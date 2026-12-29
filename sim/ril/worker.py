"""Opt-in supervised helper. Owner commands travel only on a private inherited channel."""

from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack
from dataclasses import asdict
from pathlib import Path

from .contracts import VERSION, Error, Grant
from .runtime import Runtime, _check_history_samples, engine_version
from .transports.framing import receive, send
from .views import ViewGrant

_PIPES = os.name == "nt"


class _Pipes(AbstractContextManager):
    """Use the same bounded framing over two inherited binary streams."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    def recv(self, count):
        return self.reader.read1(count)

    def sendall(self, message):
        self.writer.write(message)
        self.writer.flush()

    def gettimeout(self):
        return None  # The supervisor bounds the entire exchange, including writes.

    def settimeout(self, timeout):
        assert timeout is None

    def __exit__(self, *exc):
        self.writer.close()


def _identity():
    # Source worktrees can share a development version. Bind the bridge and step owners too.
    root = Path(__file__).resolve().parents[1]
    files = [root / file for file in ("single_run.py", "public_api/session.py", "execution/docking.py")]
    files.extend(root / file for file in (
        "flight_software/manual_docking.py", "execution/single_run_history.py",
        "actuators/command_bus.py", "runtime/satellites/flight_software_runtime.py", "public_api/fsw_observations.py",
    ))
    files.extend(sorted((root / "ril").rglob("*.py")))
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return dict(protocol=VERSION, engine=engine_version(), python=list(sys.version_info[:3]),
                runtime_sha256=digest.hexdigest())


class Worker(AbstractContextManager):
    """Launch a local worker from a trusted validated scenario, using this interpreter."""

    def __init__(self, path: Path, grant: Grant | ViewGrant, *, seed: int | None = None,
                 timeout: float = 30, expected_engine: str | None = None, pilot=None, telemetry=(), event_limit=64,
                 profile: bool = False, history_samples: int | None = 128):
        _check_history_samples(history_samples)
        if not isinstance(profile, bool):
            raise ValueError("profile must be a boolean")
        self.profile = None
        if os.name not in ("posix", "nt"):
            raise Error("local_transport_unavailable")
        self._closed = False
        self._completed = False
        self.shutdown_forced = False
        self._paused = False
        if not isinstance(grant, (Grant, ViewGrant)):
            raise Error("invalid_grant")
        if pilot is not None:
            from .pilot import PilotGrant

            if not isinstance(pilot, PilotGrant):
                raise Error("invalid_pilot_grant")
        self._directory = (tempfile.TemporaryDirectory(prefix="oel-worker-", dir="/tmp")
                           if os.name == "posix" else None)
        self._owner = self.process = self._io = None
        self._timeout = timeout
        try:
            # Pin imports even from a different working directory. Keep the Windows
            # channel independent of interpreter redirector PIDs and Winsock sharing.
            root = str(Path(__file__).resolve().parents[2])
            cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-c"]
            bootstrap = ("import sys;sys.path.insert(0,sys.argv[1]);"
                         "from sim.ril.worker import _serve;")
            if _PIPES:
                redirect = "import os;out=os.dup(1);os.dup2(2,1);"
                self.process = subprocess.Popen(
                    [*cmd, redirect + bootstrap + "_serve(out, int(sys.argv[2]))", root, str(os.getpid())],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                self._owner = _Pipes(self.process.stdout, self.process.stdin)
                self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="oel-worker")
            else:
                self._owner, child = socket.socketpair()
                with child:
                    self._owner.settimeout(timeout)
                    self.process = subprocess.Popen(
                        [*cmd, bootstrap + "_serve(int(sys.argv[2]))", root, str(child.fileno())],
                        pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    )
            identity = _identity()
            if expected_engine is not None:
                identity["engine"] = expected_engine
            if self._request(None) != identity or identity["engine"] == "unknown":
                raise Error("worker_version_mismatch")
            self.identity = identity
            reply = self._exchange(dict(op="start", path=str(Path(path).resolve(strict=True)),
                                        grant=asdict(grant), telemetry=list(telemetry), event_limit=event_limit,
                                        history_samples=history_samples, profile=profile, seed=seed,
                                        directory=self._directory.name if self._directory else None,
                                        pilot=asdict(pilot) if pilot else None))
            self.invitation = reply["invitation"]
            self.pilot_invitation = reply.get("pilot")
            self.frame = reply.get("frame")
            self.timing = None
            self.done = reply["done"]
        except BaseException:
            self.close()
            raise

    def _request(self, command):
        def transfer():
            if command is not None:
                send(self._owner, command)
            return receive(self._owner)

        if self._io is None:
            return transfer()
        pending = self._io.submit(transfer)
        try:
            return pending.result(timeout=self._timeout)
        except BaseException:
            if not pending.done():
                # Release a blocked reader or writer before closing buffered streams.
                self.process.kill()
            raise

    def _exchange(self, command):
        if self._closed:
            raise Error("worker_closed")
        try:
            reply = self._request(command)
            if "error" in reply:
                raise Error(reply["error"])
            return reply
        except BaseException:
            # Never retry a step whose execution outcome is uncertain.
            self.close()
            raise

    def _manage(self, op, **values):
        result = self._exchange(dict(op=op, **values))
        if "refused" in result:
            raise Error(result["refused"])
        return result

    def listen(self, grant: ViewGrant) -> str:
        if not isinstance(grant, ViewGrant):
            raise Error("invalid_view_grant")
        return self._manage("listen", grant=asdict(grant))["invitation"]

    def stop_listening(self, invitation: str):
        if not isinstance(invitation, str):
            raise Error("unknown_invitation")
        self._manage("revoke", invitation=invitation)

    def navigation_link(self, object_id: str, available: bool):
        self._manage("link", object_id=object_id, available=available)

    def transfer_pilot(self, grant):
        from .pilot import PilotGrant

        if not isinstance(grant, PilotGrant):
            raise Error("invalid_pilot_grant")
        result = self._manage("transfer", grant=asdict(grant))
        self.pilot_invitation = result["invitation"]
        return result["receipt"]

    def step(self) -> int:
        if self.done:
            raise Error("run_ended")
        if self._paused:
            raise Error("paused")
        result = self._exchange(dict(op="step"))
        self.done = result["done"]
        self._completed = self.done
        self.frame = result.get("frame")
        self.profile = result.get("profile")
        self.timing = result.get("timing")
        return result["tick"]

    def pause(self, paused=True):
        if type(paused) is not bool:
            raise Error("invalid_pause")
        self._exchange(dict(op="pause", paused=paused))
        self._paused = paused

    def usage(self) -> dict:
        """Sample worker CPU time and peak resident memory outside the stepping loop."""
        return self._exchange(dict(op="usage"))

    def cancel(self):
        self._exchange(dict(op="cancel"))
        self.done = True

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._owner is not None and self._io is None:
            self._owner.close()
        try:
            if self.process is not None:
                if self.process.stdin is not None:
                    try:
                        self.process.stdin.close()
                    except BrokenPipeError:
                        pass
                try:
                    # Large completed histories can take seconds to finalize. Keep
                    # cancellation and uncertain/incomplete work on the short bound.
                    self.process.wait(timeout=30 if self._completed else 3)
                except subprocess.TimeoutExpired:
                    self.shutdown_forced = True
                    self.process.kill()
                    self.process.wait(timeout=3)
        finally:
            if self._io is not None:
                self._io.shutdown(wait=True)
            if self.process is not None and self.process.stdout is not None:
                self.process.stdout.close()
            if self._directory:
                self._directory.cleanup()

    def __exit__(self, *exc):
        self.close()


def _watch_parent(pid):
    """Wait on the actual supervisor process, including during a stalled step."""
    import ctypes as ct
    from ctypes import wintypes as wt

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    parent = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
    if not parent:
        raise ct.WinError(ct.get_last_error())

    def watch():
        kernel.WaitForSingleObject(parent, 0xFFFFFFFF)
        os._exit(1)

    # The handle lives exactly as long as this worker.
    threading.Thread(target=watch, daemon=True).start()


def _peak_bytes():
    if os.name == "nt":
        import ctypes as ct
        from ctypes import wintypes as wt

        class Counters(ct.Structure):
            _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("peak", ct.c_size_t),
                        ("remaining", ct.c_size_t * 7)]

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        query = kernel.K32GetProcessMemoryInfo
        query.argtypes = (wt.HANDLE, ct.POINTER(Counters), wt.DWORD)
        query.restype = wt.BOOL
        kernel.GetCurrentProcess.restype = wt.HANDLE
        counters = Counters(cb=ct.sizeof(Counters))
        if not query(kernel.GetCurrentProcess(), ct.byref(counters), counters.cb):
            raise ct.WinError(ct.get_last_error())
        return counters.peak
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def _serve(fd, parent=None):
    if parent is not None and os.name == "nt":
        _watch_parent(parent)
    with (socket.socket(fileno=fd) if parent is None else _Pipes(sys.stdin.buffer, os.fdopen(fd, "wb"))) as owner:
        directory = None
        send(owner, _identity())
        try:
            start = receive(owner)
            if start.get("op") != "start":
                raise Error("invalid_startup")
            from sim.api import SimulationConfig

            cfg = SimulationConfig.from_yaml(start["path"])
            directory = Path(start["directory"]) if start["directory"] else None
            grant_type = ViewGrant if "channels" in start["grant"] else Grant
            grant = grant_type(**start["grant"])
            from .profiling import StepProbe

            with Runtime.open(cfg, seed=start["seed"], telemetry=start["telemetry"],
                              history_samples=start["history_samples"], event_limit=start["event_limit"]) as run, ExitStack() as diagnostics:
                invitation = run.listen(grant, directory=start["directory"])
                flight = None
                if start.get("pilot"):
                    from .pilot import PilotGrant

                    flight = run.enable_pilot(PilotGrant(**start["pilot"]))
                probe = diagnostics.enter_context(StepProbe(run)) if start["profile"] else None
                send(owner, dict(invitation=invitation, done=run.done,
                                 pilot=flight.listen(directory=start["directory"]) if flight else None,
                                 frame=flight.frame if flight else None))
                while True:
                    command = receive(owner)
                    if command == {"op": "step"}:
                        tick = (probe or run).step().step_index
                        send(owner, dict(tick=tick, done=run.done, frame=flight.frame if flight else None,
                                         timing=flight.timing if flight else None,
                                         profile=probe.latest if probe else None))
                    elif command.get("op") == "pause":
                        run.pause(command["paused"])
                        send(owner, dict(paused=command["paused"]))
                    elif command.get("op") in ("listen", "revoke", "transfer", "link"):
                        try:
                            reply = _manage(run, flight, start["directory"], command)
                        except Error as exc:
                            reply = dict(refused=str(exc))
                        send(owner, reply)
                    elif command == {"op": "usage"}:
                        send(owner, dict(cpu_s=time.process_time(), peak_rss_bytes=_peak_bytes()))
                    elif command == {"op": "cancel"}:
                        run.cancel()
                        send(owner, dict(done=True))
                    else:
                        raise Error("invalid_command")
        except (EOFError, BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            send(owner, {"error": str(exc) if isinstance(exc, Error) else "worker_failed"})
        finally:
            # If the host dies, only the child can retire the empty supervisor
            # directory. Never recursively delete a path received over the wire.
            if directory and directory.parent == Path("/tmp") and directory.name.startswith("oel-worker-"):
                try:
                    directory.rmdir()
                except OSError:
                    pass  # Still occupied or already cleaned by the parent.


def _manage(run, flight, directory, command):
    """Only the private owner channel can issue or revoke grants."""
    from .pilot import PilotGrant

    if command["op"] == "listen":
        return dict(invitation=run.listen(ViewGrant(**command["grant"]), directory=directory))
    if command["op"] == "transfer":
        receipt = run.transfer_pilot(PilotGrant(**command["grant"]))
        return dict(receipt=receipt, invitation=flight.listen(directory=directory))
    if command["op"] == "link":
        run.navigation_link(command["object_id"], command["available"])
    else:
        run.stop_listening(command["invitation"])
    return {}
