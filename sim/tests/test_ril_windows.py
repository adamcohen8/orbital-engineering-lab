"""Windows local transport. Exercise the real loopback wire on other hosts too."""

import json
import os
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import TimeoutError as FutureTimeout

import pytest

from examples.ril import bundle
from sim import ril
from sim.api import SimulationConfig
from sim.ril.contracts import MAX_BYTES
from sim.ril.pilot import PilotClient, PilotGrant
from sim.ril.transports import local, loopback, polling
from sim.ril.transports.framing import encode
from sim.ril.transports.polling import PollingClient
from sim.ril.worker import Worker
from sim.tests.test_ril_observer import _GRANT, _PAIR, _baseline, _input


@pytest.fixture(autouse=True)
def local_wire(monkeypatch):
    monkeypatch.setattr(local, "TRANSPORT", "loopback")


@pytest.mark.parametrize("bad", ("0", "-1", "65536", "1:2", "localhost", "10.1.1.1:80", "１２"))
def test_no_host_or_invalid_port(bad):
    with pytest.raises(ril.Error, match="invalid_invitation"):
        local.connection(loopback.PREFIX + bad + "|" + "f" * 64)


def test_authenticated_framing_and_bad_peer():
    seen = []
    server = local.Endpoint(lambda request: seen.append(request))
    try:
        address, token = loopback.address(server.invitation)
        assert address[0] == "127.0.0.1"
        wrong = server.invitation[:-1] + ("1" if token[-1] == "0" else "0")
        with pytest.raises(ril.Error, match="unauthorized"):
            local.connection(wrong)({"op": "hello"})
        for invalid in (True, False):
            with socket.create_connection(address, timeout=2) as sock:
                client = loopback.Exchange(token)
                sock.sendall(client.hello)
                proof = loopback._exact(sock, 64, time.monotonic() + 2)
                if invalid:
                    sock.sendall(struct.pack("!I", MAX_BYTES + 1))
                else:
                    packet = client.request(proof, encode({"op": "read"}))
                    sock.sendall(packet[:-1] + bytes([packet[-1] ^ 1]))
                assert sock.recv(1) == b""
        assert not seen
        assert local.connection(server.invitation)({"op": "hello"}) is None
        assert seen == [{"op": "hello"}]
    finally:
        server.close()
    assert not server._thread.is_alive()


def _next(client):
    until = time.monotonic() + 4
    while time.monotonic() < until:
        update = client.poll()
        if update is not None:
            return update
        time.sleep(.001)
    pytest.fail("Missing observer update")


def test_join_stall_resume_and_revoke(tmp_path):
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as run:
        invitation = run.listen(_GRANT)
        view = PollingClient(invitation, _PAIR, docking=True)
        assert _next(view)["tick"] == "0"
        assert view.capabilities["transport"] == "loopback"
        with socket.create_connection(loopback.address(invitation)[0], timeout=2) as slow:
            slow.sendall(b"\0")
            for _ in range(15):
                run.step()
            sample = _next(view)
        assert sample["skipped"] == 14
        assert [e["event"] for e in sample["events"]] == ["first_contact", "soft_capture"]
        view.close()
        client = ril.Client.connect(invitation)
        assert _baseline(client)["tick"] == "15"
        with pytest.raises(ril.Error, match="invalid_request"):
            local.connection(invitation)({"op": "step", "version": ril.VERSION})
        run.cancel()
        assert client.poll()["status"] == "cancelled"
        run.stop_listening(invitation)
        with pytest.raises(OSError):
            ril.Client.connect(invitation)


def test_local_pilot_receipt_and_stale_grant(tmp_path):
    cfg = SimulationConfig.from_yaml(_input(tmp_path, "pilot"))
    with ril.Runtime.open(cfg) as run:
        grant = PilotGrant("chaser", ("x",), 160)
        flight = run.enable_pilot(grant)
        old = flight.listen()
        first = PilotClient.connect(old)
        first.submit("1", {"x": 1}, for_tick=1)
        run.step()
        assert first.receipt("1")["status"] == "released_to_stack"
        run.transfer_pilot(grant)
        with pytest.raises(OSError):
            PilotClient.connect(old)


def test_worker_with_independent_inspector_and_unicode_path(tmp_path):
    folder = tmp_path / "flight Δ & 1"
    folder.mkdir()
    with Worker(_input(folder), _GRANT) as worker:
        with subprocess.Popen([sys.executable, "-B", "-m", "sim.ril.inspect"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as display:
            try:
                display.stdin.write(worker.invitation + "\n")
                display.stdin.flush()
                worker.step()
                worker.cancel()
                output, _ = display.communicate(timeout=20)
                assert display.returncode == 0 and "status=cancelled" in output
                assert worker.invitation not in output
            finally:
                if display.poll() is None:
                    display.kill()
    assert worker.process.returncode == 0


def test_relocated_launcher_scripts(tmp_path):
    root = tmp_path / "before"
    root.mkdir()
    command = bundle._scripts(root)
    target = tmp_path / "after Δ & 2"
    root.rename(target)
    # Check the generated imports and both entry points under isolated Python.
    package = target / "game/examples/ril"
    package.mkdir(parents=True)
    for directory in (package.parent, package):
        (directory / "__init__.py").touch()
    for name, module, method in ((command.name, "launcher", "launch"), ("oel-worker.py", "docking_sdk", "pipe_main")):
        (package / (module + ".py")).write_text(f"def {method}(): print('{method}')")
        out = subprocess.check_output([sys.executable, "-I", "-B", target / name], text=True, timeout=10)
        assert out.strip() == method


@pytest.mark.skipif(os.name != "nt", reason="native Windows process handles")
def test_exit_with_parent_on_windows(tmp_path):
    import ctypes as ct
    from ctypes import wintypes as wt

    source = _input(tmp_path)
    program = """
import json, os, sys
from sim.ril import Grant
from sim.ril.worker import Worker
host = Worker(sys.argv[1], Grant('instructor', ('target','chaser')))
print(json.dumps([host.process.pid, host.invitation]), flush=True)
sys.stdin.readline()
os._exit(0)
"""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
    kernel.CloseHandle.argtypes = (wt.HANDLE,)
    with subprocess.Popen([sys.executable, "-B", "-c", program, source], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as owner:
        try:
            pid, invitation = json.loads(owner.stdout.readline())
            handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
            assert handle
            try:
                assert ril.Client.connect(invitation).capabilities["transport"] == "loopback"
                owner.stdin.close()
                assert owner.wait(timeout=10) == 0
                assert kernel.WaitForSingleObject(handle, 5000) == 0
            finally:
                kernel.CloseHandle(handle)
            with pytest.raises(OSError):
                ril.Client.connect(invitation)
        finally:
            if owner.poll() is None:
                owner.kill()


def test_inherited_binary_pipes_and_timeout(tmp_path, monkeypatch):
    from sim.ril import worker

    monkeypatch.setattr(worker, "_PIPES", True)
    path = _input(tmp_path)
    with Worker(path, _GRANT) as host:
        process = host.process
        assert _baseline(ril.Client.connect(host.invitation))["tick"] == "0"
        assert host.step() == 1
        host.cancel()
    assert process.returncode == 0
    assert process.stdin.closed and process.stdout.closed
    with pytest.raises(FutureTimeout):
        Worker(path, _GRANT, timeout=.000001)


@pytest.mark.parametrize("gap", [0., 5.])
def test_paused_redraw_during_proof_preserves_event_cursor(tmp_path, monkeypatch, gap):
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as run:
        # Keep simulation time independent of the display's wall clock.
        offset = 0.
        monkeypatch.setattr(polling, "monotonic", lambda: time.monotonic() + offset)
        view = PollingClient(run.listen(_GRANT), _PAIR, docking=True)
        try:
            assert _next(view)["tick"] == "0"
            time.sleep(.005)
            assert view.poll() is None
            assert view._pending_proof
            # Miss the server's quarter-second handshake window before sending
            # the authenticated request. No resubscription or event loss.
            time.sleep(.35)
            offset = gap
            while not run.done:
                run.step()
            terminal = _next(view)
            assert terminal["status"] == "completed"
            assert [e["id"] for e in terminal["events"]] == ["1", "2", "3"]
        finally:
            view.close()


def test_revoked_connect_cannot_consume_pilot_deadline(tmp_path, monkeypatch):
    cfg = SimulationConfig.from_yaml(_input(tmp_path, "pilot"))
    with ril.Runtime.open(cfg) as run:
        pilot = run.enable_pilot(PilotGrant("chaser", ("x",), 160)).local()
        invitation = run.listen(_GRANT)
        run.stop_listening(invitation)

        class DelayedRefusal(socket.socket):
            def connect(self, address):
                # Model a closed port where Winsock delays refusal until timeout.
                time.sleep(min(self.gettimeout(), .6))
                raise TimeoutError

        pilot.submit("1", {"x": 1}, for_tick=1)
        with monkeypatch.context() as scope:
            scope.setattr(socket, "socket", DelayedRefusal)
            with pytest.raises(TimeoutError):
                ril.Client.connect(invitation)
        run.step()
        assert pilot.receipt("1")["status"] == "released_to_stack"


def test_slow_server_keeps_original_deadline(tmp_path, monkeypatch):
    with ril.Runtime.open(SimulationConfig.from_yaml(_input(tmp_path))) as run:
        view = PollingClient(run.listen(_GRANT), _PAIR, docking=True)
        try:
            assert _next(view)["tick"] == "0"
            clock = [time.monotonic() + .01]
            monkeypatch.setattr(polling, "monotonic", lambda: clock[0])
            monkeypatch.setattr(view, "_advance", lambda: None)
            assert view.poll() is None
            deadline = view._deadline
            for _ in range(17):
                clock[0] += .1
                assert view.poll() is None
                assert view._deadline == deadline
            clock[0] = deadline
            with pytest.raises(ril.Error, match="observer_timeout"):
                view.poll()
            assert view.closed
        finally:
            view.close()
