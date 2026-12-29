"""Launch a trusted Blender view alongside the owner-controlled trainer."""

import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from sim.rendering.blender import build_library


class Companion:
    def __init__(self, stack, executable, invitation, *, interpolate=False):
        here = Path(__file__).resolve().parent
        work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        archive = build_library(work / "oel_blender.zip")
        self.link, child = socket.socketpair(type=socket.SOCK_DGRAM)
        stack.enter_context(self.link)
        self.link.setblocking(False)
        self.latest = None
        with child:
            cmd = [executable, "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                   "--python", here / "blender_scene.py", "--python", here / "blender_keys.py",
                   "--", *(["--oel-interpolate"] if interpolate else []), str(child.fileno()),
                   archive, work / "ready"]
            self.process = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, pass_fds=(child.fileno(),), text=True,
                env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            )
            stack.callback(self.stop)
            with self.process.stdin as stream:
                stream.write(invitation + "\n")

    def stop(self):
        try:
            self.link.send(b"stop")
        except OSError:
            pass  # Window already closed. Never force-close an editor.

    def detach(self):
        # Only the owner waits, with stepping already stopped.
        self.link.settimeout(.25)
        try:
            self.link.send(b"detach")
            for _ in range(32):
                if self.link.recv(1024) == b"detached":
                    break
        except OSError:
            pass
        finally:
            self.link.setblocking(False)

    def rejoin(self, invitation):
        self.latest = None
        self.link.send(invitation.encode())

    def read(self, session):
        for _ in range(32):
            try:
                timestamp, held, identity = json.loads(self.link.recv(1024))
            except BlockingIOError:
                break
            if identity == session:
                self.latest = timestamp, set(held)
        if self.latest and 0 <= time.monotonic() - self.latest[0] <= .2:
            return self.latest[1]
        return None
