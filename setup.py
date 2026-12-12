from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class CleanBuildPy(build_py):
    """Prevent ignored stale build/lib files from leaking into wheels."""

    def run(self) -> None:
        # Only the default staging tree belongs to us. A caller can supply
        # --build-lib pointing to an existing directory shared with other work.
        build_lib = Path(self.build_lib).absolute()
        default = Path(__file__).resolve().parent / "build" / "lib"
        if not self.dry_run and build_lib == default and build_lib.exists() and build_lib.resolve() == default:
            shutil.rmtree(build_lib)
        super().run()


setup(cmdclass={"build_py": CleanBuildPy})
