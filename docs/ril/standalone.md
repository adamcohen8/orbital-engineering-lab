# Offline docking trainer

With the [game extra](../installation.md) installed, run `oel-docking --info` for the runtime, protocol, available profiles and save folder. Launch `oel-docking` for the keyboard menu or use `python -m examples.ril.pilot --menu` from a checkout. The installed command defaults to `~/OEL/Docking`. The source command defaults to `outputs/ril`. Choose another writable folder with `--output`.

| Key | Menu action |
| --- | --- |
| W | Choose the embedded engine or the supervised local worker |
| F | Choose the original 20 Hz profile or the nominal 60 Hz profile |
| I | Toggle display interpolation |
| Enter | Fly manually |
| D | Watch a corrected approach |
| Esc | Exit |

Use the [control guide](pilot.md) to fly and the [timing guide](pacing.md) to replay, inspect lag or measure input response. A worker uses the matching interpreter, engine and protocol and a private inherited owner channel. The owner and worker verify their identity before startup. Normal shutdown closes the channel. A lost host triggers cleanup when the child reaches its next owner read. A hung solver would require an external supervisor.

## Build a local development folder

The optional [folder builder](../../examples/ril/bundle.py) targets Windows and POSIX hosts with a compatible relocatable CPython and trusted offline wheels. This path is experimental. It includes no Blender executable, hosted service, compiler, system-wide installation or automatic updater.

1. Start with a clean, reviewed, relocatable CPython tree with `bin/python3` on POSIX or `python.exe` on Windows, plus pip. Verify the interpreter and wheels against their trusted sources. Use a public OEL wheel, its complete local dependency closure, matching native OEL wheels, and the Pygame provider for the chosen Python version. Include the required notices.
2. Prepare a JSON lock with `runtime_sha256` from `examples.ril.bundle.tree_digest(runtime.resolve())` and a `wheels` list. Each entry has a local `path` and its independently reviewed `sha256`. Use one wheel per distribution for the target platform. A digest identifies the input and cannot establish its trustworthiness.
3. Build into a fresh path from the matching public source or installed package.

```sh
python -m examples.ril.bundle --runtime /trusted/python --lock /trusted/game-lock.json --output "Docking Lab"
```

The build verifies digests, copies the runtime, installs into a separate local module tree without index access, checks requirements and writes `inventory.json`. The inventory includes file hashes, relative link destinations, profile identities and the wheel list. Keep the input lock separately. Check redistribution rights, supply-chain requirements and platform signing before any distribution.

On Windows, use a reviewed, relocatable full Python runtime with python.exe at its root and pip available in isolated mode. The builder copies local wheels into temporary storage so installing does not require symbolic link privileges. Budget an extra copy of the wheels. A virtual environment that refers to an external base installation cannot serve as a portable runtime.

In PowerShell from the relocated output directory, check the runtime and an owner-controlled worker.

```powershell
.\runtime\python.exe -I -B -X utf8 ".\Docking Lab.py" --info
.\runtime\python.exe -I -B -X utf8 ".\Docking Lab.py" --worker --headless --script corrected --output "$HOME\OEL\Attempts"
```

For a C# or Godot docking client, select the absolute path to oel-worker.py in that directory. Clear OEL_PYTHON so the client uses the neighboring runtime. The docking entry point uses the fixed profile. Generate a separate [scene launcher](sdk.md#windows-development) for a custom scenario. Test a copy of the folder in a new location before relying on it. Desktop editor and redistribution qualification are separate.

On POSIX launch `Docking Lab.command` from inside the folder. The script resolves its own interpreter relative to itself. To test relocation, move the whole folder, use a fresh save location, and run both variants with networking disabled.

```sh
"./Docking Lab.command" --info
"./Docking Lab.command" --profile 60 --headless --script corrected --output /writable/attempts
"./Docking Lab.command" --worker --profile 60 --replay /writable/attempts/TRACE.json --quit-on-complete
```

A completed replay checks the deterministic frames and docking summary. The original trace remains available after a failed attempt. If startup fails, inspect the console and check the profile hashes, Pygame availability, worker support and output permissions. Install upgrades side by side and recheck replay compatibility. Removing the local folder leaves user saves in place.
