# OEL RPO Trainer educational reference

This snapshot contains the browser trainer, its physics contract, reference trajectories, and browser contract tests. It comes from public OEL commit `16449f38603967a8f19a9222c0ff03e47c3ea7c8`.

From this directory, start a local HTTP server:

```sh
python3 -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/` for the tutorial and sandbox. Run `npm test` with Node.js 22 or newer to check the included fixtures and browser contracts. The physics assumptions are documented in [the physics contract](docs/physics-contract.md).

The [hosted trainer](https://oel.space/rpotrainer/) provides the live service. The local static server supports offline play. Online leaderboard and email features require a separate backend.
