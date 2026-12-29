# ruff: noqa: F401,F403,F405,I001
from .campaign_common import *
from .metrics import _metric_paths_need_payload
from .monte_carlo_preparation import prepare_monte_carlo_runs

def can_run_monte_carlo_campaign(cfg: SimulationScenarioConfig) -> bool:
    """Return whether this campaign slice is owned by the execution package."""
    return bool(cfg.monte_carlo.enabled)


def _metric_gate_entries(gates: Any) -> list[dict[str, Any]]:
    if isinstance(gates, list):
        return [dict(item) for item in gates if isinstance(item, dict)]
    if not isinstance(gates, dict):
        return []
    out: list[dict[str, Any]] = []
    for key in ("metric_gates", "metrics", "generic"):
        raw = gates.get(key)
        if isinstance(raw, list):
            out.extend(dict(item) for item in raw if isinstance(item, dict))
    return out


def _metric_gates_need_payload(gates: Any) -> bool:
    paths = [
        str(gate.get("metric", "") or gate.get("path", "") or "").strip()
        for gate in _metric_gate_entries(gates)
    ]
    return _metric_paths_need_payload(paths)


def _mc_checkpoint_dir(outdir: Path) -> Path:
    return outdir / "mc_checkpoints"


def _mc_checkpoint_path(outdir: Path, iteration: int) -> Path:
    return _mc_checkpoint_dir(outdir) / f"iteration_{int(iteration):04d}.json"


_checkpoint_result = _campaign_checkpoint_result


def _mc_checkpoint_can_resume(result: dict[str, Any] | None) -> bool:
    """Legacy results remain readable, but aggregation needs a run summary."""
    return result is not None and isinstance(result.get("summary"), dict)


def _load_mc_checkpoint(outdir: Path, iteration: int, config_hash: str | None = None) -> dict[str, Any] | None:
    path = _mc_checkpoint_path(outdir, iteration)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Ignoring unreadable Monte Carlo checkpoint %s: %s", path, exc)
        return None
    if not isinstance(raw, dict):
        return None
    result = _checkpoint_result(raw, iteration)
    if result is None:
        return None
    stored_hash = str(raw.get("config_hash", "") or "")
    if config_hash is not None and stored_hash != str(config_hash):
        if stored_hash:
            logger.info("Ignoring stale Monte Carlo checkpoint %s: config hash changed.", path)
        else:
            logger.info("Ignoring legacy Monte Carlo checkpoint %s: missing config hash.", path)
        return None
    result["resumed_from_checkpoint"] = True
    return result


def _write_mc_checkpoint(outdir: Path, iteration: int, result: dict[str, Any], config_hash: str) -> None:
    path = _mc_checkpoint_path(outdir, iteration)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        str(path),
        {
            "checkpoint_version": 1,
            "iteration": int(iteration),
            "config_hash": str(config_hash),
            "result": _json_safe(result),
        },
    )


def clear_monte_carlo_checkpoints(output_dir: str | Path) -> int:
    checkpoint_dir = _mc_checkpoint_dir(Path(output_dir))
    if not checkpoint_dir.exists():
        return 0
    count = sum(1 for path in checkpoint_dir.glob("iteration_*.json") if path.is_file())
    shutil.rmtree(checkpoint_dir)
    return int(count)


def monte_carlo_checkpoint_status(
    *,
    cfg: SimulationScenarioConfig,
    root: dict[str, Any] | None = None,
    _prepared: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    outdir = Path(cfg.outputs.output_dir).expanduser().resolve()
    if _prepared is None:
        prepared = prepare_monte_carlo_runs(cfg=cfg, root=root or cfg.to_dict(), outdir=outdir)
    else:
        # This private fast path is used only by the campaign execution owner,
        # which passes the exact list it just prepared.  Keep the public API's
        # independent preparation behavior unchanged.
        prepared = _prepared
        if len(prepared) != int(cfg.monte_carlo.iterations) or [
            int(item.get("iteration", -1)) for item in prepared
        ] != list(range(int(cfg.monte_carlo.iterations))):
            raise ValueError("reused Monte Carlo checkpoint preparation is inconsistent")
    matching: list[int] = []
    stale: list[int] = []
    legacy: list[int] = []
    missing: list[int] = []
    for item in prepared:
        iteration = int(item["iteration"])
        path = _mc_checkpoint_path(outdir, iteration)
        if not path.exists():
            missing.append(iteration)
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            stale.append(iteration)
            continue
        if not isinstance(raw, dict):
            stale.append(iteration)
            continue
        stored_hash = str(raw.get("config_hash", "") or "")
        current_hash = str(item.get("config_hash", "") or _config_fingerprint(dict(item["config_dict"])))
        if not stored_hash:
            legacy.append(iteration)
        elif stored_hash == current_hash and _mc_checkpoint_can_resume(_checkpoint_result(raw, iteration)):
            matching.append(iteration)
        else:
            stale.append(iteration)
    return {
        "checkpoint_dir": str(_mc_checkpoint_dir(outdir)),
        "total": int(len(prepared)),
        "matching": matching,
        "stale": stale,
        "legacy": legacy,
        "missing": missing,
        "matching_count": int(len(matching)),
        "stale_count": int(len(stale)),
        "legacy_count": int(len(legacy)),
        "missing_count": int(len(missing)),
    }

__all__ = [name for name in globals() if not name.startswith("__")]
