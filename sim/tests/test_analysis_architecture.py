from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

from sim.analysis.architecture import ANALYSIS_FAMILIES, analysis_module_for

ROOT = Path(__file__).resolve().parents[2]


def test_analysis_package_import_is_lazy_in_a_fresh_process() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, sim.analysis as analysis; "
            "assert not [name for name in sys.modules if name.startswith('sim.analysis.')]; "
            "assert len(analysis.__all__) == len(analysis._EXPORTS); "
            "assert analysis.loaded_export_names() == ()",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_analysis_ownership_map_is_unique_and_resolves_facade_exports() -> None:
    modules = [family.module for family in ANALYSIS_FAMILIES]
    names = [capability for family in ANALYSIS_FAMILIES for capability in family.capabilities]
    assert len(modules) == len(set(modules))
    assert len(names) == len(set(names))

    facade = importlib.import_module("sim.analysis")
    for family in ANALYSIS_FAMILIES:
        implementation = importlib.import_module(family.module)
        assert family.facade == "sim.analysis"
        for capability in family.capabilities:
            assert analysis_module_for(capability) == family.module
            assert getattr(facade, capability) is getattr(implementation, capability)


def test_analysis_facade_preserves_star_import_inventory() -> None:
    facade = importlib.import_module("sim.analysis")
    namespace: dict[str, object] = {}
    exec("from sim.analysis import *", namespace)
    assert {name for name in namespace if not name.startswith("__")} == set(facade.__all__)


def test_analysis_owners_do_not_depend_on_interface_or_reporting_layers() -> None:
    forbidden_prefixes = (
        "integrations",
        "sim.execution",
        "sim.reporting",
        "sim.single_run",
    )
    for path in (ROOT / "sim" / "analysis").glob("*.py"):
        if path.name in {"__init__.py", "architecture.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = importlib.util.resolve_name("." * node.level + module, "sim.analysis")
                imported = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            assert not any(
                value == prefix or value.startswith(prefix + ".") for value in imported for prefix in forbidden_prefixes
            ), f"{path} imports an interface-layer module"


def test_resolved_analysis_exports_keep_implementation_identity() -> None:
    facade = importlib.import_module("sim.analysis")
    assert all(
        getattr(facade, capability) is getattr(importlib.import_module(family.module), capability)
        for family in ANALYSIS_FAMILIES
        for capability in family.capabilities
    )
    assert set(facade.loaded_export_names()) == set(facade.__all__)
