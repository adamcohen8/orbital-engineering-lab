# ruff: noqa: E402 -- automation cache policy must run before plotting imports.
"""Agent-oriented OEL workflow recipes and evidence packets."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING
from typing import Any as _Any

from sim.runtime_environment import configure_headless_runtime, configure_runtime_caches

configure_runtime_caches()
configure_headless_runtime()

from sim.agent_task.models import (
    AGENT_EVIDENCE_PACKET_VERSION,
    AgentPlotRecipe,
    AgentTaskRecipe,
    EvidencePacket,
    FailureHint,
    SemanticMetric,
)
from sim.agent_task.recipes import get_recipe, list_recipes
from sim.agent_task.semantics import get_semantic_metric, list_semantic_metrics, semantic_metric_request_rows

if _TYPE_CHECKING:
    from sim.agent_task.plot_recipes import get_plot_recipe, list_plot_recipes
    from sim.agent_task.runner import compare_configs, compare_outputs, create_plot, inspect_output, run_recipe

__all__ = [
    "AGENT_EVIDENCE_PACKET_VERSION",
    "AgentPlotRecipe",
    "AgentTaskRecipe",
    "EvidencePacket",
    "FailureHint",
    "SemanticMetric",
    "compare_configs",
    "compare_outputs",
    "create_plot",
    "get_plot_recipe",
    "get_recipe",
    "get_semantic_metric",
    "inspect_output",
    "list_plot_recipes",
    "list_recipes",
    "list_semantic_metrics",
    "run_recipe",
    "semantic_metric_request_rows",
]


# Plain registry discovery should not initialize rendering or execution.
_PLOT_COMMANDS = ("get_plot_recipe", "list_plot_recipes")
_RUN_COMMANDS = ("compare_configs", "create_plot", "inspect_output", "run_recipe")
_LAZY_MODULES = ("plot_recipes", "runner", "failures")


def _original_export(name: str) -> _Any:
    # Preserve the original from-import bindings even if an owner has been
    # temporarily patched before a consumer first asks for a facade name.
    owner = ".plot_recipes" if name in _PLOT_COMMANDS else ".runner"
    return _import_module(owner, __name__)._FACADE_EXPORTS[name]


def __getattr__(name: str) -> _Any:
    if name in _LAZY_MODULES:
        return _import_module(f".{name}", __name__)
    if name in _PLOT_COMMANDS or name in _RUN_COMMANDS or name == "compare_outputs":
        return _original_export(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_LAZY_MODULES})
