"""Retrospective Earth imaging entry points and contracts.

The opportunity evaluator remains lazy so review-only installations can import
the package and its geometry/query modules without importing optional SAR/EO
dependencies.
"""

__all__ = [
    "OPPORTUNITY_CONTRACT",
    "OpportunityCandidate",
    "OpportunitySearchResult",
    "search_opportunities",
    "FLEET_WINDOWS_CONTRACT",
    "FleetProduct",
    "FleetSubset",
    "FleetSubsetResult",
    "FleetVariant",
    "FleetWindow",
    "FleetWindowCoverage",
    "FleetWindowsError",
    "FleetWindowsReport",
    "analyze_fleet_variants",
    "analyze_fleet_windows",
    "rolling_windows",
    "InstrumentPointingReplay",
    "write_quality_gap_map",
    "write_quality_gap_point_plot",
    "write_constellation_fom_map",
    "write_constellation_cell_plot",
    "plot_constellation_output",
    "write_constellation_evidence_html",
    "REFINEMENT_CONTRACT",
    "RefinementError",
    "RefinementStage",
    "refine_candidates",
    "compare_refinement_runs",
    "STAGES_CONTRACT",
    "OptimizationStagesError",
    "run_refinement",
    "validate_refinement",
]


def __getattr__(name):
    if name in __all__:
        if name == "InstrumentPointingReplay":
            from .geometry import InstrumentPointingReplay

            return InstrumentPointingReplay
        if name in {"write_quality_gap_map", "write_quality_gap_point_plot"}:
            from .quality_plot import write_quality_gap_map, write_quality_gap_point_plot

            return {
                "write_quality_gap_map": write_quality_gap_map,
                "write_quality_gap_point_plot": write_quality_gap_point_plot,
            }[name]
        if name in {
            "write_constellation_fom_map",
            "write_constellation_cell_plot",
            "plot_constellation_output",
            "write_constellation_evidence_html",
        }:
            from .optimization_plot import (
                plot_constellation_output,
                write_constellation_cell_plot,
                write_constellation_evidence_html,
                write_constellation_fom_map,
            )

            return {
                "write_constellation_fom_map": write_constellation_fom_map,
                "write_constellation_cell_plot": write_constellation_cell_plot,
                "plot_constellation_output": plot_constellation_output,
                "write_constellation_evidence_html": write_constellation_evidence_html,
            }[name]
        if (
            name.startswith("Fleet")
            or name.startswith("analyze_fleet")
            or name == "rolling_windows"
            or name == "FLEET_WINDOWS_CONTRACT"
        ):
            from . import fleet_windows

            return getattr(fleet_windows, name)
        if name in {
            "REFINEMENT_CONTRACT",
            "RefinementError",
            "RefinementStage",
            "refine_candidates",
            "compare_refinement_runs",
        }:
            from . import optimization_refinement

            return getattr(optimization_refinement, name)
        if name in {"STAGES_CONTRACT", "OptimizationStagesError", "run_refinement", "validate_refinement"}:
            from . import optimization_stages

            return getattr(optimization_stages, name)
        from . import opportunities

        return getattr(opportunities, name)
    raise AttributeError(name)
