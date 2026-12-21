"""Local data-only catalog review and numerical evidence operations."""

from .catalog_forecasts import calibrate_freshness, catalog_forecasts, forecast_series
from .catalog_history import catalog_batch, catalog_history, catalog_links, catalog_revision, merge_catalog
from .catalog_pair import catalog_pair
from .catalog_trends import (
    catalog_changes_series,
    catalog_samples,
    catalog_selection,
    catalog_trends,
    score_catalog_phases,
)
from .evidence_claims import check_claims, evidence_series

_ACTIONS = {
    catalog_pair: (
        "compute",
        "first second start_s end_s cutoff_s",
        "max_age_s clock screen_age_s within_km",
        "Compare two source manifests on an hourly grid with alternate fits and a frozen OGP baseline.",
    ),
    catalog_batch: ("read", "source cutoff_s", "clock clocks", "Decode one bounded catalog delivery manifest."),
    merge_catalog: ("compute", "batches", "tolerances", "Reconcile verified batches under the same issue."),
    catalog_history: (
        "compute",
        "manifests cutoff_s",
        "clock clocks tolerances",
        "Reconcile catalog estimates at a declared cutoff.",
    ),
    catalog_links: (
        "read",
        "history expected_sha256 projections",
        "vintage vintage_sha256",
        "Check portable investigation deliveries and optional forecast context.",
    ),
    catalog_revision: (
        "read",
        "earlier later earlier_sha256 later_sha256",
        "",
        "Compare two issued views retrospectively.",
    ),
    catalog_trends: (
        "compute",
        "history expected_sha256 gap_s windows_s floor_m threshold",
        "minimum gap_fraction followup followup_s cluster_s context",
        "Compute full visible multi-scale ranks and phases.",
    ),
    catalog_selection: (
        "read",
        "trends expected_sha256",
        "order limit start_s end_s mode",
        "Review a ranked or chronological selection with omissions.",
    ),
    catalog_samples: ("read", "trends expected_sha256", "offset limit", "Project a traceable visual evidence page."),
    catalog_changes_series: ("read", "trends expected_sha256", "", "Project every eligible change for claim checks."),
    score_catalog_phases: (
        "compute",
        "trends expected_sha256 truth_windows",
        "limit",
        "Evaluate phases and equal-budget shortlists separately from ranking.",
    ),
    catalog_forecasts: (
        "compute",
        "history expected_sha256",
        "gap_s start_s end_s minimum references independent",
        "Compare OGP vintages at identical later epochs.",
    ),
    forecast_series: (
        "read",
        "forecasts expected_sha256",
        "field",
        "Bind numerical checks to strict paired comparisons.",
    ),
    calibrate_freshness: (
        "compute",
        "case controls tolerance_s",
        "min_histories",
        "Estimate background gain on matched independent quiet histories.",
    ),
    evidence_series: (
        "read",
        "rows quantity unit frame cutoff_s epoch_utc revision",
        "group_independence",
        "Seal a complete timed selection with units and groups.",
    ),
    check_claims: (
        "read",
        "series claims expected_sha256",
        "",
        "Test explicit numerical claims and return counterexamples.",
    ),
}
ROUTES = {f.__name__: fields for f, fields in _ACTIONS.items()}
_HANDLERS = {f.__name__: f for f in _ACTIONS}
NEXT = {
    "catalog_batch": ("merge_catalog",),
    "merge_catalog": ("catalog_trends", "catalog_forecasts"),
    "catalog_history": ("catalog_trends", "catalog_forecasts", "catalog_links", "catalog_revision"),
    "catalog_trends": ("catalog_selection", "catalog_changes_series", "catalog_samples", "score_catalog_phases"),
    "catalog_forecasts": ("forecast_series", "calibrate_freshness"),
    "forecast_series": ("check_claims",),
    "catalog_changes_series": ("check_claims",),
    "evidence_series": ("check_claims",),
}


def dispatch(action, args):
    return _HANDLERS[action](**args)
