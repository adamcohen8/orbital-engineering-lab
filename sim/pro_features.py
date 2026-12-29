"""Local workflow keys shared by development checkouts and public builds.

The historical names remain for import compatibility. These keys describe
local capabilities only and confer no access to private services.
"""

FEATURE_OBJECT_PARALLELISM = "object_parallelism"
FEATURE_CAMPAIGNS = "campaigns"
FEATURE_CONSTELLATION_OPTIMIZATION = "constellation_optimization"
FEATURE_PRO_COMMUNICATIONS = "pro_communications"
FEATURE_CONTROLLER_BENCH = "controller_bench"
FEATURE_CUSTOMER_PACKAGES = "customer_packages"
FEATURE_GNC_WORKBENCH = "gnc_workbench"
FEATURE_SCALE_ANALYTICS = "scale_analytics"
FEATURE_TRAJECTORY_OPTIMIZATION = "trajectory_optimization"
FEATURE_VALIDATION_EVIDENCE = "validation_evidence"

_LOCAL_FEATURES = (
    FEATURE_CAMPAIGNS,
    FEATURE_CONSTELLATION_OPTIMIZATION,
    FEATURE_CONTROLLER_BENCH,
    FEATURE_CUSTOMER_PACKAGES,
    FEATURE_GNC_WORKBENCH,
    FEATURE_OBJECT_PARALLELISM,
    FEATURE_PRO_COMMUNICATIONS,
    FEATURE_SCALE_ANALYTICS,
    FEATURE_TRAJECTORY_OPTIMIZATION,
    FEATURE_VALIDATION_EVIDENCE,
)


def require_pro_feature(feature: str, *, version: str | None = None, **_kwargs) -> None:
    """Accept known local workflow keys without activation, regardless of version."""
    if feature not in _LOCAL_FEATURES:
        raise ImportError(f"Feature {feature!r} is not included in the local edition of OEL.")


__all__ = [
    "FEATURE_CAMPAIGNS",
    "FEATURE_CONSTELLATION_OPTIMIZATION",
    "FEATURE_PRO_COMMUNICATIONS",
    "FEATURE_CONTROLLER_BENCH", "FEATURE_CUSTOMER_PACKAGES", "FEATURE_GNC_WORKBENCH",
    "FEATURE_OBJECT_PARALLELISM", "FEATURE_SCALE_ANALYTICS", "FEATURE_TRAJECTORY_OPTIMIZATION",
    "FEATURE_VALIDATION_EVIDENCE", "require_pro_feature",
]
