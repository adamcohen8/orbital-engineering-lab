"""Study declarations for illustrative simulations, scoped to each exact input."""

from sim.analysis.confidence_applicability import SCHEMA


def contract():
    return dict(schema_version=SCHEMA, as_of="2026-12-12", by_config={}, claims={}, dependencies={}, references={})


def ceiling(metric, units, limit):
    return dict(id=metric, metric=metric, units=units, operator="less_than_or_equal", limit=limit)


def required(metric):
    return dict(id=metric, metric=metric, units="unitless", operator="equals", limit=1)


def declaration(digest, owner, component, fidelity, metrics, variables, assumptions, *, end, gap, initial=None):
    fields = {key: dict(role=role, units=units, frame=frame) for key, (role, units, frame, _) in variables.items()}
    return dict(
        scope=dict(
            model=owner, version="1", component=component, fidelity=fidelity, config_hash=digest, variables=fields
        ),
        metrics=metrics,
        assumptions=assumptions,
        limits={k: v[3] for k, v in variables.items()},
        initial=initial or {},
        start_s=0.0,
        end_s=end,
        max_gap_s=gap,
        less_equal=[],
        references=[],
    )


def evidence(requirements, values, histories):
    availability = {
        r["metric"]: dict(
            units=r["units"], status="evaluated" if values.get(r["metric"]) is not None else "not_evaluated"
        )
        for r in requirements
    }
    return dict(**values, metric_availability=availability, model_histories=histories)


def history(model, samples, end=None):
    return dict(scope=model["scope"], samples=samples, end_s=end)
