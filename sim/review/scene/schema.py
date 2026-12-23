"""Closed JSON Schemas for portable scene evidence. No renderer dependency."""

from __future__ import annotations

from .records import FEATURES, MAX_OBJECTS, MAX_ROWS, REVIEW_VERSION

VERSION = "oel.scene.evidence.v1"
BASIS = dict(
    origin="Earth",
    axes="ECI",
    clock="elapsed_s",
    position="km",
    velocity="km/s",
    acceleration="km/s^2",
    attitude="q_bn_wxyz_inertial_to_body",
)


def schemas() -> dict[str, dict]:
    """Return independent Draft 2020-12 schemas keyed by bundle filename."""

    def record(**fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    def array(items, lo, hi):
        return dict(type="array", items=items, minItems=lo, maxItems=hi)

    def nullable(spec):
        return {"anyOf": [spec, {"type": "null"}]}

    num = {"type": "number"}
    time = dict(num, minimum=0)
    idx = dict(type="integer", minimum=0)
    text = dict(type="string", minLength=1)
    sha = dict(type="string", pattern="^[0-9a-f]{64}$")
    flag = {"type": "boolean"}
    source = record(
        run_id=text,
        oel_version=text,
        review_schema_version={"const": REVIEW_VERSION},
        database_sha256=sha,
        schema_sha256=sha,
        config_sha256=sha,
        initial_jd_utc=nullable(dict(num, exclusiveMinimum=0)),
        frame_model=text,
        time_scale_model=text,
        attitude_enabled=flag,
        planned_duration_s=time,
        samples=dict(type="integer", minimum=1),
        last_time_s=time,
        status={"enum": ["recorded", "partial", "terminated"]},
        reason=nullable(text),
    )
    state = record(
        object_id=text,
        position_km=array(num, 3, 3),
        velocity_km_s=array(num, 3, 3),
        q_bn=nullable(array(num, 4, 4)),
        thrust_km_s2=nullable(array(num, 3, 3)),
    )
    sample = record(sample_index=idx, time_s=time, states=array(state, 1, MAX_OBJECTS), range_rate_km_s=nullable(num))
    event = record(event_id=text, event_type=text, object_id=nullable(text), sample_index=idx, time_s=time)
    selection = record(
        objects=dict(array(text, 1, MAX_OBJECTS), uniqueItems=True),
        interval_s=array(time, 2, 2),
        sample_count=dict(type="integer", minimum=1, maximum=MAX_ROWS),
        include_relative=flag,
        include_thrust=flag,
        prefix_reason=nullable(text),
    )
    manifest = record(
        version={"const": VERSION},
        basis={"const": dict(BASIS)},
        source=source,
        required_features=dict(array({"enum": list(FEATURES)}, 1, len(FEATURES)), uniqueItems=True),
        selection=selection,
        samples_sha256=sha,
        content_sha256=sha,
    )
    tables = record(samples=array(sample, 1, MAX_ROWS), events=array(event, 0, MAX_ROWS))
    return {
        name: {"$schema": "https://json-schema.org/draft/2020-12/schema", **spec}
        for name, spec in (("manifest.json", manifest), ("samples.json", tables))
    }
