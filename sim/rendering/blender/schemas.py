"""Portable structural contracts for authors and offline inspection of review output."""

from sim.review.scene import schemas as evidence_schemas


def record_schemas():
    """Return independent Draft 2020-12 schemas by logical filename, including both evidence files.

    Extensible renderer metadata is descriptive. Runtime checks still own mesh registration,
    coordinate conventions, content hashes, file bounds, camera support and frame parity.
    """

    def obj(**fields):
        return dict(type="object", properties=fields, required=list(fields))

    def array(item, lo=0, hi=None):
        rule = dict(type="array", items=item, minItems=lo)
        if hi is not None:
            rule["maxItems"] = hi
        return rule

    def enum(*values):
        return dict(enum=list(values))

    text = dict(type="string", minLength=1)
    number = dict(type="number")
    boolean = dict(type="boolean")
    index = dict(type="integer", minimum=0)
    count = dict(type="integer", minimum=1, maximum=600)
    fps = dict(type="integer", minimum=1, maximum=60)
    digest = dict(type="string", pattern="^[a-f0-9]{64}$")
    hashes = dict(type="object", additionalProperties=digest, minProperties=1)
    mapping = dict(type="object")
    vec = array(number, 3, 3)
    identifier = dict(type="string", pattern="^[A-Za-z0-9_.-]{1,64}$")
    attribution = dict(type="string", pattern=r"\S", maxLength=1024)
    mount = dict(obj(position_body_m=vec, axis_body=vec), additionalProperties=False)
    asset = dict(
        obj(
            schema=enum("oel.spacecraft_asset.v1"),
            id=identifier,
            revision=identifier,
            sha256=digest,
            source=attribution,
            rights=attribution,
            credit=attribution,
            units=enum("m", "cm", "mm"),
            pivot=vec,
            body_from_mesh=array(vec, 3, 3),
            dimensions_m=array(dict(type="number", minimum=1e-6), 3, 3),
            nose_mesh=vec,
            attachments=dict(type="object", maxProperties=64, propertyNames=identifier, additionalProperties=mount),
            materials=enum(["opaque_metallic_roughness"]),
        ),
        additionalProperties=False,
    )
    evidence = evidence_schemas()
    source = evidence["manifest.json"]["properties"]["source"]
    frame = obj(
        index=index,
        sample_index=index,
        time_s=number,
        origin_km=vec,
        segment=index,
        cut=array(text),
        hold=boolean,
        event_ids=array(text),
        fps=fps,
        elapsed_step_s=number,
    )
    pts = dict(type="array", prefixItems=[index, dict(type="integer", minimum=1)], minItems=2, maxItems=2)
    overlay = obj(
        schema=enum("oel.scene.overlay.v1"),
        manifest_sha256=digest,
        frame=frame,
        pts=pts,
        camera=text,
        projection=mapping,
        metrics=mapping,
        objects=mapping,
        events=array(mapping),
        tracks=array(mapping),
    )
    plate = obj(
        schema=enum("oel.scene.plate.v1"),
        engine=enum("CYCLES"),
        blender=text,
        samples=index,
        transparent=boolean,
        passes=array(enum("depth", "id"), 0, 2),
        overlay=overlay,
        sha256=hashes,
    )
    composition = obj(
        schema=enum("oel.scene.composition.v1"),
        frame=frame,
        manifest_sha256=digest,
        plate_sha256=digest,
        settings=mapping,
        labels=array(text),
        omitted=array(mapping),
        sha256=hashes,
    )
    row = obj(**frame["properties"], number=count, pts=pts, sample_ids=array(array({}, 2, 2), 1, 16))
    finished = obj(
        **row["properties"],
        camera=text,
        camera_cut=boolean,
        plate_sha256=digest,
        composition_sha256=digest,
        still_sha256=digest,
        chunk_sha256=digest,
        disposition=enum("composed", "reused"),
        encoding=enum("encoded", "reused"),
        overlay=composition,
    )
    frames = obj(
        version=enum("oel.scene.frames.v1"),
        sampling=enum("recorded"),
        source=source,
        axes=enum("ECI"),
        units=enum("m"),
        manifest_sha256=digest,
        frames=array(row, 1, 600),
    )
    size = enum([1280, 720], [1920, 1080], [3840, 2160])
    plan = obj(profile=enum("720p", "1080p", "4K"), size=size, count=count, fps=fps, estimated_bytes=index)
    resource = obj(name=text, bytes=index, sha256=digest)
    capture = obj(
        schema=enum("oel.scene.capture.v1"),
        manifest_sha256=digest,
        frames_sha256=digest,
        plan=plan,
        passes=array(enum("depth", "id"), 0, 2),
        engine=enum("CYCLES"),
        device=text,
        blender=text,
        build=text,
        samples=index,
        seed=index,
        resources=obj(script=resource, library=resource, external=array(resource)),
        segments=array(obj(start=index, stop=count, camera=text, projection_sha256=digest), 1, 600),
        plates=array(obj(index=index, sha256=digest, seconds=number), 1, 600),
    )
    shot = obj(
        capture=capture,
        capture_sha256=digest,
        scene_sha256=digest,
        plates_sha256=digest,
        composition_sha256=digest,
        encoder=mapping,
        compositor=mapping,
        default=mapping,
        styles=mapping,
    )
    quality = obj(
        schema=enum("oel.scene.quality.v1"),
        visual_qa_status=enum("pending_agent_review"),
        manifest_sha256=digest,
        movie_sha256=digest,
        contact_sha256=digest,
        source=source,
        delivery_size=size,
        plate_size=size,
        upscaled=enum(False),
        audio=enum(False),
        frame_count=count,
        fps=fps,
        duration_s=number,
        timing=obj(time_base=text, pts=array(index, 1, 600), max_error_ticks=dict(type="number", minimum=0, maximum=1)),
        decoded=array(obj(rgb_sha256=digest, mean_absolute_error=number), 1, 600),
        warnings=array(text),
    )
    records = {
        "asset.json": asset,
        "overlay.json": overlay,
        "plate.json": plate,
        "composition.json": composition,
        "capture.json": capture,
        "capture-frames.json": frames,
        "shot.json": shot,
        "frames.json": obj(**{**frames["properties"], "frames": array(finished, 1, 600)}),
        "quality.json": quality,
        "hashes.json": hashes,
    }
    return {
        **evidence,
        **{name: {"$schema": "https://json-schema.org/draft/2020-12/schema", **rule} for name, rule in records.items()},
    }
