"""Opt-in native Earth environment tied to a verified scene's clock and origin."""

from __future__ import annotations

import json
import math

from . import bake, earth_context, earth_material, geometry


class Earth:
    def __init__(
        self, shot, *, radius_km, context, lighting, studio_direction, stars, texture, credit, limb, atmosphere
    ):
        import bpy

        if earth_context.require_earth(shot.evidence) != shot.digest:
            raise ValueError("Scene identity changed")
        if context is not None:
            if not isinstance(context, earth_context.EarthContext):
                raise ValueError("Use a pinned OEL Earth context")
            context.verify(shot.evidence)
        if lighting not in ("none", "studio", "sun"):
            raise ValueError("Choose none, studio or sun lighting")
        if lighting == "sun" and (not context or context.rows[0].sun_eci_km is None):
            raise ValueError("Sun lighting requires an epoch and a qualified OEL Sun context")
        if studio_direction is not None and lighting != "studio":
            raise ValueError("A manual direction is only valid for studio lighting")
        if lighting == "studio":
            v = studio_direction if studio_direction is not None else (1, -1, 0.6)
            if (
                not isinstance(v, (tuple, list))
                or len(v) != 3
                or not all(geometry.finite(x) for x in v)
                or not 0 < math.hypot(*v) < math.inf
            ):
                raise ValueError("Supply a finite nonzero studio direction")
            studio_direction = tuple(x / math.hypot(*v) for x in v)
        if not geometry.finite(radius_km) or not 6300 <= radius_km <= 6500:
            raise ValueError("Declare a spherical Earth radius in km between 6300 and 6500")
        if not all(type(v) is bool for v in (limb, atmosphere, stars)):
            raise ValueError("Use boolean Earth effects")
        if texture is not None and not context:
            raise ValueError("Ground-aligned texture requires an epoch and supported Earth rotation context")
        if credit is not None and texture is None:
            raise ValueError("Texture credit without an image")
        self.shot = shot
        self.radius_m = radius_km * 1000
        self.context = context
        self.lighting = lighting
        self.studio_direction = studio_direction
        self.image, self.texture_sha = (None, None) if texture is None else earth_material.load_map(texture, credit)
        mesh = earth_material.sphere(self.radius_m)
        self.mesh_sha = earth_material.mesh_digest(mesh)
        self.material = earth_material.material(self.image, limb, atmosphere)
        mesh.materials.append(self.material)
        self.body = self._object("Earth", mesh)
        self.light = None
        if lighting != "none":
            lamp = bpy.data.lights.new("OEL | " + lighting, "SUN")
            lamp.energy = 5.0
            lamp.angle = 0.0
            self.light = self._object("Studio light" if lighting == "studio" else "Modeled Sun", lamp)
        self.metadata = dict(
            schema="oel.scene.earth_display.v1",
            manifest_sha256=shot.digest,
            context_sha256=context.sha256 if context else None,
            radius_km=radius_km,
            shape="sphere",
            rotation="simple_gmst" if context else "unregistered",
            lighting=lighting,
            studio_direction=studio_direction,
            sun_provider=earth_context.SUN if lighting == "sun" else None,
            texture_sha256=self.texture_sha,
            credit=credit,
            illustrative=dict(stars=stars, limb=limb, atmosphere=atmosphere),
        )
        self.body["oel_earth"] = json.dumps(self.metadata, sort_keys=True)
        self.apply(shot._sample)
        if stars:
            bpy.context.scene.world = earth_material.star_world()

    def _object(self, name, data):
        import bpy

        obj = bpy.data.objects.new("OEL | " + name, data)
        obj["oel_manifest"] = self.shot.digest
        obj["oel_role"] = name
        obj.rotation_mode = "QUATERNION"
        self.shot.collection.objects.link(obj)
        return obj

    def _reference(self, sample):
        row = self.context.at(sample.sample_index) if self.context else None
        meridian = row.greenwich if row else (1, 0, 0)
        direction = self.studio_direction
        if self.lighting == "sun":
            direction = tuple(x / math.hypot(*row.sun_eci_km) for x in row.sun_eci_km)
        center = geometry.local_m((0, 0, 0), geometry.origin_at(sample, self.shot.origin))
        return center, meridian, direction

    def apply(self, sample):
        from mathutils import Quaternion, Vector

        center, meridian, direction = self._reference(sample)
        self.body.location = center
        self.body.rotation_quaternion = Quaternion((0, 0, 1), math.atan2(meridian[1], meridian[0]))
        if self.light:
            # Blender emits toward local -Z. Positive Z points back toward the source.
            self.light.rotation_quaternion = Vector(direction).to_track_quat("Z", "Y")

    def channels(self):
        yield self.body, ("location", "rotation_quaternion")
        if self.light:
            yield self.light, ("rotation_quaternion",)

    def check_fresh(self):
        for obj, _ in self.channels():
            if obj.animation_data or obj.parent or obj.constraints:
                raise ValueError("Bake Earth before adding native motion or constraints")

    def bake(self):
        self.check_fresh()
        for frame in self.shot.playback.frames:
            self.apply(self.shot.evidence.at(frame.sample_index))
            for obj, paths in self.channels():
                for path in paths:
                    if not obj.keyframe_insert(data_path=path, frame=frame.number):
                        raise ValueError(f"Earth key failed at frame {frame.number}")
        for obj, _ in self.channels():
            for curve in obj.animation_data.action.fcurves:
                for key in curve.keyframe_points:
                    key.interpolation = "CONSTANT"
                curve.update()

    def _check(self):
        import bpy

        if self.shot.evidence.verified_digest() != self.shot.digest:
            raise ValueError("Changed Earth source")
        if self.context:
            self.context.verify(self.shot.evidence)
        if self.body.get("oel_earth") != json.dumps(self.metadata, sort_keys=True):
            raise ValueError("Changed Earth registration")
        earth_material.verify_map(self)
        if self.light and (self.light.data.type != "SUN" or self.light.data.energy <= 0 or self.light.data.angle != 0):
            raise ValueError("Invalid directional light")
        for obj, paths in self.channels():
            if (
                bpy.context.scene.objects.get(obj.name) != obj
                or obj.hide_render
                or obj.parent
                or obj.constraints
                or obj.modifiers
                or (obj.animation_data and (obj.animation_data.drivers or obj.animation_data.nla_tracks))
                or obj.get("oel_manifest") != self.shot.digest
                or obj.rotation_mode != "QUATERNION"
            ):
                raise ValueError(f"Changed Earth environment object {obj.name}")
            if self.shot.playback:
                channels = {p: 3 if p == "location" else 4 for p in paths}
                bake.verify_keys(obj, self.shot.playback.frames, channels, obj.name)

    def verify(self):
        """Compare evaluated axes, light and parallel-ray intersections to recorded resource states."""
        import bpy

        self._check()
        scene = bpy.context.scene
        original = scene.frame_current, scene.frame_subframe
        playback = self.shot.playback
        frames = playback.frames if playback else (None,)
        report = dict(
            self.metadata,
            frames=len(frames),
            max_center_error_m=0.0,
            max_axis_error=0.0,
            max_light_error=0.0,
            compared=0,
            unknown=0,
            mismatches=[],
            recorded_transitions=[],
            render_transitions=[],
        )
        previous = {}
        try:
            for frame in frames:
                if frame:
                    scene.frame_set(frame.number)
                else:
                    bpy.context.view_layer.update()
                sample = self.shot.evidence.at(frame.sample_index) if frame else self.shot._sample
                graph = bpy.context.evaluated_depsgraph_get()
                earth = self.body.evaluated_get(graph)
                matrix = earth.matrix_world
                center, x, direction = self._reference(sample)
                error = math.dist(center, matrix.translation)
                if not math.isfinite(error) or error > 1:
                    raise ValueError(f"Earth center error exceeds one metre at sample {sample.sample_index}")
                report["max_center_error_m"] = max(error, report["max_center_error_m"])
                # Greenwich, 90 degrees east and the north pole exercise all three axes.
                for i, axis in enumerate((x, (-x[1], x[0], 0), (0, 0, 1))):
                    drift = math.dist(axis, matrix.col[i][:3])
                    if not math.isfinite(drift) or drift > 1e-5:
                        raise ValueError(f"Earth landmark mismatch at sample {sample.sample_index}")
                    report["max_axis_error"] = max(drift, report["max_axis_error"])
                if self.light:
                    ray = self.light.evaluated_get(graph).matrix_world.col[2].xyz.normalized()
                    drift = math.dist(direction, ray)
                    if not math.isfinite(drift) or drift > 1e-5:
                        raise ValueError(f"Inverted or changed light at sample {sample.sample_index}")
                    report["max_light_error"] = max(drift, report["max_light_error"])
                    if self.lighting == "sun" and not (frame and frame.hold):
                        self._compare_shadow(earth, graph, sample, frame, ray, previous, report)
        finally:
            if playback:
                scene.frame_set(original[0], subframe=original[1])
        return report

    def _compare_shadow(self, earth, graph, sample, frame, ray, previous, report):
        # Ray cast only against the evaluated render mesh. Recorded fractions remain authoritative.
        inverse = earth.matrix_world.inverted()
        fractions = self.context.at(sample.sample_index).sunlit
        for oid, fraction in zip(self.shot.evidence.objects, fractions, strict=True):
            if oid not in self.shot._anchors:
                continue
            if fraction is None:
                report["unknown"] += 1
                previous.pop(oid, None)
                continue
            point = self.shot.anchor(oid).evaluated_get(graph).matrix_world.translation
            blocked = earth.ray_cast(inverse @ point, inverse.to_3x3() @ ray)[0]
            pair = (fraction < 0.5, blocked)
            row = dict(
                object_id=oid,
                sample_index=sample.sample_index,
                frame=frame.number if frame else None,
                time_s=sample.time_s,
                sunlit_fraction=fraction,
                render_blocked=blocked,
            )
            report["compared"] += 1
            if pair[0] != pair[1]:
                report["mismatches"].append(row)
            if oid in previous and not (frame and "gap" in frame.cut):
                for i, name in enumerate(("recorded_transitions", "render_transitions")):
                    if pair[i] != previous[oid][i]:
                        report[name].append(row)
            previous[oid] = pair
