"""Blender-side object creation. Only import bpy inside the running Blender process."""

from __future__ import annotations

from pathlib import Path

from . import EARTH_RADIUS_KM, bake, cameras, display, earth, geometry, overlay, plates, projection, timeline
from . import camera_geometry as cg


class Scene:
    """Place recorded samples in ECI-aligned metres relative to a chosen origin.

    The owned collection is separate from the user's objects. A second
    import with the same label or digest fails before any scene changes.
    """

    def __init__(self, evidence, *, sample_index=None, name="OEL | Evidence", origin=None):
        import bpy

        digest = evidence.verified_digest()
        sample = evidence.samples[0] if sample_index is None else evidence.at(sample_index)
        if not isinstance(name, str) or not name.strip() or len(name.encode()) > 60:
            raise ValueError("Provide a collection name up to 60 UTF-8 bytes")
        if any(c.name == name or c.get("oel_manifest") == digest for c in bpy.data.collections):
            raise ValueError("Already imported or collection name in use. Reuse the existing scene")
        self.evidence = evidence
        self.digest = digest
        self.origin = evidence.objects[0] if origin is None else origin
        self.playback = None
        self._anchors = {}
        self._markers = {}
        self._sample = sample
        self._camera = None
        self._views = {}
        self._earth = None
        self._mounts = {}
        self._registrations = {}
        self._axes = {}
        self._label = None
        self._positions(sample)  # reject invalid local coordinates before allocating
        self.collection = bpy.data.collections.new(name)
        self.collection["oel_manifest"] = digest
        self.collection["oel_run"] = evidence.source.run_id
        self.collection["oel_origin"] = self.origin if isinstance(self.origin, str) else tuple(map(float, self.origin))
        self.collection["oel_axes"] = "ECI, m"
        self.collection["oel_status"] = evidence.source.status
        self.collection["oel_limitation"] = evidence.prefix_reason or evidence.source.reason or ""
        bpy.context.scene.collection.children.link(self.collection)
        self.seek(sample.sample_index)

    def _positions(self, sample):
        return geometry.positions(sample, geometry.origin_at(sample, self.origin))

    def seek(self, sample_index):
        """Select the first occurrence of an exact source key, including after baking."""
        sample = self.evidence.at(sample_index)
        if self.playback is not None:
            self.seek_frame(self.playback.sample(sample_index).index)
            return sample
        positions = self._positions(sample)
        for state in sample.states:
            if state.object_id in self._anchors:
                bake.assign(self.anchor(state.object_id), positions[state.object_id], geometry.attitude(state.q_bn))
        self._sample = sample
        if self._earth:
            self._earth.apply(sample)
        self.collection["oel_sample"] = sample.sample_index
        self.collection["oel_time_s"] = float(sample.time_s)
        return sample

    def animate(self, *, sampling="recorded", fps=10, holds=None, cuts=(), max_gap_s=None, resolution_m=0.001):
        """Bake every recorded pose and verify the active scene. Returns the immutable frame map."""
        mapping = timeline.schedule(
            self.evidence,
            sampling=sampling,
            fps=fps,
            origin=self.origin,
            holds=holds,
            cuts=cuts,
            max_gap_s=max_gap_s,
            resolution_m=resolution_m,
        )
        return bake.bake(self, mapping)

    def seek_frame(self, index):
        """Seek by zero-based encoded frame index, including holds."""
        import bpy

        if self.playback is None:
            raise ValueError("Bake the shot first")
        frame = self.playback.at(index)
        bpy.context.scene.frame_set(frame.number)
        self._sample = self.evidence.at(frame.sample_index)
        return frame

    def replay_frames(self, path, sha256):
        """Iterate exact poses and newly delivered records, including sub-pose events."""
        from . import load_replay

        if self.playback is None:
            raise ValueError("Call animate before replay_frames")
        return load_replay(path, sha256, selection=self.evidence).frames(self.playback)

    def seek_event(self, event_id):
        return self.seek(self.evidence.event(event_id).sample_index)

    def verify(self):
        report = bake.verify(self)
        if self._earth:
            report["earth"] = self._earth.verify()
        return report

    def add_earth(
        self,
        *,
        radius_km=EARTH_RADIUS_KM,
        context=None,
        lighting="none",
        studio_direction=None,
        stars=False,
        texture=None,
        credit=None,
        limb=False,
        atmosphere=False,
    ):
        """Return an editable sphere. Optional stars replace the active scene's world."""
        import bpy

        if self._earth:
            raise ValueError("Already added Earth")
        self._earth = earth.Earth(
            self,
            radius_km=radius_km,
            context=context,
            lighting=lighting,
            studio_direction=studio_direction,
            stars=stars,
            texture=texture,
            credit=credit,
            limb=limb,
            atmosphere=atmosphere,
        )
        if self.playback:
            self._earth.bake()
            scene = bpy.context.scene
            scene.frame_set(scene.frame_current, subframe=scene.frame_subframe)
        if self._camera:
            self._camera.data.clip_end = max(self._camera.data.clip_end, 3e7)
        self.update_labels()
        return self._earth.body

    def verify_earth(self):
        """Check a static sample or all baked Earth frames against the source."""
        if not self._earth:
            raise ValueError("Add Earth first")
        if self.playback:
            bake.verify(self)
        return self._earth.verify()

    def anchor(self, object_id):
        """Return the physical anchor of a previously created display marker."""
        return self._anchors[object_id]

    def add_marker(
        self,
        object_id,
        *,
        radius_m=1.0,
        color=(0.12, 0.78, 1.0),
        mode="true_distance",
        display_scale=1.0,
        replace=False,
    ):
        """Create a symbolic sphere, optionally replacing an existing display."""
        return display.marker(self, object_id, radius_m, color, mode, display_scale, replace)

    def add_spacecraft(self, object_id, asset, *, mode="true_distance", display_scale=1.0, replace=False, twin=None):
        """Return an editable native mesh child without changing the physical track."""
        return display.spacecraft(self, object_id, asset, mode, display_scale, replace, twin)

    def add_axes(self, object_id, *, length_m=1.0):
        """Draw a physical body triad with red X, green Y and blue Z."""
        return display.axes(self, object_id, length_m)

    def attachment(self, object_id, name):
        """Return the active unscaled native mount. Its -Z points along the registered axis."""
        return self._mounts[object_id][name]

    def asset_report(self, *, calibrated=False):
        """Record active registrations and display factors. Optionally reject illustrative views."""
        return display.report(self, calibrated)

    def update_labels(self):
        """Refresh the scale disclosure after native camera or scale changes."""
        display.update_label(self)

    def add_camera(self, *, lens_mm=50.0):
        """Frame the current anchors. Assign the returned camera to the active scene explicitly."""
        import bpy
        from mathutils import Matrix, Vector

        if self._camera is not None or not self._anchors or not 5 <= lens_mm <= 250:
            raise ValueError("Add markers first, then one camera with a lens between 5 and 250 mm")
        points = [o.location.copy() for o in self._anchors.values()]
        center = sum(points, Vector((0, 0, 0))) / len(points)
        extent = max(1.0, max((p - center).length for p in points))
        # Choose an external view perpendicular to the longest offset.
        direction = max((p - center for p in points), key=lambda p: p.length)
        back = direction.orthogonal().normalized() if direction.length else Vector((0, -1, 0))
        if len(points) == 1 and self._registrations:
            oid, visual = next(iter(self._markers.items()))
            if visual["oel_role"] == "spacecraft":
                # A side-on view along a panel span can conceal the entire array.
                back = self.anchor(oid).rotation_quaternion @ Vector((5, -2.35, 3)).normalized()
                bpy.context.view_layer.update()
                extent = max((visual.matrix_local @ Vector(v)).length for v in visual.bound_box)
        data = bpy.data.cameras.new("OEL | External")
        data.lens = lens_mm
        data.sensor_fit = "HORIZONTAL"
        distance = extent * max(4, 5 * lens_mm / data.sensor_width)
        data.clip_end = max(3e7 if self._earth else 1000, distance * 3)
        cam = bpy.data.objects.new("OEL | External", data)
        cam.location = center + back * distance
        up = (0, 1, 0) if abs(back.z) > 0.999 else (0, 0, 1)
        cam.rotation_euler = Matrix(geometry.camera_basis(back, up)).transposed().to_euler()
        cam["oel_manifest"] = self.digest
        cam["oel_role"] = "camera"
        self.collection.objects.link(cam)
        self._camera = cam
        self.update_labels()
        return cam

    def inertial_camera(self, *, position_eci_km, focus_eci_km, up_eci=(0, 0, 1), lens_mm=50.0):
        """Hold the eye and focus fixed in ECI even with a moving local origin."""
        return cameras.build(
            self,
            lens_mm,
            dict(
                mode="inertial",
                position_eci_km=cg.vector(position_eci_km),
                focus_eci_km=cg.vector(focus_eci_km),
                up_eci=cg.vector(up_eci),
            ),
        )

    def _ric_ids(self, chief, deputy):
        if self.playback is None:
            raise ValueError("Bake recorded playback before reading RIC coordinates")
        return tuple(item if isinstance(item, str) else cameras.object_id(self, item) for item in (chief, deputy))

    def ric_position(self, deputy, index, *, chief, convention="rectangular"):
        """Return recorded R, I, C in metres at a zero-based playback frame."""
        return cg.ric_position(self.playback, index, *self._ric_ids(chief, deputy), convention)

    def ric_trail(self, deputy, index, *, chief, convention="rectangular"):
        """Return segmented RIC polylines in metres through a playback frame, for relative plots."""
        return cg.ric_trail(self.playback, index, *self._ric_ids(chief, deputy), convention)

    def chase_camera(
        self,
        *,
        follow,
        look_at,
        offset_m,
        offset_frame,
        convention="rectangular",
        up_eci=(0, 0, 1),
        smooth_radius=0,
        lens_mm=50.0,
    ):
        """Follow an anchor, aiming at a second anchor with projected ECI up."""
        policy = dict(
            mode="chase",
            follow=cameras.object_id(self, follow),
            look_at=cameras.object_id(self, look_at),
            offset_m=cg.vector(offset_m),
            offset_frame=offset_frame,
            up_eci=cg.vector(up_eci),
            smooth_radius=smooth_radius,
        )
        if offset_frame != "eci" or convention != "rectangular":
            policy["ric_convention"] = convention
        return cameras.build(self, lens_mm, policy)

    def ric_camera(self, *, chief, offset_ric_m, convention="rectangular", up_ric=(0, 0, 1), lens_mm=50.0):
        """Aim at the chief from a rectangular or curvilinear RIC position. Up is a direction."""
        return cameras.build(
            self,
            lens_mm,
            dict(
                mode="ric",
                chief=cameras.object_id(self, chief),
                convention=f"{convention} R,I,C about chief",
                ric_convention=convention,
                offset_ric_m=cg.vector(offset_ric_m),
                up_ric=cg.vector(up_ric),
            ),
        )

    def onboard_camera(self, *, vehicle, mount, up_body, lens_mm):
        """Use the registered mount centre and direction with a declared body up and lens."""
        return cameras.onboard(self, vehicle, mount, up_body, lens_mm)

    def use_camera(self, camera):
        """Activate a native camera and move the display labels to it."""
        return cameras.activate(self, camera)

    def camera_report(self, *, landmarks_m=None, occlusion=True):
        """Inspect the active camera at every recorded frame, including optional local landmarks."""
        return projection.report(self, {} if landmarks_m is None else landmarks_m, occlusion)

    def overlay_frame(self, index, *, trail_samples=120, path_reference=None, tracks=()):
        """Return causal screen geometry and engineering numbers for a compositor script."""
        return overlay.for_shot(
            self,
            index,
            trail_samples=trail_samples,
            path_reference=path_reference,
            tracks=tracks,
        )

    def render_plate(
        self, destination, *, index, transparent=False, passes=(), trail_samples=120, path_reference=None, tracks=()
    ):
        """Capture a new pinned plate, leaving annotation and color choices to the host."""
        return plates.render(
            self,
            destination,
            index,
            transparent,
            passes,
            dict(trail_samples=trail_samples, path_reference=path_reference, tracks=tracks),
        )

    def capture_sequence(
        self,
        destination,
        *,
        script,
        budget_bytes,
        profile="1080p",
        cameras=None,
        projects=False,
        assets=(),
        passes=(),
        path_reference=None,
    ):
        """Render new Cycles plates for a bounded review movie. Return the capture SHA-256."""
        from .capture import capture

        return capture(
            self, destination, script, budget_bytes, profile, cameras, projects, assets, passes, path_reference
        )

    def evaluated_positions(self):
        import bpy

        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        return {
            name: list(anchor.evaluated_get(graph).matrix_world.translation) for name, anchor in self._anchors.items()
        }

    def save_project(self, path):
        """Save a new project copy, leaving the interactive working file untouched."""
        import bpy

        path = Path(path).absolute()
        if path.suffix != ".blend" or path.exists() or path.is_symlink():
            raise ValueError("Choose a fresh .blend path")
        self.update_labels()
        if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, check_existing=False):
            raise RuntimeError("Blender could not save project")
        return path
