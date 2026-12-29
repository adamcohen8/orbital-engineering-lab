"""Shared batch/filter tracking predictions and correction receipts.

SLR is passive two-way laser ranging. Ground range-rate is explicitly reduced
geometric LOS rate. Native finite radio counts use their own contract.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.linalg import block_diag

from sim.dynamics.orbit.frames import FRAME_MODEL_SIMPLE_GMST, simple_gmst_offset_rotation
from sim.estimation.covariance import validate_central_steps, validate_covariance
from sim.estimation.measurement_evidence import correction as term
from sim.estimation.measurement_evidence import evidence, record, verify_observation
from sim.pro_tracking_od.core import _angular_difference, _ground_trials, _measurement_vectors
from sim.slr_tracking import C_LIGHT_KM_S, predict_slr_two_way_time_of_flight_s


def _tracking_offset(prop, state, offset, time_s, env, context):
    """Keep backwards light-time queries out of the forward history API."""
    from sim.dynamics.orbit.propagator import OrbitPropagator

    if (offset < 0 and type(prop) is OrbitPropagator and prop.numeric_backend == "rust"
            and prop.integrator == "rk4" and prop.model == "two_body" and prop.state_frame == "eci"
            and prop.plugins):
        from sim.dynamics.orbit.rust_force_plan import make_plan, native_force_plan_codes

        if native_force_plan_codes(prop, env) is not None:
            *_, stages, force = make_plan(prop, state, time_s, env, context)
            if not hasattr(force, "rk4_tracking_offset"):
                raise RuntimeError("Signed tracking offsets require the Rust rk4_tracking_offset method")
            return np.asarray(force.rk4_tracking_offset(state.tolist(), time_s, offset, stages))
    return prop.propagate(state, offset, time_s, np.zeros(3), env, context)


class TrackingMeasurementModel:
    def __init__(
        self,
        dynamics,
        *,
        frame_context=None,
        frame_model="simple",
        eop_path=None,
        inertial_frame=None,
        target=None,
        slr_min_elevation_deg=None,
    ):
        if slr_min_elevation_deg is not None and (
            type(slr_min_elevation_deg) not in (int, float) or not 0 <= slr_min_elevation_deg < 90
        ):
            raise ValueError("SLR elevation mask must be a number in [0, 90) degrees")
        self.slr_min_elevation_deg = slr_min_elevation_deg
        self.inertial_frame, self.target = inertial_frame, target
        self.dynamics, self.frame_context = dynamics, frame_context
        self.frame_model, self.eop_path = frame_model, eop_path

    def _clock_state(self, row, state):
        offset = sum(
            state[i]
            for i, p in enumerate(self.dynamics.parameters, 6)
            if p.kind == "clock_offset" and p.applies(row) and p.station_id == row.get("station_id")
        )
        changed = copy.deepcopy(row)
        if offset:
            self._continuous(row["time_s"], row["time_s"] + offset)
            from sim.estimation.sequential_od import _propagate

            ctx, env = self.dynamics.force_inputs(state)
            shifted = (
                self.dynamics.at_offset(state, row["time_s"], offset)[:6]
                if self.dynamics.schedule
                else (
                    _propagate(
                        state[:6], row["time_s"], abs(offset), self.dynamics.propagator, ctx, env, self.dynamics.step_s
                    )
                    if offset > 0
                    else _tracking_offset(self.dynamics.propagator, state[:6], offset, row["time_s"], env, ctx)
                )
            )
            state = state.copy()
            state[:6] = shifted
            changed["frame_epoch_jd_utc"] = row["time_jd_utc"]
            changed["clock_offset_s"] = offset
            changed["time_s"] += offset
            changed["time_jd_utc"] += offset / 86400.0
        return changed, state

    def _continuous(self, a, b):
        if self.dynamics.boundary_at(max(a, b), min(a, b)):
            raise ValueError("Measurement interval crosses a dynamics event")

    def vectors(self, source, state):
        verify_observation(source, self.inertial_frame)
        return self._vectors(source, np.asarray(state, dtype=float))

    def _vectors(self, source, state, *, ground_prediction=None, optical_prediction=None, prepared=None):
        if source["kind"] == "gnss":
            from sim.estimation.mixed_gnss import gnss_vectors

            return gnss_vectors(self, source, state)
        if source["kind"] == "radio":
            from sim.estimation.radiometric import radio_vectors

            return radio_vectors(self, source, np.asarray(state, dtype=float))
        if prepared is None:
            row, state = self._clock_state(source, np.asarray(state, dtype=float))
        else:
            row, state = prepared
            state = np.asarray(state, dtype=float)
        kind = row["kind"]
        audit = {
            "measurement_id": row["measurement_id"],
            "kind": kind,
            "ledger": [],
            "dependencies": [],
            "events": {"interaction_s": row["time_s"]},
        }
        if kind == "pv":
            observed = np.asarray(row["vector"], dtype=float)
            if observed.shape not in {(3,), (6,)}:
                raise ValueError("PV rows require three position or six position/velocity components")
            predicted = state[: len(observed)].copy()
            covariance = np.asarray(row["covariance"], dtype=float)
            angular = set()
        elif kind in {"ground", "optical"}:
            if row.get("measurement_semantics") != "reduced_geometric":
                raise ValueError("ground/optical rows must explicitly declare reduced_geometric semantics")
            audit["ledger"].append(
                term(
                    "reduced_geometry",
                    "applied",
                    row.get("source_sha256", "analyst"),
                    None,
                    None,
                    "input already reduced, no additional path correction",
                    "reduced_geometric.v1",
                )
            )
            model = "ground_topocentric" if kind == "ground" else "optical_ra_dec"
            target = state[:6]
            tag = row
            if (
                kind == "ground"
                and row.get("clock_offset_s")
                and (self.frame_context is None or self.frame_context.model == FRAME_MODEL_SIMPLE_GMST)
            ):
                # Express both inertial vectors in the nominal tag's axes.
                # The station owner then supplies the same moving-site geometry.
                tag = source
                rotation = simple_gmst_offset_rotation(0.0, source["time_jd_utc"], row["clock_offset_s"])
                target = (rotation @ target.reshape(2, 3).T).T.ravel()
            observed, predicted, covariance = _measurement_vectors(
                model,
                tag,
                target,
                self.frame_context,
                ground_prediction=ground_prediction,
                optical_prediction=optical_prediction,
            )
            angular = (
                {0} if kind == "optical" else {i for i, name in enumerate(row["components"]) if name == "azimuth_deg"}
            )
        elif kind == "slr":
            if not np.isfinite(row["sigma_range_km"]) or row["sigma_range_km"] <= 0:
                raise ValueError("SLR range sigma must be finite and positive")
            geometry, correction = self.slr_prediction(row, state)
            observed = np.array([row["observed_time_of_flight_s"] * C_LIGHT_KM_S / 2])
            predicted = np.array([geometry["predicted_two_way_range_km"] + correction["one_way_equivalent_km"]])
            covariance = np.array([[float(row["sigma_range_km"]) ** 2]])
            angular = set()
            audit.update(correction)
        else:
            raise ValueError("unsupported tracking observable; raw radiometric data require a separate contract")
        # Combine pass and station offsets before adding them to a large
        # geometric observable. Their derivatives coincide on a shared pass.
        offsets = np.zeros_like(predicted)
        for i, parameter in enumerate(self.dynamics.parameters, 6):
            if parameter.station_id != row.get("station_id") or not parameter.applies(source):
                continue
            if kind == "optical" and parameter.kind in ("ra_bias", "dec_bias"):
                offsets[0 if parameter.kind == "ra_bias" else 1] += state[i]
                audit["dependencies"].append(parameter.name)
                audit["ledger"].append(
                    term(
                        parameter.kind,
                        "model",
                        parameter.name,
                        float(state[i]),
                        "deg",
                        "add to direction",
                        "augmented_state.v1",
                    )
                )
            if parameter.kind not in {"clock_offset", "range_bias"}:
                continue
            if parameter.kind == "range_bias" and not (
                kind == "slr" or (kind == "ground" and "range_km" in row["components"])
            ):
                continue
            audit["dependencies"].append(parameter.name)
            audit["ledger"].append(
                term(
                    parameter.kind,
                    "model",
                    parameter.name,
                    float(state[i]),
                    parameter.unit,
                    "add to epoch" if parameter.kind == "clock_offset" else "add to prediction",
                    "augmented_state.v1",
                )
            )
            if parameter.kind == "range_bias":
                if kind == "slr":
                    offsets[0] += state[i]
                elif kind == "ground" and "range_km" in row["components"]:
                    offsets[row["components"].index("range_km")] += state[i]
        predicted += offsets
        if not np.all(np.isfinite(np.r_[observed, predicted])):
            raise ValueError("tracking vectors must be finite")
        validate_covariance(covariance, len(observed), name="measurement covariance")
        np.linalg.cholesky(covariance)  # Measurement noise must be strictly PD.
        return observed, predicted, covariance, angular, audit

    def _optical_trials(self, source, state, steps):
        """Prepare clock-adjusted optical trials and evaluate their LOS natively.

        Clock states alter the target epoch before the measurement geometry is
        evaluated.  Prepare each trial through the existing clock owner first,
        then send the resulting relative positions to the Rust optical kernel
        in one batch.  Bias states are measurement-only and therefore remain in
        the Python-owned evidence/offset layer below.
        """
        from sim.rust_estimation_backend import optical_radec_predictions

        observer_rows = []
        prepared = []
        candidates = np.vstack([state, *[state + sign * dx for dx in np.diag(steps) for sign in (1, -1)]])
        for candidate in candidates:
            row, shifted = self._clock_state(source, candidate)
            observer = np.asarray(row["observer_eci_km"], dtype=float)
            if observer.shape != (3,) or not np.all(np.isfinite(observer)):
                raise ValueError("optical observer_eci_km must contain three finite values")
            prepared.append((row, shifted))
            observer_rows.append(observer)
        relative = np.asarray([shifted[:3] - observer for (_, shifted), observer in zip(prepared, observer_rows)])
        return optical_radec_predictions(relative), prepared

    def slr_prediction(self, row, state):
        from sim.pro_slr_od.media import two_way_optical_media_correction, two_way_station_geometry

        required = {"troposphere", "center_of_mass", "target_signature", "station_eccentricity", "instrument"}
        corrections = row.get("corrections", {})
        if set(corrections) != required:
            raise ValueError("SLR requires explicit correction disposition for every modeled effect")
        flags = row["correction_flags"]
        known_flags = {
            "tropospheric_refraction_applied",
            "center_of_mass_applied",
            "receive_amplitude_applied",
            "station_system_delay_applied",
            "spacecraft_system_delay_applied",
        }
        if set(flags) - known_flags:
            raise ValueError("Unknown SLR correction flag")
        if any(type(flag) is not bool for flag in flags.values()):
            raise ValueError("SLR correction flags must be boolean")
        if corrections["instrument"].get("status") == "model" and any(
            flags.get(k) for k in ("station_system_delay_applied", "spacecraft_system_delay_applied")
        ):
            raise ValueError("SLR system delay would be applied twice")
        for name, entry in corrections.items():
            field = "ecef_offset_km" if name == "station_eccentricity" else "one_way_equivalent_km"
            allowed = {"status", "source_sha256", "model_version"}
            if (
                name == "station_eccentricity"
                and entry.get("status") == "applied"
                and entry.get("disposition") == "already_in_station_ecef_coordinate"
            ):
                allowed.add("disposition")
            if entry.get("status") == "model" and name != "troposphere":
                allowed.add(field)
                if field not in entry:
                    raise ValueError(f"Missing SLR correction value: {name}")
            if set(entry) - allowed:
                raise ValueError(f"Unknown or duplicate SLR correction fields: {name}")
            if entry.get("status") not in {"applied", "model", "unmodeled"}:
                raise ValueError(f"invalid SLR correction status: {name}")
            digest = entry.get("source_sha256", "")
            if entry["status"] != "unmodeled" and (
                len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError("SLR corrections require an authoritative source receipt")
        applied = bool(row["correction_flags"].get("tropospheric_refraction_applied", False))
        if applied != (corrections["troposphere"]["status"] == "applied"):
            raise ValueError("SLR CRD troposphere flag disagrees with correction disposition")
        com_applied = bool(row["correction_flags"].get("center_of_mass_applied", False))
        if "center_of_mass_applied" in flags and com_applied != (corrections["center_of_mass"]["status"] == "applied"):
            raise ValueError("SLR CRD center-of-mass correction would be applied twice")
        station = np.asarray(row["station_metadata"]["ecef_km"], dtype=float)
        epoch = float(row["time_jd_utc"])
        metadata = row["station_metadata"]
        if metadata.get("srp_eccentricity_applied") and corrections["station_eccentricity"]["status"] != "applied":
            raise ValueError("Station eccentricity already applied in station metadata")
        if station.shape != (3,):
            raise ValueError("Expected a three-component ECEF station")
        ledger = []
        if "velocity_ecef_km_year" in metadata:
            if np.shape(metadata["velocity_ecef_km_year"]) != (3,):
                raise ValueError("Expected a three-component station velocity")
            displacement = np.asarray(metadata["velocity_ecef_km_year"]) * (
                (epoch - float(metadata["reference_epoch_jd_utc"])) / 365.25
            )
            station = station + displacement
            ledger.append(
                term(
                    "station_motion",
                    "model",
                    metadata.get("source_sha256", "station_metadata"),
                    displacement.tolist(),
                    "km",
                    "add to station ECEF",
                    "linear_velocity.v1",
                )
            )
        if corrections["station_eccentricity"]["status"] == "model":
            offset = np.asarray(corrections["station_eccentricity"]["ecef_offset_km"], dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError("Invalid station eccentricity")
            station = station + offset
        ctx, env = self.dynamics.force_inputs(state)

        def at_offset(offset):
            if self.dynamics.schedule:
                return self.dynamics.at_offset(state, row["time_s"], float(offset))[:6]
            # A light-time leg is short, signed and uses the same ONP owner.
            prop = copy.copy(self.dynamics.propagator)
            prop._rkf78_h_next = prop._rkf78_last_t_s = None
            return _tracking_offset(prop, state[:6].copy(), float(offset), float(row["time_s"]), env, ctx)

        geometry = predict_slr_two_way_time_of_flight_s(
            epoch_jd_utc=row.get("frame_epoch_jd_utc", epoch),
            epoch_offset_s=row.get("epoch_offset_s", 0.0),
            clock_offset_s=row.get("clock_offset_s", 0.0),
            epoch_event=row["epoch_event"],
            station_ecef_km=station,
            state_at_jd_utc=lambda jd: at_offset((jd - epoch) * 86400),
            state_at_offset_s=at_offset,
            frame_model=self.frame_model,
            eop_path=self.eop_path,
        )
        events = {
            k: geometry[k]
            for k in (
                "transmit_offset_s",
                "bounce_offset_s",
                "receive_offset_s",
                "transmit_jd_utc",
                "bounce_jd_utc",
                "receive_jd_utc",
                "outbound_light_time_s",
                "inbound_light_time_s",
            )
        }
        for key in ("transmit", "bounce", "receive"):
            events[key + "_s"] = row["time_s"] + events[key + "_offset_s"]
        self._continuous(events["transmit_s"], events["receive_s"])
        correction = 0.0
        contributions = {}
        media_row = {
            **row,
            "time_jd_utc": row.get("frame_epoch_jd_utc", epoch),
            "station_metadata": {**metadata, "ecef_km": station.tolist()},
        }
        options = dict(
            frame_model=self.frame_model,
            eop_path=self.eop_path,
            state_at_offset_s=at_offset,
        )

        def at_jd(jd):
            return at_offset((jd - epoch) * 86400)

        if corrections["troposphere"]["status"] == "model":
            media = two_way_optical_media_correction(media_row, geometry, at_jd, **options)
            contributions["troposphere"] = media["one_way_equivalent_km"]
            correction += contributions["troposphere"]
            angles = [media["transmit_elevation_rad"], media["receive_elevation_rad"]]
        else:
            # A pre-corrected normal point still needs a line of sight.
            _, _, angles = two_way_station_geometry(media_row, geometry, at_jd, **options)
        tx, rx = np.degrees(angles).tolist()
        if not np.isfinite([tx, rx]).all():
            raise ValueError("Nonfinite SLR station elevation")
        events.update(
            transmit_elevation_deg=tx,
            receive_elevation_deg=rx,
            above_horizon=min(tx, rx) >= 0,
            minimum_elevation_deg=self.slr_min_elevation_deg,
        )
        if self.slr_min_elevation_deg is not None and min(tx, rx) < self.slr_min_elevation_deg:
            raise ValueError(
                f"SLR elevation mask failed for {row['measurement_id']}: "
                f"transmit {tx:.6f}, receive {rx:.6f}, minimum {self.slr_min_elevation_deg} degrees"
            )
        for name in ("center_of_mass", "target_signature", "instrument"):
            if corrections[name]["status"] == "model":
                # Explicit signed one-way-equivalent path correction, never an inferred calibration.
                value = float(corrections[name]["one_way_equivalent_km"])
                if not np.isfinite(value):
                    raise ValueError("SLR path corrections must be finite")
                correction += value
                contributions[name] = value
        for name in sorted(required):
            entry = corrections[name]
            vector = name == "station_eccentricity"
            value = entry.get("ecef_offset_km") if vector else contributions.get(name)
            operation = {
                "model": "add to station ECEF" if vector else "add to prediction",
                "applied": "already in station ECEF"
                if vector and metadata.get("srp_eccentricity_applied")
                else "already in observation",
                "unmodeled": "excluded",
            }[entry["status"]]
            ledger.append(
                term(
                    name,
                    entry["status"],
                    entry.get("source_sha256"),
                    value,
                    "km",
                    operation,
                    entry.get("model_version", "slr_two_way.v1")
                    if entry["status"] == "model"
                    else entry.get("model_version"),
                )
            )
        return geometry, {
            "ledger": ledger,
            "events": events,
            "station_ecef_km": station.tolist(),
            "one_way_equivalent_km": correction,
            "corrections": copy.deepcopy(corrections),
            "unmodeled_effects": [k for k, v in corrections.items() if v["status"] == "unmodeled"],
        }

    def __call__(self, row, state, *, with_jacobian=True):
        # The sequential estimator accepts exactly these five numerical fields.
        return self._evaluate(row, state, with_jacobian=with_jacobian, records=None)

    def evaluate(self, row, state, *, with_jacobian=True):
        """JSON-ready predictions, source-unit transforms and correction evidence."""
        records = []
        value = self._evaluate(row, state, with_jacobian=with_jacobian, records=records)
        return evidence(value, records, self.dynamics, derivatives=with_jacobian)

    def inspect(self, row, state):
        """Keep rejected records inspectable. Estimation callers always fail closed."""
        try:
            return self.evaluate(row, state)
        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
            return {
                "schema": "oel.tracking_measurement.v1",
                "valid": False,
                "rejection_reason": str(exc),
                "input": copy.deepcopy(row),
            }

    def simulate(self, row, state):
        """Noiseless native observables under the same correction and timing policy."""
        return self.evaluate(row, state, with_jacobian=False)["native_predicted"]

    def _evaluate(self, row, state, *, with_jacobian, records):
        state = np.asarray(state, dtype=float)
        if state.shape != (len(self.dynamics.state_names),) or not np.isfinite(state).all():
            raise ValueError("Expected finite tracking state in declared parameter order")
        if "epoch_rows" in row:
            items = row["epoch_rows"]
            if not items or any(item["time_s"] != row["time_s"] for item in items):
                raise ValueError("Simultaneous measurements require one common epoch")
            if len({item["time_jd_utc"] for item in items if "time_jd_utc" in item}) > 1:
                raise ValueError("Simultaneous measurements disagree on absolute epoch")
            if len({item["measurement_id"] for item in items}) != len(items):
                raise ValueError("Duplicate simultaneous measurement_id")
            if len({item.get("inertial_frame", self.inertial_frame) for item in items}) > 1:
                raise ValueError("Mixed observation frames")
            values = [self._evaluate(item, state, with_jacobian=with_jacobian, records=records) for item in items]
            covariance = row.get("epoch_covariance")
            if covariance is None and row.get("independent_measurements") is not True:
                raise ValueError("simultaneous rows require cross covariance or explicit independence")
            full_covariance = (
                np.asarray(covariance) if covariance is not None else block_diag(*[v["covariance"] for v in values])
            )
            validate_covariance(full_covariance, sum(len(v["observed"]) for v in values), name="epoch covariance")
            np.linalg.cholesky(full_covariance)
            return {
                "observed": np.concatenate([v["observed"] for v in values]),
                "predicted": np.concatenate([v["predicted"] for v in values]),
                "innovation": np.concatenate([v["innovation"] for v in values]),
                "jacobian": np.vstack([v["jacobian"] for v in values]),
                "covariance": full_covariance,
            }
        if with_jacobian:
            validate_central_steps(state, self.dynamics.steps)
        # A six-state reduced ground row has no clock or nuisance-state
        # perturbations. The full augmented route retains the per-trial policy.
        trials = None
        prepared_trials = None
        if (row.get("kind") in {"ground", "optical"} and len(state) == 6 and not row.get("clock_offset_s")
                and getattr(getattr(self.dynamics, "propagator", None), "numeric_backend", None) == "rust"):
            verify_observation(row, self.inertial_frame)
            if row.get("kind") == "ground":
                trials = _ground_trials(row, state, self.frame_context, self.dynamics.steps if with_jacobian else [])
                observed, predicted, covariance, angular, audit = self._vectors(
                    row, state, ground_prediction=trials[0]
                )
            else:
                trials, prepared_trials = self._optical_trials(
                    row, state, self.dynamics.steps if with_jacobian else []
                )
                observed, predicted, covariance, angular, audit = self._vectors(
                    row, state, optical_prediction=trials[0]
                )
        elif (
            row.get("kind") == "optical"
            and getattr(getattr(self.dynamics, "propagator", None), "numeric_backend", None) == "rust"
        ):
            verify_observation(row, self.inertial_frame)
            trials, prepared_trials = self._optical_trials(
                row, state, self.dynamics.steps if with_jacobian else []
            )
            observed, predicted, covariance, angular, audit = self._vectors(
                row,
                state,
                optical_prediction=trials[0],
                prepared=prepared_trials[0],
            )
        else:
            observed, predicted, covariance, angular, audit = self.vectors(row, state)
        if records is not None:
            records.append(record(row, audit, observed, angular, frame=self.inertial_frame, target=self.target))
        jacobian = np.zeros((len(observed), len(state)))
        for i, step in enumerate(self.dynamics.steps if with_jacobian else []):
            if trials is not None:
                high, low = trials[1 + 2 * i:3 + 2 * i]
                if prepared_trials is not None:
                    high = self._vectors(
                        row,
                        state,
                        optical_prediction=high,
                        prepared=prepared_trials[1 + 2 * i],
                    )[1]
                    low = self._vectors(
                        row,
                        state,
                        optical_prediction=low,
                        prepared=prepared_trials[2 + 2 * i],
                    )[1]
            else:
                plus, minus = state.copy(), state.copy()
                plus[i] += step
                minus[i] -= step
                high, low = self._vectors(row, plus)[1], self._vectors(row, minus)[1]
            jacobian[:, i] = _angular_difference(high, low, angular) / (2 * step)
        if not np.isfinite(jacobian).all():
            raise ValueError("Nonfinite measurement derivative")
        return {
            "observed": observed,
            "predicted": predicted,
            "jacobian": jacobian,
            "covariance": covariance,
            "innovation": _angular_difference(observed, predicted, angular),
        }

    def batch_residual(self, rows, state_at_epoch):
        """Shared predictions and full within-epoch whitening for batch least squares."""
        return np.concatenate(
            [
                np.linalg.solve(np.linalg.cholesky(value["covariance"]), value["innovation"])
                for row in rows
                for value in [self(row, state_at_epoch(float(row["time_s"])), with_jacobian=False)]
            ]
        )
