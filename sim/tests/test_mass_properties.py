from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sim.config import scenario_config_from_dict, validate_scenario_plugins
from sim.digital_twin.mass_properties import (
    audit_mass_properties,
    import_mass_properties,
    mass_property_report_markdown,
    resolve_inertia_kg_m2,
    validate_mass_properties,
)
from sim.runtime_support import _create_satellite_runtime


class TestMassProperties(unittest.TestCase):
    def test_valid_mass_properties_audit_principal_moments(self):
        specs = {
            "mass_kg": 200.0,
            "mass_properties": {
                "mass_kg": 200.0,
                "center_of_mass_body_m": [0.1, -0.2, 0.3],
                "inertia_kg_m2": [[12.0, 0.1, 0.0], [0.1, 10.0, 0.0], [0.0, 0.0, 8.0]],
                "inertia_reference_point": "center_of_mass",
                "frame": "body",
                "source": "cad_export",
                "confidence": "high",
            },
        }

        result = validate_mass_properties(specs)
        audit = audit_mass_properties(specs)

        self.assertEqual(result.errors, [])
        self.assertEqual(audit.validation.errors, [])
        self.assertTrue(np.allclose(audit.center_of_mass_body_m, np.array([0.1, -0.2, 0.3])))
        self.assertIsNotNone(audit.principal_moments_kg_m2)
        self.assertEqual(audit.source, "cad_export")

    def test_large_finite_inertia_remains_finite_in_audit_and_runtime(self):
        inertia = np.diag([1e308, 1e308, 1e308])
        specs = {
            "mass_properties": {
                "inertia_kg_m2": inertia.tolist(),
                "inertia_reference_point": "center_of_mass",
            }
        }

        with np.errstate(over="raise"):
            audit = audit_mass_properties(specs)
            resolved_inertia = resolve_inertia_kg_m2(specs)

        self.assertEqual(audit.validation.errors, [])
        np.testing.assert_array_equal(audit.inertia_kg_m2, inertia)
        np.testing.assert_array_equal(audit.principal_moments_kg_m2, inertia.diagonal())
        np.testing.assert_array_equal(resolved_inertia, inertia)

    def test_nonfinite_principal_moment_fails_inertia_validation(self):
        specs = {
            "mass_properties": {
                "inertia_kg_m2": [[1.4e308, 0.7e308, 0.0], [0.7e308, 1.4e308, 0.0], [0.0, 0.0, 1.4e308]],
                "inertia_reference_point": "center_of_mass",
            }
        }

        with self.assertRaisesRegex(ValueError, "principal moments must be finite"):
            resolve_inertia_kg_m2(specs)

    def test_audit_rejects_overflow_of_dry_and_fuel_mass_sum(self):
        audit = audit_mass_properties({"dry_mass_kg": 1e308, "fuel_mass_kg": 1e308})

        self.assertIn("dry_mass_kg + fuel_mass_kg must be finite", audit.validation.errors[0])
        self.assertIsNone(audit.mass_kg)

    def test_invalid_mass_properties_fail_strict_validation(self):
        cfg = scenario_config_from_dict(
            {
                "objects": {
                    "target": {
                        "enabled": True,
                        "specs": {
                            "mass_kg": 200.0,
                            "mass_properties": {
                                "inertia_kg_m2": [[1.0, 4.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                                "source": "cad_export",
                                "confidence": "high",
                            },
                        },
                    },
                },
                "simulator": {"duration_s": 20.0, "dt_s": 1.0},
            }
        )

        errs = validate_scenario_plugins(cfg)

        self.assertTrue(any("mass_properties.inertia_kg_m2" in err and "symmetric" in err for err in errs))

    def test_explicit_invalid_inertia_does_not_fall_back_at_runtime(self):
        specs = {
            "mass_properties": {
                "inertia_kg_m2": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            }
        }

        with self.assertRaisesRegex(ValueError, "principal moments"):
            resolve_inertia_kg_m2(specs)

    def test_explicit_inertia_with_unknown_reference_is_rejected_at_runtime(self):
        specs = {
            "mass_properties": {
                "inertia_kg_m2": [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
                "inertia_reference_point": "unknown",
                "frame": "body",
            }
        }

        with self.assertRaisesRegex(ValueError, "center_of_mass"):
            resolve_inertia_kg_m2(specs)

    def test_missing_inertia_keeps_default_compatibility(self):
        inertia = resolve_inertia_kg_m2({"mass_kg": 200.0})

        self.assertTrue(np.allclose(inertia, np.diag([120.0, 100.0, 80.0])))

    def test_invalid_mass_property_metadata_fails_without_inertia(self):
        specs = {"mass_properties": {"center_of_mass_body_m": [0.0, 0.0], "confidence": "certain"}}

        with self.assertRaisesRegex(ValueError, "center_of_mass_body_m"):
            resolve_inertia_kg_m2(specs)

    def test_mass_property_audit_reports_malformed_center_of_mass(self):
        specs = {"mass_properties": {"center_of_mass_body_m": [0.0, 0.0]}}

        audit = audit_mass_properties(specs)

        self.assertIsNone(audit.center_of_mass_body_m)
        self.assertTrue(any("center_of_mass_body_m" in error for error in audit.validation.errors))

    def test_mass_property_boolean_mass_is_rejected(self):
        result = validate_mass_properties({"mass_properties": {"mass_kg": True}})

        self.assertTrue(any("mass_kg" in error for error in result.errors))

    def test_runtime_retains_mass_properties_block(self):
        cfg = scenario_config_from_dict(
            {
                "objects": {
                    "chaser": {
                        "enabled": True,
                        "kind": "satellite",
                        "specs": {
                            "mass_kg": 200.0,
                            "mass_properties": {
                                "center_of_mass_body_m": [0.1, 0.0, 0.0],
                                "inertia_kg_m2": [[12.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 8.0]],
                                "inertia_reference_point": "center_of_mass",
                                "source": "user_supplied",
                                "confidence": "medium",
                            },
                        },
                    },
                },
                "simulator": {"duration_s": 1.0, "dt_s": 1.0},
            }
        )

        runtime = _create_satellite_runtime("chaser", cfg.objects["chaser"], cfg, np.random.default_rng(1))

        self.assertEqual(runtime.mass_properties["center_of_mass_body_m"], [0.1, 0.0, 0.0])
        self.assertTrue(np.allclose(runtime.dynamics.inertia_kg_m2, np.diag([12.0, 10.0, 8.0])))

    def test_import_mass_properties_normalizes_generic_json(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "cad_mass.json"
            path.write_text(
                json.dumps(
                    {
                        "mass": 42.0,
                        "center_of_mass": [0.1, 0.2, 0.3],
                        "inertia": [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
                    }
                ),
                encoding="utf-8",
            )

            result = import_mass_properties(path)

        self.assertEqual(result.snippet["mass_kg"], 42.0)
        self.assertEqual(result.snippet["mass_properties"]["center_of_mass_body_m"], [0.1, 0.2, 0.3])
        self.assertEqual(result.audit.validation.errors, [])

    def test_mass_property_report_includes_warnings_and_principal_moments(self):
        specs = {
            "mass_kg": 10.0,
            "mass_properties": {
                "mass_kg": 11.0,
                "inertia_kg_m2": [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
                "inertia_reference_point": "center_of_mass",
                "source": "cad_export",
                "confidence": "high",
            },
        }

        report = mass_property_report_markdown(specs)

        self.assertIn("WARNING", report)
        self.assertIn("Principal moments", report)
        self.assertIn("cad_export", report)

    def test_import_mass_properties_cli_writes_yaml_and_report(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            source = root / "cad_mass.json"
            output = root / "mass_properties.yaml"
            report = root / "report.md"
            source.write_text(
                json.dumps(
                    {
                        "mass": 42.0,
                        "center_of_mass": [0.0, 0.0, 0.0],
                        "inertia": [[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]],
                    }
                ),
                encoding="utf-8",
            )
            cmd = [
                sys.executable,
                "tools/import_mass_properties.py",
                str(source),
                "--output",
                str(output),
                "--report",
                str(report),
                "--summary",
            ]
            completed = subprocess.run(
                cmd,
                cwd=Path(__file__).resolve().parents[2],
                check=True,
                text=True,
                capture_output=True,
            )

            self.assertTrue(output.is_file())
            self.assertTrue(report.is_file())
            self.assertIn('"mass_kg": 42.0', completed.stdout)
            self.assertIn("Mass Properties Audit", report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
