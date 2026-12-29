"""PDS SHA ingestion with explicit GM, radius, normalization and frame identity."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .resources import (
    DATA_ROOT,
    MAX_MOON_PDS_SHA_DEGREE,
    MAX_PDS_SHA_BYTES,
    ResourceReceipt,
    read_json,
)


@dataclass(frozen=True)
class PreparedGravity:
    model_id: str
    body_id: str
    mu_km3_s2: float
    radius_km: float
    frame_id: str | None
    compiled: object | None
    receipts: tuple[ResourceReceipt, ...]

    def metadata(self):
        from dataclasses import asdict

        return {
            "model": self.model_id,
            "body_id": self.body_id,
            "mu_km3_s2": self.mu_km3_s2,
            "reference_radius_km": self.radius_km,
            "fixed_frame": self.frame_id,
            "normalization": "fully_normalized_no_condon_shortley",
            "static": True,
            "degree": 0 if self.compiled is None else self.compiled.n_max,
            "order": 0 if self.compiled is None else self.compiled.m_max,
            "resources": [asdict(r) for r in self.receipts],
        }


def load_pds_sha(
    path,
    label_path,
    *,
    body_id,
    frame_id,
    degree,
    order,
    expected_sha256=None,
    harmonic_limit=None,
    model_id="pds_sha_static",
):
    from sim.dynamics.orbit.spherical_harmonics import (
        SphericalHarmonicTerm,
        compile_spherical_harmonic_terms,
    )

    normalized_body = str(body_id).strip().lower()
    max_bytes = MAX_PDS_SHA_BYTES if normalized_body == "moon" and degree > 20 else None
    read_options = {} if max_bytes is None else {"max_bytes": max_bytes}
    receipt, content = ResourceReceipt.read(path, expected_sha256, **read_options)
    label_receipt, label = ResourceReceipt.read(label_path)
    label_text = label.decode("ascii")
    if not re.search(
        r'TARGET_NAME\s*=\s*"?' + re.escape(body_id.upper()) + r'"?(?=\s|$)', label_text
    ):
        raise ValueError("PDS gravity label target/body mismatch")
    # Keep the historical GMM-2B 80x80 envelope by default. Higher-fidelity
    # bundled products pass their explicitly admitted limit below. A custom
    # Moon PDS SHA field may opt into the bounded native degree-1200 path. All
    # other primary bodies retain the established 20x20 envelope.
    if harmonic_limit is None:
        harmonic_limit = (
            MAX_MOON_PDS_SHA_DEGREE
            if normalized_body == "moon"
            else 80
            if normalized_body == "mars"
            else 20
        )

    def make_term(n, m, c, s):
        return SphericalHarmonicTerm(n, m, c, s, normalized=True)

    # Cache only small fields and selections. A large lunar archive still
    # streams straight into the requested terms without an extra row copy.
    if (
        len(content) <= 1024 * 1024
        and type(degree) is int
        and degree <= 120
        and type(order) is int
        and type(harmonic_limit) is int
    ):
        radius, mu, rows = _cached_pds_rows(
            content, degree, order, harmonic_limit, csv.field_size_limit()
        )
        terms = [make_term(*row) for row in rows]
    else:
        radius, mu, terms = _parse_pds_sha(content, degree, order, harmonic_limit, make_term)
    compiled = compile_spherical_harmonic_terms(terms)
    for value in vars(compiled).values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return PreparedGravity(
        model_id,
        body_id,
        mu,
        radius,
        frame_id,
        compiled,
        (receipt, label_receipt),
    )


@lru_cache(maxsize=4)
def _cached_pds_rows(content, degree, order, harmonic_limit, field_size_limit):
    # Exact bytes and the CSV parser limit are part of the key. Receipts,
    # label checks, term objects and compilation stay local to each load.
    radius, mu, rows = _parse_pds_sha(
        content, degree, order, harmonic_limit, lambda n, m, c, s: (n, m, c, s)
    )
    return radius, mu, tuple(rows)


def _parse_pds_sha(content, degree, order, harmonic_limit, make_term):
    # Large fields can have hundreds of thousands of records beyond the
    # requested degree. Validate the whole archive without retaining text rows.
    rows = csv.reader(io.TextIOWrapper(io.BytesIO(content), encoding="ascii", newline=""))
    header = [float(v) for v in next(rows, ())]
    if (
        len(header) != 8
        or not np.all(np.isfinite(header))
        or header[0] <= 0
        or header[1] <= 0
    ):
        raise ValueError("Invalid PDS SHA gravity header")
    radius, mu, _, nmax, mmax, normalization, lon0, lat0 = header
    if nmax != int(nmax) or mmax != int(mmax) or not 0 <= mmax <= nmax or header[2] < 0:
        raise ValueError("Invalid PDS SHA maximum degree/order or GM uncertainty")
    if normalization != 1 or lon0 != 0 or lat0 != 0:
        raise ValueError(
            "PDS SHA requires fully normalized coefficients and zero reference offsets"
        )
    if not isinstance(harmonic_limit, int) or harmonic_limit < 2:
        raise ValueError("Invalid planetary harmonic degree limit")
    if not 2 <= degree <= min(int(nmax), harmonic_limit) or not 0 <= order <= min(
        degree, int(mmax)
    ):
        raise ValueError(
            f"Planetary gravity qualifies degree 2..{harmonic_limit} and order 0..degree"
        )
    seen, terms = set(), []
    for row in rows:
        if not row or not row[0].strip():
            continue
        if len(row) != 6:
            raise ValueError("PDS SHA coefficient record requires six columns")
        vals = [float(v) for v in row]
        if not np.all(np.isfinite(vals)):
            raise ValueError("PDS SHA coefficients must be finite")
        n, m = int(vals[0]), int(vals[1])
        if (
            vals[0] != n
            or vals[1] != m
            or not 0 <= m <= n <= nmax
            or (n, m) in seen
        ):
            raise ValueError("Invalid or duplicate PDS SHA coefficient")
        if vals[4] < 0 or vals[5] < 0 or (m == 0 and vals[3] != 0):
            raise ValueError("Invalid PDS SHA uncertainty or zonal sine coefficient")
        seen.add((n, m))
        if n == 0 and (m != 0 or vals[2] != 1 or vals[3] != 0):
            raise ValueError("PDS degree zero must be the unit monopole")
        if n == 1 and (vals[2] != 0 or vals[3] != 0):
            raise ValueError("Planetary gravity requires center-of-mass degree one")
        if 2 <= n <= degree and m <= order:
            terms.append(make_term(n, m, vals[2], vals[3]))
    required = {(n, m) for n in range(2, degree + 1) for m in range(min(n, order) + 1)}
    if not required.issubset(seen):
        raise ValueError("PDS SHA is missing requested coefficients")
    return radius, mu, terms


def prepare_gravity(body, config):
    model = config.get("model", "point_mass")
    if model == "point_mass":
        return PreparedGravity(
            model,
            body.body_id,
            body.mu_km3_s2,
            body.reference_radius_km,
            None,
            None,
            (),
        )
    if model == "gmm3_static":
        raise ValueError("GMM-3 exact rotation model is not yet qualified")
    if model == "gmm2b_static":
        if body.body_id != "mars":
            raise ValueError("gmm2b_static requires Mars center")
        manifest_receipt, manifest = read_json(DATA_ROOT / "gmm2b_manifest.json")
        result = load_pds_sha(
            DATA_ROOT / manifest["coefficients"],
            DATA_ROOT / manifest["label"],
            body_id="mars",
            frame_id=manifest["frame_id"],
            degree=config.get("max_degree", 20),
            order=config.get("max_order", config.get("max_degree", 20)),
            expected_sha256=manifest["coefficients_sha256"],
        )
        result.receipts[1].verify()
        if result.receipts[1].sha256 != manifest["label_sha256"]:
            raise ValueError("Bundled gravity label SHA256 mismatch")
        from dataclasses import replace

        return replace(
            result, model_id=model, receipts=result.receipts + (manifest_receipt,)
        )
    if model == "mro120d_static":
        if body.body_id != "mars":
            raise ValueError("mro120d_static requires Mars center")
        manifest_receipt, manifest = read_json(DATA_ROOT / "mro120d_manifest.json")
        result = load_pds_sha(
            DATA_ROOT / manifest["coefficients"],
            DATA_ROOT / manifest["label"],
            body_id="mars",
            frame_id=manifest["frame_id"],
            degree=config.get("max_degree", 120),
            order=config.get("max_order", config.get("max_degree", 120)),
            expected_sha256=manifest["coefficients_sha256"],
            harmonic_limit=120,
            model_id=model,
        )
        result.receipts[1].verify()
        if result.receipts[1].sha256 != manifest["label_sha256"]:
            raise ValueError("Bundled MRO120D gravity label SHA256 mismatch")
        from dataclasses import replace

        return replace(
            result, model_id=model, receipts=result.receipts + (manifest_receipt,)
        )
    if model == "pds_sha_static":
        return load_pds_sha(
            config["coeff_path"],
            config["label_path"],
            body_id=body.body_id,
            frame_id=config["frame_id"],
            degree=config.get("max_degree", 20),
            order=config.get("max_order", 20),
            expected_sha256=config.get("sha256"),
        )
    raise ValueError(f"Unsupported planetary gravity model {model!r}")
