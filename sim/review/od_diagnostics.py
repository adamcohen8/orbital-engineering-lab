"""Convert an OD forecast packet and render a read-only uncertainty report."""

from __future__ import annotations


def diagnose_packet(packet):
    from sim.estimation.covariance_diagnostics import SCHEMA, diagnose
    from sim.review.od import verify

    if isinstance(packet, dict) and set(packet) == {"data", "sha256"}:
        data = verify(packet)
        if data["solution"] != "forecast":
            raise ValueError("growth review needs a forecast, not a fitted trajectory")
        report = diagnose(
            dict(schema=SCHEMA, object_id=data["object_id"], forecast=[x["estimate"] for x in data["samples"]])
        )
        report["od_review_sha256"] = packet["sha256"]
        return report
    return diagnose(packet)


def describe_diagnostics(report):
    lines = [f"OD covariance review for {report['object_id']}"]
    summary = report["summary"]
    if summary:
        law = f"Student t with {report['model']['nu']:g} degrees of freedom" if report["model"] else "Gaussian"
        lines.extend(
            [
                "",
                f"Prediction law   {law}",
                f"Measurement blocks   {summary['blocks']}    Components   {summary['dof']}",
                f"Conditional dispersion p-value   {summary['conditional_dispersion_p']:.5g}",
                f"Joint statistic per component {summary['nis_per_dof']:.5g} (target 1)",
            ]
        )
        for c in summary["coverage"]:
            lines.append(f"Inside the {c['probability']:.2%} region   {c['inside']} / {summary['blocks']}")
    if report["growth"]:
        lines.extend(["", "Elapsed (s)   Lead (s)   Position RSS (m)   Velocity RSS (m/s)   R / T / N sigma (m)"])
        for x in report["growth"]:
            lead = "unknown" if x["horizon_s"] is None else f"{x['horizon_s']:g}"
            rtn = " / ".join(f"{v:.5g}" for v in x["position_rtn_sigma_m"])
            lines.append(
                f"{x['elapsed_s']:11g}  {lead:>9}   {x['position_rss_m']:16.6g}   {x['velocity_rss_m_s']:18.6g}   {rtn}"
            )
    if report["observability"]:
        d = report["observability"]
        lines.extend(["", f"Measurement design rank {d['rank']} of {d['parameters']}"])
    if report["reference"]:
        lines.extend(["", f"Reference comparison {report['reference']['status']}"])
        ref = report["reference"]
        if ref.get("shape"):
            shape = ref["shape"]
            lines.append(f"Six-state mean NEES   {ref['assessment']['mean_nees']:.5g} (target 6)")
            for key, value in shape["marginal_energy"].items():
                lines.append(f"{key.capitalize()} mean NEES per component   {value['per_dof']:.5g} (target 1)")
            failed = sum(not x["passed"] for x in shape["whitened_pairs"])
            lines.append(f"Whitened component pairs outside tolerance   {failed} / 15")
        elif ref.get("status") == "validated_record":
            lines.append(f"Single six-state NEES   {ref['state_nees']:.5g}")
        curved = ref.get("curvilinear_ric", {})
        if curved.get("status") == "diagnostic_only":
            lines.append(f"Curvilinear RIC mean NEES   {curved['mean_nees']:.5g} (diagnostic)")
        elif curved:
            lines.append(f"Curvilinear RIC unavailable   {curved['reason']}")
    lines.extend(["", "Review limits", *["- " + x for x in report["warnings"]]])
    lines.extend(["", f"Input SHA-256 {report.get('source_sha256', report['packet_sha256'])}"])
    return "\n".join(lines)
