"""Instructor-side summaries from the docking owner's port and event records."""

import math


def summarize(frames, events, docking):
    """Summarize a bounded training attempt. Separate sample minima from contact."""
    samples = [f["observation"]["current"] for f in frames]
    closest = min(samples, key=lambda s: math.hypot(s["gap_m"], s["lateral_m"]))
    contact = frames[-1]["observation"]["first_contact"]
    criteria = []
    latch = docking.get("latch")
    if not contact:
        criteria.append("no contact observed")
    elif not latch:
        criteria.append("capture latch unavailable")
    else:
        for field, limit in (("lateral_m", "capture_lateral_m"), ("angle_rad", "capture_angle_rad"),
                             ("speed_m_s", "capture_speed_m_s"), ("rate_rad_s", "capture_rate_rad_s")):
            if contact[field] > latch[limit]:
                criteria.append(limit)
        if math.hypot(contact["gap_m"], contact["lateral_m"]) > latch["max_travel_m"]:
            criteria.append("max_travel_m")
        if not contact.get("capture_armed"):
            criteria.append("both ports not armed at contact")
    phase = samples[-1]["phase"]
    if phase == "captured" and not any(r.get("hard_mate_requested") for r in samples):
        criteria.append("no joint hard-mate request observed")
    if phase != "mated" and not criteria:
        criteria.append("insufficient evidence to isolate latch failure")
    return dict(
        phase=phase, events=events, first_contact=contact, observations=criteria,
        closest_sample=dict(time_s=closest["time_s"], angle_rad=closest["angle_rad"],
                            port_range_m=math.hypot(closest["gap_m"], closest["lateral_m"])),
    )
