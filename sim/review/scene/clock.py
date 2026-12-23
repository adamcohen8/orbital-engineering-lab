"""Shared discrete presentation clock. The caller validates unique, ordered source keys."""


def expand_ticks(ordered, fps, pauses, events, *, max_frames, max_duration_s):
    count = len(ordered) + sum(pauses.values())
    if count > max_frames or count / fps > max_duration_s:
        raise ValueError("Limit playback including pauses to 600 frames and 30 seconds")
    frames = []
    for tick in ordered:
        for hold in range(1 + pauses.get(tick, 0)):
            frames.append(
                dict(
                    tick=tick,
                    index=len(frames),
                    pts_s=len(frames) / fps,
                    hold=bool(hold),
                    event=events.get(tick) if not hold else None,
                )
            )
    return frames
