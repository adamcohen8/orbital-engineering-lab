"""Inspect a closest recorded sample from an external RIC camera."""

import sys
from pathlib import Path


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import studio

    shot, args, plan = studio.setup()
    try:
        shot.onboard_camera(vehicle="chaser", mount="sensor", up_body=(0, 0, 1), lens_mm=35)
    except ValueError as exc:
        if "recorded attitude" not in str(exc):
            raise
        limitation = str(exc)
    else:
        raise RuntimeError("Unexpected onboard view without attitude")
    camera = shot.ric_camera(chief="target", offset_ric_m=(2450, -1300, 7100), up_ric=(1, 0, 0), lens_mm=39)
    studio.inspect_view(shot, camera, args)
    closest = shot.evidence.minimum_sampled_range()
    index = shot.playback.sample(closest.sample_index).index
    args.output.mkdir(parents=True)
    pin = shot.render_plate(args.output / "plate", index=index, path_reference="target")
    studio.receipt(
        args,
        plate_sha256=pin,
        limitation=limitation,
        range_m=closest.range_m,
        sample_index=closest.sample_index,
        plan=plan,
    )


if __name__ == "__main__":
    main()
