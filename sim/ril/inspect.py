"""Headless stream inspector. Read the private invitation from stdin."""

from __future__ import annotations

import sys
import time

from .client import Client


def main() -> None:
    with Client.connect(sys.stdin.readline().strip()) as client:
        caps = client.capabilities
        ids = [row["id"] for row in caps["catalog"]]
        update = client.subscribe(objects=ids, channels=caps["channels"])
        start = time.monotonic()
        count = skipped = 0
        last = "none"
        while True:
            if update:
                count += 1
                skipped += update["skipped"]
                if update["events"]:
                    last = update["events"][-1]["event"]
                rate = (count - 1) / max(time.monotonic() - start, 1e-9)
                print(f"tick={update['tick']} t={update['time_s']:.6f}s status={update['status']} "
                      f"rate={rate:.1f}Hz age={1000 * update['age_s']:.2f}ms ids={','.join(ids)} "
                      f"skipped={skipped} last={last}", flush=True)
                if update["status"] != "running":
                    return
            time.sleep(.005)
            update = client.poll()


if __name__ == "__main__":
    main()
