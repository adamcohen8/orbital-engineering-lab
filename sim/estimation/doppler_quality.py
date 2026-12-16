"""Station-reported quality of one-second two-way ODF Doppler counts."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isfinite
from statistics import median

from sim.estimation.mro_odf import MROODFRecord, two_way_doppler_spans
from sim.estimation.source_quality import SourceQualityReport, screen_mro_odf_records
from sim.estimation.tnf import TNFObservation


@dataclass(frozen=True)
class DopplerQuality:
    """Association evidence for a single block, without any orbit-fit input."""

    odf_records: tuple[int, ...]
    tnf_offsets: tuple[int | None, ...]
    flags: tuple[str, ...]
    median_absolute_residual_hz: float | None
    maximum_absolute_residual_hz: float | None
    median_noise_hz: float | None
    residual_limit_hz: float

    @property
    def accepted(self) -> bool:
        return not self.flags


class TwoWayDopplerQualityIndex:
    """Index one TNF by exact receiver interval start and predicted link.

    Only sample zero carries one vote per format-1 block. A station's
    prediction is an external diagnostic with shared tracking lineage. It
    does not verify actual transponder coherency or provide orbit truth.
    """

    def __init__(self, observations: Iterable[TNFObservation]):
        self._blocks: dict[tuple[int, int, int, datetime], TNFObservation | None] = {}
        for row in observations:
            if row.format_code != 1 or row.sample_index != 0:
                continue
            m = row.metadata
            if (
                m.predicts_mode != 2
                or m.spacecraft_id is None
                or m.downlink_station_id is None
                or m.predicts_uplink_station != m.downlink_station_id
                or m.uplink_band is None
            ):
                continue
            key = (m.spacecraft_id, m.downlink_station_id, m.uplink_band, m.block_epoch_utc)
            # Multiple channels on the same link are ambiguous. Never choose
            # one by file order, reported residual or received power.
            self._blocks[key] = None if key in self._blocks else row

    def assess(self, records: Sequence[MROODFRecord], *, median_limit_hz: float) -> DopplerQuality:
        """Check a homogeneous two-way block against native receiver diagnostics.

        Require one unique match per second, carrier lock code 4, a valid
        frequency and timing system, and a finite residual for every count.
        No interpolation, nearest-neighbor search or partial-block median.
        """
        if isinstance(median_limit_hz, bool) or not isfinite(median_limit_hz) or median_limit_hz <= 0:
            raise ValueError("Expected a positive finite median residual limit in Hz")
        if not records or any(
            r.observable_type_id != 12
            or r.compression_interval_s != 1
            or r.receiving_station_id != r.transmitting_station_id
            for r in records
        ):
            raise ValueError("Expected one-second two-way Doppler counts at one station")
        if len(two_way_doppler_spans(records)) != 1 or any(r.data_validity_indicator for r in records):
            raise ValueError("Expected one valid contiguous homogeneous Doppler block")

        flags: list[str] = []
        offsets: list[int | None] = []
        residuals: list[float] = []
        noise: list[float] = []
        for r in records:
            start, _ = r.doppler_interval_utc()
            key = (r.spacecraft_id, r.receiving_station_id, r.uplink_band_id, start)
            row = self._blocks.get(key)
            if row is None:
                offsets.append(None)
                flags.append("ambiguous_match" if key in self._blocks else "missing_match")
                continue
            offsets.append(row.source_offset)
            if row.metadata.carrier_lock_status != 4:
                flags.append("carrier_lock")
            if row.metadata.fts_valid != 1:
                flags.append("timing")
            value = row.doppler_pseudo_residual_hz
            if value is None or not isfinite(value):
                flags.append("missing_residual")
            else:
                residuals.append(abs(value))
            reported = row.doppler_noise_hz
            if reported is not None and isfinite(reported) and reported >= 0:
                noise.append(reported)

        complete = len(residuals) == len(records)
        typical = median(residuals) if complete else None
        if typical is not None and typical > median_limit_hz:
            flags.append("station_residual")
        return DopplerQuality(
            odf_records=tuple(r.source_record for r in records),
            tnf_offsets=tuple(offsets),
            flags=tuple(dict.fromkeys(flags)),
            median_absolute_residual_hz=typical,
            maximum_absolute_residual_hz=max(residuals) if complete else None,
            median_noise_hz=median(noise) if len(noise) == len(records) else None,
            residual_limit_hz=float(median_limit_hz),
        )


@dataclass(frozen=True)
class ScreenedDopplerCount:
    """One complete count or an explicit gap, with original source identities."""

    source_records: tuple[int, ...]
    start_utc: datetime
    stop_utc: datetime
    frequency_hz: float | None
    quality: SourceQualityReport
    receiver: DopplerQuality | None = None


def aggregate_two_way_count(
    records: Sequence[MROODFRecord],
    *,
    duration_s: int,
    max_step_hz: float,
    max_second_difference_hz: float,
    receiver_index: TwoWayDopplerQualityIndex | None = None,
    median_limit_hz: float | None = None,
) -> ScreenedDopplerCount:
    """Check a preselected one-second ODF window before averaging its frequency.

    Each input row represents one second of a two-way count at the same
    station. The caller owns the window grid. A missing second, source flag,
    configuration boundary or failed receiver check means the whole window
    has no frequency. Never shorten a window or move a later sample into it.
    """
    if type(duration_s) is not int or duration_s <= 0 or not records:
        raise ValueError("Expected a nonempty window and positive integer duration in seconds")
    if (receiver_index is None) != (median_limit_hz is None):
        raise ValueError("Supply a receiver index and median limit together")
    if any(
        r.observable_type_id != 12
        or r.compression_interval_s != 1
        or r.receiving_station_id != r.transmitting_station_id
        for r in records
    ):
        raise ValueError("Expected one-second two-way Doppler records")
    keys = tuple(row.source_record for row in records)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate Doppler source identity")
    quality = screen_mro_odf_records(
        records,
        expected_interval_s=1.0,
        max_step=max_step_hz,
        max_second_difference=max_second_difference_hz,
        require_status=True,
    )
    spans = quality.aggregation_spans(records)
    start = records[0].doppler_interval_utc()[0]
    stop = records[-1].doppler_interval_utc()[1]
    frequency = receiver = None
    if (
        len(records) == duration_s
        and len(spans) == 1
        and len(spans[0]) == duration_s
        and (stop - start).total_seconds() == duration_s
    ):
        if receiver_index is not None:
            receiver = receiver_index.assess(spans[0], median_limit_hz=median_limit_hz)
        if receiver is None or receiver.accepted:
            frequency = fsum(r.observable for r in spans[0]) / duration_s
    return ScreenedDopplerCount(keys, start, stop, frequency, quality, receiver)
