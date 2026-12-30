"""5.7K camera clock calibration and independent GPIO cue checks.

SD microseconds and media-clock milliseconds have different origins. Never
reuse a 4K offset or carry a calibration across sessions or camera restarts.
"""

import math
import statistics
import subprocess

import numpy as np

if __package__:
    from scripts.process_workbench.reconstruction.sd57_clock import onset, require
else:
    from archive_common import require
    from sd57_audio import onset

# Policy limits in ms, not a claim about the absolute optical error.
CLOCK_P95 = 3
MAX_OFFSET_ERROR = 10
MAX_VALIDATION_AGE_NS = 300_000_000_000
ORDERS = range(1, 7)


def bands(path, hz, begin, length):
    """One decode and one short-time FFT for all six harmonic orders."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(begin),
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-t",
            str(length),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-f",
            "f32le",
            "-",
        ],
        timeout=45,
        stderr=subprocess.PIPE,
    )
    x = np.frombuffer(raw, np.float32)
    require(len(x) > 2400 and np.isfinite(x).all(), "Missing or invalid X3 audio")
    frames = np.lib.stride_tricks.sliding_window_view(x, 240)[::24]
    # Bound FFT scratch memory on the Pi.
    bins = np.array([order * hz // 100 for order in ORDERS])
    chunks = []
    for i in range(0, len(frames), 512):
        power = np.abs(np.fft.rfft(frames[i : i + 512] * np.hanning(240), axis=1))
        chunks.append(
            np.maximum(
                0, power[:, bins] - np.maximum(power[:, bins - 2], power[:, bins + 2])
            )
        )
    return dict(zip(ORDERS, np.concatenate(chunks).T, strict=True))


def consensus(candidates, tolerance, name):
    """Use a unique cluster. Reject a tie between unrelated sound events."""
    require(bool(candidates), f"No verified {name}")
    ordered = sorted(candidates, key=lambda r: r[0])
    groups = [
        [r for r in ordered if lo <= r[0] <= lo + tolerance] for lo, *_ in ordered
    ]
    largest = max(groups, key=len)
    require(len(largest) * 2 > len(ordered), f"Conflicting {name}")
    return largest


def start_pair(path, start):
    a, b = start["cue"]["tones"][:2]
    require([a["hz"], b["hz"]] == [1000, 1000], "Unexpected GPIO pattern")
    gap = (b["start_ns"] - a["start_ns"]) / 1e6
    require(550 <= gap <= 650, "Invalid cue times")
    starts = []
    start_bands = bands(path, 1000, 0, 10)
    for order, values in start_bands.items():
        try:
            x, _ = onset(values)
            y, _ = onset(values, x + gap)
        except ValueError:
            continue
        if abs(y - x - gap) <= 15:
            starts.append(((x + y - gap) / 2, order, x, y))
    selected = consensus(starts, 10, "start pair")
    # Choose an observed pair close to the consensus, never align to the stop.
    middle = statistics.median(r[0] for r in selected)
    _, _, x, y = min(selected, key=lambda r: abs(r[0] - middle))
    offsets = [tone["start_ns"] - ms * 1_000_000 for tone, ms in ((a, x), (b, y))]
    zero = sum(offsets) // 2
    # The two tones can be audible on different harmonics. Validate the edges
    # separately without letting the secondary bands move the selected pair.
    support = []
    for edge in (x, y):
        seen = []
        for order, values in start_bands.items():
            try:
                onset_ms, _ = onset(values, edge)
                if abs(onset_ms - edge) <= 10:
                    seen.append(order)
            except ValueError:
                continue
        support.append(seen)
    return dict(
        audio_zero_pi_ns=zero,
        start_ms=[x, y],
        start_support=support,
        start_orders=[r[1] for r in selected],
        start_pair_difference_ms=(offsets[1] - offsets[0]) / 1e6,
        strong=len(selected) >= 2 or min(map(len, support)) >= 2,
    )


def measure(path, events):
    start, stop = events
    b = start["cue"]["tones"][1]
    c = stop["cue"]["tones"][0]
    require(c["hz"] == 1300, "Unexpected GPIO pattern")
    require(b["start_ns"] < c["start_ns"], "Invalid cue times")
    cue = start_pair(path, start)
    zero = cue["audio_zero_pi_ns"]
    predicted = (c["start_ns"] - zero) / 1e6
    seek = max(0, int(predicted // 1000) - 2)
    stops = []
    for order, values in bands(path, 1300, seek, 5).items():
        try:
            z, _ = onset(values, predicted - 1000 * seek)
        except ValueError:
            continue
        stops.append((z + 1000 * seek, order))
    # A slow attack can give a late edge on a harmonic. Apply the original
    # independent 40 ms stop gate to each edge, before combining votes.
    usable = [r for r in stops if abs(r[0] - predicted) < 40]
    require(usable or not stops, "Stop cue residual too large")
    secondary = []
    try:
        verified = consensus(usable, 15, "stop cue")
    except ValueError:
        # Some videos include the second (1200 Hz) stop tone. It can resolve
        # an ambiguous first tone but cannot replace a missing first tone.
        if not usable or len(stop["cue"]["tones"]) < 2:
            raise
        d = stop["cue"]["tones"][1]
        delay = (d["start_ns"] - c["start_ns"]) / 1e6
        require(d["hz"] == 1200 and 550 <= delay <= 650, "Bad stop pair")
        for order, values in bands(path, 1200, seek, 5).items():
            try:
                tail, _ = onset(values, predicted + delay - 1000 * seek)
            except ValueError:
                continue
            secondary.append((tail + 1000 * seek - delay, order))
        tail_group = consensus(secondary, 12, "second stop tone")
        require(len(tail_group) >= 2, "Insufficient evidence for second stop tone")
        edge = statistics.median(r[0] for r in tail_group)
        verified = consensus(
            [r for r in usable if abs(r[0] - edge) <= 10], 15, "stop pair"
        )
        secondary = [r[1] for r in tail_group]
    z = statistics.median(r[0] for r in verified)
    error = z - predicted
    require(abs(error) < 40, "Stop cue residual too large")
    strong = (
        cue["strong"]
        and (len(verified) >= 2 or bool(secondary))
        and abs(error) <= 10
    )
    # A clean single-band pair is useful as a fallback with an independent stop.
    require(
        strong or abs(error) <= 10 or (len(cue["start_orders"]) >= 2 and len(verified) >= 2),
        "Weak cue evidence",
    )
    return dict(
        cue,
        stop_ms=z,
        second_stop_orders=secondary,
        stop_orders=[r[1] for r in verified],
        stop_residual_ms=error,
        strong=strong,
    )


def clock_residuals(queries):
    """Predict each query midpoint with that query excluded from the fit."""
    import align

    held = align.Clock(iter(queries))
    out = []
    for q in queries:
        predicted, _, _ = held.at(q.cam, holdout=True)
        if predicted is not None:
            out.append((q.tx, abs(predicted - (q.tx + q.rx) // 2) / 1e6))
    return out


def inspect_timing(master, events, first, clock, residuals, lo, hi):
    t0, exposure = first
    require(0 < exposure < 0.1, "Invalid initial exposure")
    errors = sorted(v for t, v in residuals if lo <= t < hi)
    p95 = errors[math.ceil(0.95 * len(errors)) - 1] if errors else None
    item = dict(
        t0=t0,
        half_ns=round(exposure * 5e8),
        start=lo,
        holdout_n=len(errors),
        holdout_p95_ms=p95,
        clock_ok=len(errors) >= 6 and p95 <= CLOCK_P95,
    )
    try:
        cue = measure(master, events)
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        item["audio_error"] = str(exc)
        item["conflict"] = str(exc) == "Stop cue residual too large"
        return item
    item["cue"] = cue
    # Only the per-trial comparator uses this trial's sound.
    if item["clock_ok"]:
        wanted = cue["audio_zero_pi_ns"] + item["half_ns"]
        offset = 0
        for _ in range(3):
            host = clock.pi(t0 + offset)
            if host is None:
                item["clock_ok"] = False
                return item
            offset += round((wanted - host) / 1000)
        check = clock.pi(t0 + offset)
        if check is not None and abs(check - wanted) <= 100_000:
            item["measured_us"] = offset
    return item


def predict(num, items):
    """Leave this clip out. Estimate SD/media offset from nearby strong peers."""
    item = items[num]
    eligible = [
        (i, v)
        for i, v in items.items()
        if i != num
        and v.get("cue", {}).get("strong")
        and "measured_us" in v
        and abs(v["start"] - item["start"]) <= MAX_VALIDATION_AGE_NS
    ]
    peers = sorted(eligible, key=lambda r: abs(r[1]["start"] - item["start"]))[:8]
    if not peers or not item["clock_ok"] or item.get("conflict"):
        return None
    offsets = [v["measured_us"] for _, v in peers]
    center = round(statistics.median(offsets))
    spread = max(abs(x - center) for x in offsets) / 1000
    if spread > MAX_OFFSET_ERROR:
        return None
    # With no usable sound, require interpolation across multiple stable
    # neighbours, including a leave-one-out check on the neighbours themselves.
    if "cue" not in item:
        if len(peers) < 3 or not min(v["start"] for _, v in peers) < item[
            "start"
        ] < max(v["start"] for _, v in peers):
            return None
        for j, x in enumerate(offsets):
            if (
                abs(x - statistics.median(offsets[:j] + offsets[j + 1 :]))
                > MAX_OFFSET_ERROR * 1000
            ):
                return None
    return dict(offset_us=center, peer_clips=[i for i, _ in peers], spread_ms=spread)


def resolve(num, items, clock):
    item = items[num]
    cue = item.get("cue")
    timing = dict(
        cue or {}, holdout_n=item["holdout_n"], holdout_p95_ms=item["holdout_p95_ms"]
    )
    if not cue:
        timing["audio_error"] = item.get("audio_error", "No cue")
    prediction = predict(num, items)
    if prediction:
        timing["prediction"] = prediction
        offset = prediction["offset_us"]
        host = clock.pi(item["t0"] + offset)
        if host is not None:
            zero = host - item["half_ns"]
            if cue:
                delta = (zero - cue["audio_zero_pi_ns"]) / 1e6
                timing["clock_minus_audio_ms"] = delta
                timing["clock_stop_residual_ms"] = cue["stop_residual_ms"] + delta
            if not cue or (
                abs(delta) <= MAX_OFFSET_ERROR
                and abs(timing["clock_stop_residual_ms"]) < 40
            ):
                return dict(
                    timing,
                    reference="media_clock",
                    sd_to_camera_us=offset,
                    video_zero_pi_ns=zero,
                )
    require(
        cue is not None, f"No validated clock or audio: {timing.get('audio_error')}"
    )
    if prediction and "clock_minus_audio_ms" in timing:
        require(cue["strong"], "Weak cue conflicts with media clock")
    if "measured_us" in item:
        return dict(
            timing,
            reference="audio_with_media_clock",
            sd_to_camera_us=item["measured_us"],
            video_zero_pi_ns=cue["audio_zero_pi_ns"],
        )
    require(cue["strong"], "Poor media clock and insufficient independent audio checks")
    return dict(
        timing,
        reference="audio_only",
        sd_to_camera_us=None,
        video_zero_pi_ns=cue["audio_zero_pi_ns"],
    )
