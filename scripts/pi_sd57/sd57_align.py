"""Offline native X3 dual INSV alignment on the Pi monotonic clock."""

import csv
import math
import struct
import subprocess
from array import array
from bisect import bisect_left
from pathlib import Path

if __package__:
    # Desktop replay uses verified exposure and raw IMU tables from the transfer.
    from scripts.process_workbench.ingestion.online_archive import read as load
    from scripts.process_workbench.ingestion.online_archive import require
    from scripts.process_workbench.reconstruction import sd57_clock as align
    from scripts.process_workbench.vision.image_config import SD57_MODE as MODE
    from scripts.utils.json_files import write_json as save

    IMU_RELATIVE_US = -3500
else:
    import align
    import sd57_sync as sync
    import sd_imu
    from archive_common import load, require, save, sha
    from sd57_batch import MODE, pair

    # isort: split
    # sd57_batch adds the SDK extraction directories before importing the readers.
    from extract_calibration import fields, read_metadata
    from extract_x3_imu import extract

    IMU_RELATIVE_US = sd_imu.VISUAL_US - sd_imu.USB_US

# Anchor the first exposure center to the audio/video origin of each new clip.
# The old 4K absolute offsets do not transfer to card-only capture.
CAL = dict(
    mode=MODE,
    imu_relative_us=IMU_RELATIVE_US,
    tactile_center_add_ns=2000000,
    reference="validated media clock, independent GPIO check",
    physical_calibration="provisional, 5.7K optical cross-check pending",
    clock="CLOCK_MONOTONIC",
    time_unit="ns",
    offset_source="see per-clip anchor.reference",
)


def video_time(path):
    raw, version, truncated = read_metadata(path)
    m = fields(raw)
    require(
        version == 3
        and not truncated
        and m[20] == 30
        and fields(m[19]) == {1: 2880, 2: 2880},
        "Not a full X3 5.7K30 primary",
    )
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(size - 40)
        start = size - struct.unpack("<I", f.read(4))[0]
        pos = size - 72
        for _ in range(256):
            if pos < start + 6:
                break
            f.seek(pos - 6)
            kind, tag, n = struct.unpack("<BBI", f.read(6))
            pos -= 6 + n
            require(pos >= start, "Truncated trailer")
            if tag != 4:
                continue
            require(
                kind == 0 and n % 16 == 0 and 0 < n <= 128 * 1024**2,
                "Invalid exposure data",
            )
            f.seek(pos)
            table = list(struct.iter_unpack("<Qd", f.read(n)))
            first = next((i for i, r in enumerate(table) if r[0] == m[24]), None)
            require(first is not None, "No exposure for first frame")
            return table, first, struct.unpack("<d", m[25])[0]
    raise ValueError("Exposure record missing")


def p95(a):
    return sorted(a)[math.ceil(len(a) * 0.95) - 1]


def nearest(a, t):
    j = bisect_left(a, t)
    require(0 < j < len(a), "Missing sensor bracket")
    return j - 1 if t - a[j - 1] <= a[j] - t else j


def metrics(stamps, lo, hi, dropped=0):
    a, b = bisect_left(stamps, lo), bisect_left(stamps, hi)
    require(
        b - a >= 2 and all(y > x for x, y in zip(stamps, stamps[1:], strict=False)),
        "Sensor timestamps invalid",
    )
    return dict(
        first_frame=a,
        last_frame=b - 1,
        frames=b - a,
        hz=(b - a - 1) * 1e9 / (stamps[b - 1] - stamps[a]),
        dropped=dropped,
    )


def prepare(root, num, clock, residuals, events):
    clip = root / f"{num:03d}"
    folder = clip / "x3"
    capture = load(folder / "capture.json")
    lo, hi = capture["start_ns"], capture["stop_ns"]
    require(
        lo < hi
        and [(e["action"], e["clip"], e["key_ns"]) for e in events]
        == [("START", num, lo), ("STOP", num, hi)],
        "Invalid action window or event association",
    )
    lenses = load(folder / "lenses.json")
    require(
        [f["remote"] for f in lenses] == pair(folder)
        and all(f["path"] == Path(f["remote"]).name for f in lenses),
        "Camera source mismatch",
    )
    for lens in lenses:
        path = folder / Path(lens["remote"]).name
        require(
            path.name == lens["path"]
            and path.stat().st_size == lens["bytes"]
            and sha(path) == lens["sha256"],
            "Local INSV differs from download",
        )
    master = folder / lenses[0]["path"]
    table, first, readout = video_time(master)
    n = min(x["packets"] for x in lenses)
    require(
        len(table) - first >= n
        and abs(lenses[0]["packets"] - lenses[1]["packets"]) <= 1,
        "Invalid pair length",
    )
    frames = table[first : first + n]
    require(
        n > 1
        and all(
            31000 < b[0] - a[0] < 36000
            for a, b in zip(frames, frames[1:], strict=False)
        ),
        "X3 exposure gap",
    )
    item = sync.inspect_timing(master, events, frames[0], clock, residuals, lo, hi)
    if "measured_us" in item:
        # An interior gap may not show up in the query residual percentiles.
        if any(clock.pi(t + item["measured_us"]) is None for t, _ in frames):
            item["clock_ok"] = False
            del item["measured_us"]
    return item


def audit(root, num, clock, queries, timing, *, output=None):
    source = root / f"{num:03d}"
    clip = source if output is None else output
    folder = clip / "x3"
    capture = load(source / "x3/capture.json")
    lo, hi = capture["start_ns"], capture["stop_ns"]
    lenses = load(source / "x3/lenses.json")
    master = source / "x3" / lenses[0]["path"]
    calibration = CAL
    if output is None:
        table, first, readout = video_time(master)
    else:
        original = load(source / "window.json")
        first, readout = original["exposure_first"], original["readout_ms"]
        table = [
            (int(row["sd_us"]), float(row["duration_s"]))
            for row in align.rows(source / "x3/exposures.csv", "sd_us duration_s")
        ]
        calibration = dict(CAL, reference="per-clip start cue and media clock")
    n = min(x["packets"] for x in lenses)
    frames = table[first : first + n]
    offset = timing["sd_to_camera_us"]
    relative = CAL["imu_relative_us"]
    timing["imu_to_camera_us"] = None if offset is None else offset + relative
    first_us, exp = frames[0]

    def to_pi(us):
        if offset is None:
            return (
                timing["video_zero_pi_ns"] + round(exp * 5e8) + (us - first_us) * 1000
            )
        return clock.pi(us + offset)

    timing["readout_ms"] = readout
    save(folder / "time_anchor.json", timing)
    with (folder / "exposures.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "sd_us", "duration_s", "pair_frame"])
        for i, (us, exp) in enumerate(table):
            w.writerow([i, us, exp, i - first if first <= i < first + n else ""])
    centers = []
    with (folder / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "exposure_record",
                "sd_us",
                "duration_s",
                "camera_us",
                "exposure_end_pi_ns",
                "exposure_center_pi_ns",
            ]
        )
        for i, (t, exp) in enumerate(frames):
            require(0 < exp < 0.1, "Invalid exposure")
            cam = t + offset if offset is not None else None
            end = to_pi(t)
            require(end is not None, "Clock does not bracket SD video")
            c = end - round(exp * 5e8)
            centers.append(c)
            w.writerow([i, first + i, t, exp, cam, end, c])
    require(centers[0] <= lo and centers[-1] >= hi, "SD video does not cover action")
    if timing["reference"] == "audio_only":
        require(
            abs(timing["stop_residual_ms"]) <= 10, "Unreliable direct audio alignment"
        )
    streams = {"x3": metrics(centers, lo, hi)}
    buffered = {"x3": dict(frames=n, file_bytes=sum(x["bytes"] for x in lenses))}
    touches = []
    for kind in ("tactile_0013", "tactile_0014"):
        d = source / kind
        controls = list(
            align.rows(
                d / "exposure.csv",
                "phase auto_exposure exposure_time_absolute hwtimestamps",
            )
        )
        require(
            [r["phase"] for r in controls] == ["start", "end"]
            and all(
                [
                    r[k]
                    for k in ("auto_exposure", "exposure_time_absolute", "hwtimestamps")
                ]
                == ["1", "40", "1"]
                for r in controls
            ),
            "Tactile calibration changed",
        )
        stamps = []
        missed = size = 0
        for i, r in enumerate(
            align.rows(d / "frames.csv", "frame pi_ns offset bytes skipped error")
        ):
            t = int(r["pi_ns"]) + CAL["tactile_center_add_ns"]
            require(
                int(r["frame"]) == i
                and int(r["offset"]) == size
                and int(r["bytes"]) > 0,
                "Tactile index mismatch",
            )
            if lo <= t < hi:
                missed += int(r["skipped"]) + int(r["error"])
            size += int(r["bytes"])
            stamps.append(t)
        require(
            (d / "samples.mjpg").stat().st_size == size and not missed,
            "Incomplete tactile stream",
        )
        streams[kind] = metrics(stamps, lo, hi, missed)
        buffered[kind] = dict(frames=len(stamps), file_bytes=size)
        touches.append(stamps)
    enc = [
        (int(r["t_mid_ns"]), int(r["sample_id"]), r["angle_deg"])
        for r in align.rows(source / "encoder.csv", "t_mid_ns sample_id angle_deg usable")
        if r["usable"] == "1"
    ]
    et = [r[0] for r in enc]
    em = metrics(et, lo, hi)
    import tempfile

    if output is None:
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            temp = Path(scratch) / "raw.csv"
            info = extract(str(master), temp)
            temp.replace(folder / "imu_sd.csv")
    else:
        info = original["sd_imu"]["download"]
    it = array("q")
    with (
        (source / "x3/imu_sd.csv").open() as src,
        (folder / "imu_aligned.csv").open("w", newline="") as out,
    ):
        rows = csv.reader(src)
        writer = csv.writer(out)
        writer.writerow(
            ["index", "sd_us", "camera_us", "pi_ns", "in_window"] + next(rows)[9:]
        )
        for row in rows:
            visual = int(row[1]) + relative
            us = None if offset is None else visual + offset
            ts = to_pi(visual)
            require(ts is not None, "Clock does not bracket SD IMU")
            it.append(ts)
            writer.writerow([row[0], row[1], us, ts, int(lo <= ts < hi), *row[9:]])
    im = metrics(it, lo, hi)
    ds, es, ms = [], [], []
    with (
        (clip / "center_matches.csv").open("w", newline="") as a,
        (clip / "encoder_matches.csv").open("w", newline="") as b,
        (folder / "video_imu.csv").open("w", newline="") as c,
    ):
        touch, angle, imu = map(csv.writer, (a, b, c))
        touch.writerow(
            "frame exposure_center_pi_ns frame_0013 frame_0014 delta_ms_0013 delta_ms_0014 valid".split()
        )
        angle.writerow(
            "frame exposure_center_pi_ns sample_id t_mid_ns angle_deg delta_ms valid".split()
        )
        imu.writerow("frame exposure_center_pi_ns sd_index imu_pi_ns delta_ms".split())
        for i, t in enumerate(centers):
            if not lo <= t < hi:
                continue
            j, k = [nearest(v, t) for v in touches]
            d1, d2 = (touches[0][j] - t) / 1e6, (touches[1][k] - t) / 1e6
            ds.append(max(abs(d1), abs(d2)))
            touch.writerow([i, t, j, k, d1, d2, 1])
            x = nearest(et, t)
            y = nearest(it, t)
            ed, md = (et[x] - t) / 1e6, (it[y] - t) / 1e6
            es.append(abs(ed))
            ms.append(abs(md))
            angle.writerow([i, t, enc[x][1], et[x], enc[x][2], ed, 1])
            imu.writerow([i, t, y, it[y], md])
    require(
        len(ds) == streams["x3"]["frames"]
        and max(ds) < 9
        and max(es) < 12
        and max(ms) < 2,
        "Missing samples near video",
    )
    inside = [q for q in queries if lo <= q.tx < hi]
    if offset is not None:
        require(inside, "No clock queries in recording")
    residuals = [
        abs(pred - (q.tx + q.rx) // 2) / 1e6
        for q in inside
        if (pred := clock.pi(q.cam * 1000)) is not None
    ]
    sd = dict(
        ok=True,
        remote=lenses[0]["remote"],
        download=info,
        samples=len(it),
        window_samples=im["frames"],
        video_frames=len(ds),
        hz=im["hz"],
        nearest_abs_ms={"p95": p95(ms)},
        calibration=calibration,
        anchor=timing,
    )
    save(folder / "sd_imu.json", sd)
    window = dict(
        ok=True,
        clip=num,
        start_ns=lo,
        stop_ns=hi,
        streams=streams,
        buffered=dict(streams=buffered),
        lenses=lenses,
        mode=MODE,
        readout_ms=readout,
        exposure_first=first,
        clock_low_rtt=len(inside),
        clock_p95_ms=p95(residuals) if residuals else None,
        video_lead_ms=(lo - centers[0]) / 1e6,
        video_tail_ms=(centers[-1] - hi) / 1e6,
        encoder=dict(
            ok=True,
            usable=em["frames"],
            actual_hz=em["hz"],
            matched=len(es),
            p95_abs_ms=p95(es),
        ),
        sd_imu=sd,
        matches=dict(matched=len(ds), worst_of_two_ms=dict(p95=p95(ds))),
        warnings=[CAL["physical_calibration"]],
    )
    if timing["reference"] == "audio_with_media_clock" and not timing["strong"]:
        window["warnings"].append("Limited start-tone frequency support")
    if timing["reference"] not in ("media_clock", "audio_with_media_clock"):
        window["warnings"].append("Timing fallback: " + timing["reference"])
    if "audio_error" in timing:
        window["warnings"].append(
            "No independent audio check: " + timing["audio_error"]
        )
    save(clip / "window.json", window)
    print(
        "ALIGNED",
        num,
        len(ds),
        "clock anchors",
        len(inside),
        "p95 ms",
        p95(ds),
        p95(es),
        p95(ms),
        flush=True,
    )
    return window


# Only catch clip data/decoder errors. Disk faults, programming errors and
# interruptions must never be mistaken for a valid subset.
CLIP_ERRORS = (
    ValueError,
    FileNotFoundError,
    KeyError,
    IndexError,
    TypeError,
    struct.error,
    csv.Error,
    StopIteration,
    subprocess.SubprocessError,
)


def align_batch(root, count, progress, *, download_errors=None):
    path = root / "media_time.csv"
    session = load(root / "session.json")
    events = session["events"]
    require(
        session["mode"] == MODE
        and not session.get("error")
        and session["returncode"] == 0
        and len(events) == 2 * count
        and 0 < count <= 999,
        "Invalid closed SD57 session",
    )
    require(
        not (root.parent / ".archive" / root.name / "manifest.json").exists(),
        "Already sealed",
    )
    summary = dict(stream_exit=0, attempted=count, passed=0, completed=False)
    # Invalidate earlier summaries before a retry. Only this run's successful
    # windows may enter the accepted list; a stale window cannot imply success.
    save(root / "timings.json", summary)
    save(
        root / "sd57_review.json", dict(checked=0, total=count, accepted=[], failed={})
    )
    save(root / "windows.json", dict(ok=False, total=count, passed=0, clips=[]))
    try:
        queries = list(align.low_rtt(path))
        clock = sd_imu.MediaClock(path)
        residuals = sync.clock_residuals(queries)
    except (FileNotFoundError, ValueError, csv.Error) as exc:
        summary["clock_error"] = str(exc)
        clock, queries, residuals = None, [], []
    items, errors, clips = {}, {}, []
    download_errors = download_errors or {}
    require(
        set(download_errors) <= {f"{i:03d}" for i in range(1, count + 1)},
        "Invalid download failure IDs",
    )
    for i in range(1, count + 1):
        progress(f"正在核对原片、时钟和提示音 {i}/{count}")
        if f"{i:03d}" in download_errors:
            errors[i] = "download: " + download_errors[f"{i:03d}"]
            continue
        try:
            items[i] = prepare(root, i, clock, residuals, events[2 * i - 2 : 2 * i])
        except CLIP_ERRORS as exc:
            errors[i] = f"prepare: {type(exc).__name__}: {exc}"
    for i in range(1, count + 1):
        progress(f"正在对齐双镜头视频、触觉、编码器和 IMU {i}/{count}")
        if i in items:
            try:
                timing = sync.resolve(i, items, clock)
                clips.append(audit(root, i, clock, queries, timing))
            except CLIP_ERRORS as exc:
                errors[i] = f"align: {type(exc).__name__}: {exc}"
        if i in errors:
            print("REJECTED", i, errors[i], flush=True)
        save(
            root / "sd57_review.json",
            dict(
                checked=i,
                total=count,
                accepted=[w["clip"] for w in clips],
                failed={f"{k:03d}": v for k, v in errors.items() if k <= i},
            ),
        )
    n = sum(w["matches"]["matched"] for w in clips)
    failed = {f"{i:03d}": msg for i, msg in sorted(errors.items())}
    state = "passed" if not failed else "partial" if clips else "failed"
    summary.update(
        completed=True,
        passed=len(clips),
        failed=failed,
        status=state,
        accepted=[w["clip"] for w in clips],
        totals=dict(x3_n=n, matched=n),
    )
    save(
        root / "windows.json",
        dict(
            ok=not failed,
            total=count,
            passed=len(clips),
            clips=clips,
            status=state,
            failed=failed,
            calibration=CAL,
        ),
    )
    save(root / "timings.json", summary)
    progress(
        f"验收 {len(clips)}/{count} 段通过"
        + ("，未通过 " + ", ".join(failed) if failed else "")
    )
    return summary
