#!/usr/bin/env bash
set -euo pipefail
script=$(realpath -- "${BASH_SOURCE[0]}")
export MUJOCO_GL=${MUJOCO_GL:-egl}

# Each worker uses its project's own Python dependencies. Inputs and outputs
# for one trial live in the private run directory selected by the batch driver.
if [[ ${1:-} == __simulate ]]; then
  exec "$SIM/.venv/bin/python" - <<'PY'
import json, os, tomllib
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from specialist_dataset import schema
from specialist_dataset.read import Recording
from specialist_sim.take import hand_state
from specialist_sim.scripts.replay_arm import read_config, summary, write_frames
from specialist_sim.take import HandState
from specialist_sim.arm import Fr3, replay
from specialist_sim import omega_ik

meta = json.loads(Path("input.json").read_text())
with Recording(Path(meta["state"])) as recording:
    hand = meta["hand"]
    track = hand_state(recording, hand)
    opening_path = schema.state_opening(hand)
    if opening_path + "_rad" in recording.entity_paths():
        width_t, recorded = recording.values(opening_path, schema.SCALARS, 1)
        assert np.array_equal(width_t, track.times)
        raw_width = recorded[:, 0]
    else:
        # 旧层只有物理角度，沿用 048 与 RCS 的闭合、张开端点。
        raw_width = np.clip((track.opening + 0.1518) / 0.8499, 0, 1)
    assert np.all((raw_width >= 0) & (raw_width <= 1))
    entity = schema.state_image(hand)
    table = recording.series("/" + entity)
    blobs = table.column(schema.selector(entity, "EncodedImage:blob"))
    image_t = recording.seconds(table.filter(blobs.is_valid()))
assert len(image_t) and np.all(np.diff(image_t) > 0)
t = track.times
assert len(t) > 1 and np.allclose(t[[0, -1]], meta["window"], atol=1e-6, rtol=0)
cfg = Path(os.environ["LAYOUT"])
layout, ik, _ = read_config(cfg, None)
ik = replace(ik, position_tolerance_m=0.010, rotation_tolerance_deg=6.0)
def matrix(pose):
    p = np.asarray(pose)
    m = np.eye(4)
    m[:3, :3] = R.from_quat(p[[4, 5, 6, 3]]).as_matrix()
    m[:3, 3] = p[:3]
    return m

world_base = matrix(layout.world_from_base)
flange_tag = matrix(layout.attachment_from_gripper_base) @ matrix(layout.gripper_base_from_tag)
world_tags = np.stack([matrix(p) for p in track.poses])
original = os.environ["ORIGINAL_SPEED_IK_ONLY"] == "1"
if original:
    image_row = np.flatnonzero((image_t >= t[0]) & (image_t <= t[-1]))
    source_t = image_t[image_row]
    if len(source_t) < 2 or np.any(np.abs(np.diff(source_t) - 1/30) > 0.5/30):
        raise ValueError("Original-speed export requires consecutive 30 Hz exposures")
    replay_t = source_t - source_t[0]
    # Evaluate the observed tag at exposure before applying the rigid tool offsets.
    targets = np.tile(np.eye(4), (len(source_t), 1, 1))
    targets[:, :3, 3] = np.column_stack([np.interp(source_t, t, v) for v in world_tags[:, :3, 3].T])
    targets[:, :3, :3] = Slerp(t, R.from_matrix(world_tags[:, :3, :3]))(source_t).as_matrix()
    flanges = np.linalg.inv(world_base) @ targets @ np.linalg.inv(flange_tag)
    xyz = flanges[:, :3, 3]
    rot = R.from_matrix(flanges[:, :3, :3])
else:
    flanges = np.linalg.inv(world_base) @ world_tags @ np.linalg.inv(flange_tag)
    steps = int(np.ceil(round((t[-1] - t[0]) * 120, 8)))
    replay_t = np.arange(steps + 1) / 30
    source_t = np.minimum(t[0] + replay_t * 0.25, t[-1])
    source_t[-1] = t[-1]
    xyz = np.column_stack([np.interp(source_t, t, v) for v in flanges[:, :3, 3].T])
    rot = Slerp(t, R.from_matrix(flanges[:, :3, :3]))(source_t)
    image_row = np.searchsorted(image_t, source_t, side="right") - 1
width = np.interp(source_t, t, raw_width)
angle = np.interp(source_t, t, track.opening)
np.savez("reference.npz", replay_t=replay_t, source_t=source_t, xyz=xyz,
         xyzw=rot.as_quat(), width=width, opening_rad=angle, image_row=image_row,
         pose_time_bounds=t[[0, -1]], image_t=image_t, world_base=world_base, flange_tag=flange_tag)

dr = (rot[1:] * rot[:-1].inv()).as_rotvec()
action = np.column_stack([np.diff(xyz, axis=0), dr, width[1:]])
start = np.r_[xyz[0], rot[0].as_quat()[[3, 0, 1, 2]]]
header = "\n".join([
    "dx dy dz (m) rx ry rz (rad) gripper_width_normalized",
    "translation additive in base; rotation vector left-multiplies current orientation",
    "Original camera exposures; 1x source time" if original else "30 Hz; 0.25x source time already applied",
    "initial absolute target flange x y z qw qx qy qz: " + " ".join(map(str, start)),
    f"Initial gripper opening at tick 0: {width[0]:.17g}",
])
np.savetxt("actions.txt", action, fmt="%.17g", header=header)
saved = np.loadtxt("actions.txt", ndmin=2)
assert np.allclose(xyz[0] + saved[:, :3].cumsum(axis=0), xyz[1:], rtol=0, atol=1e-9)
r = rot[0]
for step, target in zip(saved, rot[1:], strict=True):
    r = R.from_rotvec(step[3:6]) * r
    assert (r * target.inv()).magnitude() < 1e-9
assert np.array_equal(saved[:, 6], width[1:]) and np.all((width >= 0) & (width <= 1))

arm = Fr3(layout, meta["hand"])
t = replay_t
flanges = np.tile(np.eye(4), (len(t), 1, 1))
flanges[:, :3, 3] = xyz
flanges[:, :3, :3] = rot.as_matrix()
substeps = int(os.environ.get("IK_SUBSTEPS", "1"))
ik_source_t = source_t
if substeps > 1:
    # Interpolate in fingertip TCP coordinates, then recover the flange for IK.
    tcp_pose = np.array(json.loads(os.environ["FLANGE_TCP"]))
    flange_tcp = np.eye(4)
    flange_tcp[:3, :3] = R.from_quat(tcp_pose[3:]).as_matrix()
    flange_tcp[:3, 3] = tcp_pose[:3]
    tcp = flanges @ flange_tcp
    knots = np.arange(len(tcp))
    phase = np.arange((len(tcp)-1) * substeps + 1) / substeps
    target_tcp = np.tile(np.eye(4), (len(phase), 1, 1))
    target_tcp[:, :3, 3] = np.column_stack([np.interp(phase, knots, v) for v in tcp[:, :3, 3].T])
    target_tcp[:, :3, :3] = Slerp(knots, R.from_matrix(tcp[:, :3, :3]))(phase).as_matrix()
    execution_flanges = target_tcp @ np.linalg.inv(flange_tcp)
    np.testing.assert_allclose(execution_flanges[::substeps], flanges, atol=1e-10, rtol=0)
    flanges = execution_flanges
    angle = np.interp(phase, knots, angle)
    ik_source_t = np.interp(phase, knots, source_t)
    t = np.arange(len(phase)) / 30
tags = world_base @ flanges @ flange_tag
q = R.from_matrix(tags[:, :3, :3]).as_quat()[:, [3, 0, 1, 2]]
pose = np.column_stack([tags[:, :3, 3], q])
pre = 30
track = HandState(np.r_[np.arange(-pre, 0) / 30, t],
                  np.vstack([np.repeat(pose[:1], pre, axis=0), pose]),
                  np.r_[np.repeat(angle[0], pre), angle])
local = Path(os.environ["SIM"]) / "local"
with cfg.open("rb") as stream:
    settings = tomllib.load(stream).get("omega", {})
with omega_ik.open_worker(local / "Omega-Infra-dev-fr3", local / "fr3-env/solver/bin/python",
                          arm, layout, ik, True, settings) as (solver, info):
    frames = list(replay(arm, solver, track, ik))
write_frames(Path("ik_start.csv"), frames[:pre], layout)
scored = frames[pre:]
write_frames(Path("ik_frames.csv"), scored, layout)
report = summary(scored, layout, ik)
report.update(solver_info=info, input=meta, start_pose_ok=scored[0].passed)
bad = [not frame.passed or bool(frame.over_speed_limit) for frame in scored]
report["review_intervals"] = []
for a, b in np.flatnonzero(np.diff(np.r_[False, bad, False])).reshape(-1, 2):
    report["review_intervals"].append(dict(
        source_s=ik_source_t[[a, b-1]].tolist(),
        max_mm=1000 * max(f.position_error_m for f in scored[a:b]),
        max_deg=max(f.rotation_error_deg for f in scored[a:b]),
    ))
Path("ik_summary.json").write_text(json.dumps(report, default=str, indent=2) + "\n")
PY
fi

if [[ ${1:-} == __accept ]]; then
  export PYTHONPATH="$FRANKA/fr3_incremental_tracking/src${PYTHONPATH:+:$PYTHONPATH}"
  accept_python=$RCS_PY
  if [[ $ORIGINAL_SPEED_IK_ONLY == 1 ]]; then accept_python="$SIM/.venv/bin/python"; fi
  exec "$accept_python" - <<'PY'
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
original = os.environ["ORIGINAL_SPEED_IK_ONLY"] == "1"
if not original:
    import gymnasium as gym
    from pinocchio import exp3
    from rcs import common
    from rcs.envs.base import RelativeActionSpace
    from fr3_incremental_tracking.config import BareFlangeFR3TrackingEnv, TrackingConfig

    cfg = BareFlangeFR3TrackingEnv(TrackingConfig()).config()
    if cfg.frequency != 30 or cfg.robot_cfg.policy_rate != 30 or not np.allclose(
        cfg.max_relative_movement, (0.005, np.deg2rad(3)), rtol=0, atol=1e-12
    ):
        raise ValueError("部署频率或限幅与训练约定的 30 Hz、5 mm / 3° 不一致")

    class OfflineEnv(gym.Env):
        robot = None

        def __init__(self):
            self.action_space = gym.spaces.Dict({})

        def get_control_mode(self):
            return cfg.control_mode


def continuous_range(good):
    """Return [first, stop) only if the passing samples form one run."""
    indices = np.flatnonzero(good)
    if not len(indices):
        return None, "no_pass"
    first, stop = int(indices[0]), int(indices[-1]) + 1
    if not np.all(good[first:stop]):
        return None, "interior_failure"
    return (first, stop), None


ref = np.load("reference.npz")
actions = np.loadtxt("actions.txt", ndmin=2)
with open("ik_frames.csv") as f:
    frames = list(csv.DictReader(f))
substeps = int(os.environ.get("IK_SUBSTEPS", "1"))
assert len(frames) == len(actions) * substeps + 1 and len(actions) + 1 == len(ref["xyz"])


def check_rcs(start, stop):
    origin = common.Pose(translation=ref["xyz"][start], quaternion=ref["xyzw"][start])
    wrapper = RelativeActionSpace(OfflineEnv(), relative_to=cfg.relative_to,
                                  max_mov=cfg.max_relative_movement)
    wrapper.set_origin(origin)
    pos, rot = np.zeros(3), np.eye(3)
    max_mm = max_deg = 0.0
    clipped = []
    for k in range(start, stop):
        pos += actions[k, :3]
        rot = exp3(actions[k, 3:6]) @ rot
        offset = common.Pose(translation=pos, rotation=rot)
        previous = wrapper._last_action
        diff = offset if previous is None else offset * previous.inverse()
        quat = diff.rotation_q()
        max_mm = max(max_mm, float(1000 * np.linalg.norm(diff.translation())))
        max_deg = max(max_deg, float(np.rad2deg(2 * np.arctan2(np.linalg.norm(quat[:3]), abs(quat[3])))))
        command = wrapper.action({"tquat": np.r_[pos, offset.rotation_q()]})["tquat"]
        actual = common.Pose(translation=command[:3], quaternion=command[3:])
        target = common.Pose(translation=ref["xyz"][k+1], quaternion=ref["xyzw"][k+1])
        error = actual.inverse() * target
        if np.linalg.norm(error.translation()) > 1e-9 or np.linalg.norm(error.rotation_q()[:3]) > 1e-9:
            clipped.append(k)
    return dict(start=start, stop=stop, clipped_steps=clipped, max_mm=max_mm, max_deg=max_deg)


pose_ok = [r["passed"] == "1" and not json.loads(r["over_speed_limit"]) for r in frames]
bounds, issue = continuous_range(pose_ok)
reason = "ik_" + issue if issue else None
accepted = None
checks = []
if bounds is not None:
    start, stop = (bounds[0] + substeps - 1) // substeps, (bounds[1] - 1) // substeps
    # Both endpoints and every intermediate IK sample must pass.
    if start >= stop:
        reason = "no_action"
    if original and start < stop:
        accepted = (start, stop)
    while not original and start < stop:
        check = check_rcs(start, stop)
        checks.append(check)
        if not check["clipped_steps"]:
            accepted = (start, stop)
            break
        good = np.ones(stop - start, dtype=bool)
        good[np.asarray(check["clipped_steps"]) - start] = False
        keep, issue = continuous_range(good)
        if issue:
            reason = "rcs_" + issue
            break
        # Recheck the shorter trajectory with the same origin used at deployment.
        start, stop = start + keep[0], start + keep[1]
if not original:
    Path("rcs_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

meta = json.loads(Path("input.json").read_text())
obs, horizon = int(os.environ["OBS_STEPS"]), int(os.environ["PRED_STEPS"])
trial_key = f"{os.environ['TASK']}:{meta['trial']:03d}"
bucket = int.from_bytes(hashlib.sha256(trial_key.encode()).digest()[:4], "big") % 10
split = "val" if bucket == 0 else "train"
count = 0
with open("windows.csv", "w", newline="") as out:
    table = csv.writer(out)
    table.writerow(["trial", "split", "obs_start", "action_start", "action_stop"])
    if accepted is not None:
        start, stop = accepted
        for k in range(start + obs - 1, stop - horizon + 1):
            first = k - obs + 1
            if np.all(ref["image_row"][first:k+1] >= 0):
                table.writerow([meta["trial"], split, first, k, k + horizon])
                count += 1
status = "accepted" if count else "review"
if reason is None and not count:
    reason = "no_complete_window"
report = dict(acceptance="ik_only" if original else "ik_and_rcs", source_speed=1.0 if original else 0.25,
              trial=meta["trial"], status=status, reason=reason, split=split,
              actions=len(actions), kept_actions=accepted,
              source_s=None if accepted is None else ref["source_t"][list(accepted)].tolist(),
              obs_steps=obs, prediction_steps=horizon, windows=count)
Path("training_summary.json").write_text(json.dumps(report, indent=2) + "\n")
PY
fi

exec python3 - "$script" "$@" <<'PY'
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

script = Path(sys.argv[1])
sys.path.insert(0, str(script.parent))
from utils.after_processing_exclusions import read_exclusions
parser = argparse.ArgumentParser(prog=script.name, description="从 Vicon 合格的单机右手试次生成连续训练窗口")
parser.add_argument("--dataset", type=Path, required=True, help="含 single/ 的任务根目录")
parser.add_argument("--trials", nargs="+", type=int, metavar="NNN", help="默认处理全部 holdout/pass")
parser.add_argument("--scoring-run", type=Path, help="指定 Vicon 评分运行目录")
parser.add_argument("--alignment-summary", type=Path, help="使用该对齐清单中的 state，原始 Vicon 打分仍按原始 state 核对")
parser.add_argument("--jobs", type=int, default=1, help="并发验收的 trial 数")
parser.add_argument("--output-dir", type=Path, help="存放新 run_* 目录的父目录")
parser.add_argument("--layout", type=Path, help="FR3/Omega 布局 TOML")
parser.add_argument("--obs-steps", type=int, default=2)
parser.add_argument("--pred-steps", type=int, default=16)
parser.add_argument("--original-speed-ik-only", action="store_true", help="按原始相机曝光时刻重算 IK，仅按 IK 验收")
parser.add_argument("--ik-substeps", choices=(1, 4), type=int, help="每一原速动作的 30 Hz IK 子步数，默认 4；1 用于原速执行诊断")
parser.add_argument("--deployment-config", type=Path, default=Path.home() / "franka_control/franka_umi/config/deployment.yaml")
args = parser.parse_args(sys.argv[2:])
if min(args.obs_steps, args.pred_steps, args.jobs) < 1:
    parser.error("窗口长度和并发数必须为正整数")

if args.ik_substeps and not args.original_speed_ik_only:
    parser.error("--ik-substeps requires --original-speed-ik-only")
substeps = (args.ik_substeps or 4) if args.original_speed_ik_only else 1

def ledger(path):
    with path.open() as stream:
        return {int(row["trial"]): row for row in csv.DictReader(stream)}

def eligible(row):
    return row.get("stage") == "holdout" and row.get("status") == "pass"

def same_score(a, b):
    if not eligible(a) or int(a["calibration_trial"]) != int(b["calibration_trial"]):
        return False
    return (a["sync"] == b["sync"]
            and all(math.isclose(float(a[k]), float(b[k]), abs_tol=1e-10, rel_tol=1e-10)
                    for k in ("offset_s", "corr", "full_frames", "full_p50_mm", "full_p90_mm", "full_p99_mm")))

dataset = args.dataset.resolve(strict=True)
excluded = read_exclusions(dataset)
task = dataset.name
scores = dataset / "single/reconstruction"
current = ledger(scores / "summary.csv")
reconstruction = ledger(scores / "reconstruction.csv")
aligned = ledger(args.alignment_summary) if args.alignment_summary else None
trials = sorted(set(args.trials)) if args.trials else sorted(n for n, r in current.items() if eligible(r))
sim = script.parents[2] / "specialist_sim"
layout = (args.layout or sim / "src/specialist_sim/configs/fr3_omega.toml").resolve(strict=True)
if args.scoring_run:
    candidates = [args.scoring_run.resolve(strict=True)]
else:
    candidates = sorted([*scores.glob("run_*"), *scores.glob("history/run_*")],
                        key=lambda p: p.name, reverse=True)
runs = [(p, ledger(p / "summary.csv"), ledger(p / "reconstruction.csv"))
        for p in candidates if (p / "summary.csv").is_file() and (p / "reconstruction.csv").is_file()]
env = dict(os.environ, ORIGINAL_SPEED_IK_ONLY=str(int(args.original_speed_ik_only)), SIM=str(sim), TASK=task, LAYOUT=str(layout), OBS_STEPS=str(args.obs_steps),
           PRED_STEPS=str(args.pred_steps), FRANKA=os.environ.get("FRANKA", str(Path.home() / "franka_control")),
           RCS_PY=os.environ.get("RCS_PY", str(Path.home() / "miniforge3/envs/rcs/bin/python")))
settings = dict(dataset=str(dataset), source_speed=1.0 if args.original_speed_ik_only else 0.25,
                acceptance="ik_only" if args.original_speed_ik_only else "ik_and_rcs", ik_substeps=substeps)
env["IK_SUBSTEPS"] = str(substeps)
if substeps > 1:
    calibration = json.loads(subprocess.check_output([sim / ".venv/bin/python", "-c",
        "import json, sys, yaml; print(json.dumps(yaml.safe_load(sys.stdin)['hardware']['flange_to_tcp']))"],
        input=args.deployment_config.read_bytes()))
    if len(calibration) != 7 or not all(map(math.isfinite, calibration)) or not math.isclose(math.hypot(*calibration[3:]), 1, abs_tol=1e-7):
        raise ValueError("Invalid fingertip TCP calibration")
    settings["flange_to_tcp_xyz_xyzw"] = calibration
    env["FLANGE_TCP"] = json.dumps(calibration)
out = (args.output_dir or sim / "local/training" / task).resolve()
out.mkdir(parents=True, exist_ok=True)
run = Path(tempfile.mkdtemp(prefix="run_", dir=out))
print(f"输出目录 {run}", flush=True)
shutil.copyfile(layout, run / "layout_snapshot.toml")
(run / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

def process(n, dest):
    if f"{n:03d}" in excluded:
        return dict(status="skipped", reason="后处理标记为数据集排除", windows=0)
    if n not in current:
        raise ValueError("累计评分表缺少该试次")
    if not eligible(current[n]):
        return dict(status="skipped", reason="未满足 holdout/pass", windows=0)
    latest = reconstruction[n]
    state = Path(latest["state_rrd"]).resolve(strict=True)
    for scoring, rows, rec in runs:
        if n not in rows or n not in rec or not same_score(rows[n], current[n]):
            continue
        keys = ("state_rrd", "estimate", "state_start_s", "state_end_s", "state_boundary")
        if (all(rec[n][k] == latest[k] for k in keys)
                and state.stat().st_mtime_ns <= (scoring / "summary.csv").stat().st_mtime_ns):
            break
    else:
        raise ValueError("找不到与现行 state 和累计评分一致的运行，请核对 --scoring-run 或重新评分")
    dest.mkdir()
    source_state = state
    if aligned is not None:
        row = aligned[n]
        directory = args.alignment_summary.resolve(strict=True).parent
        state = Path(row["state_rrd"]).resolve(strict=True)
        if state != directory / source_state.relative_to(dataset / "single/processed"):
            raise ValueError("对齐后的 state 与原始 trial 和 state 版本不匹配")
    meta = dict(trial=n, hand="right", scoring_run=str(scoring), score=rows[n],
                state=str(state), state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),
                window=[float(latest[k]) for k in ("state_start_s", "state_end_s")])
    if aligned is not None:
        meta.update(source_state=str(source_state), alignment_summary=str(args.alignment_summary.resolve()))
    (dest / "input.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (dest / "processing.log").open("w") as log:
        for stage in ("__simulate", "__accept"):
            subprocess.run(["bash", str(script), stage], cwd=dest, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    return json.loads((dest / "training_summary.json").read_text())

def process_trial(n):
    try:
        return process(n, run / f"trial_{n:03d}")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        return dict(status="error", reason=str(exc), windows=0)

errors = 0
with (run / "summary.csv").open("w", newline="") as stream, ThreadPoolExecutor(args.jobs) as pool:
    table = csv.writer(stream)
    table.writerow(["trial", "status", "reason", "start", "stop", "windows"])
    for n, result in zip(trials, pool.map(process_trial, trials)):
        errors += result["status"] == "error"
        table.writerow([f"{n:03d}", result["status"], result["reason"],
                        *(result.get("kept_actions") or ("", "")), result["windows"]])
        stream.flush()
        print(f"{n:03d} {result['status']}  窗口 {result['windows']}  {result['reason'] or ''}", flush=True)
sys.exit(bool(errors))
PY
