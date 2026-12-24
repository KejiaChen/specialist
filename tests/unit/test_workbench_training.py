import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def test_all_presets_default_to_current_frame(tmp_path, monkeypatch):
  from scripts.process_workbench import training_export_settings as settings

  monkeypatch.setattr(settings, "PRESET_DIR", tmp_path)
  for name in settings.PRESETS:
    assert settings.preset_defaults(name)["history_steps"] == 1
  assert settings.history_steps({}) == 1


def test_observation_history_migrates_and_validates(tmp_path, monkeypatch):
  from scripts.process_workbench import training_export_settings as settings

  monkeypatch.setattr(settings, "PRESET_DIR", tmp_path)
  name = "openpi · 末端相对 H50"
  old = dict(settings.builtin_recipe(name), width=224, height=224, states=[])
  old.pop("history_steps")
  (tmp_path / f"{name}.json").write_text(json.dumps(old))
  recipe = settings.preset_defaults(name)
  assert recipe == dict(old, history_steps=1)
  assert settings.dataset_name(recipe) == settings.dataset_name(old)
  assert "_hist1_" in settings.dataset_name(recipe)
  for bad in (0, -1, True, 1.5, "2"):
    with pytest.raises(ValueError, match="观测历史"):
      settings.validate_recipe(dict(recipe, history_steps=bad))
  recipe["history_steps"] = 2
  settings.save_preset_defaults(recipe)
  assert settings.preset_defaults(name) == recipe
  assert "_hist1_" not in settings.dataset_name(recipe)


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_observation_history_window_boundaries(steps):
  from scripts.process_workbench.training_export_settings import builtin_recipe
  from scripts.process_workbench.workbench_training import labels, segment_counts

  recipe = dict(builtin_recipe("openpi · 末端相对 H50"), history_steps=steps, horizon=3)
  assert segment_counts(3 + steps - 1, recipe) == (0, 0)
  assert segment_counts(3 + steps, recipe) == (steps, 1)
  assert segment_counts(9, recipe) == (6, 7 - steps)
  assert segment_counts(9, dict(recipe, preset="DECO · 逐帧 TCP")) == (9, 7 - steps)
  t = np.arange(9) / 30
  xyz = np.column_stack((t, t * 2, t * 3))
  rot = np.tile(np.eye(3), (len(t), 1, 1))
  hist, chunk = labels(t, xyz, rot, t, None, recipe, None)
  assert hist.shape == (6, steps, 10)
  for i in range(steps - 1, len(chunk)):
    past = slice(i - steps + 1, i + 1)
    np.testing.assert_allclose(hist[i, :, 9], t[past])
    np.testing.assert_allclose(hist[i, :, :3], xyz[past] - xyz[i])
    np.testing.assert_allclose(chunk[i, :, 9], t[i + 1 : i + 4])
  rgb, actions = labels(t, xyz, rot, t, None, dict(recipe, states=[]), None)
  assert rgb is None
  np.testing.assert_array_equal(actions, chunk)


def test_save_defaults_updates_only_the_selected_recipe(tmp_path, monkeypatch):
  from scripts.process_workbench import training_export_settings as settings

  monkeypatch.setattr(settings, "PRESET_DIR", tmp_path / "presets")
  name = "openpi · 末端相对 H50"
  other = "openpi · 末端相对 H16"
  recipe = dict(
    settings.preset_defaults(name),
    width=224,
    height=160,
    states=[],
    horizon=12,
    action="tool_delta",
  )
  settings.save_preset_defaults(recipe)
  assert settings.preset_defaults(name) == recipe
  assert settings.preset_defaults(other) == settings.builtin_recipe(other)
  with pytest.raises(ValueError, match="偶数"):
    settings.save_preset_defaults(dict(recipe, width=101))
  assert settings.preset_defaults(name) == recipe


def test_export_names_follow_actual_settings_and_preserve_existing_paths(tmp_path):
  from scripts.process_workbench.training_export_settings import (
    dataset_name,
    export_layout,
  )

  recipe = dict(
    preset="openpi · 末端相对 H50",
    action="ee_relative",
    states=["ee_relative", "opening"],
    horizon=50,
    history_steps=2,
    width=224,
    height=224,
  )
  name = "openpi_obs_ee_relative_act_ee_relative_h50_224x224"
  assert export_layout(tmp_path, [recipe]) == (tmp_path / name, [name])
  assert "_obs_ee_relative_no_opening_" in dataset_name(
    dict(recipe, states=["ee_relative"])
  )
  assert "_obs_opening_act_" in dataset_name(dict(recipe, states=["opening"]))
  (tmp_path / name).mkdir()
  (tmp_path / (name + "_v2")).symlink_to(tmp_path / "missing")
  assert export_layout(tmp_path, [recipe])[0] == tmp_path / (name + "_v3")
  second = dict(recipe, preset="DECO · 自定义窗口", action="tool_delta", states=[])
  bundle, names = export_layout(tmp_path, [recipe, second, second])
  assert bundle.name == name + "_plus_2"
  assert names == [
    name,
    "deco_obs_rgb_act_delta_ee_h50_224x224",
    dataset_name(second) + "_v2",
  ]
  assert "_act_base_ee_" in dataset_name(dict(second, action="base_delta"))
  assert "_act_joint_velocity_" in dataset_name(dict(second, action="joint_velocity"))
  assert dataset_name(dict(recipe, preset="自定义窗口")) == name


@pytest.mark.parametrize(
  "action", ["base_delta", "tool_delta", "joint_velocity", "ee_relative"]
)
def test_action_chunk_recovers_future_targets(action):
  from scripts.process_workbench.workbench_training import labels

  times = np.array([0.0, 0.033, 0.064, 0.10, 0.131, 0.164])
  pos = np.column_stack((times**2, times, -times))
  rotations = Rotation.from_euler("xz", np.column_stack((2 * times, times + 0.7)))
  opening = np.linspace(0, 1, len(times))
  rates = np.arange(1, 8)
  joints = times[:, None] * rates
  base = np.eye(4)
  base[:3, :3] = Rotation.from_euler("y", 1.2).as_matrix()
  rec = dict(action=action, states=[], horizon=3, history_steps=2)
  hist, chunks = labels(times, pos, rotations.as_matrix(), opening, joints, rec, base)
  assert hist is None
  start = 2
  p, rot = pos[start].copy(), rotations[start]
  for k, step in enumerate(chunks[start], start + 1):
    assert step[-1] == pytest.approx(opening[k])
    if action == "joint_velocity":
      np.testing.assert_allclose(step[:-1], rates)
    elif action == "ee_relative":
      np.testing.assert_allclose(
        pos[start] + rotations[start].apply(step[:3]), pos[k], atol=1e-7
      )
      target = (rotations[start].inv() * rotations[k]).as_matrix()[:2].ravel()
      np.testing.assert_allclose(step[3:9], target, atol=1e-7)
    else:
      dr = Rotation.from_rotvec(step[3:6])
      if action == "base_delta":
        world_to_base = Rotation.from_matrix(base[:3, :3])
        p += world_to_base.inv().apply(step[:3])
        rot = world_to_base.inv() * dr * world_to_base * rot
      else:
        p += rot.apply(step[:3])
        rot = rot * dr
      np.testing.assert_allclose(p, pos[k], atol=1e-7)
      np.testing.assert_allclose(rot.as_matrix(), rotations[k].as_matrix(), atol=1e-7)
  rec.update(states=["ee_pose", "joint_position", "opening"], action="joint_absolute")
  hist, chunks = labels(times, pos, rotations.as_matrix(), opening, joints, rec, base)
  np.testing.assert_allclose(hist[start, :, :3], pos[start - 1 : start + 1])
  np.testing.assert_allclose(hist[start, :, 9:16], joints[start - 1 : start + 1])
  np.testing.assert_allclose(hist[start, :, -1], opening[start - 1 : start + 1])
  np.testing.assert_allclose(chunks[start, :, :7], joints[start + 1 :])


def test_workbench_rejects_only_old_audio_cutoff(tmp_path):
  from scripts.process_workbench.training_export_settings import batch_rows

  rows = [dict(trial="001", excluded=False, recording="one.csv")]
  state = dict(build=str(tmp_path), rows=rows)
  for folder in ("audio_state", "audio_state_end", "trial_001"):
    rrd = tmp_path / folder / "state_s8_r100/session.rrd"
    rrd.parent.mkdir(parents=True)
    rrd.touch()
    (tmp_path / "reconstruction.csv").write_text(
      f"trial,state_status,state_rrd\n001,built,{rrd}\n"
    )
    if folder == "audio_state":
      with pytest.raises(ValueError, match="X3 重建"):
        batch_rows(tmp_path, state)
    else:
      kept, skipped = batch_rows(tmp_path, state)
      assert list(kept) == ["001"] and not skipped


def test_export_uses_current_mapping_and_both_exclusions(tmp_path):
  from scripts.process_workbench.training_export_settings import (
    batch_rows,
    split_trials,
  )

  (tmp_path / "excluded_recordings.csv").write_text(
    "recording,recording_date,recording_no\ncapture_091.csv,20261213,091\n"
  )
  (tmp_path / "excluded_trials_after_processing.csv").write_text("trial\n002\n")
  rrd = tmp_path / "state.rrd"
  rrd.touch()
  (tmp_path / "reconstruction.csv").write_text(
    "trial,state_status,state_rrd\n"
    + "".join(f"{n},built,{rrd}\n" for n in ["001", "002", "003", "009"])
    + f"004,failed,{rrd}\n"
  )
  rows = [
    dict(trial=f"{k:03}", excluded=False, recording=f"capture_{k + 90:03}.csv")
    for k in range(1, 6)
  ]
  kept, skipped = batch_rows(tmp_path, dict(build=str(tmp_path), rows=rows))
  assert list(kept) == ["003"]
  assert skipped == {
    "001": "采集排除",
    "002": "后处理排除",
    "004": "缺少有效 state",
    "005": "缺少有效 state",
  }
  opts = dict(task="box", validation_percent=10, split_file="")
  assert split_trials(kept, opts) == {"003": "train"}
  trial_ids = ["003", "004", "005"]
  parts = split_trials(trial_ids, opts)
  assert parts == split_trials(reversed(trial_ids), opts)
  assert list(parts.values()).count("val") == 1
  file = tmp_path / "episodes.jsonl"
  file.write_text(json.dumps({"trial": "003", "split": "val"}))
  assert split_trials(kept, dict(opts, split_file=str(file))) == {"003": "val"}


def test_optional_pair_filter_precedes_split_and_ignores_scores(tmp_path):
  from scripts.process_workbench.training_export_settings import batch_rows

  ids = ["001", "002", "003", "004", "005"]
  (tmp_path / "state.rrd").touch()
  (tmp_path / "reconstruction.csv").write_text(
    "trial,state_status,state_rrd\n"
    + "".join(f"{n},built,{tmp_path}/state.rrd\n" for n in ids)
  )
  state = dict(
    build=str(tmp_path),
    rows=[dict(trial=n, excluded=False, recording=f"{n}.csv") for n in ids],
    pairs={
      n: dict(status=status)
      for n, status in zip(
        ids[:4], ("pass", "review", "error", "needs_estimate"), strict=True
      )
    },
    result={"001": {"status": "scale_rejected"}},
  )
  assert list(batch_rows(tmp_path, state)[0]) == ids
  with pytest.raises(ValueError, match="时间配对"):
    batch_rows(tmp_path, state, vicon_only=True)
  state["pair_ready"] = True
  kept, skipped = batch_rows(tmp_path, state, vicon_only=True)
  assert list(kept) == ["001"]
  assert skipped == dict.fromkeys(ids[1:], "Vicon 时间配对未通过")
  assert list(batch_rows(tmp_path, state)[0]) == ids
