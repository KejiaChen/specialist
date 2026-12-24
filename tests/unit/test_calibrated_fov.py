import numpy as np
import pytest
from scripts.process_workbench import fov, recipe_yaml
from scripts.process_workbench.image_config import ImageSpec
from specialist_camera.mei import MeiParams


@pytest.fixture
def camera():
  return fov.Camera(
    "capture",
    720,
    "rear",
    MeiParams(
      560.927419,
      560.799194,
      362.32621,
      361.72379,
      0.38965765,
      1.36954319,
      -4.25047779,
      -0.00390802,
      -0.00160158,
      1.94817,
    ),
  )


def test_geometry(camera):
  default = ImageSpec()
  crop = fov.plan(camera, default)
  assert (crop.width, crop.height) == (460, 460)
  assert crop.actual_deg == pytest.approx(130, abs=fov.ANGLE_TOLERANCE)
  assert fov.plan(camera, ImageSpec(output_size=[448, 448])) == crop
  moved = fov.plan(camera, ImageSpec(offset_x=0.025))
  assert moved.x + moved.width / 2 == pytest.approx(camera.params.cx + 18, abs=0.51)
  assert fov.plan(camera, ImageSpec(fov_deg=120)).width < crop.width
  for spec in (
    ImageSpec(fov_deg=150),
    ImageSpec(offset_y=0.15),
  ):
    with pytest.raises(ValueError, match="capture"):
      fov.plan(camera, spec)
  # Rounding to the same safe integer ROI does not introduce a black corner.
  assert fov.plan(camera, ImageSpec(fov_deg=crop.max_deg + 0.001)) == fov.plan(
    camera, ImageSpec(fov_deg=crop.max_deg)
  )
  with pytest.raises(ValueError):
    fov.process(np.zeros((360, 360, 3), np.uint8), camera, default)
  image = np.zeros((720, 720, 3), np.uint8)
  assert fov.process(image, camera, default).shape == tuple(default.shape)
  assert fov.process(image, camera, ImageSpec(output_size=[448, 224])).shape == (
    224,
    448,
    3,
  )


def test_effective_yaml(tmp_path):
  src = tmp_path / "test.yaml"
  cfg = "observation:\n  state: [opening, ee_pose]\ntrajectory:\n  fps: 15\n  chunk_size: 25\n"
  src.write_text(cfg)
  r = recipe_yaml.load(src, {"fov_deg": 120})
  assert r["states"] == ["opening", "ee_pose"] and r["horizon"] == 25
  dest = tmp_path / "out.yaml"
  recipe_yaml.save(dest, r)
  assert recipe_yaml.load(dest) == r and src.read_text() == cfg
  for bad in (
    "image: {fov: 120}",
    "image: {offset_x: .nan}",
    "image: {output_size: [359, 360]}",
    "observation: {state: [opening, opening]}",
    "trajectory: {fps: 12}",
  ):
    src.write_text(bad)
    with pytest.raises(ValueError):
      recipe_yaml.load(src)


def test_size_only_from_output_size(tmp_path):
  from scripts.process_workbench import training_export_settings as settings
  from scripts.process_workbench.image_config import OPENPI_INPUT_SIZE

  recipe = recipe_yaml.load()
  assert (recipe["width"], recipe["height"]) == OPENPI_INPUT_SIZE
  assert not settings.size_notice(recipe)
  assert "deco" not in recipe_yaml.document(recipe)
  old = tmp_path / "v1.yaml"
  old.write_text("image: {output_size: [360, 360]}\ndeco: {input_size: [224, 224]}\n")
  recipe = recipe_yaml.load(old, {"width": 448, "height": 320})
  assert settings.size_notice(recipe)
  assert recipe_yaml.document(recipe)["image"]["output_size"] == [448, 320]
  assert "model_width" not in recipe and "model_height" not in recipe
  assert "deco" not in recipe_yaml.document(recipe)
  old.write_text("deco: {unknown: 123}\n")
  with pytest.raises(ValueError):
    recipe_yaml.load(old)


def test_old_deco_preset(tmp_path, monkeypatch):
  import json

  from scripts.process_workbench import training_export_settings as settings

  monkeypatch.setattr(settings, "PRESET_DIR", tmp_path)
  name = "DECO · 自定义窗口"
  r = dict(settings.builtin_recipe(name), width=360, height=256)
  saved = dict(r, model_width=224, model_height=224)
  (tmp_path / (name + ".json")).write_text(json.dumps(saved))
  assert settings.preset_defaults(name) == r
  assert not settings.size_notice(r)


def test_black_corner_consent(camera, tmp_path):
  from scripts.process_workbench import training_export_settings as settings

  accepted = ImageSpec(fov_deg=150, allow_black_corners=True)
  roi = fov.plan(camera, accepted)
  assert roi.black_corners and roi.actual_deg == pytest.approx(
    150, abs=fov.ANGLE_TOLERANCE
  )
  assert roi.max_deg < roi.actual_deg
  assert not fov.plan(camera, ImageSpec()).black_corners
  with pytest.raises(ValueError, match="确认黑角"):
    fov.plan(camera, ImageSpec(fov_deg=150))
  with pytest.raises(ValueError, match="原图范围"):
    fov.plan(camera, ImageSpec(fov_deg=150, offset_x=0.35, allow_black_corners=True))
  assert ImageSpec.from_config(accepted.config()) == accepted
  legacy = accepted.config()
  del legacy["allow_black_corners"]
  assert not ImageSpec.from_config(legacy).allow_black_corners
  del legacy["offset_x"]
  with pytest.raises(ValueError):
    ImageSpec.from_config(legacy)
  with pytest.raises(ValueError):
    ImageSpec(allow_black_corners="false")
  path = tmp_path / "dataset.yaml"
  r = dict(recipe_yaml.load(), fov_deg=150, allow_black_corners=True)
  assert recipe_yaml.document(r)["image"] == accepted.config()
  recipe_yaml.save(path, r)
  assert not settings.image_spec(recipe_yaml.load(path)).allow_black_corners


def test_interactive_corners(camera, monkeypatch):
  import hashlib
  import io
  import json
  from dataclasses import asdict

  from scripts.process_workbench import meta_export
  from scripts.process_workbench.image_config import VERSION, WRIST

  data = asdict(camera)
  key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
  ref = dict(key=key, state_rrd_digest="trial")
  profiles = dict(version=VERSION, devices={key: data}, trials={"a": ref})
  info = dict(camera_profiles=profiles, features={WRIST: dict(shape=[camera.size] * 2)})
  episode = dict(trial="a", state_rrd_digest="trial")
  source = (info, [episode, episode])
  safe = recipe_yaml.load()
  risky = dict(safe, fov_deg=150)
  warnings = meta_export.corner_warnings(source, [safe, risky])
  assert list(warnings) == [1] and "1/1" in warnings[1]
  stdin = io.StringIO("y\n")
  monkeypatch.setattr("sys.stdin", stdin)
  with pytest.raises(ValueError, match="非交互"):
    meta_export.confirm_corners(source, [risky], False)
  monkeypatch.setattr(stdin, "isatty", lambda: True)
  chosen = risky.copy()
  meta_export.confirm_corners(source, [safe, chosen], False)
  assert chosen["allow_black_corners"] and not safe.get("allow_black_corners")
  with pytest.raises(ValueError, match="取消"):
    meta_export.confirm_corners(source, [risky], False)
  stdin = io.StringIO("invalid\n130\n")
  monkeypatch.setattr(stdin, "isatty", lambda: True)
  monkeypatch.setattr("sys.stdin", stdin)
  meta_export.confirm_corners(source, [risky], False)
  assert risky == safe
  episode["state_rrd_digest"] = "mismatch"
  with pytest.raises(ValueError, match="不匹配"):
    meta_export.confirm_corners(source, [risky], True)
