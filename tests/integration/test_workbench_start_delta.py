"""Start times on the aligned X3 and Vicon clocks."""

import pytest

pytest.importorskip("tkinter")
from scripts.process_workbench import specialist_workbench as ui


def test_online_start_delta_uses_state_window_and_final_clock():
  pair = dict(status="pass", offset_s="-2.121907033", correction_ms=180, online_key="a")
  build = dict(state_start_s="2.3", online_key="a")
  assert ui.online_start_delta(pair, build) == "+178.1"
  assert ui.online_start_delta(dict(pair, offset_s="-2.35"), build) == "-50.0"
  assert (
    ui.online_start_delta(dict(pair, offset_s=0), dict(build, state_start_s=0))
    == "+0.0"
  )
  for change in (dict(status="review"), dict(online_key="old"), dict(offset_s="nan")):
    assert ui.online_start_delta(dict(pair, **change), build) == "—"
  assert ui.online_start_delta(pair, dict(online_key="a")) == "—"


def test_online_start_delta_visible_for_rejected_trial(tmp_path, monkeypatch):
  try:
    root = ui.tk.Tk()
  except ui.tk.TclError:
    pytest.skip("Tk requires a display")
  monkeypatch.setattr(ui, "PREFS", tmp_path / "prefs.json")
  try:
    app = ui.Workbench(root)
    app.cfg = dict(online=True, boundary="audio")
    app.state = dict(
      rows=[dict(trial="004", x3_front="x3", recording="", excluded=False)],
      pairs={
        "004": dict(status="pass", offset_s="-1.75", corr="0.99", correction_ms=0)
      },
      build_rows={"004": dict(state_start_s="2.0", state_rrd="state.rrd")},
      result={"004": dict(status="scale_rejected", rejected_scale="1.058")},
    )
    app.issues.set(True)
    for view in (ui.ACCURACY, ui.PAIRING):
      app.view.set(view)
      app.render_table()
      assert "start_delta" in app.table["displaycolumns"]
      assert app.table.set("004", "start_delta") == "+250.0"
      assert app.table.set("004", "corr") == "0.99"
      app.table.selection_set("004")
      app.details()
      assert "起始差 +250.0 ms" in app.detail.cget("text")
      assert "速度校正 +0.0 ms" in app.detail.cget("text")
    assert app.table.set("004", "offset") == "-1.75"
    app.cfg["online"] = False
    app.state["pairs"]["004"].update(audio_offset_s="0.1", start_onset_s="1.85")
    app.render_table()
    assert "start_delta" not in app.table["displaycolumns"]
    assert app.table.heading("offset", "text") == "起音偏移 / s"
    assert app.table.set("004", "offset") == "+0.10000"
  finally:
    root.destroy()
