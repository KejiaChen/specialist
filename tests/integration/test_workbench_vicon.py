import pytest

pytest.importorskip("tkinter")
from scripts.process_workbench import specialist_workbench as ui


def test_comparison_button_uses_selected_score_run(tmp_path, monkeypatch):
  try:
    root = ui.tk.Tk()
  except ui.tk.TclError:
    pytest.skip("Tk requires a display")
  monkeypatch.setattr(ui, "PREFS", tmp_path / "prefs.json")
  try:
    app = ui.Workbench(root)
    results = {
      "001": dict(status="pass"),
      "002": dict(status="scale_rejected"),
      "003": dict(status="pairing_review"),
    }
    app.state = dict(
      score=str(tmp_path),
      result=results,
      rows=[
        dict(trial=n, x3_front="x3", recording="", excluded=False) for n in results
      ],
    )
    app.view.set(ui.ACCURACY)
    app.render_table()
    calls = []
    monkeypatch.setattr(app, "launch_viewer", lambda *args: calls.append(args))
    for ids in [(), ("001",), ("002",), ("003",), ("001", "002")]:
      app.table.selection_set(ids)
      app.details()
      app.comparison.invoke()
    assert [c[1] for c in calls] == ["001", "002"]
    assert calls[1][2][-2:] == [str(tmp_path), "002"]
    assert app.comparison.winfo_manager() == "pack"
    app.view.set(ui.OVERVIEW)
    app.render_table()
    assert not app.comparison.winfo_manager()
  finally:
    root.destroy()
