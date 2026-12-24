from scripts.reconstruction_reports import publish_reports, read_table


def test_reconstruction_ledgers_keep_other_trials_and_replace_failed_scores(tmp_path):
  first = tmp_path / "run_first"
  first.mkdir()
  (first / "reconstruction.csv").write_text(
    "trial,reconstruction\n001,built\n002,built\n"
  )
  (first / "summary.csv").write_text(
    "trial,status,full_p50_mm\n001,pass,2\n002,pass,3\n"
  )
  publish_reports(first, tmp_path)

  second = tmp_path / "run_second"
  second.mkdir()
  (second / "reconstruction.csv").write_text(
    "trial,reconstruction\n002,reused\n003,built\n"
  )
  (second / "summary.csv").write_text(
    "trial,status,full_p50_mm\n002,scale_rejected,\n003,pass,4\n"
  )
  publish_reports(second, tmp_path)

  build = tmp_path / "run_build"
  build.mkdir()
  (build / "reconstruction.csv").write_text(
    "trial,reconstruction\n003,reused\n004,built\n"
  )
  publish_reports(build, tmp_path)
  publish_reports(build, tmp_path)

  scores = read_table(tmp_path / "summary.csv")[1]
  builds = read_table(tmp_path / "reconstruction.csv")[1]
  assert list(scores) == list(builds) == ["001", "002", "003", "004"]
  assert [row["status"] for row in scores.values()] == [
    "pass",
    "scale_rejected",
    "pass",
    "not_scored",
  ]
  assert [row["full_p50_mm"] for row in scores.values()] == ["2", "", "4", ""]
  assert builds["002"]["reconstruction"] == "reused"
  assert list(read_table(second / "summary.csv")[1]) == ["002", "003"]
  assert not (build / "summary.csv").exists()
  assert (tmp_path / "latest").resolve() == build
