import numpy as np
import pytest

from specialist.loader.audio_markers import find_markers


def test_recovers_two_playbacks_with_fragmented_first_end_tone():
  activity = np.zeros((240, 3), dtype=bool)
  for onset in (20, 130):
    activity[onset : onset + 5, 1] = True
    activity[onset + 11 : onset + 17, 1] = True
    activity[onset + 30 : onset + 48, 2] = True
  markers = find_markers(activity)
  assert [m["type"] for m in markers] == ["end", "end"]
  assert [m["onset_s"] for m in markers] == pytest.approx([0.40, 2.60], abs=0.04)
  assert [m["time_s"] for m in markers] == pytest.approx([1.35, 3.55], abs=0.04)


@pytest.mark.parametrize("pulse, gap", [(10, 8), (17, 13), (19, 11)])
def test_each_boundary_uses_measured_second_pulse_end(pulse, gap):
  activity = np.zeros((180, 3), dtype=bool)
  for onset, first, second in [(10, 0, 0), (100, 1, 2)]:
    activity[onset : onset + pulse, first] = True
    last = onset + pulse + gap
    activity[last : last + pulse, second] = True
  markers = find_markers(activity)
  assert [m["type"] for m in markers] == ["start", "end"]
  assert [m["onset_s"] for m in markers] == pytest.approx([0.2, 2.0])
  assert [m["time_s"] for m in markers] == pytest.approx(
    [(onset + 2 * pulse + gap) * 0.02 for onset in (10, 100)]
  )


def test_fragmented_start_preserves_fitted_first_pulse_onset():
  activity = np.zeros((100, 3), dtype=bool)
  activity[20:25, 0] = True
  activity[31:37, 0] = True
  activity[50:67, 0] = True
  (start,) = find_markers(activity)
  assert start["type"] == "start"
  assert start["onset_s"] == pytest.approx(0.4)
  assert start["time_s"] == pytest.approx(1.34)


@pytest.mark.parametrize("second_onset,second_band", [(30, None), (80, 2), (50, 0)])
def test_isolated_mistimed_or_wrong_frequency_tones(second_onset, second_band):
  activity = np.zeros((140, 3), dtype=bool)
  activity[20:37, 1] = True
  if second_band is not None:
    activity[second_onset : second_onset + 17, second_band] = True
  assert find_markers(activity) == []
