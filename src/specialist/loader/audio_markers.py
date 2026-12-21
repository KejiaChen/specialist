"""Print X3 marker candidates in seconds from the start of the decoded audio."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 8000
FRAME = 160  # 20 ms, giving FFT bins spaced 50 Hz apart.
START_HZ = 1000
END_HIGH_HZ = 1600
END_LOW_HZ = 1200
FREQUENCIES = (START_HZ, END_HIGH_HZ, END_LOW_HZ)


class Marker(TypedDict):
  type: Literal["start", "end"]
  time_s: float
  onset_s: float


@dataclass(frozen=True)
class AudioTiming:
  """Cue onsets and the original state window (both trailing edges) on one clock."""

  start_onset_s: float
  window: tuple[float, float]
  end_onset_s: float

  @property
  def pairing_window(self) -> tuple[float, float]:
    """Only match motion after the start cue and before the end cue."""
    start = self.window[0]
    if self.end_onset_s <= start:
      raise ValueError("开始音播完到结束音响起之间没有可配对的时间段")
    return start, self.end_onset_s

  def shifted(self, shift: float) -> "AudioTiming":
    start, end = self.window
    return AudioTiming(
      self.start_onset_s + shift, (start + shift, end + shift), self.end_onset_s + shift
    )


def detect_activity(path: str | Path, ffmpeg: str = "ffmpeg") -> npt.NDArray[np.bool_]:
  command = [
    ffmpeg,
    "-nostdin",
    "-v",
    "error",
    "-i",
    path,
    "-map",
    "0:a:0",
    "-ac",
    "1",
    "-ar",
    str(SAMPLE_RATE),
    "-f",
    "s16le",
    "pipe:1",
  ]
  window = np.hanning(FRAME)
  chunks = []
  with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
    assert process.stdout is not None
    while raw := process.stdout.read(FRAME * 2 * 500):
      samples = np.frombuffer(raw, dtype="<i2")
      frames = len(samples) // FRAME
      if not frames:
        break
      data = samples[: frames * FRAME].reshape(frames, FRAME)
      power = np.abs(np.fft.rfft(data * window, axis=1)) ** 2
      flags = []
      for freq in FREQUENCIES:
        k = freq * FRAME // SAMPLE_RATE
        peak = power[:, k]
        nearby = power[:, [k - 5, k - 4, k - 3, k - 2, k + 2, k + 3, k + 4, k + 5]]
        floor = np.maximum(np.median(nearby, axis=1), FRAME)
        centered = peak > 1.4 * np.maximum(power[:, k - 1], power[:, k + 1])
        flags.append(np.where(centered & (peak > 10 * floor), peak, 0.0))
      chunks.append(np.column_stack(flags))
    if process.wait():
      raise ValueError("FFmpeg could not decode the audio stream.")
  if not chunks:
    raise ValueError("Empty audio stream.")
  tone_power = np.concatenate(chunks)
  # A quiet reverberant tail can still dominate its frequency bin. Use a
  # local reference so changes in playback volume between markers are fine.
  padded = np.pad(tone_power, ((10, 10), (0, 0)), mode="edge")
  neighborhoods = np.lib.stride_tricks.sliding_window_view(padded, 21, axis=0)
  active: npt.NDArray[np.bool_] = tone_power > neighborhoods.max(axis=-1) * 0.063
  return active  # 12 dB below local peak


def short_pulses(
  active: npt.NDArray[np.bool_], frequency: int, pulse_frames: range, max_dropout: int
) -> list[tuple[int, int, int]]:
  # Bridge a single noisy frame inside a tone.
  active = active.copy()
  active[1:-1] |= active[:-2] & active[2:]
  if max_dropout == 2:
    # The longer pulse can also tolerate a 40 ms dropout inside the tone.
    bounded = active[:-3] & active[3:]
    active[1:-2] |= bounded
    active[2:-1] |= bounded
  edges = np.flatnonzero(np.diff(active.astype(int), prepend=0, append=0))
  return [
    (int(start), int(end), frequency)
    for start, end in edges.reshape(-1, 2)
    if end - start in pulse_frames
  ]


def _wav_marker_frames(
  activity: npt.NDArray[np.bool_], first: int, second: int
) -> list[int]:
  """Fit the 950 ms playback rhythm to partially audible pulses, on the 20 ms grid."""
  # The WAV has 350 ms of tone, 250 ms of silence, then 350 ms of tone.
  # Use the 17 full frames in each pulse. Their onsets are 30 frames apart.
  width = 47
  if len(activity) < width:
    return []
  windows = np.lib.stride_tricks.sliding_window_view(activity, width, axis=0)
  first_hits = windows[:, first, :17].sum(axis=1)
  second_hits = windows[:, second, 30:].sum(axis=1)
  gap_hits = (windows[:, first, 17:30] | windows[:, second, 17:30]).sum(axis=1)
  # Require evidence in both pulses, two thirds of their combined duration,
  # and a mostly quiet gap. Either pulse can be the quieter one.
  hits = first_hits + second_hits
  offsets = np.flatnonzero(
    (first_hits >= 6) & (second_hits >= 6) & (hits >= 23) & (gap_hits <= 6)
  )
  if not len(offsets):
    return []
  score = hits - gap_hits
  boundaries = []
  # Nearby shifts describe the same playback. Separate playbacks stay distinct.
  for group in np.split(offsets, np.flatnonzero(np.diff(offsets) > 5) + 1):
    best = group[score[group] == score[group].max()]
    onset = int(best[len(best) // 2])
    boundaries.append(onset)
  return boundaries


def find_markers(activity: npt.NDArray[np.bool_]) -> list[Marker]:
  """Use the trailing edge of the second pulse for both task boundaries."""
  markers: list[Marker] = []
  # Match fallback detections against the same edges as before. Echoes can
  # move the end of the second tone without changing the onset of the first.
  measured: dict[str, list[int]] = {"start": [], "end": []}
  # Pulse and gap lengths in 20 ms frames, for the 0.55 s and 0.95 s markers.
  profiles = [(range(7, 14), range(5, 11), 1), (range(14, 22), range(9, 17), 2)]
  for pulse_frames, gap_frames, max_dropout in profiles:
    pulses = {
      hz: short_pulses(activity[:, i], hz, pulse_frames, max_dropout)
      for i, hz in enumerate(FREQUENCIES)
    }
    for kind, first_hz, second_hz in (
      ("start", START_HZ, START_HZ),
      ("end", END_HIGH_HZ, END_LOW_HZ),
    ):
      candidates = pulses[first_hz]
      if first_hz != second_hz:
        candidates = sorted(candidates + pulses[second_hz])
      for first, second in zip(candidates, candidates[1:], strict=False):
        start1, end1, hz1 = first
        start2, end2, hz2 = second
        if (hz1, hz2) == (first_hz, second_hz) and (start2 - end1) in gap_frames:
          measured[kind].append(end2 if kind == "start" else start1)
          markers.append(
            {
              "type": "start" if kind == "start" else "end",
              "time_s": end2 * FRAME / SAMPLE_RATE,
              "onset_s": start1 * FRAME / SAMPLE_RATE,
            }
          )
  # Keep directly measured edges for clean pulses. The WAV rhythm also recovers
  # markers whose edges were extended by echoes or fragmented by short dropouts.
  bridged = activity.copy()
  bridged[1:-1] |= activity[:-2] & activity[2:]
  for first_band, second_band in ((0, 0), (1, 2)):
    wav_kind: Literal["start", "end"] = "start" if first_band == second_band else "end"
    for onset in _wav_marker_frames(bridged, first_band, second_band):
      edge = onset + 47 if wav_kind == "start" else onset
      if not any(abs(frame - edge) <= 8 for frame in measured[wav_kind]):
        # Preserve the original start alignment. When the end pulse is
        # fragmented, use the full WAV duration from its fitted onset.
        boundary_s = edge * FRAME / SAMPLE_RATE
        if wav_kind == "end":
          boundary_s += 0.95
        markers.append(
          {
            "type": wav_kind,
            "time_s": boundary_s,
            "onset_s": onset * FRAME / SAMPLE_RATE,
          }
        )
  return sorted(markers, key=lambda marker: marker["time_s"])


def video_markers(source: Path) -> list[Marker]:
  """All detected boundaries, in seconds relative to the first video frame."""
  import av

  from specialist.loader.audio_sync import resolve_ffmpeg

  with av.open(str(source)) as media:
    if not media.streams.audio or not media.streams.video:
      raise ValueError(f"{source}: 需要带音轨的原始录像")
    audio, video = media.streams.audio[0], media.streams.video[0]
    if (
      audio.start_time is None
      or audio.time_base is None
      or video.start_time is None
      or video.time_base is None
    ):
      raise ValueError(f"{source}: 缺少音视频时间戳")
    offset = float(
      audio.start_time * audio.time_base - video.start_time * video.time_base
    )
  markers = find_markers(detect_activity(source, resolve_ffmpeg()))
  for marker in markers:
    marker["time_s"] += offset
    marker["onset_s"] += offset
  return markers


def video_marker_timing(source: Path) -> AudioTiming:
  """One unambiguous marker pair on the video clock."""
  from specialist.loader.source_cache import cached_read

  # Cache on the video clock so each base still applies its own clock shift.
  version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  markers = json.loads(
    cached_read(source, "audio-" + version, lambda: json.dumps(video_markers(source)))
  )
  if [m["type"] for m in markers] != ["start", "end"]:
    raise ValueError(
      f"{source}: 需要唯一一组先开始后结束的音频标记，检测结果 {markers}"
    )
  start, end = (m["time_s"] for m in markers)
  if end <= start:
    raise ValueError(f"{source}: 音频标记窗口为空")
  return AudioTiming(markers[0]["onset_s"], (start, end), markers[1]["onset_s"])


def video_marker_window(source: Path) -> tuple[float, float]:
  return video_marker_timing(source).window


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "recording", help="Video or audio file containing the recorded markers"
  )
  args = parser.parse_args()
  try:
    print(json.dumps(find_markers(detect_activity(args.recording)), indent=2))
  except (OSError, ValueError) as exc:
    parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
  main()
