#!/usr/bin/env bash
set -euo pipefail

# 参数与输出目录
usage() {
  cat <<'EOF'
用法：pair_x3_vicon.sh --dataset 数据集目录 --trials 048 049 ...
  --anchor-ids 0,1             线速度轨迹的锚点 ID，第一个为参考锚点
  --anchor-size 0.100          线速度轨迹的锚点边长（米）
  --min-overlap-fraction 0.75  最低重叠比例（0 到 1）
  --state-boundary audio|hold-tap  音频配对从开始音播完到结束音响起前，默认 hold-tap 使用全段
  --output-dir 目录            默认：数据集/single/pairing
输入为已归档的 single/raw/x3/trial_YYMMDD_NNN/ 和 single/raw/vicon/*_YYMMDD_NNN.csv。
时间配对使用 X3 重建轨迹与 Vicon 刚体的线速度，缺少轨迹时记为 needs_estimate。
以开始音起点（非音频模式用会话起点）为零点，从 −2 s 到 +2 s 每 20 ms 搜索一次。
输出目录的 summary.csv 按试次更新；每次运行的参数和日志在 run_*/。
EOF
}
die() { echo "$*" >&2; exit 1; }
scripts=$(cd -- "$(dirname -- "$0")" && pwd -P)
specialist=$(dirname -- "$scripts")
py="$specialist/.venv/bin/python"
export PATH="$specialist/tools/ffmpeg/bin:$PATH"
dataset= output= anchor_ids= anchor_size= overlap=0.75 boundary=hold-tap
trials=()
while (($#)); do
  case $1 in
    --dataset) dataset=${2:?缺少数据集目录}; shift 2 ;;
    --anchor-ids) anchor_ids=${2:?缺少锚点 ID}; shift 2 ;;
    --anchor-size) anchor_size=${2:?缺少锚点边长}; shift 2 ;;
    --output-dir) output=${2:?缺少输出目录}; shift 2 ;;
    --min-overlap-fraction) overlap=${2:?缺少重叠比例}; shift 2 ;;
    --state-boundary) boundary=${2:?缺少起止标记模式}; shift 2 ;;
    --trials)
      shift
      [[ $# -gt 0 && $1 != -* ]] || die "--trials 缺少试次号"
      while (($#)) && [[ $1 != -* ]]; do trials+=("$1"); shift; done ;;
    --help|-h) usage; exit 0 ;;
    *) die "未知参数 $1；请用 --help 查看用法" ;;
  esac
done
case $boundary in
  audio) pairing_window=audio ;;
  hold-tap) pairing_window=full ;;
  *) die "--state-boundary 应为 audio 或 hold-tap" ;;
esac
[[ -n $dataset && -d $dataset ]] || die "请用 --dataset 指定任务数据集"
dataset=$(realpath -e -- "$dataset")
layout=$("$py" "$scripts/dataset_layout.py" "$dataset" single)
mapfile -t paths <<< "$layout"
raw=${paths[0]} vicon=${paths[1]} pairing=${paths[2]}
[[ -d $raw && -d $vicon ]] || die "缺少输入目录：$raw 或 $vicon"
((${#trials[@]})) || die "请用 --trials 指定三位试次号"
declare -A seen=()
for n in "${trials[@]}"; do
  [[ $n =~ ^[0-9]{3}$ ]] || die "试次号须为三位数字：$n"
  [[ ! -v seen[$n] ]] || die "重复试次：$n"
  seen[$n]=1
done
mapfile -t trials < <(printf '%s\n' "${trials[@]}" | LC_ALL=C sort)
"$py" - "$overlap" "$anchor_ids" "$anchor_size" <<'PY'
import math, re, sys
overlap, ids, size = sys.argv[1:]
if ids and (not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", ids)
            or len(set(ids.split(","))) != len(ids.split(","))):
    sys.exit("锚点 ID 应为逗号分隔的非负整数，且不能重复")
if size and (not re.fullmatch(r"(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+)", size)
             or not 0 < float(size) < math.inf):
    sys.exit("锚点边长必须是大于零的有限十进制数（米）")
try:
    if 0 <= float(overlap) <= 1:
        sys.exit(0)
except ValueError:
    pass
sys.exit("重叠比例必须在 0 到 1 之间")
PY
output=${output:-"$pairing"}
mkdir -p -- "$output"
output=$(realpath -e -- "$output")
exec {lock_fd}<"$output"
flock -n "$lock_fd" || die "同一输出目录已有任务在运行：$output"
[[ ! -e "$output/latest" || -L "$output/latest" ]] || die "latest 已被普通文件或目录占用"
# 如上次发布被中断，先完成它，再开始下一次配对。
if [[ -L "$output/.publishing" ]]; then
  "$py" "$scripts/publish_pairing.py" "$output" "$(realpath -e -- "$output/.publishing")"
fi
run=$(mktemp -d -- "$output/run_$(date +%Y%m%d_%H%M%S)_XXXX")
mkdir -p -- "$run/logs"
printf 'dataset=%s\ntrials=%s\nanchor_ids=%s\nanchor_size_m=%s\nmin_overlap_fraction=%s\n' \
  "$dataset" "${trials[*]}" "$anchor_ids" "$anchor_size" "$overlap" > "$run/parameters.txt"
echo "本次运行 $run"
echo "pairing_window=$pairing_window" >> "$run/parameters.txt"
if [[ $boundary == audio ]]; then
  echo "pairing_end=end_tone_onset" >> "$run/parameters.txt"
fi

exec "$py" -u "$scripts/pair_trials.py" "$dataset" "$run" "$anchor_ids" "$anchor_size" \
  "$overlap" "$pairing_window" "${trials[@]}"
