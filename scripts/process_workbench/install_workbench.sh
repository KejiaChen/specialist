#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
desktop=$(xdg-user-dir DESKTOP)
apps=${XDG_DATA_HOME:-"$HOME/.local/share"}/applications
mkdir -p -- "$apps" "$desktop"
launcher=specialist-workbench.desktop
cat > "$apps/$launcher" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Specialist 数据处理
Comment=单机 X3 与 Vicon 归档、时间配对和精度比较
Exec=/usr/bin/python3 "$root/scripts/process_workbench/specialist_workbench.py"
Path=$root
Icon=applications-science
Terminal=false
Categories=Science;
EOF
install -m 755 -- "$apps/$launcher" "$desktop/$launcher"
gio set "$desktop/$launcher" metadata::trusted true
echo "$desktop/$launcher"
