#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

package=drdds-ros2-msgs
install -d runtime/wheels
# Preserve only files owned by the vendor DDS message package under the ROS prefix.
dpkg-query -L "$package" | while IFS= read -r path; do
  case "$path" in
    /opt/ros/jazzy/*)
      if [[ -f "$path" || -L "$path" ]]; then
        printf '%s\0' "${path#/}"
      fi
      ;;
  esac
done | tar --create --gzip --file=runtime/drdds-nos.tar.gz --directory=/ \
  --null --no-recursion --files-from=-
dpkg-query -W -f='${Package} ${Version}\n' "$package"
