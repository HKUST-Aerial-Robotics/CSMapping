#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 {maptrv2|maptracker} NEW_CHECKOUT" >&2
  exit 2
fi
scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
case "$1" in
  maptrv2)
    url=https://github.com/hustvl/MapTR.git
    revision=e03f097abef19e1ba3fed5f471a8d80fbfa0a064
    patch=maptr.patch
    ;;
  maptracker)
    url=https://github.com/woodfrog/maptracker.git
    revision=684494b92c31cc9246d4e3dd2aa7edfbcc0e4432
    patch=maptracker.patch
    ;;
  *)
    echo "Unknown detector: $1" >&2
    exit 2
    ;;
esac

target=$2
if [[ -e "$target" || -L "$target" ]]; then
  echo "Checkout path already exists: $target" >&2
  exit 2
fi
mkdir -- "$target"
git -C "$target" init --quiet
git -C "$target" remote add origin "$url"
git -C "$target" fetch --depth 1 origin "$revision"
git -C "$target" checkout --detach FETCH_HEAD
[[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]]
git -C "$target" apply --check --index "$scripts/patches/$patch"
git -C "$target" apply --index "$scripts/patches/$patch"
