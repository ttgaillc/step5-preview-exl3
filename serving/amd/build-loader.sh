#!/usr/bin/env bash
set -eu

recipe_dir=$(cd "$(dirname "$0")" && pwd)
release_dir=$(dirname "$recipe_dir")
wheel_name=ttg_step5_vllm-0.1.0-py3-none-any.whl
destination=${1:-"$recipe_dir"}
mkdir -p "$destination"
destination=$(cd "$destination" && pwd)
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

# Normalize ZIP member timestamps for a reproducible release wheel.
export SOURCE_DATE_EPOCH=315532800
cd "$release_dir"
echo "07d0f3dcf6ea2fd26769b3ac40a21db6a2217b9d3ba256ea91ffc15909219775  $wheel_name" | sha256sum -c -
python3 -m wheel unpack --dest "$build_dir" "$wheel_name"
cd "$build_dir/ttg_step5_vllm-0.1.0"
git apply --no-index "$recipe_dir/rocm-loader.patch"
python3 -m wheel pack --build-number 2rocm --dest-dir "$destination" .
