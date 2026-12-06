#!/bin/sh
# 16-bit convolutions (ConvSpec i16: two int8 output passes) against
# conv_npu16, on the emulated NPU or, with RKNPU_DEVICE=1, on the device.
# B: build directory with rknpu-compile and rknpu-run (default build).
set -e
B=${B:-build}
dir=$(dirname "$0")/rknpu-i16
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
emulate=--emulate
[ "${RKNPU_DEVICE:-0}" = 1 ] && emulate=
n=0
for spec in "$dir"/*.json; do
    name=$(basename "$spec" .json)
    "$B/rknpu-compile" "$spec" -o "$tmp/$name.rkpu" --random-input 5 --write-input "$tmp/$name.in" \
        --expect "$tmp/$name.lo" --expect-hi "$tmp/$name.hi" >/dev/null
    if ! "$B/rknpu-run" "$tmp/$name.rkpu" "$tmp/$name.in" $emulate --repeat 2 \
        --expect "$tmp/$name.lo" --expect "$tmp/$name.hi" >"$tmp/$name.log" 2>&1; then
        echo "FAIL $name"
        cat "$tmp/$name.log"
        exit 1
    fi
    n=$((n + 1))
done
echo "rknpu i16 test passed ($n convolutions${emulate:+, emulated})"
