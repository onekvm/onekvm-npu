#!/bin/sh
# rknpu backend through its real ioctl path, against the LD_PRELOAD fake
# device (tests/rknpu_fake_device.cpp): conformance plus byte-exact output.
set -eu
B=${B:-build}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
FAKE="$(pwd)/$B/rknpu_fake_device.so"

for spec in tools/rknpu-compile/examples/*.json; do
    n=$(basename "$spec" .json)
    "$B/rknpu-compile" "$spec" -o "$T/$n.rkpu" --random-input 5 --write-input "$T/$n.in" --expect "$T/$n.out" >/dev/null
    RKNPU_FAKE_STRICT=1 RKNPU_FAKE_DUMP="$T/$n.dump" LD_PRELOAD="$FAKE" \
        "$B/conformance" "$B/onekvm-npu-rknpu.so" "$T/$n.rkpu" "$T/$n.in" -- "$T/$n.out" 0
    grep -q '^task 0 count ' "$T/$n.dump"
done

# A model for other PC parameters loads nowhere: the backend says ENOTSUP.
"$B/rknpu-compile" tools/rknpu-compile/examples/conv1x1-16.json --soc rk3588 -o "$T/rk3588.rkpu" >/dev/null
if LD_PRELOAD="$FAKE" "$B/conformance" "$B/onekvm-npu-rknpu.so" "$T/rk3588.rkpu" >"$T/log" 2>&1; then
    echo "rknpu: RK3588 model was accepted" >&2
    exit 1
fi
grep -q 'load' "$T/log"

# Requant rounding of the emulated NPU differs from the model's: outputs
# must no longer match (the comparison really looks at the bytes).
spec=tools/rknpu-compile/examples/conv3x3-same-relu.json
if RKNPU_FAKE_ROUND=floor LD_PRELOAD="$FAKE" "$B/conformance" "$B/onekvm-npu-rknpu.so" \
        "$T/conv3x3-same-relu.rkpu" "$T/conv3x3-same-relu.in" -- "$T/conv3x3-same-relu.out" 0 >"$T/log" 2>&1; then
    echo "rknpu: output check did not notice a rounding change" >&2
    exit 1
fi
echo "rknpu fake-device test passed"
