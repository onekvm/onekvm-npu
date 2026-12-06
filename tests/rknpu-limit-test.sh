#!/bin/sh
# Device memory limit (rknpu backend, fake device): with room for one model
# only, the daemon unloads the other model before each load, outputs stay
# exact, and the backend refuses the load before allocating anything.
set -eu
B=${B:-build}
T=$(mktemp -d)
d=
trap '[ -z "$d" ] || kill $d 2>/dev/null || true; rm -rf "$T"' EXIT
FAKE="$(pwd)/$B/rknpu_fake_device.so"
fail() { echo "FAIL $*"; cat "$T/log" 2>/dev/null; exit 1; }

mkdir -p "$T/models/a" "$T/models/b"
"$B/rknpu-compile" tools/rknpu-compile/examples/conv1x1-16.json -o "$T/models/a/model.rkpu" \
    --random-input 5 --write-input "$T/a.in" --expect "$T/a.out" >/dev/null
"$B/rknpu-compile" tools/rknpu-compile/examples/conv3x3-same-relu.json -o "$T/models/b/model.rkpu" \
    --random-input 5 --write-input "$T/b.in" --expect "$T/b.out" >/dev/null
mem() {
    LD_PRELOAD="$FAKE" "$B/rknpu-run" "$T/models/$1/model.rkpu" "$T/$1.in" |
        sed -n 's/.*device memory \([0-9]*\),.*/\1/p'
}
a=$(mem a)
b=$(mem b)
[ -n "$a" ] && [ -n "$b" ] || fail "no device memory reported"
limit=$(( (a > b ? a : b) + 4096 ))
[ "$limit" -lt $((a + b)) ] || fail "models too small for the test"

RKNPU_FAKE_LOG=1 LD_PRELOAD="$FAKE" "$B/onekvm-npud" --listen "$T/s" \
    --backend "$B/onekvm-npu-rknpu.so" --models "$T/models" --user-models "$T/none" \
    --options "max_device_memory=$((limit / 1024))K" --idle 10 2>"$T/log" &
d=$!
i=0
until [ -S "$T/s" ]; do i=$((i + 1)); [ $i -lt 50 ] || fail "daemon did not start"; sleep 0.1; done
run() {
    "$B/onekvm-npu" --socket "$T/s" run "$1" -o "$T/o" "$T/$1.in" >/dev/null || fail "run $1"
    cmp -s "$T/o0.bin" "$T/$1.out" || fail "run $1: wrong output"
}
run a
run b
run a
run b
kill $d
wait $d 2>/dev/null || true
d=
[ "$(grep -c 'unloaded .* to make room' "$T/log")" = 3 ] || fail "expected 3 unloads"
# Each load allocates once: no buffer is created for a refused load.
creates=$(grep -c 'create_bo ' "$T/log" || true)
per_a=$(LD_PRELOAD="$FAKE" RKNPU_FAKE_LOG=1 "$B/rknpu-run" "$T/models/a/model.rkpu" "$T/a.in" 2>&1 >/dev/null | grep -c 'create_bo ' || true)
per_b=$(LD_PRELOAD="$FAKE" RKNPU_FAKE_LOG=1 "$B/rknpu-run" "$T/models/b/model.rkpu" "$T/b.in" 2>&1 >/dev/null | grep -c 'create_bo ' || true)
[ "$per_a" -gt 0 ] || fail "fake device does not log buffer creation"
[ "$creates" = $((2 * per_a + 2 * per_b)) ] || fail "buffers created for refused loads ($creates)"

echo "ok   device memory limit: one model resident, the other unloaded before each load"
