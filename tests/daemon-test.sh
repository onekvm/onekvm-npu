#!/bin/sh
# Host test of onekvm-npud under socket activation.
#   tests/daemon-test.sh BACKEND.so MODELS_DIR MODEL INPUT EXPECTED
# MODELS_DIR must also hold mock/model.mock ("ONEKVM-MOCK 4 1 3000") when the
# backend is the mock; with another backend the cancel step is skipped.
set -eu
B=build
backend=$1 models=$2 model=$3 input=$4 expected=$5
dir=$(mktemp -d)
sock=$dir/npu.sock
log=$dir/npud.log
fail() { echo "FAIL $*"; cat "$log"; exit 1; }

systemd-socket-activate -l "$sock" -- \
    "$PWD/$B/onekvm-npud" --backend "$backend" --models "$models" --idle 2 2>"$log" &
act=$!
sleep 0.3

"$B/onekvm-npu" --socket "$sock" info | grep -q '^backend ' || fail info
echo "ok   info (started on first connection)"
"$B/onekvm-npu" --socket "$sock" describe "$model" >"$dir/desc" || fail describe
echo "ok   describe: $(grep -c '' "$dir/desc") lines"
"$B/onekvm-npu" --socket "$sock" run "$model" -o "$dir/out" "$input" >"$dir/run" || fail run
cmp -s "$dir/out0.bin" "$expected" || fail "output differs from reference"
echo "ok   run output identical to reference ($(grep '^run' "$dir/run"))"
"$B/onekvm-npu" --socket "$sock" run "$model" "$input" -o "$dir/bad" "$input" 2>/dev/null \
    && fail "wrong input count accepted"
echo "ok   wrong input count rejected"
"$B/onekvm-npu" --socket "$sock" run "../etc" "$input" 2>/dev/null && fail "bad model id accepted"
echo "ok   invalid model id rejected"

# Idle exit.
sleep 3
pgrep -f "$B/onekvm-npud --backend $backend" >/dev/null && fail "daemon did not exit when idle"
grep -q 'idle, exiting' "$log" || fail "no idle exit log"
echo "ok   exited after idle timeout"
# Restart on the next connection needs real systemd (the device test).
kill $act 2>/dev/null || true
wait $act 2>/dev/null || true
pkill -f "$B/onekvm-npud --backend $backend" 2>/dev/null || true
rm -rf "$dir"
echo "daemon-test: ok"
