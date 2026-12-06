#!/bin/sh
# A client that disconnects mid-run cancels it; the next request is served
# without waiting for the cancelled one. Uses the mock backend (3 s model).
set -eu
B=build
dir=$(mktemp -d)
mkdir -p "$dir/models/slow"
printf 'ONEKVM-MOCK 4 1 3000' > "$dir/models/slow/model.mock"
printf '\000\000\200\077\000\000\000\100\000\000\100\100\000\000\200\100' > "$dir/in.bin"
"$B/onekvm-npud" --listen "$dir/s" --backend "$B/onekvm-npu-mock.so" --models "$dir/models" --user-models "$dir/none" --idle 10 2>"$dir/log" &
d=$!
sleep 0.3
timeout 0.5 "$B/onekvm-npu" --socket "$dir/s" run slow -o "$dir/o" "$dir/in.bin" >/dev/null 2>&1 || true
start=$(date +%s%N)
# Same model again: must start within well under 3 s of the abandoned run.
printf 'ONEKVM-MOCK 4 1 3000' >/dev/null
"$B/onekvm-npu" --socket "$dir/s" describe slow >/dev/null
waited=$(( ($(date +%s%N) - start) / 1000000 ))
kill $d; wait $d 2>/dev/null || true
rm -rf "$dir"
[ "$waited" -lt 1000 ] || { echo "FAIL cancel: next request waited ${waited} ms"; exit 1; }
echo "ok   disconnect cancelled the run (next request after ${waited} ms)"
