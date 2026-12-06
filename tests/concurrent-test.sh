#!/bin/sh
# An idle open connection does not hold up others, and runs from several
# connections all complete. Uses the mock backend (200 ms model).
set -eu
B=build
dir=$(mktemp -d)
mkdir -p "$dir/models/m"
printf 'ONEKVM-MOCK 4 2.5 200' > "$dir/models/m/model.mock"
printf '\000\000\200\077\000\000\000\100\000\000\100\100\000\000\200\100' > "$dir/in.bin"
"$B/onekvm-npud" --listen "$dir/s" --backend "$B/onekvm-npu-mock.so" --models "$dir/models" --user-models "$dir/none" --idle 10 2>"$dir/log" &
d=$!
sleep 0.3
# A connection that stays open without sending anything.
python3 -c 'import socket,sys,time; s=socket.socket(socket.AF_UNIX); s.connect(sys.argv[1]); time.sleep(3)' "$dir/s" &
idle=$!
sleep 0.2
start=$(date +%s%N)
for i in 1 2 3; do
  "$B/onekvm-npu" --socket "$dir/s" run m -o "$dir/o$i" "$dir/in.bin" >/dev/null &
done
wait %3 %4 %5 2>/dev/null || wait
took=$(( ($(date +%s%N) - start) / 1000000 ))
ok=1
for i in 1 2 3; do cmp -s "$dir/o${i}0.bin" "$dir/o10.bin" && [ -s "$dir/o${i}0.bin" ] || ok=0; done
kill $idle $d 2>/dev/null; wait 2>/dev/null || true
rm -rf "$dir"
[ "$ok" = 1 ] || { echo "FAIL concurrent: missing or different outputs"; exit 1; }
[ "$took" -lt 2500 ] || { echo "FAIL concurrent: runs waited for an idle connection (${took} ms)"; exit 1; }
echo "ok   idle connection does not block, 3 concurrent runs (${took} ms)"
