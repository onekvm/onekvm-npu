#!/bin/sh
# Callers pass their own model files (LOAD); the daemon reads them through the
# descriptor, shares one copy across connections and refuses non-files.
# Uses the mock backend.
set -eu
B=build
dir=$(mktemp -d)
mkdir -p "$dir/caller" "$dir/empty"
printf 'ONEKVM-MOCK 12 1' > "$dir/caller/det.mock"
chmod 0600 "$dir/caller/det.mock"
"$B/onekvm-npud" --listen "$dir/s" --backend "$B/onekvm-npu-mock.so" --models "$dir/empty" \
    --user-models "$dir/empty" --idle 10 2>"$dir/log" &
d=$!
sleep 0.3
fail() { echo "FAIL $*"; cat "$dir/log"; kill $d; exit 1; }
"$B/onekvm-npu" --socket "$dir/s" load "$dir/caller/det.mock" | grep -q 'dims 1 12 ' ||
    fail "caller model not loaded"
echo "ok   caller model loaded from its descriptor"
"$B/onekvm-npu" --socket "$dir/s" load "$dir/caller/det.mock" | grep -q '^load ' &&
    fail "caller model loaded twice"
echo "ok   one copy for every connection"
"$B/onekvm-npu" --socket "$dir/s" load "$dir/caller" 2>&1 | grep -q 'Invalid argument' ||
    fail "directory accepted"
echo "ok   only regular files"
"$B/onekvm-npu" --socket "$dir/s" describe file 2>&1 | grep -q 'No such file' ||
    fail "name leaked to another connection"
echo "ok   names stay on their connection"
kill $d; wait $d 2>/dev/null || true
rm -rf "$dir"
