#!/bin/sh
# Uploaded models (--user-models) take precedence over installed ones; a
# symlinked upload is ignored. Uses the mock backend.
set -eu
B=build
dir=$(mktemp -d)
mkdir -p "$dir/installed/m" "$dir/installed/other" "$dir/user/m" "$dir/user/other" "$dir/elsewhere"
printf 'ONEKVM-MOCK 4 1' > "$dir/installed/m/model.mock"
printf 'ONEKVM-MOCK 8 1' > "$dir/user/m/model.mock"
printf 'ONEKVM-MOCK 4 1' > "$dir/installed/other/model.mock"
printf 'ONEKVM-MOCK 16 1' > "$dir/elsewhere/model.mock"
ln -s "$dir/elsewhere/model.mock" "$dir/user/other/model.mock"
"$B/onekvm-npud" --listen "$dir/s" --backend "$B/onekvm-npu-mock.so" --models "$dir/installed" \
    --user-models "$dir/user" --idle 10 2>"$dir/log" &
d=$!
sleep 0.3
fail() { echo "FAIL $*"; cat "$dir/log"; kill $d; exit 1; }
"$B/onekvm-npu" --socket "$dir/s" describe m | grep -q 'dims 1 8 ' || fail "uploaded model not preferred"
echo "ok   uploaded model preferred"
"$B/onekvm-npu" --socket "$dir/s" describe other | grep -q 'dims 1 4 ' || fail "symlinked upload not ignored"
echo "ok   symlinked upload ignored"
kill $d; wait $d 2>/dev/null || true
rm -rf "$dir"
