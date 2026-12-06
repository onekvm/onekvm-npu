#!/bin/sh
# An accelerator out of memory (mock backend, max_models=1): loading a model
# unloads the least recently used one, which reloads on its next run; both
# installed models and callers' files reload.
set -eu
B=build
dir=$(mktemp -d)
mkdir -p "$dir/models/a" "$dir/caller"
printf 'ONEKVM-MOCK 4 2' > "$dir/models/a/model.mock"
printf 'ONEKVM-MOCK 4 3' > "$dir/caller/b.mock"
printf '\000\000\200\077\000\000\000\100\000\000\100\100\000\000\200\100' > "$dir/in.bin"
printf '\000\000\000\100\000\000\200\100\000\000\300\100\000\000\000\101' > "$dir/a.bin"
printf '\000\000\100\100\000\000\300\100\000\000\020\101\000\000\100\101' > "$dir/b.bin"
"$B/onekvm-npud" --listen "$dir/s" --backend "$B/onekvm-npu-mock.so" --models "$dir/models" \
    --user-models "$dir/none" --options max_models=1 --idle 10 2>"$dir/log" &
d=$!
sleep 0.3
fail() { echo "FAIL $*"; cat "$dir/log"; kill $d; exit 1; }
run() {
    "$B/onekvm-npu" --socket "$dir/s" run "$1" -o "$dir/o" "$dir/in.bin" >/dev/null || fail "run $1"
    cmp -s "$dir/o0.bin" "$dir/$2.bin" || fail "run $1: wrong output"
}
run a a
run "$dir/caller/b.mock" b
run a a
run "$dir/caller/b.mock" b
[ "$(grep -c 'unloaded .* to make room' "$dir/log")" = 3 ] || fail "expected 3 unloads"
[ "$(grep -c '^onekvm-npud: loaded a ' "$dir/log")" = 2 ] || fail "installed model not reloaded"
[ "$(grep -c '^onekvm-npud: loaded file:' "$dir/log")" = 2 ] || fail "caller's file not reloaded"
echo "ok   out of memory: least recently used model unloaded and reloaded on its next run"
kill $d; wait $d 2>/dev/null || true
rm -rf "$dir"
