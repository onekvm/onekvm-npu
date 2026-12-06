#!/bin/sh
# rknpu-o1 against the fake /dev/onekvm-rknpu (tests/rknpu_fake_device.cpp):
# every subcommand must pass, and a bad count must be a usage error.
set -eu
B=${B:-build}
export RKNPU_FAKE_STRICT=1 LD_PRELOAD="$(pwd)/$B/rknpu_fake_device.so"
"$B/rknpu-o1" query >/dev/null
"$B/rknpu-o1" bo-loop 8 >/dev/null
"$B/rknpu-o1" export-import >/dev/null
"$B/rknpu-o1" timeout 3 >/dev/null
rc=0
"$B/rknpu-o1" bo-loop 0 2>/dev/null || rc=$?
[ "$rc" = 2 ]
# Without a device every subcommand fails.
rc=0
"$B/rknpu-o1" --device /nonexistent query 2>/dev/null || rc=$?
[ "$rc" = 1 ]
echo "rknpu-o1 fake-device test passed"
