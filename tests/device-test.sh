#!/bin/sh
# NanoKVM PCIe test of onekvm-npu with the CVI backend. Run on the host:
#   tests/device-test.sh HOST MODELDIR
# MODELDIR holds rec/ and det/ with model.cvimodel, input0.bin, output0.bin.
set -eu
host=$1 models=$2
ssh_() { ssh "root@$host" "$@"; }
st() { ssh_ "grep -E '^(in_use_bytes|retained_bytes) ' /sys/devices/platform/onekvm-lazy-cma/stats | tr '\n' ' '"; }
out=$(mktemp -d)
for m in rec det; do
    ssh_ "mkdir -p /usr/share/onekvm-npu/models/ocr-$m /tmp/npu"
    scp -q "$models/$m/model.cvimodel" "root@$host:/usr/share/onekvm-npu/models/ocr-$m/model.cvimodel"
    scp -q "$models/$m/input0.bin" "root@$host:/tmp/npu/$m-in.bin"
done
ssh_ "systemctl stop onekvm-npu.service 2>/dev/null; modprobe -r soph_tpu 2>/dev/null; systemctl enable --now onekvm-npu.socket"
echo "before: $(st)  tpu: $(ssh_ 'ls /dev/cvi-tpu0 2>/dev/null || echo absent')"
ssh_ onekvm-npu info
echo "daemon: $(ssh_ 'systemctl is-active onekvm-npu.service') tpu: $(ssh_ 'ls /dev/cvi-tpu0')"
for m in rec det; do
    ssh_ "onekvm-npu describe ocr-$m"
    for i in 1 2 3 4 5 6; do
        ssh_ "onekvm-npu run ocr-$m -o /tmp/npu/$m-out /tmp/npu/$m-in.bin" | grep -E '^(load|run)' | tr '\n' ' '
        echo
    done
    scp -q "root@$host:/tmp/npu/$m-out0.bin" "$out/$m.bin"
    echo "$m vs CPU FP32: $(${PYTHON:-local-docs/venv/bin/python} tests/compare.py $m "$out/$m.bin" "$models/$m/output0.bin")"
done
echo "loaded: $(st)"
echo "waiting for idle exit"
sleep 35
echo "after idle: $(st) daemon: $(ssh_ 'systemctl is-active onekvm-npu.service || true')"
ssh_ "journalctl -u onekvm-npu.service --since -3min --no-pager | tail -6"
t0=$(date +%s%N)
ssh_ "onekvm-npu run ocr-rec -o /tmp/npu/again /tmp/npu/rec-in.bin" | grep -E '^(load|run)' | tr '\n' ' '
echo "(cold start incl. activation $(( ($(date +%s%N) - t0) / 1000000 )) ms)"
rm -rf "$out"
