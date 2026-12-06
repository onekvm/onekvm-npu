#!/bin/sh
# Convert a fixed-shape ONNX model to a CV181x (SG2002) cvimodel with TPU-MLIR.
#   tools/convert-cvi.sh MODEL.onnx N,C,H,W QUANT OUT.cvimodel
# QUANT: BF16 (no calibration) or F32. TRANSFORM_ARGS and DEPLOY_ARGS are
# passed to model_transform.py / model_deploy.py (e.g. fused preprocessing:
# TRANSFORM_ARGS="--mean .. --scale .. --pixel_format bgr"
# DEPLOY_ARGS="--fuse_preprocess --customization_format YUV_NV21 --aligned_input").
# Runs in sophgo/tpuc_dev with the
# pinned tpu_mlir wheel; the pip cache lives in local-docs/pip-cache.
set -eu
onnx=$(realpath "$1") shape=$2 quant=$3 out=$4
mkdir -p "$(dirname "$out")" local-docs/pip-cache
out=$(realpath "$(dirname "$out")")/$(basename "$out")
work=$(mktemp -d)
docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$work:/work" -v "$(dirname "$onnx"):/in:ro" -v "$(dirname "$out"):/out" \
    -v "$PWD/local-docs/pip-cache:/pip" -w /work sophgo/tpuc_dev:latest sh -euc "
pip install -q --cache-dir /pip --user tpu_mlir==1.30.2 >/dev/null
export PATH=/tmp/.local/bin:\$PATH
model_transform.py --model_name m --model_def /in/$(basename "$onnx") \
    --input_shapes [[$shape]] ${TRANSFORM_ARGS:-} --mlir m.mlir >transform.log 2>&1 || { tail -20 transform.log; exit 1; }
model_deploy.py --mlir m.mlir --quantize $quant --processor cv181x ${DEPLOY_ARGS:-} \
    --model /out/$(basename "$out") >deploy.log 2>&1 || { tail -20 deploy.log; exit 1; }
tail -3 deploy.log"
rm -rf "$work"
sha256sum "$out"
