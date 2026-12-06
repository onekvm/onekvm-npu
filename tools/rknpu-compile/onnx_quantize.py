#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Quantise a float ONNX model (after onnx_prepare.py) to the QDQ form that
rknpu-graph compiles for RV1106 16-bit graphs.

    onnx_quantize.py IN.onnx OUT.onnx --images TILES.npy
                     [--mean 0.485,0.456,0.406] [--std 0.229,0.224,0.225]

TILES.npy holds calibration images, uint8 [N, H, W, C] in the model's
channel order; the model input is (x / 255 - mean) / std, NCHW.

Uses ONNX Runtime's static quantiser (MinMax, QDQ, int16 activations and
per-channel int16 weights), then:
  - activations get the 15-bit range the NPU's two output passes rebuild
    exactly ([-16319, 16191]) and zero points that are multiples of 128;
  - ONNX Runtime folds a ReLU into the int16 minimum of the producer's
    quantisation; with the new zero point that clamp is gone, so it comes
    back as Relu -> Q -> DQ with the same parameters;
  - unary float chains after HardSwish (scalar Mul/Add), Sigmoid and
    x * Sigmoid(x) stay float: rknpu-graph turns each chain into one lookup
    table; nodes with non-4-D outputs (a transformer neck, the output
    Softmax) stay float and run as CPU float operators.
Weights stay per channel; rknpu-graph requantises them to the per-tensor
int16 form the NPU needs. Needs onnx, onnxruntime and numpy.
"""
import argparse

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

# Exact range of the two-pass reconstruction (cpu_ops16.h merge16).
Q_MIN, Q_MAX = -16319, 16191


def float_chains(m):
    """Names of the nodes that stay float: the scalar Mul/Add nodes after
    each HardSwish, Sigmoids and the Mul of x * Sigmoid(x) (lookup tables in
    rknpu-graph), and every node whose output is not 4-D (sequence parts
    such as a transformer neck and its Softmax, CPU float operators)."""
    g = m.graph
    inits = {i.name for i in g.initializer}
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    inferred = onnx.shape_inference.infer_shapes(m).graph
    rank = {v.name: len(v.type.tensor_type.shape.dim) for v in
            list(inferred.value_info) + list(inferred.output) + list(inferred.input)}
    names = []
    for n in g.node:
        if n.op_type == 'HardSwish':
            c = consumers.get(n.output[0], [])
            while len(c) == 1 and c[0].op_type in ('Mul', 'Add') and any(i in inits for i in c[0].input):
                names.append(c[0].name)
                c = consumers.get(c[0].output[0], [])
        elif n.op_type == 'Sigmoid':
            names.append(n.name)
            # swish: x * Sigmoid(x)
            for c in consumers.get(n.output[0], []):
                if c.op_type == 'Mul' and n.input[0] in c.input:
                    names.append(c.name)
        if n.output and rank.get(n.output[0], 4) != 4:
            names.append(n.name)
    return sorted(set(names))


def requantize_activations(m):
    g = m.graph
    init = {i.name: i for i in g.initializer}

    def arr(name):
        return numpy_helper.to_array(init[name])

    def put(name, a):
        init[name].CopyFrom(numpy_helper.from_array(a, name))

    done, relu = set(), set()
    for n in g.node:
        if n.op_type not in ('QuantizeLinear', 'DequantizeLinear') or n.input[0] in init:
            continue
        key = (n.input[1], n.input[2])
        if key in done:
            continue
        done.add(key)
        s, z = float(arr(key[0])), int(arr(key[1]))
        if z == -32768:
            relu.add(key)
        lo, hi = (-32768 - z) * s, (32767 - z) * s
        # Leave 128 levels of slack for rounding the zero point.
        s2 = (hi - lo) / (Q_MAX - Q_MIN - 128)
        z2 = int(128 * round((-(lo + hi) / (2 * s2) + (Q_MIN + Q_MAX) / 2) / 128))
        put(key[0], np.array(s2, np.float32))
        put(key[1], np.array(z2, np.int16))
    # The clamp ONNX Runtime folded into the int16 minimum, made explicit.
    new = []
    for n in g.node:
        new.append(n)
        if n.op_type != 'DequantizeLinear' or n.input[0] in init or (n.input[1], n.input[2]) not in relu:
            continue
        out = n.output[0]
        n.output[0] = out + '_unclamped'
        domain = n.domain
        new.append(helper.make_node('Relu', [out + '_unclamped'], [out + '_relu'], name=out + '_relu'))
        new.append(helper.make_node('QuantizeLinear', [out + '_relu', n.input[1], n.input[2]], [out + '_relu_q'],
                                    name=out + '_relu_q', domain=domain))
        new.append(helper.make_node('DequantizeLinear', [out + '_relu_q', n.input[1], n.input[2]], [out],
                                    name=out + '_relu_dq', domain=domain))
    del g.node[:]
    g.node.extend(new)
    return len(relu)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--images', required=True)
    ap.add_argument('--mean', default='0.485,0.456,0.406')
    ap.add_argument('--std', default='0.229,0.224,0.225')
    a = ap.parse_args()
    images = np.load(a.images)
    mean = np.array([float(v) for v in a.mean.split(',')], np.float32)
    std = np.array([float(v) for v in a.std.split(',')], np.float32)
    model = onnx.load(a.src)
    name = model.graph.input[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(images):
                return None
            x = (images[self.i].astype(np.float32) / 255.0 - mean) / std
            self.i += 1
            return {name: x.transpose(2, 0, 1)[None].astype(np.float32)}

    tmp = a.dst + '.ort.onnx'
    quantize_static(a.src, tmp, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt16, weight_type=QuantType.QInt16,
                    calibrate_method=CalibrationMethod.MinMax, nodes_to_exclude=float_chains(model),
                    extra_options={'WeightSymmetric': True, 'ActivationSymmetric': False,
                                   'UseQDQContribOps': True})
    m = onnx.load(tmp)
    clamps = requantize_activations(m)
    onnx.checker.check_model(m)
    onnx.save(m, a.dst)
    print('%s: %d calibration images, %d ReLU clamps restored' % (a.dst, len(images), clamps))


if __name__ == '__main__':
    main()
