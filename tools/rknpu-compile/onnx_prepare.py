#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rewrite a float ONNX model into the form rknpu-graph imports.

    onnx_prepare.py IN.onnx OUT.onnx

Exact float rewrites (the model computes the same function):
  - Constant nodes become initializers; opset is raised to 14.
  - Conv -> Mul(scalar) -> Add(scalar) (learnable affine) folds into the conv.
  - BatchNormalization after a Conv (or after the bias Add of a rewritten
    ConvTranspose) folds into the conv.
  - x + 3 -> Clip(0, 6) -> x * . -> / 6 becomes HardSwish(x).
  - ConvTranspose (kernel = stride = 2, no padding, group 1) becomes a 1x1
    Conv with 4x the output channels and DepthToSpace (CRD); a following
    per-channel bias Add folds into the conv.
  - A Relu right after a Conv stays (the importer fuses it).
  - Nodes with constant inputs (Shape of a fixed-size tensor counts) become
    initializers; x * 1.0 is dropped; Flatten -> Softmax -> Reshape becomes
    Softmax over the last axis.
  - The primitive LayerNorm chain becomes LayerNormalization (opset 17).
  - Self-attention from one packed q/k/v projection becomes
    com.microsoft.MultiHeadAttention on slices of the projection.
  - A (1, T, K) x (K, N) MatMul (+ bias) whose chain ends in a graph output
    becomes a 1x1 Conv between transposes.
Needs onnx and numpy.
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, version_converter


def load(path):
    m = onnx.load(path)
    if m.opset_import[0].version < 14:
        m = version_converter.convert_version(m, 14)
    return m


class G:
    def __init__(self, m):
        self.m = m
        self.g = m.graph
        self.init = {i.name: numpy_helper.to_array(i) for i in self.g.initializer}
        # Constant nodes -> initializers
        keep = []
        for n in self.g.node:
            if n.op_type == 'Constant' and len(n.output) == 1:
                for a in n.attribute:
                    if a.name == 'value':
                        self.init[n.output[0]] = numpy_helper.to_array(a.t)
                        break
                else:
                    keep.append(n)
            else:
                keep.append(n)
        self.nodes = keep

    def consumers(self, name):
        return [n for n in self.nodes if name in n.input]

    def producer(self, name):
        for n in self.nodes:
            if name in n.output:
                return n
        return None

    def scalar(self, name):
        v = self.init.get(name)
        if v is None or v.size != 1:
            return None
        return float(v.reshape(-1)[0])

    def other(self, n, name):
        ins = [i for i in n.input if i != name]
        return ins[0] if len(ins) == 1 else None

    def is_output(self, name):
        return any(o.name == name for o in self.g.output)

    def only_consumer(self, name, op):
        c = self.consumers(name)
        if len(c) == 1 and c[0].op_type == op and not self.is_output(name):
            return c[0]
        return None

    def rename_input(self, old, new):
        for n in self.nodes:
            for i, x in enumerate(n.input):
                if x == old:
                    n.input[i] = new
        for o in self.g.output:
            if o.name == old:
                o.name = new

    def remove(self, n):
        self.nodes.remove(n)

    def attr(self, n, name, default=None):
        for a in n.attribute:
            if a.name == name:
                return helper.get_attribute_value(a)
        return default

    def conv_wb(self, conv):
        w = self.init[conv.input[1]].astype(np.float64)
        b = (self.init[conv.input[2]].astype(np.float64) if len(conv.input) > 2 and conv.input[2]
             else np.zeros(w.shape[0]))
        return w, b

    def set_conv_wb(self, conv, w, b):
        wn, bn = conv.input[1] + '_f', conv.output[0] + '_bias'
        self.init[wn] = w.astype(np.float32)
        self.init[bn] = b.astype(np.float32)
        conv.input[1] = wn
        if len(conv.input) > 2:
            conv.input[2] = bn
        else:
            conv.input.append(bn)

    def save(self, path):
        used = set()
        for n in self.nodes:
            used.update(n.input)
        del self.g.node[:]
        self.g.node.extend(self.nodes)
        del self.g.initializer[:]
        self.g.initializer.extend(numpy_helper.from_array(v, k) for k, v in self.init.items() if k in used)
        onnx.checker.check_model(self.m)
        onnx.save(self.m, path)


FOLDABLE = {'Shape', 'Cast', 'Slice', 'Concat', 'Gather', 'Unsqueeze', 'Squeeze', 'Reshape', 'Mul', 'Add', 'Sub',
            'Div', 'Sqrt', 'Pow', 'Range', 'Equal', 'Where', 'ConstantOfShape', 'Identity'}


def static_shapes(g):
    """Static tensor shapes of the current graph (fixed-size inputs)."""
    del g.g.node[:]
    g.g.node.extend(g.nodes)
    del g.g.initializer[:]
    g.g.initializer.extend(numpy_helper.from_array(v, k) for k, v in g.init.items())
    del g.g.value_info[:]
    m = onnx.shape_inference.infer_shapes(g.m)
    shapes = {}
    for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        dims = v.type.tensor_type.shape.dim
        if dims and all(d.HasField('dim_value') for d in dims):
            shapes[v.name] = [d.dim_value for d in dims]
    return shapes


def fold_constants(g):
    """Nodes whose inputs are all constant (Shape of a static tensor counts)
    become initializers, evaluated with onnx.reference."""
    from onnx.reference import ReferenceEvaluator
    changed = True
    while changed:
        changed = False
        shapes = static_shapes(g)
        for n in list(g.nodes):
            if n.op_type not in FOLDABLE or n.domain not in ('', 'ai.onnx'):
                continue
            if n.op_type == 'Shape':
                if n.input[0] not in shapes:
                    continue
                sh = np.array(shapes[n.input[0]], np.int64)
                start, end = g.attr(n, 'start', 0), g.attr(n, 'end', None)
                g.init[n.output[0]] = sh[start:end]
            else:
                if not all(i == '' or i in g.init for i in n.input):
                    continue
                inputs = [helper.make_tensor_value_info(i, onnx.TensorProto.UNDEFINED, None) for i in n.input if i]
                outs = [helper.make_tensor_value_info(o, onnx.TensorProto.UNDEFINED, None) for o in n.output]
                mm = helper.make_model(helper.make_graph([n], 'fold', inputs, outs), opset_imports=g.m.opset_import)
                vals = ReferenceEvaluator(mm).run(None, {i: g.init[i] for i in n.input if i})
                for o, v in zip(n.output, vals):
                    g.init[o] = np.asarray(v)
            g.remove(n)
            changed = True


def fold_affine(g):
    """Conv -> Mul(scalar) -> Add(scalar) and Conv -> BatchNormalization."""
    changed = True
    while changed:
        changed = False
        for conv in list(g.nodes):
            if conv.op_type != 'Conv' or conv.input[1] not in g.init:
                continue
            out = conv.output[0]
            c = g.consumers(out)
            if len(c) != 1 or g.is_output(out):
                continue
            n = c[0]
            w, b = g.conv_wb(conv)
            if n.op_type in ('Mul', 'Add'):
                k = g.scalar(g.other(n, out))
                if k is None:
                    continue
                if n.op_type == 'Mul':
                    w, b = w * k, b * k
                else:
                    b = b + k
            elif n.op_type == 'BatchNormalization':
                s, t, mean, var = (g.init[x].astype(np.float64) for x in n.input[1:5])
                eps = g.attr(n, 'epsilon', 1e-5)
                f = s / np.sqrt(var + eps)
                w = w * f.reshape(-1, *([1] * (w.ndim - 1)))
                b = (b - mean) * f + t
            else:
                continue
            g.set_conv_wb(conv, w, b)
            g.rename_input(n.output[0], out)
            g.remove(n)
            changed = True


def fuse_hardswish(g):
    for add in list(g.nodes):
        if add.op_type != 'Add' or add not in g.nodes:
            continue
        x = next((i for i in add.input if i not in g.init), None)
        if x is None or g.scalar(g.other(add, x)) != 3.0:
            continue
        clip = g.only_consumer(add.output[0], 'Clip')
        if not clip or g.scalar(clip.input[1]) != 0.0 or g.scalar(clip.input[2]) != 6.0:
            continue
        mul = g.only_consumer(clip.output[0], 'Mul')
        if not mul or g.other(mul, clip.output[0]) != x:
            continue
        div = g.only_consumer(mul.output[0], 'Div')
        if not div or g.scalar(div.input[1]) != 6.0:
            continue
        hs = helper.make_node('HardSwish', [x], [div.output[0]], name=div.output[0] + '_hs')
        i = g.nodes.index(add)
        for n in (add, clip, mul, div):
            g.remove(n)
        g.nodes.insert(i, hs)


def rewrite_convtranspose(g):
    for ct in list(g.nodes):
        if ct.op_type != 'ConvTranspose':
            continue
        k, s = g.attr(ct, 'kernel_shape'), g.attr(ct, 'strides')
        if k != [2, 2] or s != [2, 2] or g.attr(ct, 'group', 1) != 1 or any(g.attr(ct, 'pads', [0] * 4)) \
                or any(x != 1 for x in g.attr(ct, 'dilations', [1, 1])) or g.attr(ct, 'output_padding'):
            raise SystemExit('ConvTranspose %s: only kernel 2, stride 2, no padding' % ct.name)
        wt = g.init[ct.input[1]].astype(np.float64)       # [Cin, Cout, 2, 2]
        cin, cout = wt.shape[0], wt.shape[1]
        b = (g.init[ct.input[2]].astype(np.float64) if len(ct.input) > 2 and ct.input[2] else np.zeros(cout))
        # CRD: channel c * 4 + i * 2 + j holds output (c, 2y + i, 2x + j)
        w = wt.transpose(1, 2, 3, 0).reshape(cout * 4, cin, 1, 1)
        b4 = np.repeat(b, 4)
        out = ct.output[0]
        mid = out + '_s2d'
        conv = helper.make_node('Conv', [ct.input[0], ct.input[1] + '_c1', out + '_c1b'], [mid],
                                name=out + '_conv', kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0])
        g.init[ct.input[1] + '_c1'] = w.astype(np.float32)
        g.init[out + '_c1b'] = b4.astype(np.float32)
        # per-channel bias Add and BatchNormalization after the transpose fold
        # into the 1x1 conv (each acts on all four sub-pixels of a channel)
        cur = out
        while True:
            c = g.consumers(cur)
            if len(c) != 1 or g.is_output(cur):
                break
            n = c[0]
            if n.op_type == 'Add':
                v = g.init.get(g.other(n, cur))
                if v is None or v.size != cout:
                    break
                b4 = b4 + np.repeat(v.reshape(-1).astype(np.float64), 4)
            elif n.op_type == 'BatchNormalization':
                sc, t, mean, var = (g.init[x].astype(np.float64) for x in n.input[1:5])
                f = np.repeat(sc / np.sqrt(var + g.attr(n, 'epsilon', 1e-5)), 4)
                w = w * f.reshape(-1, 1, 1, 1)
                b4 = (b4 - np.repeat(mean, 4)) * f + np.repeat(t, 4)
            else:
                break
            g.rename_input(n.output[0], cur)
            g.remove(n)
        g.init[ct.input[1] + '_c1'] = w.astype(np.float32)
        g.init[out + '_c1b'] = b4.astype(np.float32)
        # Relu commutes with DepthToSpace: keep it on the conv side
        relu = g.only_consumer(cur, 'Relu')
        d2s_in = mid
        i = g.nodes.index(ct)
        g.remove(ct)
        new = [conv]
        if relu:
            g.remove(relu)
            new.append(helper.make_node('Relu', [mid], [mid + '_relu'], name=mid + '_relu'))
            d2s_in = mid + '_relu'
            out_name = relu.output[0]
        else:
            out_name = out
        new.append(helper.make_node('DepthToSpace', [d2s_in], [out_name], name=out_name + '_d2s',
                                    blocksize=2, mode='CRD'))
        for k_, n in enumerate(new):
            g.nodes.insert(i + k_, n)


def drop_unit_mul(g):
    """x * 1.0 (scalar) is x."""
    for n in list(g.nodes):
        if n.op_type != 'Mul':
            continue
        x = next((i for i in n.input if i not in g.init), None)
        if x is None or g.scalar(g.other(n, x)) != 1.0 or g.is_output(n.output[0]):
            continue
        g.rename_input(n.output[0], x)
        g.remove(n)


def canonical_softmax(g):
    """Flatten -> Softmax -> Reshape back (opset < 13 conversion) becomes
    Softmax over the last axis."""
    shapes = static_shapes(g)
    for fl in list(g.nodes):
        if fl.op_type != 'Flatten' or fl.input[0] not in shapes:
            continue
        sh = shapes[fl.input[0]]
        sm = g.only_consumer(fl.output[0], 'Softmax')
        if not sm or g.attr(fl, 'axis', 1) != len(sh) - 1 or g.attr(sm, 'axis', -1) not in (-1, 1):
            continue
        rs = g.only_consumer(sm.output[0], 'Reshape')
        if not rs or list(g.init.get(rs.input[1], [])) != sh:
            continue
        new = helper.make_node('Softmax', [fl.input[0]], [rs.output[0]], name=sm.name, axis=-1)
        i = g.nodes.index(fl)
        for n in (fl, sm, rs):
            g.remove(n)
        g.nodes.insert(i, new)


def fuse_layernorm(g):
    """ReduceMean -> Sub -> Pow 2 -> ReduceMean -> Add eps -> Sqrt -> Div ->
    Mul gamma -> Add beta over the last axis becomes LayerNormalization."""
    found = 0
    for rm in list(g.nodes):
        if rm.op_type != 'ReduceMean' or rm not in g.nodes or g.attr(rm, 'axes') != [-1]:
            continue
        x = rm.input[0]
        subs = [n for n in g.consumers(rm.output[0]) if n.op_type == 'Sub' and n.input == [x, rm.output[0]]]
        if len(subs) != 1:
            continue
        sub = subs[0]
        d = sub.output[0]
        dc = g.consumers(d)
        pw = next((n for n in dc if n.op_type == 'Pow' and g.scalar(n.input[1]) == 2.0), None)
        dv = next((n for n in dc if n.op_type == 'Div' and n.input[0] == d), None)
        if not pw or not dv or len(dc) != 2:
            continue
        rm2 = g.only_consumer(pw.output[0], 'ReduceMean')
        if not rm2 or g.attr(rm2, 'axes') != [-1]:
            continue
        ad = g.only_consumer(rm2.output[0], 'Add')
        eps = g.scalar(g.other(ad, rm2.output[0])) if ad else None
        sq = g.only_consumer(ad.output[0], 'Sqrt') if ad else None
        if eps is None or not sq or dv.input[1] != sq.output[0]:
            continue
        mul = g.only_consumer(dv.output[0], 'Mul')
        gamma = g.other(mul, dv.output[0]) if mul else None
        add = g.only_consumer(mul.output[0], 'Add') if mul else None
        beta = g.other(add, mul.output[0]) if add else None
        if gamma not in g.init or beta not in g.init:
            continue
        ln = helper.make_node('LayerNormalization', [x, gamma, beta], [add.output[0]], name=add.output[0] + '_ln',
                              axis=-1, epsilon=float(eps))
        i = g.nodes.index(rm)
        for n in (rm, sub, pw, rm2, ad, sq, dv, mul, add):
            g.remove(n)
        g.nodes.insert(i, ln)
        found += 1
    return found


def fuse_attention(g):
    """Multi-head self-attention from one packed projection (B, S, 3 * H * D):
    Reshape (0, S, 3, H, D) -> Transpose (2, 0, 3, 1, 4) -> q, k, v slices ->
    (q * scale) @ k^T -> Softmax -> @ v -> Transpose (0, 2, 1, 3) -> Reshape
    (0, S, H * D) becomes com.microsoft.MultiHeadAttention on three slices of
    the projection's last axis."""
    found = 0
    shapes = static_shapes(g)
    for rs in list(g.nodes):
        if rs.op_type != 'Reshape' or rs not in g.nodes or rs.input[1] not in g.init:
            continue
        shape = [int(v) for v in g.init[rs.input[1]]]
        qkv = rs.input[0]
        if len(shape) != 5 or shape[2] != 3 or qkv not in shapes or len(shapes[qkv]) != 3:
            continue
        heads, hd = shape[3], shape[4]
        tr = g.only_consumer(rs.output[0], 'Transpose')
        if not tr or g.attr(tr, 'perm') != [2, 0, 3, 1, 4]:
            continue
        parts = {}
        for sl in g.consumers(tr.output[0]):
            if sl.op_type != 'Slice' or len(sl.input) < 4 or [int(v) for v in g.init.get(sl.input[3], [-1])] != [0]:
                break
            idx = int(g.init[sl.input[1]][0])
            sq = g.only_consumer(sl.output[0], 'Squeeze')
            if not sq or [int(v) for v in g.init.get(sq.input[1], [-1])] != [0]:
                break
            parts[idx] = (sl, sq)
        if sorted(parts) != [0, 1, 2]:
            continue
        qmul = g.only_consumer(parts[0][1].output[0], 'Mul')
        scale = g.scalar(g.other(qmul, parts[0][1].output[0])) if qmul else None
        kt = g.only_consumer(parts[1][1].output[0], 'Transpose')
        if scale is None or not kt or g.attr(kt, 'perm') != [0, 1, 3, 2]:
            continue
        mm1 = g.only_consumer(qmul.output[0], 'MatMul')
        if not mm1 or mm1.input != [qmul.output[0], kt.output[0]]:
            continue
        sm = g.only_consumer(mm1.output[0], 'Softmax')
        mm2 = g.only_consumer(sm.output[0], 'MatMul') if sm and g.attr(sm, 'axis', -1) == -1 else None
        if not mm2 or mm2.input != [sm.output[0], parts[2][1].output[0]]:
            continue
        tr2 = g.only_consumer(mm2.output[0], 'Transpose')
        rs2 = g.only_consumer(tr2.output[0], 'Reshape') if tr2 and g.attr(tr2, 'perm') == [0, 2, 1, 3] else None
        if not rs2 or rs2.input[1] not in g.init or [int(v) for v in g.init[rs2.input[1]]][-1] != heads * hd:
            continue
        out = rs2.output[0]
        dim = heads * hd
        new = []
        names = []
        for k, tag in enumerate('qkv'):
            nm = out + '_' + tag
            st, en, ax = nm + '_start', nm + '_end', nm + '_axes'
            g.init[st] = np.array([k * dim], np.int64)
            g.init[en] = np.array([(k + 1) * dim], np.int64)
            g.init[ax] = np.array([-1], np.int64)
            new.append(helper.make_node('Slice', [qkv, st, en, ax], [nm], name=nm))
            names.append(nm)
        new.append(helper.make_node('MultiHeadAttention', names, [out], name=out + '_mha', domain='com.microsoft',
                                    num_heads=heads, scale=float(scale)))
        old = [rs, tr, kt, qmul, mm1, sm, mm2, tr2, rs2] + [n for p in parts.values() for n in p]
        i = min(g.nodes.index(n) for n in old)
        for n in old:
            g.remove(n)
        for k_, n in enumerate(new):
            g.nodes.insert(i + k_, n)
        found += 1
    return found


def matmul_to_conv(g, out_names):
    """x (1, T, K) @ W (K, N) + b feeding the graph output's chain (the CTC
    head) becomes Transpose -> Unsqueeze -> 1x1 Conv -> Squeeze -> Transpose,
    so it quantises and compiles like any convolution."""
    shapes = static_shapes(g)
    for mm in list(g.nodes):
        if mm.op_type != 'MatMul' or mm.input[1] not in g.init:
            continue
        x, w = mm.input[0], g.init[mm.input[1]]
        if x not in shapes or len(shapes[x]) != 3 or shapes[x][0] != 1 or w.ndim != 2:
            continue
        # only the projection that ends in a graph output (through Add, Softmax)
        cur, chain = mm.output[0], []
        while not g.is_output(cur):
            c = g.consumers(cur)
            if len(c) != 1 or c[0].op_type not in ('Add', 'Softmax'):
                break
            chain.append(c[0])
            cur = c[0].output[0]
        if not g.is_output(cur) or cur not in out_names:
            continue
        add = chain[0] if chain and chain[0].op_type == 'Add' else None
        b = g.init.get(g.other(add, mm.output[0])) if add else None
        if add is not None and (b is None or b.size != w.shape[1]):
            add, b = None, None
        n = w.shape[1]
        y = add.output[0] if add is not None else mm.output[0]
        base = y + '_c'
        g.init[base + '_w'] = w.T.reshape(n, w.shape[0], 1, 1).astype(np.float32)
        g.init[base + '_b'] = (b.reshape(-1) if b is not None else np.zeros(n)).astype(np.float32)
        g.init[base + '_ax2'] = np.array([2], np.int64)
        new = [helper.make_node('Transpose', [x], [base + '_t'], name=base + '_t', perm=[0, 2, 1]),
               helper.make_node('Unsqueeze', [base + '_t', base + '_ax2'], [base + '_u'], name=base + '_u'),
               helper.make_node('Conv', [base + '_u', base + '_w', base + '_b'], [base + '_conv'], name=base + '_conv',
                                kernel_shape=[1, 1]),
               helper.make_node('Squeeze', [base + '_conv', base + '_ax2'], [base + '_s'], name=base + '_s'),
               helper.make_node('Transpose', [base + '_s'], [y], name=base + '_t2', perm=[0, 2, 1])]
        i = g.nodes.index(mm)
        g.remove(mm)
        if add is not None:
            g.remove(add)
        for k_, nd in enumerate(new):
            g.nodes.insert(i + k_, nd)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    m = load(sys.argv[1])
    g = G(m)
    fold_constants(g)
    drop_unit_mul(g)
    canonical_softmax(g)
    fold_affine(g)
    fuse_hardswish(g)
    rewrite_convtranspose(g)
    fold_affine(g)
    if fuse_layernorm(g):
        m.opset_import[0].version = max(m.opset_import[0].version, 17)
    if fuse_attention(g) and not any(o.domain == 'com.microsoft' for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid('com.microsoft', 1))
    matmul_to_conv(g, {o.name for o in m.graph.output})
    g.save(sys.argv[2])
    import collections
    print(dict(collections.Counter(n.op_type for n in g.nodes)))


if __name__ == '__main__':
    main()
