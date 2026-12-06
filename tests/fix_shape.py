"""Fix an ONNX model's input/output shapes and write reference I/O.

usage: fix_shape.py IN.onnx OUT.onnx N,C,H,W OUTDIR SEED
Writes OUTDIR/input0.bin (deterministic random F32 in [0,1) then normalized
like PaddleOCR: (x-0.5)/0.5) and OUTDIR/output<i>.bin from onnxruntime.
"""
import sys
import numpy as np
import onnx
import onnxruntime as ort

src, dst, shape, outdir, seed = sys.argv[1:6]
dims = [int(x) for x in shape.split(',')]
m = onnx.load(src)
inp = m.graph.input[0]
for d, v in zip(inp.type.tensor_type.shape.dim, dims):
    d.ClearField('dim_param'); d.dim_value = v
rng = np.random.default_rng(int(seed))
x = ((rng.random(dims, dtype=np.float32) - 0.5) / 0.5).astype(np.float32)
sess = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
outs = sess.run(None, {inp.name: x})
for o, val in zip(m.graph.output, outs):
    for d, v in zip(o.type.tensor_type.shape.dim, val.shape):
        d.ClearField('dim_param'); d.dim_value = v
onnx.save(m, dst)
x.tofile(f'{outdir}/input0.bin')
for i, val in enumerate(outs):
    val.astype(np.float32).tofile(f'{outdir}/output{i}.bin')
    print('output', i, m.graph.output[i].name, val.shape, val.dtype)
