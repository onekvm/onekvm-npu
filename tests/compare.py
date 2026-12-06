"""Compare a backend output with the CPU (ONNX Runtime FP32) reference.

usage: compare.py KIND GOT.bin REF.bin   (KIND: rec | det)
rec: [1,T,C] softmax per time step -> argmax agreement and max abs error.
det: [1,1,H,W] probability map -> max abs error and agreement at 0.3.
"""
import json, sys
import numpy as np

kind, got, ref = sys.argv[1:4]
a = np.fromfile(got, np.float32)
b = np.fromfile(ref, np.float32)
assert a.size == b.size, (a.size, b.size)
r = {'max_abs': float(np.abs(a - b).max()), 'mean_abs': float(np.abs(a - b).mean())}
if kind == 'rec':
    a = a.reshape(40, -1); b = b.reshape(40, -1)
    r['argmax_agree'] = float((a.argmax(1) == b.argmax(1)).mean())
else:
    r['binary_agree_0.3'] = float(((a > 0.3) == (b > 0.3)).mean())
print(json.dumps(r))
