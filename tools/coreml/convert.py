"""One of comma's big driving models, as graph.json + weights.safetensors -> a Core ML package for the Neural Engine (fp16).

The queues stay outside: the model takes this frame's two image pairs, the 8 history features and the conditioning values, and
returns the 18452 outputs. Every operation between those is the graph's, in the precision the graph gives it (the encoder's last norm
is in float32, which Core ML runs on the CPU) or better. Rounding inside the Neural Engine is its own, so outputs are close to MLX's,
not the same bits. Three things there would cost far more than rounding, and are written differently for it:
- Its GELU and sigmoid are coarse tables, off by up to 0.006 and 0.003. In the policy they are spelled out instead (`hinge`). The
  encoder keeps the engine's GELU: spelled out it takes 14 ms more, for features that are 0.32% off instead of 0.35%.
- It rounds attention scores to half precision before the softmax, which the GPU doesn't. Impala's reach 971, where half precision has
  steps of 0.5. Taking the mean key off every key changes no probability and leaves scores of about 10.
- What works on one token, the lane line and other heads, is small and runs on the CPU, whose half precision matmuls round 4 to 24 times
  worse than the GPU's, so it is in float32.
--float32 converts everything in float32 for the CPU instead: far too slow to drive with, but what is left between it and MLX is
rounding alone, so it tells whether the conversion is faithful.
  python tools/coreml/convert.py MODEL_DIR OUT.mlpackage [--float32]"""
import json, struct, sys
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

src, out, WIDE = Path(sys.argv[1]), sys.argv[2], '--float32' in sys.argv
REAL, KIND = (np.float32, types.fp32) if WIDE else (np.float16, types.fp16)
graph = json.loads((src / 'graph.json').read_text())
raw = np.memmap(src / 'weights.safetensors', dtype='u1', mode='r'); n = struct.unpack('<Q', raw[:8].tobytes())[0]; head = json.loads(raw[8:8 + n].tobytes())
DT = {'F16': '<f2', 'F32': '<f4', 'I64': '<i8', 'I32': '<i4', 'BOOL': '?', 'U8': 'u1'}
W = {k: np.frombuffer(raw[8 + n + v['data_offsets'][0]:8 + n + v['data_offsets'][1]].tobytes(), DT[v['dtype']]).reshape(v['shape']) for k, v in head.items() if k != '__metadata__'}
made = {o: node for node in graph['nodes'] for o in node['outputs']}
users = lambda x: [n for n in graph['nodes'] if x in n['inputs']]
def after(x, *ops):      # what comes out of a chain of operations
    for op in ops: x = next(n for n in users(x) if n['op'] == op)['outputs'][0]
    return x
[gather] = [n for n in graph['nodes'] if n['op'] == 'GatherND']; [longest] = [n for n in graph['nodes'] if n['op'] == 'ReduceMax']
IMG = next(n['outputs'][0] for n in graph['nodes'] if n['op'] == 'Cast' and [u['op'] for u in users(n['outputs'][0])] == ['Sub'])      # the images, before their mean is taken off
HIST = after(gather['outputs'][0], 'Transpose')      # [1, 9, 32, 512] features: 8 from the history, then this frame's
FEAT = made[made[made[gather['inputs'][0]]['inputs'][0]]['inputs'][1]]['inputs'][0]
OUT = made['outputs']['inputs'][0]
# The conditioning: 200 desire values for each of the 9 frames, 2 for the traffic side, 2 for the delays. Impala v1.2 joins them, the others use each.
DESIRE = after(longest['outputs'][0], 'Transpose', 'Cast', 'Gather', 'Reshape'); TRAFFIC, ACTION = after('traffic_convention', 'Cast'), after('action_t', 'Cast')
COND = next((n['outputs'][0] for n in users(DESIRE) if n['op'] == 'Concat'), None)
GIVEN = (IMG, COND) if COND else (IMG, DESIRE, TRAFFIC, ACTION)

def need(name, seen):
    if name in seen or name in W or name in GIVEN or not name: return
    seen.add(name)
    for i in ([FEAT] if name == HIST else made[name]['inputs']): need(i, seen)
wanted = set(); need(OUT, wanted)
real = lambda a: a.astype(REAL) if a.dtype.kind == 'f' else a

# GELU (its tanh form) and SiLU are max(x, 0) - u * exp(m(u)) with u = |x|, m a smooth function: here as a polynomial, fitted for the smallest
# error of the whole (0.00007 and 0.0001). Both ends come out exact, so no error leans one way and adds up over a thousand units.
GELU, SILU = (12, [-.691093, -.804969, -.316372, -.0275366]), (13, [-.696767, -.480364, -.158078, .0234245, -.00159341, 3.58882e-5])
def hinge(x, shape):
    (end, m), h = shape, np.float16; u = mb.minimum(x=mb.abs(x=x), y=h(end)); r = h(m[-1])
    for c in m[-2::-1]: r = mb.add(x=mb.mul(x=u, y=r), y=h(c))
    return mb.sub(x=mb.relu(x=x), y=mb.mul(x=u, y=mb.exp(x=r)))
def to_softmax(x):      # attention scores: only scaled and masked before their softmax
    while len(users(x)) == 1 and users(x)[0]['op'] in ('Mul', 'Where'): x = users(x)[0]['outputs'][0]
    return [n['op'] for n in users(x)] == ['Softmax']

@mb.program(input_specs=[mb.TensorSpec((1, 24, 128, 256), KIND), mb.TensorSpec((1, 8, 32, 512), KIND), mb.TensorSpec((1, 9, 204), KIND)], opset_version=ct.target.macOS15)
def policy(images, history, condition):
    env = {IMG: images}
    if COND: env[COND] = condition
    else:
        part = lambda a, b, frames: mb.slice_by_index(x=condition, begin=[0, 0, a], end=[1, frames, b])
        env.update({DESIRE: part(0, 200, 9), TRAFFIC: mb.squeeze(x=part(200, 202, 1), axes=[1]), ACTION: mb.squeeze(x=part(202, 204, 1), axes=[1])})
    val = lambda x: env[x] if x in env else W[x]
    const = lambda x: x in W and x not in env
    kind = lambda x: np.float32 if val(x).dtype == types.fp32 else np.float16      # of a computed value
    for node in graph['nodes']:
        name = node['outputs'][0]
        if HIST not in env and FEAT in env: env[HIST] = mb.concat(values=[history, mb.expand_dims(x=env[FEAT], axes=[1])], axis=1)
        if not any(o in wanted for o in node['outputs']) or name in env: continue
        op, a, I = node['op'], node['attrs'], node['inputs']
        if all(const(i) or not i for i in I):      # masks, position embeddings, conditioning that never changes
            x = [W[i] for i in I if i]
            W[name] = {'Not': lambda: ~x[0], 'Unsqueeze': lambda: np.expand_dims(x[0], tuple(x[1])), 'Reshape': lambda: x[0].reshape(x[1]), 'Add': lambda: (x[0] + x[1]), 'Cast': lambda: x[0].astype('f4'),
                       'Gemm': lambda: x[0] @ x[1].astype('f4').T + (x[2].astype('f4') if len(x) > 2 else 0), 'Sigmoid': lambda: 1 / (1 + np.exp(-x[0])), 'Mul': lambda: x[0] * x[1],
                       'Gather': lambda: np.take(x[0], x[1], a.get('axis', 0))}[op](); continue
        ints = lambda k: [int(v) for v in np.atleast_1d(W[I[k]])]
        if op in ('Add', 'Sub', 'Mul', 'Div'):
            t = next(kind(i) for i in I if not const(i)); x, y = (np.asarray(val(i)).astype(t) if const(i) else val(i) for i in I)
            r = {'Add': mb.add, 'Sub': mb.sub, 'Mul': mb.mul, 'Div': mb.real_div}[op](x=x, y=y)
        elif op == 'Cast': r = val(I[0]) if WIDE else mb.cast(x=val(I[0]), dtype={1: 'fp32', 10: 'fp16'}[a['to']])
        elif op in ('Contiguous', 'Identity'): r = val(I[0])
        elif op == 'Conv':
            d = a['pads']; r = mb.conv(x=val(I[0]), weight=real(W[I[1]]), bias=real(W[I[2]]), strides=a['strides'], pad_type='custom', pad=[d[0], d[2], d[1], d[3]], groups=a['group'])
        elif op == 'Transpose': r = mb.transpose(x=val(I[0]), perm=a['perm'])
        elif op == 'LayerNormalization':
            t = kind(I[0]); gamma = W[I[1]].astype(t); r = mb.layer_norm(x=val(I[0]), axes=[-1], gamma=gamma, beta=W[I[2]].astype(t) if len(I) > 2 and I[2] else np.zeros_like(gamma), epsilon=t(a['epsilon']))
        elif op == 'Gelu':
            tanh = a.get('approximate') == 'tanh'
            r = hinge(val(I[0]), GELU) if tanh and kind(I[0]) == np.float16 else mb.gelu(x=val(I[0]), mode='TANH_APPROXIMATION' if tanh else 'EXACT')
        elif op == 'MatMul' and const(I[1]): r = mb.linear(x=val(I[0]), weight=W[I[1]].T.astype(kind(I[0])).copy())
        elif op == 'MatMul':
            y = val(I[1])
            if kind(I[0]) == np.float16 and to_softmax(name): y = mb.sub(x=y, y=mb.reduce_mean(x=y, axes=[-1], keep_dims=True))      # [..., 64, keys]
            r = mb.matmul(x=val(I[0]), y=y)
        elif op == 'Gemm':
            assert (a.get('transA', 0), a.get('transB', 0), a.get('alpha', 1), a.get('beta', 1)) == (0, 1, 1, 1)
            t = kind(I[0]); w = W[I[1]].astype(t); r = mb.linear(x=val(I[0]), weight=w, bias=W[I[2]].astype(t) if len(I) > 2 and I[2] else np.zeros(len(w), t))
        elif op == 'Reshape': r = mb.reshape(x=val(I[0]), shape=ints(1))
        elif op == 'Sigmoid':
            [times] = users(name); assert times['op'] == 'Mul' and I[0] in times['inputs']      # SiLU
            if kind(I[0]) == np.float16: env[times['outputs'][0]] = hinge(val(I[0]), SILU); continue
            r = mb.sigmoid(x=val(I[0]))
        elif op == 'ReduceMean': r = mb.reduce_mean(x=mb.cast(x=val(I[0]), dtype='fp32'), axes=ints(1), keep_dims=bool(a['keepdims']))
            # the lane line and other heads of all but Impala v1.2 start here. In half precision the M4's Neural Engine compiler refuses the whole model.
        elif op == 'Softmax': r = mb.softmax(x=val(I[0]), axis=-1)
        elif op == 'Where': r = mb.add(x=val(I[2]), y=np.where(W[I[0]], REAL(-4e4), REAL(0)))   # masked scores: exp of this is zero in either precision, and -inf is not safe on every unit
        elif op == 'Squeeze': r = mb.squeeze(x=val(I[0]), axes=ints(1))
        elif op == 'Unsqueeze': r = mb.expand_dims(x=val(I[0]), axes=ints(1))
        elif op == 'Gather' and val(I[0]).shape[a['axis']] == 1 and W[I[1]].ndim == 0: r = mb.squeeze(x=val(I[0]), axes=[a['axis']])
        elif op == 'Gather':
            r = mb.gather(x=val(I[0]), indices=np.int32(W[I[1]]) % val(I[0]).shape[a['axis']], axis=a['axis'])
            if r.shape == (1, 512): r = mb.cast(x=r, dtype='fp32')      # the token a head reads
        elif op == 'Slice':
            x = val(I[0]); lo, hi = [0] * x.rank, list(x.shape)
            for start, end, axis in zip(ints(1), ints(2), ints(3)): lo[axis], hi[axis], _ = slice(start, end).indices(x.shape[axis])
            assert ints(4) == [1] * len(ints(3)); r = mb.slice_by_index(x=x, begin=lo, end=hi)
        elif op == 'Tanh':
            assert kind(I[0]) == np.float32; r = mb.tanh(x=val(I[0]))      # in a head; the Neural Engine's is a coarse table too
        elif op == 'Expand': r = mb.tile(x=val(I[0]), reps=[max(1, t // s) for s, t in zip(val(I[0]).shape, ints(1))])
        elif op == 'Concat': r = mb.concat(values=[real(W[i]) if const(i) else mb.cast(x=val(i), dtype='fp16') if not WIDE and kind(i) == np.float32 else val(i) for i in I], axis=a['axis'])
        elif op == 'Split':
            for o, t in zip(node['outputs'], mb.split(x=val(I[0]), num_splits=len(node['outputs']), axis=a['axis'])): env[o] = t
            continue
        else: raise SystemExit(f'no rule for {op} ({node["name"]})')
        env[name] = r
    return mb.identity(x=env[OUT], name='outputs')

model = ct.convert(policy, convert_to='mlprogram', compute_precision=ct.precision.FLOAT32,      # as written above; the default would lower float32 to fp16
                   compute_units=ct.ComputeUnit.CPU_ONLY if WIDE else ct.ComputeUnit.CPU_AND_NE, minimum_deployment_target=ct.target.macOS15,
                   outputs=[ct.TensorType(name='outputs', dtype=REAL)], skip_model_load=True)
# Where the conditioning values meet the first weights, half precision overflows from about this much on, and the outputs MLX gives are not
# numbers. The Neural Engine hides that, and NaN too: the app checks its inputs against this instead.
def first(x):      # the weights a conditioning value meets first
    return [w for n in users(x) if n['outputs'][0] in wanted for w in ([np.abs(W[n['inputs'][1]].astype('f8'))] if n['op'] in ('MatMul', 'Gemm') else first(n['outputs'][0]))]
met = [first(x) for x in GIVEN[1:]]; assert all(met); met = [w[512:] if COND else w for ws in met for w in ws]
model.user_defined_metadata['condition_limit'] = str(round(6e4 / max(w.max() for w in met), 1))
model.save(out); print('saved', out, 'ops', len(policy.functions['main'].operations))
