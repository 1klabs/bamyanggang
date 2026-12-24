"""Impala v1.2's or Springbock's graph.json + weights.safetensors -> a Core ML package for the Neural Engine (fp16).

The queues stay outside: the model takes this frame's two image pairs, the 8 history features and the conditioning values, and
returns the 18452 outputs. Every operation between those is the graph's, in the precision the graph gives it (the encoder's last norm
is in float32, which Core ML runs on the CPU) or better: the layers after a policy's last token was picked are small and run on the CPU
too, whose half precision matmuls round 4 to 24 times worse than the GPU's, so they are in float32. Rounding inside the Neural Engine is its own, so outputs are close to MLX's, not the same bits.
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
IMG, HIST = '_to_copy_4', 'index'      # cast images, [1, 9, 32, 512] features
users = lambda x: [n for n in graph['nodes'] if x in n['inputs']]
def after(x, *ops):      # what comes out of a chain of operations
    for op in ops: x = next(n for n in users(x) if n['op'] == op)['outputs'][0]
    return x
OUT = made['outputs']['inputs'][0]
FEAT = made[next(n for n in graph['nodes'] if n['op'] == 'Concat' and '_to_copy_1' in n['inputs'])['inputs'][1]]['inputs'][0]      # this frame's
assert made[HIST]['op'] == 'Transpose' and made[made[HIST]['inputs'][0]]['op'] == 'GatherND'
# The conditioning: 200 desire values for each of the 9 frames, 2 for the traffic side, 2 for the delays. Impala joins them, Springbock uses each.
DESIRE, TRAFFIC, ACTION = after('_to_copy', 'Gather', 'Reshape'), after('_to_copy_2', 'Unsqueeze', 'Gather'), after('_to_copy_3', 'Unsqueeze', 'Gather')
COND = next((n['outputs'][0] for n in users(DESIRE) if n['op'] == 'Concat'), None)
GIVEN = (IMG, COND) if COND else (IMG, DESIRE, TRAFFIC, ACTION)

def need(name, seen):
    if name in seen or name in W or name in GIVEN or not name: return
    seen.add(name)
    for i in ([FEAT] if name == HIST else made[name]['inputs']): need(i, seen)
wanted = set(); need(OUT, wanted)
real = lambda a: a.astype(REAL) if a.dtype.kind == 'f' else a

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
        if all(const(i) or not i for i in I):      # masks, position embeddings
            x = [W[i] for i in I if i]
            W[name] = {'Not': lambda: ~x[0], 'Unsqueeze': lambda: np.expand_dims(x[0], tuple(x[1])), 'Reshape': lambda: x[0].reshape(x[1]), 'Add': lambda: (x[0] + x[1]), 'Cast': lambda: x[0],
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
        elif op == 'Gelu': r = mb.gelu(x=val(I[0]), mode='TANH_APPROXIMATION' if a.get('approximate') == 'tanh' else 'EXACT')
        elif op == 'MatMul' and const(I[1]): r = mb.linear(x=val(I[0]), weight=W[I[1]].T.astype(kind(I[0])).copy())
        elif op == 'MatMul': r = mb.matmul(x=val(I[0]), y=val(I[1]))
        elif op == 'Gemm':
            assert (a.get('transA', 0), a.get('transB', 0), a.get('alpha', 1), a.get('beta', 1)) == (0, 1, 1, 1)
            t = kind(I[0]); w = W[I[1]].astype(t); r = mb.linear(x=val(I[0]), weight=w, bias=W[I[2]].astype(t) if len(I) > 2 and I[2] else np.zeros(len(w), t))
        elif op == 'Reshape': r = mb.reshape(x=val(I[0]), shape=ints(1))
        elif op == 'Sigmoid': r = mb.sigmoid(x=val(I[0]))
        elif op == 'ReduceMean':
            r = mb.reduce_mean(x=val(I[0]), axes=ints(1), keep_dims=bool(a['keepdims']))
            # Springbock's point policy, as small as the layers after a last token. In half precision the M4's Neural Engine compiler refuses the whole model.
            if r.shape == (1, 512) and not WIDE: r = mb.cast(x=r, dtype='fp32')
        elif op == 'Softmax': r = mb.softmax(x=val(I[0]), axis=-1)
        elif op == 'Where': r = mb.add(x=val(I[2]), y=np.where(W[I[0]], REAL(-4e4), REAL(0)))   # masked scores: exp of this is zero in either precision, and -inf is not safe on every unit
        elif op == 'Squeeze': r = mb.squeeze(x=val(I[0]), axes=ints(1))
        elif op == 'Unsqueeze': r = mb.expand_dims(x=val(I[0]), axes=ints(1))
        elif op == 'Gather':
            r = mb.gather(x=val(I[0]), indices=np.int32(W[I[1]]) % val(I[0]).shape[a['axis']], axis=a['axis'])
            if r.shape == (1, 512): r = mb.cast(x=r, dtype='fp32')      # the last token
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
first = [np.abs(W[n['inputs'][1]].astype('f8')) for x in GIVEN[1:] for n in (users('cat_5') if COND else users(x)) if n['op'] in ('MatMul', 'Gemm')]
first = [w[512:] if COND else w for w in first]; assert len(first) == (2 if COND else 6)
model.user_defined_metadata['condition_limit'] = str(round(6e4 / max(w.max() for w in first), 1))
model.save(out); print('saved', out, 'ops', len(policy.functions['main'].operations))
