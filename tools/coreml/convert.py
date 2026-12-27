"""One of comma's big driving models, as graph.json + weights.safetensors -> a Core ML package for the Neural Engine (fp16).

The queues stay outside: the model takes this frame's two image pairs, the 8 history features and the conditioning values, and
returns either `(sent_outputs [1, 2068] fp32, hidden_state [1, 16384] fp16)` (default ANE path, collapsing the graph into
2 compute segments: 1 single ANE backbone -> 1 tiny fp32 CPU head tail) or `outputs [1, 18452]` (`--float32` reference).

Key ANE optimizations & accuracy protections:
- Built-in GELU and sigmoid on the Neural Engine are coarse tables, off by up to 0.006 and 0.003. Policy layers spell them
  out as exact-to-rounding `hinge` polynomials; the encoder keeps built-in GELU (14 ms saved for 0.03% feature diff).
- Attention scores round to fp16 before softmax; subtracting the mean key from every key preserves probabilities and keeps
  scores around ~10 instead of ~971.
- 5D QKV attention reshape/transpose/split/squeeze blocks are rewritten as pure 4D (`split(axis=-1)` + `reshape([1,S,H,D])`
  + `transpose([0,2,1,3])` before `q_norm`/`k_norm`), eliminating 42 Squeeze ops and 14 5D transposes with identical accuracy.
- The encoder's final LayerNorm (`[1, 32, 512]`) folds its affine scale/bias and stays on ANE in fp16, eliminating the
  encoder->policy ANE<->CPU partition transition while improving accuracy vs fp32 reference.
- All single-token policy heads are topologically deferred after the ANE backbone and fused (Gemm + scale_layer) into compact
  fp32 linear projections returning `sent_outputs` directly in fp32 (no extra fp32->fp16->fp32 round-trip or ANE re-entry).
- Uniform image normalization `(x - mean) / std` is recorded in `input_norm` metadata so the host performs it bit-identically
  in its UInt8->Float16 LUT during frame preparation, eliminating 2 full-image ANE passes.
- A policy stack whose last transformer block is only read at one token computes that block's query, attention row and MLP for
  that token alone; keys and values still cover every token (`--no-single-query` turns this off).
- Unmasked attentions (spatial blocks and single-query final temporal rows) use macOS 15 `scaled_dot_product_attention`,
  with the mean key still subtracted first (`--no-sdpa`); masked blocks keep explicit matmul+mask+softmax because Core ML's
  iOS18 ANE SDPA lowering drops constant masks.
- Queries, keys and values are reshaped and transposed together, then split: a third of the transposes (`--no-packed-qkv`).
- The conditioning is projected once per frame and added to the projected features, instead of being tiled over the 32 tokens
  and concatenated to them (`--no-factor-cond`).
- `--float32` converts everything in float32 for the CPU instead (single `outputs` tensor) for faithful reference checks.
  python tools/coreml/convert.py MODEL_DIR OUT.mlpackage [--float32] [--no-single-query] [--no-sdpa] [--no-packed-qkv] [--no-factor-cond]"""
import json, struct, sys
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

src, out, FLAGS = Path(sys.argv[1]), sys.argv[2], set(sys.argv[3:])
if FLAGS - {'--float32', '--no-single-query', '--no-sdpa', '--no-packed-qkv', '--no-factor-cond'}: raise SystemExit(f'unknown option in {sorted(FLAGS)}')
WIDE = '--float32' in FLAGS
SINGLE_QUERY, SDPA, PACKED_QKV, FACTOR_COND = (not WIDE and f'--no-{f}' not in FLAGS for f in ('single-query', 'sdpa', 'packed-qkv', 'factor-cond'))
REAL, KIND = (np.float32, types.fp32) if WIDE else (np.float16, types.fp16)
graph = json.loads((src / 'graph.json').read_text())
raw = np.memmap(src / 'weights.safetensors', dtype='u1', mode='r'); n = struct.unpack('<Q', raw[:8].tobytes())[0]; head = json.loads(raw[8:8 + n].tobytes())
DT = {'F16': '<f2', 'F32': '<f4', 'I64': '<i8', 'I32': '<i4', 'BOOL': '?', 'U8': 'u1'}
W = {k: np.frombuffer(raw[8 + n + v['data_offsets'][0]:8 + n + v['data_offsets'][1]].tobytes(), DT[v['dtype']]).reshape(v['shape']).copy()
     for k, v in head.items() if k != '__metadata__'}
nodes = graph['nodes']
made = {o: node for node in nodes for o in node['outputs']}
users_map = {}
for nd in nodes:
    for inp in nd['inputs']:
        if inp:
            users_map.setdefault(inp, []).append(nd)
users = lambda x: users_map.get(x, [])

def after(x, *ops):      # what comes out of a chain of operations
    for op in ops: x = next(n for n in users(x) if n['op'] == op)['outputs'][0]
    return x

[gather] = [n for n in nodes if n['op'] == 'GatherND']; [longest] = [n for n in nodes if n['op'] == 'ReduceMax']
IMG = next(n['outputs'][0] for n in nodes if n['op'] == 'Cast' and [u['op'] for u in users(n['outputs'][0])] == ['Sub'])
HIST = after(gather['outputs'][0], 'Transpose')      # [1, 9, 32, 512] features: 8 from the history, then this frame's
FEAT = made[made[made[gather['inputs'][0]]['inputs'][0]]['inputs'][1]]['inputs'][0]
OUT = made['outputs']['inputs'][0]
DESIRE = after(longest['outputs'][0], 'Transpose', 'Cast', 'Gather', 'Reshape'); TRAFFIC, ACTION = after('traffic_convention', 'Cast'), after('action_t', 'Cast')
COND = next((n['outputs'][0] for n in users(DESIRE) if n['op'] == 'Concat'), None)
GIVEN = (IMG, COND) if COND else (IMG, DESIRE, TRAFFIC, ACTION)

def need(name, seen):
    if name in seen or name in W or name in GIVEN or not name: return
    seen.add(name)
    for i in ([FEAT] if name == HIST else made[name]['inputs']): need(i, seen)
wanted = set(); need(OUT, wanted)
real = lambda a: a.astype(REAL) if a.dtype.kind == 'f' else a

# --- L2/L5 safe graph pattern analysis (fp16 ANE path only) ---
skip_nodes, alias_input = set(), {}
input_norm_meta = None
enc_norm_info, enc_norm_skip = None, set()
qkv_4d_map, qkv_4d_skip = {}, set()
single_query, single_token, factored_cond, rewritten = {}, {}, {}, set()      # `rewritten`: nodes whose work another node's rewrite does
head_stages, head_branch_nodes, fused_head_skip = [], set(), set()
split_outputs = False
ordered_nodes = nodes
cat_out_node = made[OUT]
hidden_slice = graph.get('metadata', {}).get('output_slices', {}).get('hidden_state')
hidden_tensor_name = None

if not WIDE:
    # 1. Offload uniform Sub(_mean) + Div(_std) to host exact fp16 LUT via `input_norm` metadata.
    sub_n = next((nd for nd in users(IMG) if nd['op'] == 'Sub'), None)
    if sub_n and len(users(sub_n['outputs'][0])) == 1 and users(sub_n['outputs'][0])[0]['op'] == 'Div':
        div_n = users(sub_n['outputs'][0])[0]
        if sub_n['inputs'][1] in W and div_n['inputs'][1] in W:
            mean_w, std_w = W[sub_n['inputs'][1]].astype(np.float64), W[div_n['inputs'][1]].astype(np.float64)
            if np.all(mean_w == mean_w.flat[0]) and np.all(std_w == std_w.flat[0]) and std_w.flat[0] != 0:
                skip_nodes.update([sub_n['name'], div_n['name']])
                alias_input[div_n['outputs'][0]] = IMG
                input_norm_meta = f"{float(mean_w.flat[0]):g},{float(std_w.flat[0]):g}"

    # 2. Keep encoder final norm (`Cast(fp32) -> Transpose -> Reshape -> LayerNorm -> Mul -> Add -> Cast(fp16)`)
    #    on ANE in fp16 with folded affine scale/bias (eliminates Encoder->Policy ANE<->CPU partition).
    for nd in nodes:
        if nd['op'] == 'Cast' and nd['attrs'].get('to') == 1 and nd['outputs'][0] in wanted:
            u1 = users(nd['outputs'][0])
            if len(u1) == 1 and u1[0]['op'] == 'Transpose':
                u2 = users(u1[0]['outputs'][0])
                if len(u2) == 1 and u2[0]['op'] == 'Reshape':
                    u3 = users(u2[0]['outputs'][0])
                    if len(u3) == 1 and u3[0]['op'] == 'LayerNormalization':
                        u4 = users(u3[0]['outputs'][0])
                        if len(u4) == 1 and u4[0]['op'] == 'Mul':
                            u5 = users(u4[0]['outputs'][0])
                            if len(u5) == 1 and u5[0]['op'] == 'Add':
                                u6 = users(u5[0]['outputs'][0])
                                if len(u6) == 1 and u6[0]['op'] == 'Cast' and u6[0]['attrs'].get('to') == 10:
                                    ln_n, mul_n, add_n = u3[0], u4[0], u5[0]
                                    g_mul = mul_n['inputs'][1] if mul_n['inputs'][0] == ln_n['outputs'][0] else mul_n['inputs'][0]
                                    b_add = add_n['inputs'][1] if add_n['inputs'][0] == mul_n['outputs'][0] else add_n['inputs'][0]
                                    ln_beta_ok = len(ln_n['inputs']) <= 2 or not ln_n['inputs'][2] or ln_n['inputs'][2] in W
                                    if (u2[0]['inputs'][1] in W and ln_n['inputs'][1] in W and ln_beta_ok
                                            and g_mul in W and b_add in W
                                            and ln_n['attrs'].get('axis', -1) in (-1, len(np.atleast_1d(W[u2[0]['inputs'][1]])) - 1)):
                                        enc_norm_info = {'cast_in': nd, 'trans': u1[0], 'reshape': u2[0],
                                                         'ln': ln_n, 'mul': mul_n, 'add': add_n, 'cast_out': u6[0],
                                                         'g_mul': g_mul, 'b_add': b_add}
                                        enc_norm_skip.update(enc_norm_info[k]['name'] for k in ('trans', 'reshape', 'ln', 'mul', 'add', 'cast_out'))
                                        break

    # 3. Rewrite 5D QKV attention split (`Reshape([1,S,3,H,D]) -> Transpose([2,0,3,1,4]) -> Split -> 3x Squeeze`)
    #    as pure 4D (`split(axis=-1) -> reshape([1,S,H,D]) -> transpose([0,2,1,3])`), preserving post-transpose
    #    `q_norm`/`k_norm` layout for exact ANE precision.
    for nd in nodes:
        if nd['op'] != 'Reshape' or nd['inputs'][1] not in W or nd['outputs'][0] not in wanted: continue
        sh = [int(v) for v in np.atleast_1d(W[nd['inputs'][1]])]
        if len(sh) != 5 or sh[0] != 1 or sh[2] != 3: continue
        u1 = users(nd['outputs'][0])
        if len(u1) != 1 or u1[0]['op'] != 'Transpose' or u1[0]['attrs'].get('perm') != [2, 0, 3, 1, 4]: continue
        u2 = users(u1[0]['outputs'][0])
        if len(u2) != 1 or u2[0]['op'] != 'Split' or len(u2[0]['outputs']) != 3: continue
        sp = u2[0]
        sqs = [users(o)[0] for o in sp['outputs'] if len(users(o)) == 1 and users(o)[0]['op'] == 'Squeeze']
        if len(sqs) != 3: continue
        q_ln = users(sqs[0]['outputs'][0])[0] if len(users(sqs[0]['outputs'][0])) == 1 and users(sqs[0]['outputs'][0])[0]['op'] == 'LayerNormalization' else None
        k_ln, k_tr = None, None
        uk = users(sqs[1]['outputs'][0])
        if len(uk) == 1 and uk[0]['op'] == 'LayerNormalization':
            k_ln = uk[0]
            uk2 = users(k_ln['outputs'][0])
            if len(uk2) == 1 and uk2[0]['op'] == 'Transpose' and uk2[0]['attrs'].get('perm') == [0, 1, 3, 2]: k_tr = uk2[0]
        elif len(uk) == 1 and uk[0]['op'] == 'Transpose' and uk[0]['attrs'].get('perm') == [0, 1, 3, 2]:
            k_tr = uk[0]
        qkv_4d_map[nd['name']] = {'shape': sh, 'sqs': sqs, 'q_ln': q_ln, 'k_ln': k_ln, 'k_tr': k_tr}
        qkv_4d_skip.update(s['name'] for s in [u1[0], sp] + sqs + [x for x in (q_ln, k_ln, k_tr) if x is not None])

    # 3b. Follow each of those attentions to its end, and, where only one token of the block's result is read, the block to its end.
    only = lambda x, op: users(x)[0] if len(users(x)) == 1 and users(x)[0]['op'] == op else None      # the one operation that reads x
    other = lambda node, x: node['inputs'][1] if node['inputs'][0] == x else node['inputs'][0]
    fixed = lambda x: W[x] if x in W else ~W[made[x]['inputs'][0]] if x in made and made[x]['op'] == 'Not' and made[x]['inputs'][0] in W else None

    def attention(pat):      # MatMul(q, k) -> Mul(scale) -> [Where(mask)] -> Softmax -> MatMul(v)
        q, v = (pat['q_ln'] or pat['sqs'][0])['outputs'][0], pat['sqs'][2]['outputs'][0]
        if pat['k_tr'] is None or not (qk := only(q, 'MatMul')) or qk['inputs'] != [q, pat['k_tr']['outputs'][0]] or only(qk['inputs'][1], 'MatMul') is not qk: return None
        if not (mul := only(qk['outputs'][0], 'Mul')) or (scale := fixed(other(mul, qk['outputs'][0]))) is None or scale.size != 1: return None
        inner, x, blocked, S = [qk, mul], mul['outputs'][0], None, pat['shape'][1]
        if where := only(x, 'Where'):
            blocked, low = fixed(where['inputs'][0]), fixed(where['inputs'][1])
            if where['inputs'][2] != x or blocked is None or blocked.dtype != bool or blocked.size != S * S or blocked.shape[-2:] != (S, S) or low is None or not np.all(low <= -4e4): return None
            blocked = blocked.reshape(1, 1, S, S); inner.append(where); x = where['outputs'][0]
        if not (soft := only(x, 'Softmax')) or soft['attrs'].get('axis', -1) not in (-1, 3): return None
        if not (av := only(soft['outputs'][0], 'MatMul')) or av['inputs'] != [soft['outputs'][0], v] or only(v, 'MatMul') is not av: return None
        return {'inner': inner + [soft, av], 'scale': float(scale.reshape(-1)[0]), 'blocked': blocked, 'out': av['outputs'][0]}

    def dense(x):      # MatMul(weights) -> Add(bias) that alone reads x: its two operations, weights as `linear` takes them, and bias
        mat = only(x, 'MatMul'); add = mat and mat['inputs'][0] == x and mat['inputs'][1] in W and only(mat['outputs'][0], 'Add')
        return (mat, add, W[mat['inputs'][1]].T, W[other(add, mat['outputs'][0])]) if add and other(add, mat['outputs'][0]) in W else None

    def last_block(reshape, pat, att):      # x -> LN -> QKV -> attention -> projection -> + x -> LN -> MLP -> + -> Gather(one token)
        _, S, _, H, D = pat['shape']; add = made.get(reshape['inputs'][0]); mat = add and add['op'] == 'Add' and next((made[i] for i in add['inputs'] if i in made), None)
        ln1 = mat and mat['op'] == 'MatMul' and made.get(mat['inputs'][0])
        if not ln1 or ln1['op'] != 'LayerNormalization' or not (qkv := dense(ln1['outputs'][0])) or qkv[1] is not add or only(add['outputs'][0], 'Reshape') is not reshape: return None
        x = ln1['inputs'][0]
        if not (tr := only(att['out'], 'Transpose')) or tr['attrs']['perm'] != [0, 2, 1, 3]: return None
        if not (rs := only(tr['outputs'][0], 'Reshape')) or fixed(rs['inputs'][1]) is None or fixed(rs['inputs'][1]).tolist() != [1, S, H * D]: return None
        if not (proj := dense(rs['outputs'][0])) or not (mid := only(proj[1]['outputs'][0], 'Add')) or other(mid, proj[1]['outputs'][0]) != x: return None
        m = mid['outputs'][0]; ln2 = next((u for u in users(m) if u['op'] == 'LayerNormalization'), None)
        if len(users(m)) != 2 or not ln2 or not (fc1 := dense(ln2['outputs'][0])) or not (gelu := only(fc1[1]['outputs'][0], 'Gelu')) or gelu['attrs'].get('approximate') != 'tanh': return None
        if not (fc2 := dense(gelu['outputs'][0])) or not (end := only(fc2[1]['outputs'][0], 'Add')) or other(end, fc2[1]['outputs'][0]) != m: return None
        if not (pick := only(end['outputs'][0], 'Gather')) or pick['attrs'].get('axis', 0) != 1 or fixed(pick['inputs'][1]) is None or fixed(pick['inputs'][1]).ndim != 0: return None
        if any(o in graph_outputs for nd in (mid, end) for o in nd['outputs']) or pick['outputs'][0] not in wanted: return None
        rewritten.update(nd['name'] for nd in [*qkv[:2], reshape, *att['inner'], tr, rs, *proj[:2], mid, ln2, *fc1[:2], gelu, *fc2[:2], end])
        return {'ln1': ln1, 'token': int(fixed(pick['inputs'][1])) % S, 'pat': pat, 'att': att, 'qkv': qkv[2:], 'proj': proj[2:], 'ln2': ln2, 'fc1': fc1[2:], 'fc2': fc2[2:], 'pick': pick['outputs'][0]}

    graph_outputs = {o['name'] for o in graph.get('outputs', [])}
    by_name, sdpa_count = {nd['name']: nd for nd in nodes}, 0
    for nm, pat in qkv_4d_map.items():
        att = attention(pat)
        if not att: continue
        att['fused'] = SDPA and abs(att['scale'] * pat['shape'][4] ** .5 - 1) < 1e-6      # the built-in operation always scales by 1 / sqrt(D)
        block = SINGLE_QUERY and last_block(by_name[nm], pat, att)
        if block:
            single_query[block['ln1']['name']] = block
            row = att['blocked']
            sdpa_count += att['fused'] and (row is None or not row[:, :, block['token']].any())
        elif att['fused']:
            pat['att'] = att; rewritten.update(nd['name'] for nd in att['inner'])
            sdpa_count += att['blocked'] is None

    # 3c. `[features, Expand(Unsqueeze(condition))] -> Concat -> MatMul -> Add`: project each part by its own weights. The condition's
    #     projection is the same for all tokens of a frame, so once per frame is enough.
    if FACTOR_COND:
        for cat in nodes:
            if cat['op'] != 'Concat' or cat['outputs'][0] not in wanted or len(cat['inputs']) != 2 or cat['attrs']['axis'] not in (-1, 3): continue
            feat, wide = cat['inputs']; tile = made.get(wide); lift = tile and tile['op'] == 'Expand' and made.get(tile['inputs'][0])
            if not lift or lift['op'] != 'Unsqueeze' or np.atleast_1d(fixed(lift['inputs'][1])).tolist() != [2]: continue
            times = fixed(tile['inputs'][1])
            if times is None or times.size != 4 or [int(t) for t in times[[0, 1, 3]]] != [1, 1, 1]: continue
            found = []
            for mat in users(cat['outputs'][0]):
                add = mat['op'] == 'MatMul' and mat['inputs'][0] == cat['outputs'][0] and mat['inputs'][1] in W and W[mat['inputs'][1]].ndim == 2 and only(mat['outputs'][0], 'Add')
                if add and other(add, mat['outputs'][0]) in W and W[other(add, mat['outputs'][0])].ndim == 1: found.append((mat, add))
            if not found or len(found) != len(users(cat['outputs'][0])): continue      # the joined tensor is needed anyway
            for mat, add in found:
                factored_cond[add['name']] = {'feat': feat, 'cond': lift['inputs'][0], 'weight': W[mat['inputs'][1]].T, 'bias': W[other(add, mat['outputs'][0])]}
                rewritten.add(mat['name'])
            rewritten.add(cat['name'])
            if len(users(wide)) == 1:
                rewritten.add(tile['name'])
                if len(users(lift['outputs'][0])) == 1: rewritten.add(lift['name'])
    print('matched', len(qkv_4d_map), 'attentions:', len(single_query), 'single-query,', len(qkv_4d_map) - len(single_query) if PACKED_QKV else 0, 'packed QKV,', sdpa_count, 'SDPA;', len(factored_cond), 'factored conditioning projections')

    # 4. Identify pure leaf single-token fp32 head branches (`Gather -> LayerNorm -> Gemm+ -> (Mul scale)* -> cat_8`)
    #    so they can be topologically deferred after the entire ANE backbone and fused per head stage.
    if cat_out_node['op'] == 'Concat' and hidden_slice == [2066, 18450]:
        # Identify the Reshape node feeding `hidden_state` (`[1, 16384]`) into cat_out_node
        for inp_nm in cat_out_node['inputs']:
            prod = made.get(inp_nm)
            if prod and prod['op'] == 'Reshape' and prod['inputs'][1] in W:
                rsh = [int(v) for v in np.atleast_1d(W[prod['inputs'][1]])]
                if rsh == [1, 16384] or rsh == [-1, 16384]:
                    hidden_tensor_name = inp_nm
                    break
        cat_inputs_set = set(cat_out_node['inputs'])
        for nd in nodes:
            if nd['op'] == 'Gather' and nd['outputs'][0] in wanted:
                us = users(nd['outputs'][0])
                if len(us) == 1 and us[0]['op'] == 'LayerNormalization':
                    ln = us[0]
                    gemms = users(ln['outputs'][0])
                    if gemms and all(u['op'] == 'Gemm' for u in gemms):
                        stage_items = []
                        ok = True
                        for gm in gemms:
                            ga = gm['attrs']
                            if (gm['inputs'][1] not in W
                                    or (ga.get('transA', 0), ga.get('transB', 0), ga.get('alpha', 1), ga.get('beta', 1)) != (0, 1, 1, 1)
                                    or (len(gm['inputs']) > 2 and gm['inputs'][2] and gm['inputs'][2] not in W)):
                                ok = False; break
                            gm_us = users(gm['outputs'][0])
                            if len(gm_us) == 1 and gm_us[0]['op'] == 'Mul' and gm_us[0]['outputs'][0] in cat_inputs_set and len(users(gm_us[0]['outputs'][0])) == 1:
                                s_nm = gm_us[0]['inputs'][1] if gm_us[0]['inputs'][0] == gm['outputs'][0] else gm_us[0]['inputs'][0]
                                if s_nm not in W: ok = False; break
                                stage_items.append((gm, gm_us[0], gm_us[0]['outputs'][0]))
                            elif gm['outputs'][0] in cat_inputs_set and len(gm_us) == 1:
                                stage_items.append((gm, None, gm['outputs'][0]))
                            else:
                                ok = False; break
                        if ok:
                            head_branch_nodes.add(nd['name']); head_branch_nodes.add(ln['name'])
                            for gm, ml, _ in stage_items:
                                head_branch_nodes.add(gm['name']); fused_head_skip.add(gm['name'])
                                if ml: head_branch_nodes.add(ml['name']); fused_head_skip.add(ml['name'])
                            head_stages.append((nd, ln, stage_items))
        if head_stages:
            backbone = [nd for nd in nodes if nd['name'] not in head_branch_nodes and nd['name'] != cat_out_node['name']]
            heads = [nd for nd in nodes if nd['name'] in head_branch_nodes]
            ordered_nodes = backbone + heads + [cat_out_node]
            if hidden_tensor_name is not None:
                split_outputs = True

# GELU (its tanh form) and SiLU are max(x, 0) - u * exp(m(u)) with u = |x|, m a smooth function: here as a polynomial, fitted for the smallest
# error of the whole (0.00007 and 0.0001). Both ends come out exact, so no error leans one way and adds up over a thousand units.
GELU, SILU = (12, [-.691093, -.804969, -.316372, -.0275366]), (13, [-.696767, -.480364, -.158078, .0234245, -.00159341, 3.58882e-5])
def hinge(x, shape):
    (end, m), h = shape, np.float16; u = mb.minimum(x=mb.abs(x=x), y=h(end)); r = h(m[-1])
    for c in m[-2::-1]: r = mb.add(x=mb.mul(x=u, y=r), y=h(c))
    return mb.sub(x=mb.relu(x=x), y=mb.mul(x=u, y=mb.exp(x=r)))
def norm(x, ln):        # in fp16
    gamma = W[ln['inputs'][1]].astype(np.float16)
    return mb.layer_norm(x=x, axes=[-1], gamma=gamma, beta=W[ln['inputs'][2]].astype(np.float16) if len(ln['inputs']) > 2 and ln['inputs'][2] else np.zeros_like(gamma), epsilon=np.float16(ln['attrs']['epsilon']))
def split_heads(x, parts, S, H, D):      # [1, S, parts * H * D] -> parts of [1, H, S, D]
    if PACKED_QKV: return mb.split(x=mb.transpose(x=mb.reshape(x=x, shape=[1, S, parts * H, D]), perm=[0, 2, 1, 3]), num_splits=parts, axis=1)
    return [mb.transpose(x=mb.reshape(x=p, shape=[1, S, H, D]), perm=[0, 2, 1, 3]) for p in mb.split(x=x, num_splits=parts, axis=-1)]
def attend(q, k, v, att, blocked):      # keys less their mean: the same probabilities from scores small enough for fp16
    k = mb.sub(x=k, y=mb.reduce_mean(x=k, axes=[-2], keep_dims=True)); mask = None if blocked is None else np.where(blocked, np.float16(-4e4), np.float16(0))
    # Core ML's iOS18 ANE lowering of scaled_dot_product_attention drops constant masks (NK-7: 5.74% driving error across
    # bool/-1e4/-4e4/-inf masks), whereas unmasked SDPA (spatial blocks + single-query final temporal rows) is exact.
    if att['fused'] and blocked is None: return mb.scaled_dot_product_attention(query=q, key=k, value=v)
    scores = mb.mul(x=mb.matmul(x=q, y=k, transpose_y=True), y=np.float16(att['scale']))
    return mb.matmul(x=mb.softmax(x=scores if mask is None else mb.add(x=scores, y=mask), axis=-1), y=v)
def one_token(x, b):      # a transformer block of which only one token's result is read: [1, S, C] -> [1, C]
    _, S, _, H, D = b['pat']['shape']; C, t = H * D, b['token']; half = lambda a: a.astype(np.float16).copy()
    pick = lambda y: mb.slice_by_index(x=y, begin=[0, t, 0], end=[1, t + 1, y.shape[2]])
    dense = lambda y, wb: mb.linear(x=y, weight=half(wb[0]), bias=half(wb[1]))
    y, (w, bias) = norm(x, b['ln1']), b['qkv']
    q = mb.reshape(x=dense(pick(y), (w[:C], bias[:C])), shape=[1, H, 1, D])      # one token: no transpose needed, here or after the attention
    k, v = split_heads(dense(y, (w[C:], bias[C:])), 2, S, H, D)
    if b['pat']['q_ln'] is not None: q = norm(q, b['pat']['q_ln'])
    if b['pat']['k_ln'] is not None: k = norm(k, b['pat']['k_ln'])
    row = b['att']['blocked']; row = None if row is None or not row[:, :, t].any() else row[:, :, t:t + 1]
    r = mb.add(x=pick(x), y=dense(mb.reshape(x=attend(q, k, v, b['att'], row), shape=[1, 1, C]), b['proj']))
    r = mb.add(x=r, y=dense(hinge(dense(norm(r, b['ln2']), b['fc1']), GELU), b['fc2']))
    return mb.squeeze(x=r, axes=[1])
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
    def resolve(x):
        while x in alias_input: x = alias_input[x]
        return x
    val = lambda x: env[resolve(x)] if resolve(x) in env else W[resolve(x)]
    const = lambda x: resolve(x) in W and resolve(x) not in env
    kind = lambda x: np.float32 if val(x).dtype == types.fp32 else np.float16      # of a computed value
    hidden_out_var = None

    for node in ordered_nodes:
        name = node['outputs'][0]
        if HIST not in env and FEAT in env: env[HIST] = mb.concat(values=[history, mb.expand_dims(x=env[FEAT], axes=[1])], axis=1)
        if split_outputs and hidden_out_var is None and hidden_tensor_name in env:
            # Emit `hidden_state` identity inside the ANE segment before the CPU head tail (0 ANE re-entry!).
            hidden_out_var = mb.identity(x=env[hidden_tensor_name], name='hidden_state')
        if not any(o in wanted for o in node['outputs']) or name in env: continue
        if node['name'] in skip_nodes or node['name'] in enc_norm_skip or node['name'] in qkv_4d_skip or node['name'] in fused_head_skip or node['name'] in rewritten: continue
        op, a, I = node['op'], node['attrs'], node['inputs']

        if enc_norm_info and node['name'] == enc_norm_info['cast_in']['name']:
            x = mb.cast(x=val(I[0]), dtype='fp16') if kind(I[0]) == np.float32 else val(I[0])
            xt = mb.transpose(x=x, perm=enc_norm_info['trans']['attrs']['perm'])
            sh = [int(v) for v in np.atleast_1d(W[enc_norm_info['reshape']['inputs'][1]])]
            xr = mb.reshape(x=xt, shape=sh)
            ln_n = enc_norm_info['ln']
            g_mul_w = W[enc_norm_info['g_mul']].astype(np.float64)
            ln_beta = W[ln_n['inputs'][2]].astype(np.float64) if len(ln_n['inputs']) > 2 and ln_n['inputs'][2] else 0.0
            gamma = (W[ln_n['inputs'][1]].astype(np.float64) * g_mul_w).reshape(-1).astype(np.float16)
            beta = (ln_beta * g_mul_w + W[enc_norm_info['b_add']].astype(np.float64)).reshape(-1).astype(np.float16)
            env[enc_norm_info['cast_out']['outputs'][0]] = mb.layer_norm(x=xr, axes=[-1], gamma=gamma, beta=beta, epsilon=np.float16(ln_n['attrs']['epsilon']))
            continue

        if node['name'] in qkv_4d_map:
            pat = qkv_4d_map[node['name']]
            _, S, _, H, D = pat['shape']
            q4, k4, v4 = split_heads(val(I[0]), 3, S, H, D)      # the norms come after the transpose: precision on the Neural Engine depends on it
            if pat['q_ln'] is not None: q4 = norm(q4, pat['q_ln'])
            if pat['k_ln'] is not None: k4 = norm(k4, pat['k_ln'])
            if 'att' in pat: env[pat['att']['out']] = attend(q4, k4, v4, pat['att'], pat['att']['blocked']); continue
            env[(pat['q_ln'] or pat['sqs'][0])['outputs'][0]] = q4
            if pat['k_tr'] is not None: env[pat['k_tr']['outputs'][0]] = mb.transpose(x=k4, perm=[0, 1, 3, 2])
            else: env[(pat['k_ln'] or pat['sqs'][1])['outputs'][0]] = k4
            env[pat['sqs'][2]['outputs'][0]] = v4
            continue

        if node['name'] in single_query:      # its result is what the head's Gather gives
            b = single_query[node['name']]; single_token[b['pick']] = one_token(val(I[0]), b); continue

        if name in single_token:
            env[name] = mb.cast(x=single_token[name], dtype='fp32') if single_token[name].shape == (1, 512) else single_token[name]; continue      # the token a head reads

        if node['name'] in factored_cond:
            f = factored_cond[node['name']]; feat, cond = (mb.cast(x=val(i), dtype='fp16') if kind(i) == np.float32 else val(i) for i in (f['feat'], f['cond'])); w = f['weight'].astype(np.float16); at = feat.shape[-1]
            each = mb.linear(x=cond, weight=w[:, at:].copy())
            env[name] = mb.add(x=mb.linear(x=feat, weight=w[:, :at].copy(), bias=f['bias'].astype(np.float16)), y=mb.expand_dims(x=each, axes=[2])); continue

        if all(const(i) or not i for i in I):      # masks, position embeddings, conditioning that never changes
            x = [W[resolve(i)] for i in I if i]
            W[name] = {'Not': lambda: ~x[0], 'Unsqueeze': lambda: np.expand_dims(x[0], tuple(x[1])), 'Reshape': lambda: x[0].reshape(x[1]), 'Add': lambda: (x[0] + x[1]), 'Cast': lambda: x[0].astype('f4'),
                       'Gemm': lambda: x[0] @ x[1].astype('f4').T + (x[2].astype('f4') if len(x) > 2 else 0), 'Sigmoid': lambda: 1 / (1 + np.exp(-x[0])), 'Mul': lambda: x[0] * x[1],
                       'Gather': lambda: np.take(x[0], x[1], a.get('axis', 0))}[op](); continue

        if head_stages and node['name'] == cat_out_node['name']:
            in_order = {nm: idx for idx, nm in enumerate(I)}
            stage_out_vars = {}
            for _, ln, stage_items in head_stages:
                ln_var = env[ln['outputs'][0]]
                if ln_var.dtype != types.fp32: ln_var = mb.cast(x=ln_var, dtype='fp32')
                ordered_items = sorted(stage_items, key=lambda it: in_order[it[2]])
                ws, bs, widths = [], [], []
                for gm, ml, out_nm in ordered_items:
                    w = W[gm['inputs'][1]].astype(np.float64)
                    b = np.broadcast_to(W[gm['inputs'][2]].astype(np.float64), (len(w),)).copy() if len(gm['inputs']) > 2 and gm['inputs'][2] else np.zeros(len(w), np.float64)
                    if ml is not None:
                        s_nm = ml['inputs'][1] if ml['inputs'][0] == gm['outputs'][0] else ml['inputs'][0]
                        s = W[s_nm].astype(np.float64).reshape(-1)
                        w, b = w * s[:, None], b * s
                    ws.append(w.astype(np.float32)); bs.append(b.astype(np.float32)); widths.append((out_nm, w.shape[0]))
                y_cat = mb.linear(x=ln_var, weight=np.concatenate(ws, axis=0), bias=np.concatenate(bs, axis=0))
                idxs = [in_order[nm] for nm, _ in widths]
                if idxs == list(range(idxs[0], idxs[0] + len(idxs))):
                    stage_out_vars[idxs[0]] = (idxs[-1], y_cat)
                else:
                    off = 0
                    for nm, wid in widths:
                        stage_out_vars[in_order[nm]] = (in_order[nm], mb.slice_by_index(x=y_cat, begin=[0, off], end=[1, off + wid]))
                        off += wid
            if split_outputs:
                sent_parts = []
                idx = 0
                while idx < len(I):
                    if idx in stage_out_vars:
                        end_idx, v = stage_out_vars[idx]; sent_parts.append(v); idx = end_idx + 1
                    else:
                        inp_nm = I[idx]
                        if inp_nm != hidden_tensor_name:
                            sent_parts.append(W[inp_nm].astype(np.float32) if const(inp_nm) else (val(inp_nm) if kind(inp_nm) == np.float32 else mb.cast(x=val(inp_nm), dtype='fp32')))
                        idx += 1
                sent_fp32 = mb.concat(values=sent_parts, axis=1)
                return mb.identity(x=sent_fp32, name='sent_outputs'), (hidden_out_var if hidden_out_var is not None else mb.identity(x=val(hidden_tensor_name), name='hidden_state'))
            else:
                cat_vals = []
                idx = 0
                while idx < len(I):
                    if idx in stage_out_vars:
                        end_idx, v = stage_out_vars[idx]; cat_vals.append(mb.cast(x=v, dtype='fp16')); idx = end_idx + 1
                    else:
                        inp_nm = I[idx]
                        cat_vals.append(real(W[inp_nm]) if const(inp_nm) else mb.cast(x=val(inp_nm), dtype='fp16') if kind(inp_nm) == np.float32 else val(inp_nm))
                        idx += 1
                env[name] = mb.concat(values=cat_vals, axis=a['axis'])
                continue

        ints = lambda k: [int(v) for v in np.atleast_1d(W[resolve(I[k])])]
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

out_types = ([ct.TensorType(name='sent_outputs', dtype=np.float32), ct.TensorType(name='hidden_state', dtype=np.float16)]
             if split_outputs else [ct.TensorType(name='outputs', dtype=REAL)])
model = ct.convert(policy, convert_to='mlprogram', compute_precision=ct.precision.FLOAT32,      # as written above; the default would lower float32 to fp16
                   compute_units=ct.ComputeUnit.CPU_ONLY if WIDE else ct.ComputeUnit.CPU_AND_NE, minimum_deployment_target=ct.target.macOS15,
                   outputs=out_types, skip_model_load=True)
# Where the conditioning values meet the first weights, half precision overflows from about this much on, and the outputs MLX gives are not
# numbers. The Neural Engine hides that, and NaN too: the app checks its inputs against this instead.
def first(x):      # the weights a conditioning value meets first
    return [w for n in users(x) if n['outputs'][0] in wanted for w in ([np.abs(W[n['inputs'][1]].astype('f8'))] if n['op'] in ('MatMul', 'Gemm') else first(n['outputs'][0]))]
met = [first(x) for x in GIVEN[1:]]; assert all(met); met = [w[512:] if COND else w for ws in met for w in ws]
model.user_defined_metadata['condition_limit'] = str(round(6e4 / max(w.max() for w in met), 1))
if input_norm_meta:
    model.user_defined_metadata['input_norm'] = input_norm_meta
model.save(out); print('saved', out, 'ops', len(policy.functions['main'].operations))
