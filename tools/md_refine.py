#!/usr/bin/env python3
"""
Mountain Dew / Train Track: add the action refinement those models have and the reference
architecture (Cinque Terre) lacks, after tools/pkl2weights.py has taken their other weights.

In the compiled model, a third temporal summarizer (the on-policy one's structure, its own
weights) reads the same inputs; its summary, plus an embedding of the action head's first two
outputs, goes through one more hydra head whose 512 -> 2 output corrects those two outputs:

  e      = W2 @ silu(W1 @ action[:2] + b1)
  s      = summary' + e                      (summary' from the copied summarizer)
  h      = s + c_proj(gelu(c_fc(norm(s))))
  action = concat(action[:2] + Wf @ h + bf, action[2:])

The copied summarizer's weights are the artifact's buffers nothing else claimed, placed where the
same kernels read the on-policy summarizer's buffers in the same order.

  python3 tools/md_refine.py Models/pkl/mdv3.pkl Models/mountain_dew Models/mountain_dew_v3
"""
import argparse
import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pkl2weights as P  # noqa: E402
from safetensors_io import write_safetensors  # noqa: E402

PREFIX = "model/refine."


def kernel_reads(header: dict):
  """span -> [(kernel index, program name, arg position)] for every initialized buffer read."""
  init = {i: tuple(b["init"]) for i, b in enumerate(header["buffers"]) if "init" in b}
  reads = collections.defaultdict(list)
  for k, call in enumerate(header["calls"]):
    if call["kind"] == "program":
      for pos, i in enumerate(call["ins"]):
        if call["args"][i].get("buffer") in init:
          reads[init[call["args"][i]["buffer"]]].append((k, call["name"], pos))
  return reads


def main():
  p = argparse.ArgumentParser()
  p.add_argument("artifact", type=Path)
  p.add_argument("base", type=Path, help="tools/pkl2weights.py output for the same artifact")
  p.add_argument("out", type=Path)
  p.add_argument("--embed", choices=["scaled", "raw"], default="scaled", help="action fed to the embedding: after the scale layer or before")
  p.add_argument("--combine", choices=["add", "replace"], default="add", help="the correction adds to action[:2] or replaces it")
  p.add_argument("--embed-slice", default="0:2", help="which action outputs are embedded")
  p.add_argument("--in-place", action="store_true", help="write over the base (no room for a second copy of the weights)")
  p.add_argument("--reference", type=Path, help="reference.safetensors to check against (default: the base's)")
  p.add_argument("--name", help="display name reported to the device")
  args = p.parse_args()

  header, blob, _ = P.read_artifact(args.artifact)
  graph = json.loads((args.base / "graph.json").read_text())
  weights = {k: np.array(v) for k, v in P.read_safetensors(args.base / "weights.safetensors").items()}
  report = {r["weight"]: r for r in json.loads((args.base / "match_report.json").read_text())}
  nodes = graph["nodes"]
  producer = {t: i for i, n in enumerate(nodes) for t in n["outputs"]}
  users = collections.defaultdict(list)
  for i, n in enumerate(nodes):
    for t in n["inputs"]:
      users[t].append(i)

  def ancestors(t):
    seen, stack = set(), [t]
    while stack:
      x = stack.pop()
      if x in producer and producer[x] not in seen:
        seen.add(producer[x])
        stack += nodes[producer[x]]["inputs"]
    return seen

  def head_norm(prefix):
    return nodes[users[f"model/{prefix}.norm.weight"][0]]
  on_ln = head_norm("on_policy.temporal_hydra.head_mlp.action")
  on_summary = on_ln["inputs"][0]
  off_summary = head_norm("off_policy.temporal_hydra.head_mlp.plan")["inputs"][0]
  summarizer = sorted(ancestors(on_summary) - ancestors(off_summary))  # the on-policy summarizer's own nodes
  trained = [w for w in dict.fromkeys(t for i in summarizer for t in nodes[i]["inputs"]) if w in weights and weights[w].dtype == np.float16]

  # the buffers nothing claimed, by the kernels that read them
  reads = kernel_reads(header)
  claimed = {tuple(r["span"]) for r in report.values() if r["span"]}
  spans = sorted({tuple(b["init"]) for b in header["buffers"] if "init" in b})
  free = [s for s in spans if s not in claimed and reads[s]]

  def role(s):
    k, name, pos = reads[s][0]
    return (name, pos, s[1] - s[0])

  # the action refinement's own buffers, read after the on-policy action head (final_layer.action)
  last_action = max(k for k, _, _ in reads[tuple(report["model/on_policy.temporal_hydra.final_layer.action.weight"]["span"])])
  tail = sorted((s for s in free if reads[s][0][0] > last_action), key=lambda s: (reads[s][0][0], reads[s][0][2]))
  copy = [s for s in free if s not in tail]
  print(f"{len(trained)} on-policy summarizer weights to copy; {len(copy)} free buffers before the action head, {len(tail)} after")
  for s in tail:
    print(f"  tail k{reads[s][0][0]} {reads[s][0][1][:24]} arg {reads[s][0][2]} {s[1] - s[0]}B")

  # copied summarizer: the free buffer in the same kernel role and order as the on-policy one's
  by_role = collections.defaultdict(list)
  for s in copy:
    by_role[role(s)].append(s)
  for r in by_role.values():
    r.sort(key=lambda s: reads[s][0][0])
  want = collections.defaultdict(list)
  unplaced = []
  for w in trained:
    span = report[w]["span"]
    if span is None or not reads[tuple(span)]:
      unplaced.append(w)
      continue
    want[role(tuple(span))].append(w)
  copied = {}
  for r, ws in want.items():
    ws.sort(key=lambda w: reads[tuple(report[w]["span"])][0][0])
    have = by_role.get(r, [])
    if len(have) == len(ws):
      copied |= dict(zip(ws, have))
    else:
      unplaced += ws
  left = [s for s in copy if s not in copied.values()]
  # the summarizer's last c_proj is fused with the embedding (a different kernel): match by size and order
  for w in sorted(unplaced, key=lambda w: reads[tuple(report[w]["span"])][0][0] if report[w]["span"] else 1e9):
    size = weights[w].nbytes
    fits = [s for s in left if s[1] - s[0] == size] + [s for s in tail if s[1] - s[0] == size and reads[s][0][1].endswith("_512")]
    if fits:
      copied[w] = fits[0]
      (left if fits[0] in left else tail).remove(fits[0])
  missing = [w for w in trained if w not in copied]
  print(f"placed {len(copied)} of {len(trained)}; kept as is (shared constants?): {[m.replace('model/', '') for m in missing]}")
  print(f"free buffers left before the head: {[(reads[s][0][0], reads[s][0][1][:20], s[1] - s[0]) for s in left]}")

  def data(s, shape):
    return blob[s[0]:s[1]].view(np.float16).reshape(shape).copy()

  # tail buffers by kernel: k557 embedding (W1, b1), k558 (c_proj w, c_proj b, W2), k561 norm (w, b), k562 c_fc, k563 c_proj, k564 final (w, b)
  by_kernel = collections.defaultdict(list)
  for s in tail:
    by_kernel[reads[s][0][0]].append(s)
  ks = sorted(by_kernel)
  embed_k, fused_k, norm_k, fc_k, proj_k, final_k = ks[0], ks[1], ks[2], ks[3], ks[4], ks[5]
  W1 = data(sorted(by_kernel[embed_k], key=lambda s: reads[s][0][2])[0], (512, 2))
  b1 = data(sorted(by_kernel[embed_k], key=lambda s: reads[s][0][2])[1], (512,))
  W2 = data(next(s for s in by_kernel[fused_k] if s[1] - s[0] == 512 * 512 * 2), (512, 512))
  nw, nb = (data(s, (512,)) for s in sorted(by_kernel[norm_k], key=lambda s: reads[s][0][2]))
  fc = data(by_kernel[fc_k][0], (1024, 512))
  proj = data(by_kernel[proj_k][0], (512, 1024))
  fw, fb = sorted(by_kernel[final_k], key=lambda s: -(s[1] - s[0]))
  Wf, bf = data(fw, (2, 512)), data(fb, (2,))

  # graph: copy the summarizer under new tensor names, then the embedding, head and correction
  rename = {}
  for i in summarizer:
    for o in nodes[i]["outputs"]:
      rename[o] = "refine/" + o
  for w in trained:
    if w in copied:
      rename[w] = PREFIX + w.split("/", 1)[1]
      weights[rename[w]] = data(copied[w], weights[w].shape)
  new_nodes = []
  for i in summarizer:
    n = nodes[i]
    new_nodes.append(n | {"name": "refine/" + n["name"], "inputs": [rename.get(x, x) for x in n["inputs"]],
                          "outputs": [rename[o] for o in n["outputs"]]})
  final_gemm = nodes[users[on_ln["outputs"][0]][0]]
  action_scaled = nodes[users["model/on_policy.temporal_hydra.final_layer.action.weight"][0]]["outputs"][0]
  action = nodes[users[action_scaled][0]]["outputs"][0]  # after the scale layer
  feed = action if args.embed == "scaled" else action_scaled
  lo, hi = (int(x) for x in args.embed_slice.split(":"))
  for name, value in {"W1": W1, "b1": b1, "W2": W2, "norm.weight": nw, "norm.bias": nb, "c_fc.weight": fc,
                      "c_proj.weight": proj, "final.weight": Wf, "final.bias": bf}.items():
    weights[PREFIX + "head." + name] = value
  for name, value in {"lo": [lo], "hi": [hi], "zero": [0], "two": [2], "four": [4], "axis": [1]}.items():
    weights[PREFIX + "const." + name] = np.array(value, dtype=np.int64)
  c = lambda n: PREFIX + "const." + n  # noqa: E731
  w = lambda n: PREFIX + "head." + n  # noqa: E731
  gemm = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1}

  def node(op, inputs, output, **attrs):
    new_nodes.append({"op": op, "domain": "", "name": "refine/" + output, "inputs": inputs, "outputs": ["refine/" + output], "attrs": attrs})
    return "refine/" + output
  a = node("Slice", [feed, c("lo"), c("hi"), c("axis")], "action_in")
  e1 = node("Gemm", [a, w("W1"), w("b1")], "embed1", **gemm)
  e = node("Mul", [e1, node("Sigmoid", [e1], "embed_gate")], "embed_silu")
  e2 = node("Gemm", [e, w("W2")], "embed2", **gemm)
  s = node("Add", [rename[on_summary], e2], "summary")
  ln = node("LayerNormalization", [s, w("norm.weight"), w("norm.bias")], "norm", **on_ln["attrs"])
  gelu = nodes[users[nodes[users[on_ln["outputs"][0]][0]]["outputs"][0]][0]]
  h = node("Gemm", [node("Gelu", [node("Gemm", [ln, w("c_fc.weight")], "c_fc", **gemm)], "gelu", **gelu["attrs"]), w("c_proj.weight")], "c_proj", **gemm)
  h = node("Add", [h, s], "residual")
  d = node("Gemm", [h, w("final.weight"), w("final.bias")], "delta", **gemm)
  first = node("Slice", [action, c("zero"), c("two"), c("axis")], "action_first")
  rest = node("Slice", [action, c("two"), c("four"), c("axis")], "action_rest")
  fixed = node("Add", [first, d], "action_first_fixed") if args.combine == "add" else d
  out = node("Concat", [fixed, rest], "action", axis=1)
  del final_gemm
  # the refined action goes where the action head's went
  at = max(users[action])
  for i in users[action]:
    nodes[i]["inputs"] = [out if x == action else x for x in nodes[i]["inputs"]]
  graph["nodes"] = nodes[:at] + new_nodes + nodes[at:]
  if args.name:
    graph["metadata"]["model_name"] = args.name
  out = args.base if args.in_place else args.out
  out.mkdir(parents=True, exist_ok=True)
  reference = Path(args.reference or args.base / "reference.safetensors")
  if args.in_place:
    del blob, header  # the weights are copies by now
    (args.base / "weights.safetensors").unlink()
  (out / "graph.json").write_text(json.dumps(graph))
  write_safetensors(out / "weights.safetensors", weights)
  if reference.resolve() != (out / "reference.safetensors").resolve():
    shutil.copy(reference, out / "reference.safetensors")
  print(f"wrote {out}: {len(new_nodes)} nodes added")


if __name__ == "__main__":
  main()
