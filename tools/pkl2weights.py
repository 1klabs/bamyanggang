#!/usr/bin/env python3
"""
Take a big driving model's weights out of a compiled sunnypilot model (the plain tinygrad
artifact, "SPTGPLN1", from sunnypilot_models_v1) when only that is published, not its ONNX.

The artifact has no names or layouts, just the weights as GPU buffers, so this needs a converted
model of the same architecture (tools/onnx2mlx.py output) to match them against: a retrained
model's weights stay close to the ones it was trained from, so each buffer is matched to the
reference weight of the same size it correlates with best. The reference's graph.json is reused
as is; the artifact's own compile-time check (one step's inputs and outputs) becomes
reference.safetensors, so the result is checked like any converted model (swift test).

  python3 tools/pkl2weights.py Models/pkl/mdv3.pkl Models/big_driving Models/mountain_dew --name "Mountain Dew Model v3"

When the reference model's own artifact is at hand too (--reference-artifact; sunnypilot compiles the
models comma publishes as ONNX), the match is by place instead of by value, and exact: the reference
artifact holds each reference weight byte for byte, so it tells which kernel reads which weight, and
the same kernel of the target reads the target's. This also holds for a model trained from another
start (Ass Driving vs Impala v1.2), where values don't correlate.

  python3 tools/pkl2weights.py Models/pkl/adm14.pkl Models/impala-1.2 Models/ass-driving-1.4 \
    --reference-artifact Models/pkl/impala12.pkl --name "Ass Driving Model v1.4"
"""
import argparse
import builtins
import io
import json
import pickle
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from safetensors_io import write_safetensors  # noqa: E402

MAGIC, ALIGNMENT = b"SPTGPLN1", 256
DTYPES = {"F16": np.float16, "F32": np.float32, "I64": np.int64, "BOOL": np.bool_, "U8": np.uint8}


class _DataOnly(pickle.Unpickler):
  """The artifact's metadata is plain data; anything else in a downloaded file is refused."""
  def find_class(self, module, name):
    if module == "builtins" and name in ("dict", "list", "tuple", "set", "frozenset", "str", "bytes", "int", "float", "bool", "complex"):
      return getattr(builtins, name)
    raise pickle.UnpicklingError(f"{module}.{name} is not allowed in model metadata")


def read_artifact(path: Path):
  data = np.memmap(path, dtype=np.uint8, mode="r")
  if bytes(data[:8]) != MAGIC:
    raise SystemExit(f"{path}: not a plain tinygrad artifact")
  n = struct.unpack("<Q", bytes(data[8:16]))[0]
  header = json.loads(bytes(data[16:16 + n]))
  start = 16 + n + -(16 + n) % ALIGNMENT
  part = header["parts"][0]
  blob = data[start + part["blob"][0]:start + part["blob"][1]]
  extras = _DataOnly(io.BytesIO(bytes(data[start + header["extras"][0]:start + header["extras"][1]]))).load()
  return part["header"], blob, extras


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
  data = np.memmap(path, dtype=np.uint8, mode="r")
  n = struct.unpack("<Q", bytes(data[:8]))[0]
  header = json.loads(bytes(data[8:8 + n]))
  header.pop("__metadata__", None)
  return {k: data[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]].view(DTYPES[v["dtype"]]).reshape(v["shape"])
          for k, v in header.items()}


def similarities(buffers: list[np.ndarray], refs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
  """[weight, buffer] similarity: correlation, or for near-constant weights (norm scales, ~1)
  one minus the relative distance, whichever is higher; a 2D weight may also be stored
  transposed (the second array says which won)."""
  M = np.stack([b.astype(np.float32).reshape(-1) for b in buffers])
  n = M.shape[1]
  m_sum, m_sq = M.sum(1, dtype=np.float64), (M.astype(np.float64) ** 2).sum(1)

  def score(C):  # from dot products only: big weights don't fit centered copies
    dot = (C @ M.T).astype(np.float64)
    c_sum, c_sq = C.sum(1, dtype=np.float64), (C.astype(np.float64) ** 2).sum(1)
    cov = dot - np.outer(c_sum, m_sum) / n
    var = np.outer(c_sq - c_sum ** 2 / n, m_sq - m_sum ** 2 / n)
    corr = np.where(var > 0, cov / np.sqrt(np.maximum(var, 1e-30)), 0.0)
    dist = np.sqrt(np.maximum(c_sq[:, None] + m_sq[None, :] - 2 * dot, 0)) / np.maximum(np.sqrt(c_sq), 1e-12)[:, None]
    return np.maximum(corr, 1 - dist)
  S = score(np.stack([w.astype(np.float32).reshape(-1) for w in refs]))
  transposed = np.zeros(S.shape, dtype=bool)
  if all(w.ndim == 2 and min(w.shape) > 1 for w in refs):
    T = score(np.stack([w.astype(np.float32).T.reshape(-1) for w in refs]))
    transposed = T > S + 0.1  # only when clearly better: small matrices correlate either way by chance
    S = np.where(transposed, T, S)
  return S, transposed


def onnx_neighborhoods(graph: dict, weights: set[str], depth: int = 6) -> dict[str, dict[str, int]]:
  """For each weight, the other weights within `depth` nodes of where it's used, and how far."""
  producer = {t: i for i, n in enumerate(graph["nodes"]) for t in n["outputs"]}
  consumers: dict[str, list[int]] = {}
  for i, n in enumerate(graph["nodes"]):
    for t in n["inputs"]:
      consumers.setdefault(t, []).append(i)
  adj = [set() for _ in graph["nodes"]]
  for i, n in enumerate(graph["nodes"]):
    for t in n["inputs"]:
      if t in producer:
        adj[i].add(producer[t]), adj[producer[t]].add(i)
  near = {}
  for w in weights:
    dist = {i: 0 for i in consumers.get(w, [])}
    frontier = list(dist)
    for d in range(1, depth + 1):
      frontier = [j for i in frontier for j in adj[i] if j not in dist]
      for j in frontier:
        dist.setdefault(j, d)
    found: dict[str, int] = {}
    for i, d in dist.items():
      for t in graph["nodes"][i]["inputs"]:
        if t in weights and t != w:
          found[t] = min(found.get(t, d), d)
    near[w] = found
  return near


def kernel_readers(header: dict) -> dict[tuple, int]:
  """How many kernels read each initialized buffer."""
  init = {i: tuple(b["init"]) for i, b in enumerate(header["buffers"]) if "init" in b}
  count: dict[tuple, int] = {}
  for call in header["calls"]:
    if call["kind"] == "program":
      for s in {init[call["args"][i]["buffer"]] for i in call["ins"] if call["args"][i].get("buffer") in init}:
        count[s] = count.get(s, 0) + 1
  return count


def kernel_neighborhoods(header: dict, depth: int = 3) -> dict[tuple, dict[tuple, int]]:
  """The same for the artifact's initialized buffers, over its kernels: a kernel follows the
  last earlier one that wrote what it reads (scratch buffers are reused, so by byte range)."""
  calls = header["calls"]
  init = {i: tuple(b["init"]) for i, b in enumerate(header["buffers"]) if "init" in b}

  def io(call):
    if call["kind"] == "program":
      return [call["args"][i] for i in call["ins"]], [call["args"][i] for i in call["outs"]]
    return call["args"][1:], call["args"][:1]
  writes: dict[int, list[tuple[int, int, int]]] = {}
  adj = [set() for _ in calls]
  reads_init: list[set] = [set() for _ in calls]
  for k, call in enumerate(calls):
    ins, outs = io(call)
    for a in ins:
      if "buffer" not in a:
        continue
      if a["buffer"] in init:
        reads_init[k].add(init[a["buffer"]])
        continue
      lo, hi = a["offset"], a["offset"] + a["nbytes"]
      for w0, w1, j in reversed(writes.get(a["buffer"], [])):
        if w0 < hi and lo < w1:
          adj[k].add(j), adj[j].add(k)
          break
    for a in outs:
      if "buffer" in a:
        writes.setdefault(a["buffer"], []).append((a["offset"], a["offset"] + a["nbytes"], k))
  readers: dict[tuple, list[int]] = {}
  for k, spans in enumerate(reads_init):
    for s in spans:
      readers.setdefault(s, []).append(k)
  near = {}
  for s, ks in readers.items():
    dist = {k: 0 for k in ks}
    frontier = list(dist)
    for d in range(1, depth + 1):
      frontier = [j for i in frontier for j in adj[i] if j not in dist]
      for j in frontier:
        dist.setdefault(j, d)
    found: dict[tuple, int] = {}
    for k, d in dist.items():
      for t in reads_init[k]:
        if t != s:
          found[t] = min(found.get(t, d), d)
    near[s] = found
  return near


def weight_reads(header: dict) -> list[list[tuple[int, tuple]]]:
  """per kernel: (input position, initialized buffer) for every weight it reads"""
  init = {i: tuple(b["init"]) for i, b in enumerate(header["buffers"]) if "init" in b}
  return [[(pos, init[c["args"][i]["buffer"]]) for pos, i in enumerate(c["ins"]) if c["args"][i].get("buffer") in init]
          for c in header["calls"]]


def aligned_kernels(ref_header: dict, header: dict) -> dict[int, int]:
  """reference kernel -> target kernel, over runs of the same programs in the same order"""
  import difflib
  a = [(c["name"], tuple(c["global_size"]), tuple(c["local_size"])) for c in ref_header["calls"]]
  b = [(c["name"], tuple(c["global_size"]), tuple(c["local_size"])) for c in header["calls"]]
  ra, rb = weight_reads(ref_header), weight_reads(header)
  sig = lambda reads: tuple(s[1] - s[0] for _, s in reads)  # noqa: E731
  pairs = {}
  for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
    if tag == "equal":
      pairs.update(zip(range(i1, i2), range(j1, j2)))
    elif tag == "replace":  # a kernel shaped differently (all tokens instead of the last) reading the same weights
      js = [j for j in range(j1, j2) if rb[j]]
      for i in (i for i in range(i1, i2) if ra[i]):
        if js and sig(ra[i]) == sig(rb[js[0]]):
          pairs[i] = js.pop(0)
  return pairs


def by_place(header, blob, ref: dict, ref_header, ref_blob):
  """Each reference weight is found byte for byte in the reference artifact; the kernels that read it
  there name, at the same argument, the target's buffer. Fails rather than guess."""
  ref_spans: dict[int, list[tuple]] = {}
  for s in sorted({tuple(b["init"]) for b in ref_header["buffers"] if "init" in b}):
    ref_spans.setdefault(s[1] - s[0], []).append(s)
  ref_reads, reads = weight_reads(ref_header), weight_reads(header)
  readers: dict[tuple, list[tuple[int, int]]] = {}
  for k, rs in enumerate(ref_reads):
    for pos, s in rs:
      readers.setdefault(s, []).append((k, pos))
  pairs = aligned_kernels(ref_header, header)
  print(f"{len(pairs)} of {len(ref_header['calls'])} reference kernels aligned with the target's {len(header['calls'])}")

  weights, report, problems = {}, [], []
  for name, w in ref.items():
    layouts = [("as is", w)] + ([("transposed", w.T)] if w.ndim == 2 and min(w.shape) > 1 else [])
    found = []  # (layout, reference span)
    for layout, arr in layouts:
      raw = np.ascontiguousarray(arr).reshape(-1).view(np.uint8)
      found += [(layout, s) for s in ref_spans.get(raw.size, []) if np.array_equal(ref_blob[s[0]:s[1]], raw)]
    targets = set()
    for layout, s in found:
      for k, pos in readers.get(s, []):
        if k not in pairs:
          continue
        tr = [t for p_, t in reads[pairs[k]] if p_ == pos]
        if tr and tr[0][1] - tr[0][0] == s[1] - s[0]:
          targets.add((layout, tr[0]))
    trained = np.issubdtype(w.dtype, np.floating) and w.size >= 2 and len({float(x) for x in w.reshape(-1)[:64]}) > 1
    distinct = {bytes(blob[t[0]:t[1]]) for _, t in targets}
    if len(distinct) == 1:
      layout, t = next(iter(targets))
      m = blob[t[0]:t[1]].view(w.dtype)
      weights[name] = (m.reshape(w.shape[::-1]).T if layout == "transposed" else m.reshape(w.shape)).copy()
      same = np.array_equal(weights[name], w)
      report.append((name, f"{layout}, by place" + (" (same as the reference)" if same else ""), 1.0, 1.0, t))
      continue
    weights[name] = np.array(w)
    if not trained:
      report.append((name, "kept (constant)", 1.0, 0.0, None))
    elif not targets:
      report.append((name, "kept (not read by an aligned kernel)", 0.0, 0.0, None))
      problems.append(f"{name} {list(w.shape)}: no kernel of the target reads it")
    else:
      report.append((name, "kept (ambiguous)", 0.0, 0.0, None))
      problems.append(f"{name} {list(w.shape)}: {len(distinct)} different target buffers")
  if problems:
    raise SystemExit("trained weights without a place:\n  " + "\n  ".join(problems))
  return weights, report


def by_value(args, header, blob, ref: dict, by_size: dict, graph: dict):
  """Each reference weight to the buffer of the same size it correlates with best (see the top)."""
  weights, report, used = {}, [], set()
  # constants (shapes, masks, ...) the architecture fixes: the artifact has them byte for byte
  for name, w in ref.items():
    if w.dtype == np.float16:
      continue
    raw = w.reshape(-1).view(np.uint8)
    hit = next((s for s in by_size.get(raw.size, []) if np.array_equal(blob[s[0]:s[1]], raw)), None)
    weights[name] = np.array(w)
    report.append((name, "exact" if hit else "kept (constant not found)", 1.0 if hit else 0.0, 0.0, hit))

  # trained weights, in two passes. By value: a weight whose best buffer clearly beats the rest
  # (margin) is settled, and becomes an anchor. The rest (norm scales that all sit near 1, and
  # policy heads whose on/off copies were still twins in the reference) by where they sit: the
  # anchors around the weight in the ONNX graph should be around its buffer in the kernels.
  sims = {}
  for size in sorted({w.nbytes for w in ref.values() if w.dtype == np.float16}):
    names = [n for n, w in ref.items() if w.dtype == np.float16 and w.nbytes == size]
    cands = by_size.get(size, [])
    if cands:
      sims[size] = (names, cands, similarities([blob[s[0]:s[1]].view(np.float16) for s in cands], [ref[n] for n in names]))
  settled: dict[str, tuple] = {}
  for names, cands, (S, layout) in sims.values():
    for i, name in enumerate(names):
      order = np.argsort(-S[i])
      margin = S[i, order[0]] - (S[i, order[1]] if len(order) > 1 else 0.0)
      # and nothing else claims the buffer more, except a twin: on/off policy copies that were
      # equal in the reference and now share one tensor (the artifact reads one buffer for both)
      if margin >= args.margin and S[i, order[0]] >= S[:, order[0]].max() - args.twin:
        settled[name] = (cands[order[0]], layout[i, order[0]], float(S[i, order[0]]), float(margin), "value")
  anchors = {span: name for name, (span, *_) in settled.items()}
  readers = kernel_readers(header)
  twins = {}  # on/off policy copies that were equal in the reference
  for name, w in ref.items():
    other = name.replace("on_policy", "\0").replace("off_policy", "on_policy").replace("\0", "off_policy")
    if other != name and other in ref and ref[other].shape == w.shape and w.dtype == np.float16:
      a, b = w.astype(np.float32).ravel(), ref[other].astype(np.float32).ravel()
      if a.std() > 0 and b.std() > 0 and np.corrcoef(a, b)[0, 1] > 0.95:
        twins[name] = other
  def shared(name: str, span: tuple) -> bool:
    """The twins share this buffer: both copies' kernels read it, or (where tinygrad merged the
    two copies' identical work into one kernel) it's this weight's own best match too."""
    names, cands, (S, _) = sims[ref[name].nbytes]
    return readers.get(span, 0) >= 2 or cands[int(S[names.index(name)].argmax())] == span

  for name, twin in twins.items():  # a twin settled by value, on a buffer they share
    if name not in settled and twin in settled and shared(name, settled[twin][0]):
      span, lay, _, margin, _ = settled[twin]
      names, cands, (S, _) = sims[ref[name].nbytes]
      settled[name] = (span, lay, float(S[names.index(name), cands.index(span)]), margin, "twin")
  near_weight = onnx_neighborhoods(graph, set(ref))
  near_buffer = kernel_neighborhoods(header)
  for names, cands, (S, layout) in sims.values():
    open_names = [n for n in names if n not in settled]
    taken = {settled[n][0] for n in names if n in settled}  # shared only by twins, settled above
    open_cands = [s for s in cands if s not in taken]
    pairs = []
    for name in open_names:
      i = names.index(name)
      around = {a: 1.0 / (1 + d) for a, d in near_weight.get(name, {}).items() if a in settled}
      total = sum(around.values())
      for s in open_cands:
        j = cands.index(s)
        found = {anchors[a] for a in near_buffer.get(s, {}) if a in anchors}
        place = sum(v for a, v in around.items() if a in found) / total if total else 0.0
        pairs.append((place + S[i, j], place, float(S[i, j]), name, s, layout[i, j]))
    pairs.sort(key=lambda x: -x[0])
    done = set()
    for score, place, value, name, s, lay in pairs:
      if name in settled or s in done:
        continue
      done.add(s)
      runner = max((p[0] for p in pairs if p[3] == name and p[4] != s), default=0.0)
      settled[name] = (s, lay, value, score - runner, f"place {place:.2f}")
      twin = twins.get(name)
      if twin and twin not in settled and shared(twin, s):
        settled[twin] = (s, lay, float(S[names.index(twin), cands.index(s)]), score - runner, f"twin, place {place:.2f}")
  for name in (n for n, w in ref.items() if w.dtype == np.float16):
    if name not in settled:
      weights[name] = np.array(ref[name])
      report.append((name, "kept (no buffer left)", 0.0, 0.0, None))
      continue
    s, lay, value, margin, how = settled[name]
    m, shape = blob[s[0]:s[1]].view(np.float16), ref[name].shape
    weights[name] = (m.reshape(shape[::-1]).T if lay else m.reshape(shape)).copy()
    report.append((name, f"{'transposed' if lay else 'as is'}, by {how}", value, margin, s))
  return weights, report


def main():
  p = argparse.ArgumentParser()
  p.add_argument("artifact", type=Path, help="compiled model (.pkl, SPTGPLN1)")
  p.add_argument("reference", type=Path, help="converted model of the same architecture (graph.json, weights.safetensors)")
  p.add_argument("out", type=Path)
  p.add_argument("--name", help="display name reported to the device")
  p.add_argument("--min-score", type=float, default=0.5, help="flag matches below this")
  p.add_argument("--margin", type=float, default=0.1, help="lead over the runner-up that settles a match by value")
  p.add_argument("--twin", type=float, default=0.02, help="how close another weight's claim on a buffer makes it a twin")
  p.add_argument("--reference-artifact", type=Path, help="the reference model's own compiled artifact: match by place, exactly")
  args = p.parse_args()

  header, blob, extras = read_artifact(args.artifact)
  ref = read_safetensors(args.reference / "weights.safetensors")
  # each distinct initialized buffer once (the artifact shares one copy between buffers)
  spans = sorted({tuple(b["init"]) for b in header["buffers"] if "init" in b})
  by_size: dict[int, list[tuple[int, int]]] = {}
  for s in spans:
    by_size.setdefault(s[1] - s[0], []).append(s)

  graph = json.loads((args.reference / "graph.json").read_text())
  used_names = {t for n in graph["nodes"] for t in n["inputs"]}
  dropped = [k for k in ref if k not in used_names]
  if dropped:
    print(f"{len(dropped)} weights no node uses are left out: {dropped[:6]}{' ...' if len(dropped) > 6 else ''}")
  ref = {k: v for k, v in ref.items() if k in used_names}
  if args.reference_artifact:
    ref_header, ref_blob, _ = read_artifact(args.reference_artifact)
    weights, report = by_place(header, blob, ref, ref_header, ref_blob)
  else:
    weights, report = by_value(args, header, blob, ref, by_size, graph)

  weak = [r for r in report if r[2] < args.min_score]
  close = [r for r in report if r[3] < 0.01 and r[4] is not None and "by" in r[1]]
  print(f"{len(ref)} weights, {len(spans)} buffers; {len(weak)} below {args.min_score}, {len(close)} with a margin under 0.01")
  for r in sorted(report, key=lambda r: r[2])[:25]:
    print(f"  {r[2]:6.3f} (+{r[3]:.3f})  {r[1]:<26} {r[0]}  {list(ref[r[0]].shape)}")

  args.out.mkdir(parents=True, exist_ok=True)
  write_safetensors(args.out / "weights.safetensors", {k: weights[k] for k in ref})
  meta = graph.setdefault("metadata", {})
  if args.name:
    meta["model_name"] = args.name
  inner = extras.get("metadata", {})
  inner = inner.get("metadata", inner)  # the artifact nests openpilot's metadata one level down
  if "model_checkpoint" in inner:
    meta["model_checkpoint"] = inner["model_checkpoint"]
  (args.out / "graph.json").write_text(json.dumps(graph))

  # the artifact's compile-time check, as step 0 of reference.safetensors
  check, saved = header["check"], {}
  for path, stored, _ in check["inputs"]:
    arr = np.frombuffer(bytes(blob[slice(*stored["data"])]), dtype=np.dtype(stored["dtype"])).reshape(stored["shape"])
    if path[0] != check["output_container"]:
      saved[f"0.in.{path[0]}"] = arr
  out_names = [path[1] for path, _, _ in check["inputs"] if path[0] == check["output_container"]]
  for name, stored in zip(out_names, check["outputs"], strict=True):
    saved[f"0.out.{name}"] = np.frombuffer(bytes(blob[slice(*stored["data"])]), dtype=np.dtype(stored["dtype"])).reshape(stored["shape"])
  write_safetensors(args.out / "reference.safetensors", saved)
  (args.out / "match_report.json").write_text(json.dumps(
    [{"weight": n, "layout": layout, "score": s, "margin": m, "span": span} for n, layout, s, m, span in report], indent=1))
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
