#!/usr/bin/env python3
"""
A converted model with parts of its graph taken out: each --bypass old=new makes everything that used
tensor `old` use `new` instead, then nodes nothing needs any more go. weights.safetensors is linked, not
copied (weights no node uses are left in it and ignored).

Impala v1.3 is Impala v1.2 without the norm on the vision features and the norm before each hydra:

  python3 tools/graph_edit.py Models/impala-1.2 Models/impala-1.2-bare \
    --bypass add_36=view_39 --bypass layer_norm_50=select_2 --bypass layer_norm_76=select_5 --bypass layer_norm_102=select_8
"""
import argparse
import json
import os
from pathlib import Path


def main():
  p = argparse.ArgumentParser()
  p.add_argument("model", type=Path, help="converted model (graph.json, weights.safetensors)")
  p.add_argument("out", type=Path)
  p.add_argument("--bypass", action="append", default=[], metavar="OLD=NEW", help="use tensor NEW wherever OLD was used")
  args = p.parse_args()

  graph = json.loads((args.model / "graph.json").read_text())
  nodes = graph["nodes"]
  produced = {t for n in nodes for t in n["outputs"]} | {i["name"] for i in graph["inputs"]}
  swap = dict(b.split("=", 1) for b in args.bypass)
  for old, new in swap.items():
    if old not in produced: raise SystemExit(f"{old}: no such tensor")
    if new not in produced: raise SystemExit(f"{new}: no such tensor")
  for n in nodes:
    n["inputs"] = [swap.get(t, t) for t in n["inputs"]]
  for o in graph["outputs"]:
    if o["name"] in swap: raise SystemExit(f"{o['name']} is a graph output")

  # keep what the outputs need
  producer = {t: i for i, n in enumerate(nodes) for t in n["outputs"]}
  need, stack = set(), [o["name"] for o in graph["outputs"]]
  while stack:
    t = stack.pop()
    if t in producer and producer[t] not in need:
      need.add(producer[t])
      stack += nodes[producer[t]]["inputs"]
  graph["nodes"] = [n for i, n in enumerate(nodes) if i in need]
  print(f"{len(nodes) - len(graph['nodes'])} nodes taken out, {len(graph['nodes'])} left")

  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "graph.json").write_text(json.dumps(graph))
  dst = args.out / "weights.safetensors"
  if dst.exists(): dst.unlink()
  os.link(args.model / "weights.safetensors", dst)
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
