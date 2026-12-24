#!/usr/bin/env python3
"""
Convert an openpilot driving ONNX into the layout bamyanggang's MLX graph executor loads:

  <out>/graph.json          nodes, inputs/outputs, attributes, openpilot metadata
  <out>/weights.safetensors every initializer (and Constant node value)

Usage:
  uv run --with onnx==1.19.0 --with numpy==2.3.3 tools/onnx2mlx.py Models/big_driving_supercombo.onnx Models/big_driving
"""
import argparse
import base64
import io
import json
import pickle
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

from safetensors_io import write_safetensors

# Inputs openpilot always gives the same value (modeld.py) and the device doesn't send. They become weights.
CONSTANTS = {"behavior_cond": 1.0}


class SliceUnpickler(pickle.Unpickler):
  """output_slices is a pickle inside a downloaded file: let it build slices and nothing else."""
  def find_class(self, module, name):
    if (module, name) == ("builtins", "slice"):
      return slice
    raise pickle.UnpicklingError(f"output_slices: unexpected {module}.{name}")


def attr_value(a: onnx.AttributeProto):
  v = onnx.helper.get_attribute_value(a)
  if isinstance(v, bytes):
    return v.decode()
  if isinstance(v, onnx.TensorProto):
    return {"tensor": numpy_helper.to_array(v).tolist()}
  if isinstance(v, (list, tuple)):
    return [x.decode() if isinstance(x, bytes) else x for x in v]
  return v


def value_info(v: onnx.ValueInfoProto) -> dict:
  t = v.type.tensor_type
  return {"name": v.name, "dtype": onnx.helper.tensor_dtype_to_np_dtype(t.elem_type).name,
          "shape": [d.dim_value for d in t.shape.dim]}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("onnx", type=Path)
  p.add_argument("out", type=Path)
  p.add_argument("--name", help='display name reported to the device, e.g. "Cinque Terre Model v2"')
  args = p.parse_args()

  model = onnx.load(str(args.onnx))
  g = model.graph
  props = {p.key: p.value for p in model.metadata_props}

  weights = {t.name: numpy_helper.to_array(t) for t in g.initializer}
  nodes = []
  for i, n in enumerate(g.node):
    if n.op_type == "Constant":  # fold into weights
      weights[n.output[0]] = numpy_helper.to_array(onnx.helper.get_attribute_value(n.attribute[0]))
      continue
    nodes.append({"op": n.op_type, "domain": n.domain, "name": n.name or f"node_{i}",
                  "inputs": list(n.input), "outputs": list(n.output),
                  "attrs": {a.name: attr_value(a) for a in n.attribute}})

  for v in g.input:
    if v.name in CONSTANTS:
      weights[v.name] = np.full(value_info(v)["shape"], CONSTANTS[v.name], np.float32)

  initializer_names = set(weights)
  graph = {
    "format": "bamyanggang-graph/1",
    "source_sha256_hint": args.onnx.name,
    "opset": {o.domain: o.version for o in model.opset_import},
    "inputs": [value_info(v) for v in g.input if v.name not in initializer_names],
    "outputs": [value_info(v) for v in g.output],
    "nodes": nodes,
    "metadata": {
      "model_checkpoint": props.get("model_checkpoint", ""),
      **({"model_name": args.name} if args.name else {}),
      "output_slices": {k: [s.start, s.stop] for k, s in SliceUnpickler(io.BytesIO(base64.b64decode(props["output_slices"]))).load().items()},
    },
  }

  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / "graph.json").write_text(json.dumps(graph, indent=1))
  write_safetensors(args.out / "weights.safetensors", weights)
  print(f"{len(nodes)} nodes, {len(weights)} tensors, "
        f"{sum(w.nbytes for w in weights.values()) / 1e6:.0f} MB -> {args.out}")


if __name__ == "__main__":
  main()
