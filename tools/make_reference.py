#!/usr/bin/env python3
"""
Run the ONNX through tinygrad (openpilot's own runtime) for a few chained steps and save
inputs/outputs as safetensors, so the MLX executor can be checked against it.

  DEV=METAL PYTHONPATH=<openpilot>/tinygrad_repo python tools/make_reference.py Models/big_driving_supercombo.onnx Models/big_driving/reference.safetensors
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor
from tinygrad.dtype import _to_np_dtype as _to_np
from tinygrad.nn.onnx import OnnxRunner

sys.path.insert(0, str(Path(__file__).parent))
from safetensors_io import write_safetensors  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("onnx", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--steps", type=int, default=3)
args = p.parse_args()

runner = OnnxRunner(args.onnx)
rng = np.random.default_rng(0)
# openpilot always gives it 1, and onnx2mlx.py makes it a weight
fixed = {k: np.ones(v.shape, dtype=np.float32) for k, v in runner.graph_inputs.items() if k == "behavior_cond"}
state = {k: np.zeros(v.shape, dtype=_to_np(v.dtype)) for k, v in runner.graph_inputs.items() if k.startswith("state_")}
saved = {}
for step in range(args.steps):
  inputs = {
    "new_img": rng.integers(0, 256, (2, 6, 128, 256), dtype=np.uint8),
    "desire": (np.arange(8) == step % 8).astype(np.float32),
    "traffic_convention": np.array([[1, 0]], dtype=np.float32),
    "action_t": rng.uniform(0.1, 0.5, (1, 2)).astype(np.float32),
  }
  outs = runner({k: Tensor(v) for k, v in (inputs | fixed | state).items()})
  outs = {k: v.numpy() for k, v in outs.items()}
  for k, v in inputs.items():
    saved[f"{step}.in.{k}"] = v
  for k, v in outs.items():
    saved[f"{step}.out.{k}"] = v
  state = {k: outs[f"next_{k}"] for k in state}
  print(f"step {step}: outputs[:4]={outs['outputs'][0, :4]} finite={np.isfinite(outs['outputs']).all()}")
write_safetensors(args.out, saved)
