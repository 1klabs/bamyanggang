"""Minimal safetensors writer (numpy only)."""
import json
import struct
from pathlib import Path

import numpy as np

SAFETENSORS_DTYPES = {
  np.dtype(np.float16): "F16", np.dtype(np.float32): "F32", np.dtype(np.int64): "I64",
  np.dtype(np.int32): "I32", np.dtype(np.uint8): "U8", np.dtype(np.bool_): "BOOL",
}


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
  header, offset, blobs = {}, 0, []
  for name, arr in tensors.items():
    shape = list(np.shape(arr))  # before ascontiguousarray, which promotes 0-d scalars to 1-d
    arr = np.ascontiguousarray(arr)
    if arr.dtype not in SAFETENSORS_DTYPES:
      raise ValueError(f"{name}: unsupported dtype {arr.dtype}")
    header[name] = {"dtype": SAFETENSORS_DTYPES[arr.dtype], "shape": shape,
                    "data_offsets": [offset, offset + arr.nbytes]}
    offset += arr.nbytes
    blobs.append(arr)
  header_bytes = json.dumps(header, separators=(",", ":")).encode()
  header_bytes += b" " * (-len(header_bytes) % 8)
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for arr in blobs:
      f.write(arr.tobytes())
