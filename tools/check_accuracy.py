#!/usr/bin/env python3
"""
All-slice multi-frame accuracy & per-slice regression gate for Bamyanggang (Python 3.9+ stdlib; uses numpy if installed).

Automatically reads EVERY slice in `graph.json` (`metadata.output_slices`) — including `meta`, `action`,
`plan`, `lane_lines`, `lane_lines_prob`, `road_edges`, `lead`, `lead_prob`, `pose`, `desire_pred`,
`desire_state`, `wide_from_device_euler`, `road_transform`, `pad`, and `hidden_state` (when full outputs
are supplied) — so an `overall` improvement can NEVER hide a per-slice regression such as `meta` or `action`.

Also reports early-vs-late frame drift (first 25% vs last 25% of frames) to surface temporal history-ring
accumulation error on long sequences (recommended >= 140 frames to exceed the 128-slot feature queue wrap).

Examples:
  # Audit candidate against fp32 CPU reference and baseline across ALL output_slices:
  python3 tools/check_accuracy.py \
    --graph-json /tmp/bamyanggang-models/impala-1.2/graph.json \
    --ref /tmp/bamyanggang-models/impala-1.2-fp32-ref.bin \
    --base /tmp/cand_base.npy \
    --cand /tmp/cand_new.npy

  # Run built-in stdlib self-test (verifies .npy/.bin parsing, slice remapping, and meta-regression rejection):
  python3 tools/check_accuracy.py --self-test
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
import tempfile
from array import array
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # Pure Python 3.9+ stdlib fallback


def load_float32_matrix(path: Path, expected_cols: tuple[int, ...] | None = None) -> tuple[Any, int, int]:
    """Loads a 2D float32 array from `.npy` or raw little-endian float32 `.bin`."""
    if np is not None:
        if path.suffix == ".npy":
            arr = np.load(path)
            if arr.ndim != 2:
                raise ValueError(f"{path}: expected 2D array, got shape {arr.shape}")
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            return arr, int(arr.shape[0]), int(arr.shape[1])
        raw = np.fromfile(path, dtype="<f4")
        if not expected_cols:
            raise ValueError(f"{path}: raw .bin requires expected_cols from graph.json")
        for cols in expected_cols:
            if cols > 0 and raw.size % cols == 0:
                rows = raw.size // cols
                return raw.reshape(rows, cols), int(rows), int(cols)
        raise ValueError(f"{path}: raw float count {raw.size} not divisible by any of {expected_cols}")

    # Pure Python stdlib loader (zero external dependencies)
    data = path.read_bytes()
    if path.suffix == ".npy":
        if not data.startswith(b"\x93NUMPY"):
            raise ValueError(f"{path}: invalid .npy magic header")
        major, minor = data[6], data[7]
        if major == 1:
            hdr_len = struct.unpack("<H", data[8:10])[0]
            hdr_off = 10
        elif major in (2, 3):
            hdr_len = struct.unpack("<I", data[8:12])[0]
            hdr_off = 12
        else:
            raise ValueError(f"{path}: unsupported .npy version {major}.{minor}")
        header = ast.literal_eval(data[hdr_off:hdr_off + hdr_len].decode("latin1"))
        if header.get("fortran_order"):
            raise ValueError(f"{path}: Fortran-order .npy unsupported in stdlib fallback")
        descr = header.get("descr", "")
        if descr not in ("<f4", "=f4", "f4"):
            raise ValueError(f"{path}: expected little-endian float32 ('<f4'), got {descr!r}")
        shape = header.get("shape", ())
        if len(shape) != 2:
            raise ValueError(f"{path}: expected 2D .npy array, got shape {shape}")
        rows, cols = int(shape[0]), int(shape[1])
        payload = data[hdr_off + hdr_len:]
        vals = array("f")
        vals.frombytes(payload)
        if sys.byteorder != "little":
            vals.byteswap()
        if len(vals) != rows * cols:
            raise ValueError(f"{path}: payload size {len(vals)} != {rows}*{cols}")
        return vals, rows, cols

    if not expected_cols:
        raise ValueError(f"{path}: raw .bin requires expected_cols from graph.json")
    vals = array("f")
    vals.frombytes(data)
    if sys.byteorder != "little":
        vals.byteswap()
    for cols in expected_cols:
        if cols > 0 and len(vals) % cols == 0:
            rows = len(vals) // cols
            return vals, rows, cols
    raise ValueError(f"{path}: raw float count {len(vals)} not divisible by any of {expected_cols}")


def parse_output_slices(graph_json: Path) -> tuple[int, int, dict[str, tuple[int, int]], dict[str, tuple[int, int]], tuple[int, int] | None]:
    """Returns (full_dim, sent_dim, full_slices, sent_slices, hidden_range)."""
    graph = json.loads(graph_json.read_text(encoding="utf-8"))
    raw_slices = graph.get("metadata", {}).get("output_slices", {})
    out_specs = graph.get("outputs", [])
    full_dim = 0
    for spec in out_specs:
        if spec.get("name") == "outputs" and spec.get("shape"):
            full_dim = int(spec["shape"][-1])
            break
    if full_dim <= 0:
        full_dim = max((int(hi) for _, hi in raw_slices.values() if hi is not None), default=0)
    if full_dim <= 0:
        raise ValueError(f"{graph_json}: could not determine output vector dimension")

    full_slices: dict[str, tuple[int, int]] = {}
    for name, bounds in raw_slices.items():
        if not isinstance(bounds, list) or len(bounds) != 2:
            continue
        lo = 0 if bounds[0] is None else int(bounds[0])
        hi = full_dim if bounds[1] is None else int(bounds[1])
        if 0 <= lo < hi <= full_dim:
            full_slices[name] = (lo, hi)

    hidden_range = full_slices.get("hidden_state")
    if hidden_range is None:
        return full_dim, full_dim, full_slices, dict(full_slices), None

    h_lo, h_hi = hidden_range
    h_cnt = h_hi - h_lo
    sent_dim = full_dim - h_cnt
    sent_slices: dict[str, tuple[int, int]] = {}
    for name, (lo, hi) in full_slices.items():
        if name == "hidden_state":
            continue
        if hi <= h_lo:
            sent_slices[name] = (lo, hi)
        elif lo >= h_hi:
            sent_slices[name] = (lo - h_cnt, hi - h_cnt)
        else:
            raise ValueError(f"{graph_json}: slice `{name}` [{lo},{hi}) overlaps hidden_state [{h_lo},{h_hi})")
    return full_dim, sent_dim, full_slices, sent_slices, hidden_range


def extract_sent_from_full(mat: Any, rows: int, full_dim: int, hidden_range: tuple[int, int]) -> Any:
    h_lo, h_hi = hidden_range
    if np is not None:
        return np.ascontiguousarray(np.concatenate([mat[:rows, :h_lo], mat[:rows, h_hi:]], axis=1), dtype=np.float32)
    out = array("f")
    for r in range(rows):
        base = r * full_dim
        out.extend(mat[base:base + h_lo])
        out.extend(mat[base + h_hi:base + full_dim])
    return out


def compute_slice_metrics(cand: Any, ref: Any, rows: int, cols: int, lo: int, hi: int) -> dict[str, Any]:
    if np is not None:
        c = cand[:rows, lo:hi]
        r = ref[:rows, lo:hi]
        finite = bool(np.isfinite(c).all())
        if not finite:
            return {"finite": False, "rel_pct": float("inf"), "mean_abs": float("inf"),
                    "p95_abs": float("inf"), "p99_abs": float("inf"), "max_abs": float("inf"),
                    "ref_mean_abs": float(np.mean(np.abs(r))), "early_rel_pct": float("inf"), "late_rel_pct": float("inf")}
        diff = np.abs(c - r)
        ref_abs = np.abs(r)
        ref_mean = float(np.mean(ref_abs))
        mean_abs = float(np.mean(diff))
        rel_pct = 0.0 if (ref_mean < 1e-12 and mean_abs < 1e-12) else float(100.0 * mean_abs / max(ref_mean, 1e-8))
        q = max(1, rows // 4)
        e_ref = float(np.mean(ref_abs[:q]))
        l_ref = float(np.mean(ref_abs[rows - q:]))
        e_mean = float(np.mean(diff[:q]))
        l_mean = float(np.mean(diff[rows - q:]))
        early_rel = 0.0 if (e_ref < 1e-12 and e_mean < 1e-12) else float(100.0 * e_mean / max(e_ref, 1e-8))
        late_rel = 0.0 if (l_ref < 1e-12 and l_mean < 1e-12) else float(100.0 * l_mean / max(l_ref, 1e-8))
        return {
            "finite": True,
            "rel_pct": rel_pct,
            "mean_abs": mean_abs,
            "p95_abs": float(np.percentile(diff, 95)),
            "p99_abs": float(np.percentile(diff, 99)),
            "max_abs": float(np.max(diff)),
            "ref_mean_abs": ref_mean,
            "early_rel_pct": early_rel,
            "late_rel_pct": late_rel,
        }

    # Pure Python stdlib implementation
    diffs: list[float] = []
    ref_sum = 0.0
    diff_sum = 0.0
    q = max(1, rows // 4)
    e_ref_sum = e_diff_sum = l_ref_sum = l_diff_sum = 0.0
    width = hi - lo
    for row in range(rows):
        off = row * cols
        for j in range(lo, hi):
            cv = cand[off + j]
            rv = ref[off + j]
            if not math.isfinite(cv):
                return {"finite": False, "rel_pct": float("inf"), "mean_abs": float("inf"),
                        "p95_abs": float("inf"), "p99_abs": float("inf"), "max_abs": float("inf"),
                        "ref_mean_abs": 0.0, "early_rel_pct": float("inf"), "late_rel_pct": float("inf")}
            d = abs(cv - rv)
            ra = abs(rv)
            diffs.append(d)
            diff_sum += d
            ref_sum += ra
            if row < q:
                e_diff_sum += d
                e_ref_sum += ra
            if row >= rows - q:
                l_diff_sum += d
                l_ref_sum += ra
    count = rows * width
    q_count = q * width
    ref_mean = ref_sum / count
    mean_abs = diff_sum / count
    rel_pct = 0.0 if (ref_mean < 1e-12 and mean_abs < 1e-12) else (100.0 * mean_abs / max(ref_mean, 1e-8))
    e_ref = e_ref_sum / q_count
    e_mean = e_diff_sum / q_count
    l_ref = l_ref_sum / q_count
    l_mean = l_diff_sum / q_count
    early_rel = 0.0 if (e_ref < 1e-12 and e_mean < 1e-12) else (100.0 * e_mean / max(e_ref, 1e-8))
    late_rel = 0.0 if (l_ref < 1e-12 and l_mean < 1e-12) else (100.0 * l_mean / max(l_ref, 1e-8))
    diffs.sort()

    def pct(p: float) -> float:
        idx = (len(diffs) - 1) * (p / 100.0)
        lo_i = int(math.floor(idx))
        hi_i = int(math.ceil(idx))
        return diffs[lo_i] + (diffs[hi_i] - diffs[lo_i]) * (idx - lo_i)

    return {
        "finite": True,
        "rel_pct": rel_pct,
        "mean_abs": mean_abs,
        "p95_abs": pct(95.0),
        "p99_abs": pct(99.0),
        "max_abs": diffs[-1],
        "ref_mean_abs": ref_mean,
        "early_rel_pct": early_rel,
        "late_rel_pct": late_rel,
    }


def evaluate_accuracy(
    graph_json: Path,
    ref_path: Path,
    cand_path: Path,
    base_path: Path | None = None,
    min_frames: int = 1,
    max_overall_bump_pp: float = 0.005,
    max_slice_bump_pp: float = 0.010,
    max_overall_rel: float | None = None,
    max_slice_rel: float | None = None,
) -> dict[str, Any]:
    full_dim, sent_dim, full_slices, sent_slices, hidden_range = parse_output_slices(graph_json)
    expected_cols = (full_dim, sent_dim) if full_dim != sent_dim else (full_dim,)

    cand_mat, cand_rows, cand_cols = load_float32_matrix(cand_path, expected_cols)
    ref_mat, ref_rows, ref_cols = load_float32_matrix(ref_path, expected_cols)

    if cand_cols == sent_dim and ref_cols == full_dim and hidden_range is not None:
        ref_mat = extract_sent_from_full(ref_mat, ref_rows, full_dim, hidden_range)
        ref_cols = sent_dim
    elif cand_cols != ref_cols:
        raise ValueError(f"Dimension mismatch: candidate has {cand_cols} cols, reference has {ref_cols} cols")

    slices = sent_slices if cand_cols == sent_dim else full_slices
    rows = min(cand_rows, ref_rows)
    failures: list[str] = []
    if cand_rows != ref_rows:
        failures.append(f"candidate has {cand_rows} frames, reference has {ref_rows}")

    base_mat = None
    if base_path is not None:
        b_mat, b_rows, b_cols = load_float32_matrix(base_path, expected_cols)
        if b_cols == full_dim and cand_cols == sent_dim and hidden_range is not None:
            b_mat = extract_sent_from_full(b_mat, b_rows, full_dim, hidden_range)
            b_cols = sent_dim
        if b_cols != cand_cols:
            raise ValueError(f"Dimension mismatch: baseline has {b_cols} cols, candidate has {cand_cols} cols")
        if b_rows != ref_rows:
            failures.append(f"baseline has {b_rows} frames, reference has {ref_rows}")
        rows = min(rows, b_rows)
        base_mat = b_mat

    if rows == 0:
        raise ValueError("no frames to compare")
    # NaN is never above a limit, so without this every comparison with it would pass
    for label, mat in (("reference", ref_mat), ("baseline", base_mat)):
        if mat is not None and not (bool(np.isfinite(mat[:rows]).all()) if np is not None
                                    else all(map(math.isfinite, mat[:rows * cand_cols]))):
            failures.append(f"{label} outputs contain NaN or Inf")
    if rows < min_frames:
        failures.append(f"frame count {rows} < --min-frames {min_frames}")

    cand_overall = compute_slice_metrics(cand_mat, ref_mat, rows, cand_cols, 0, cand_cols)
    base_overall = (
        compute_slice_metrics(base_mat, ref_mat, rows, cand_cols, 0, cand_cols)
        if base_mat is not None else None
    )

    if not cand_overall["finite"]:
        failures.append("candidate outputs contain NaN or Inf")
    if max_overall_rel is not None and cand_overall["rel_pct"] > max_overall_rel:
        failures.append(f"overall rel_pct {cand_overall['rel_pct']:.4f}% > limit {max_overall_rel:.4f}%")
    if base_overall is not None:
        delta = cand_overall["rel_pct"] - base_overall["rel_pct"]
        if delta > max_overall_bump_pp:
            failures.append(
                f"overall rel_pct regressed by +{delta:.4f}%p "
                f"({base_overall['rel_pct']:.4f}% -> {cand_overall['rel_pct']:.4f}%, cap +{max_overall_bump_pp:.4f}%p)"
            )

    slice_results: dict[str, dict[str, Any]] = {}
    for name, (lo, hi) in slices.items():
        cm = compute_slice_metrics(cand_mat, ref_mat, rows, cand_cols, lo, hi)
        bm = compute_slice_metrics(base_mat, ref_mat, rows, cand_cols, lo, hi) if base_mat is not None else None
        status = "PASS"
        if not cm["finite"]:
            status = "FAIL"
            failures.append(f"slice `{name}` contains NaN or Inf")
        else:
            if max_slice_rel is not None and cm["ref_mean_abs"] >= 1e-6 and cm["rel_pct"] > max_slice_rel:
                status = "FAIL"
                failures.append(f"slice `{name}` rel_pct {cm['rel_pct']:.4f}% > limit {max_slice_rel:.4f}%")
            if bm is not None and cm["ref_mean_abs"] >= 1e-6:
                delta_pp = cm["rel_pct"] - bm["rel_pct"]
                if delta_pp > max_slice_bump_pp:
                    status = "FAIL"
                    failures.append(
                        f"slice `{name}` regressed by +{delta_pp:.4f}%p "
                        f"({bm['rel_pct']:.4f}% -> {cm['rel_pct']:.4f}%, cap +{max_slice_bump_pp:.4f}%p)"
                    )
                elif delta_pp < -0.002:
                    status = "IMPROVED"
                elif delta_pp > 0.002:
                    status = "WARN"
        entry: dict[str, Any] = {"dim": hi - lo, "range": [lo, hi], "cand": cm, "status": status}
        if bm is not None:
            entry["base"] = bm
            entry["delta_pp"] = cm["rel_pct"] - bm["rel_pct"]
        slice_results[name] = entry

    return {
        "frames": rows,
        "dim": cand_cols,
        "includes_hidden_state": "hidden_state" in slices,
        "slice_count": len(slice_results),
        "overall": {"cand": cand_overall, "base": base_overall},
        "slices": slice_results,
        "passed": len(failures) == 0,
        "failures": failures,
    }


def render_markdown(report: dict[str, Any], cand_label: str, base_label: str | None) -> str:
    verdict = "PASS" if report["passed"] else "FAIL"
    has_base = report["overall"]["base"] is not None
    lines = [
        f"### All-Slice Accuracy Gate ({report['frames']} frames, {report['dim']} dims, {report['slice_count']} slices) — **{verdict}**",
        "",
    ]
    if has_base:
        lines.append(
            f"| Slice (dim) | {base_label or 'Base'} rel% | {cand_label} rel% | Delta (%p) | "
            f"{cand_label} max_abs | Early→Late rel% | Status |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        ov_b = report["overall"]["base"]
        ov_c = report["overall"]["cand"]
        ov_d = ov_c["rel_pct"] - ov_b["rel_pct"]
        lines.append(
            f"| **OVERALL ({report['dim']})** | {ov_b['rel_pct']:.4f}% | **{ov_c['rel_pct']:.4f}%** | "
            f"{ov_d:+.4f}%p | {ov_c['max_abs']:.4f} | {ov_c['early_rel_pct']:.4f}%→{ov_c['late_rel_pct']:.4f}% | **{verdict}** |"
        )
        for name, info in report["slices"].items():
            b = info["base"]
            c = info["cand"]
            d = info["delta_pp"]
            lines.append(
                f"| `{name}` ({info['dim']}) | {b['rel_pct']:.4f}% | {c['rel_pct']:.4f}% | "
                f"{d:+.4f}%p | {c['max_abs']:.4f} | {c['early_rel_pct']:.4f}%→{c['late_rel_pct']:.4f}% | {info['status']} |"
            )
    else:
        lines.append(
            f"| Slice (dim) | {cand_label} rel% | mean_abs | p99_abs | max_abs | Early→Late rel% | Status |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        ov_c = report["overall"]["cand"]
        lines.append(
            f"| **OVERALL ({report['dim']})** | **{ov_c['rel_pct']:.4f}%** | {ov_c['mean_abs']:.5f} | "
            f"{ov_c['p99_abs']:.4f} | {ov_c['max_abs']:.4f} | {ov_c['early_rel_pct']:.4f}%→{ov_c['late_rel_pct']:.4f}% | **{verdict}** |"
        )
        for name, info in report["slices"].items():
            c = info["cand"]
            lines.append(
                f"| `{name}` ({info['dim']}) | {c['rel_pct']:.4f}% | {c['mean_abs']:.5f} | "
                f"{c['p99_abs']:.4f} | {c['max_abs']:.4f} | {c['early_rel_pct']:.4f}%→{c['late_rel_pct']:.4f}% | {info['status']} |"
            )

    if report["failures"]:
        lines.append("")
        lines.append("**Gate Failures:**")
        for f in report["failures"]:
            lines.append(f"- {f}")
    return "\n".join(lines)


def _write_npy_stdlib(path: Path, rows: int, cols: int, flat: list[float]) -> None:
    hdr_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    # Pad header to 64-byte alignment
    pad_len = (64 - ((10 + len(hdr_dict) + 1) % 64)) % 64
    hdr = (hdr_dict + (" " * pad_len) + "\n").encode("latin1")
    arr = array("f", flat)
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + arr.tobytes())


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="bamyanggang-acc-test-") as tmp:
        t = Path(tmp)
        # Synthetic graph with plan (8), meta (4), hidden_state (4), action (2) => full=18, sent=14
        graph = {
            "metadata": {
                "output_slices": {
                    "plan": [0, 8],
                    "meta": [8, 12],
                    "hidden_state": [12, 16],
                    "action": [16, 18],
                }
            },
            "outputs": [{"name": "outputs", "shape": [1, 18]}],
        }
        gpath = t / "graph.json"
        gpath.write_text(json.dumps(graph), encoding="utf-8")

        rows = 8
        ref_full = [1.0 + 0.1 * ((r + c) % 5) for r in range(rows) for c in range(18)]
        ref_bin = t / "ref.bin"
        ref_arr = array("f", ref_full)
        if sys.byteorder != "little":
            ref_arr.byteswap()
        ref_bin.write_bytes(ref_arr.tobytes())

        # Baseline sent (14 cols: plan[0..8], meta[8..12], action[12..14]): uniform 0.20% error
        base_sent: list[float] = []
        cand_hide_meta: list[float] = []
        cand_clean: list[float] = []
        cand_nan: list[float] = []
        for r in range(rows):
            row_ref = ref_full[r * 18:r * 18 + 12] + ref_full[r * 18 + 16:r * 18 + 18]
            for c, rv in enumerate(row_ref):
                base_sent.append(rv * 1.0020)  # 0.20% across all slices
                # cand_hide_meta: improves plan (0.05%) so OVERALL improves, but regresses meta (0.25% => +0.05%p)!
                if c < 8:
                    cand_hide_meta.append(rv * 1.0005)
                elif c < 12:
                    cand_hide_meta.append(rv * 1.0025)
                else:
                    cand_hide_meta.append(rv * 1.0020)
                cand_clean.append(rv * 1.0010)  # 0.10% everywhere
                cand_nan.append(float("nan") if (r == 3 and c == 9) else rv * 1.0010)

        base_npy = t / "base.npy"
        bad_meta_npy = t / "bad_meta.npy"
        clean_npy = t / "clean.npy"
        nan_npy = t / "nan.npy"
        _write_npy_stdlib(base_npy, rows, 14, base_sent)
        _write_npy_stdlib(bad_meta_npy, rows, 14, cand_hide_meta)
        _write_npy_stdlib(clean_npy, rows, 14, cand_clean)
        _write_npy_stdlib(nan_npy, rows, 14, cand_nan)

        # 1) Hidden meta regression MUST FAIL even though overall improved!
        rep_bad = evaluate_accuracy(gpath, ref_bin, bad_meta_npy, base_npy, max_slice_bump_pp=0.010)
        assert rep_bad["overall"]["cand"]["rel_pct"] < rep_bad["overall"]["base"]["rel_pct"]
        assert not rep_bad["passed"]
        assert rep_bad["slices"]["meta"]["status"] == "FAIL"
        assert "action" in rep_bad["slices"] and rep_bad["slices"]["action"]["range"] == [12, 14]

        # 2) Clean improvement across all slices MUST PASS!
        rep_ok = evaluate_accuracy(gpath, ref_bin, clean_npy, base_npy, max_slice_bump_pp=0.010)
        assert rep_ok["passed"] and rep_ok["slice_count"] == 3

        # 3) NaN in meta MUST FAIL!
        rep_nan = evaluate_accuracy(gpath, ref_bin, nan_npy, base_npy)
        assert not rep_nan["passed"] and not rep_nan["slices"]["meta"]["cand"]["finite"]

        # NaN in the reference or the baseline, and a run that stopped early, MUST FAIL!
        nan_ref = t / "nan_ref.npy"
        _write_npy_stdlib(nan_ref, rows, 18, [float("nan") if i == 40 else v for i, v in enumerate(ref_full)])
        assert not evaluate_accuracy(gpath, nan_ref, clean_npy, base_npy)["passed"]
        assert not evaluate_accuracy(gpath, ref_bin, clean_npy, nan_npy)["passed"]
        short_npy = t / "short.npy"
        _write_npy_stdlib(short_npy, 2, 14, cand_clean[:2 * 14])
        assert not evaluate_accuracy(gpath, ref_bin, short_npy, base_npy)["passed"]

        # 4) Full 18-col evaluation MUST include hidden_state!
        full_cand = t / "full_cand.npy"
        _write_npy_stdlib(full_cand, rows, 18, [v * 1.0010 for v in ref_full])
        rep_full = evaluate_accuracy(gpath, ref_bin, full_cand)
        assert rep_full["passed"] and rep_full["includes_hidden_state"] and "hidden_state" in rep_full["slices"]
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="All-slice multi-frame accuracy & regression gate for Bamyanggang")
    parser.add_argument("--self-test", action="store_true", help="Run built-in stdlib unit tests")
    parser.add_argument("--graph-json", type=Path, help="Model graph.json containing metadata.output_slices")
    parser.add_argument("--ref", type=Path, help="fp32 CPU reference outputs (.bin or .npy)")
    parser.add_argument("--cand", type=Path, help="Candidate outputs (.npy or .bin)")
    parser.add_argument("--base", type=Path, default=None, help="Optional baseline outputs (.npy or .bin) for regression check")
    parser.add_argument("--cand-label", default="Candidate", help="Display label for candidate")
    parser.add_argument("--base-label", default="Baseline", help="Display label for baseline")
    parser.add_argument("--min-frames", type=int, default=140,
                        help="Minimum required evaluated frames (default: 140, more than the 128 the model remembers)")
    parser.add_argument("--max-overall-bump-pp", type=float, default=0.005,
                        help="Max allowed overall rel_pct increase over baseline in percentage points (default: 0.005)")
    parser.add_argument("--max-slice-bump-pp", type=float, default=0.010,
                        help="Max allowed per-slice rel_pct increase over baseline in percentage points (default: 0.010)")
    parser.add_argument("--max-overall-rel", type=float, default=None, help="Optional absolute cap on overall rel_pct")
    parser.add_argument("--max-slice-rel", type=float, default=None, help="Optional absolute cap on each slice rel_pct")
    parser.add_argument("--json", action="store_true", help="Emit JSON report instead of Markdown")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not (args.graph_json and args.ref and args.cand):
        parser.error("Specify --graph-json, --ref, and --cand (or --self-test).")
    if args.base is None and args.max_overall_rel is None and args.max_slice_rel is None:
        parser.error("Nothing to judge the candidate by: specify --base, --max-overall-rel or --max-slice-rel.")

    report = evaluate_accuracy(
        graph_json=args.graph_json,
        ref_path=args.ref,
        cand_path=args.cand,
        base_path=args.base,
        min_frames=args.min_frames,
        max_overall_bump_pp=args.max_overall_bump_pp,
        max_slice_bump_pp=args.max_slice_bump_pp,
        max_overall_rel=args.max_overall_rel,
        max_slice_rel=args.max_slice_rel,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_markdown(report, args.cand_label, args.base_label if args.base else None))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
