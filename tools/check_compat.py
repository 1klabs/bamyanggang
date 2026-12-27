#!/usr/bin/env python3
"""
M1-M5 & macOS 15-27 compatibility and dual-dialect Metal shader harness for Bamyanggang.

Fast mode (default, ~1-2s, CPU-only, no GPU lock needed):
  python3 tools/check_compat.py
  - Verifies macOS 15.0 deployment targets in Package.swift and project.yml.
  - Verifies runtime MTLDevice.supportsFamily(1010 && 5002) capability checks behind
    `#available(macOS 26.2, *)` + `BAMYANGGANG_NO_NAX=1` override, with zero hardcoded chip names
    or macOS-26-only MTLGPUFamily enum cases that break macOS 15 SDK compilation.
  - Verifies cross-module `public enum NeuralError` when App/ or Server/ references it,
    Core ML M1-M4 fallback safeguards, M1/M2 eviction-safe Engine.standByStep, hash-pinned-only
    Python imports in tools/coreml/convert.py, safe Metal math mode, and git index hygiene.
  - Compiles a Metal 3.2 baseline smoke kernel (and any custom portable Metal 3 / Metal 4 NAX
    kernels defined in GraphExecutor.swift) offline with `xcrun metal -fno-fast-math -Wall -Wextra -Werror`.

Full verification matrix (runs GPU tests sequentially via xcodebuild):
  python3 tools/check_compat.py --run-tests [--model-dir /path/to/model] [--with-app]
  - Runs `make cli`, Native `make test`, Simulated M1-M4 (`TEST_RUNNER_BAMYANGGANG_NO_NAX=1 make test`),
    and optionally `make app` (auto-restoring `project.pbxproj` if xcodegen dirties it alone).
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class CheckFailure(Exception):
    pass


def ok(msg: str) -> None:
    print(f"  [PASS] {msg}")


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def fail(msg: str) -> None:
    raise CheckFailure(msg)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def exists(rel: str) -> bool:
    return (ROOT / rel).exists()


def code_lines_without_line_comments(src: str) -> list[str]:
    return [line for line in src.splitlines() if not line.lstrip().startswith("//")]


def extract_swift_multiline_string(src: str, anchor: str) -> str:
    """Extracts the first Swift \"\"\"...\"\"\" string literal following `anchor`, dedented per Swift rules."""
    idx = src.find(anchor)
    if idx < 0:
        fail(f"Could not find Swift anchor: {anchor}")
    start = src.find('"""', idx)
    if start < 0:
        fail(f"Could not find opening triple quote after: {anchor}")
    nl = src.find("\n", start)
    end = src.find('"""', nl + 1)
    if end < 0:
        fail(f"Could not find closing triple quote after: {anchor}")
    line_start = src.rfind("\n", 0, end) + 1
    indent = src[line_start:end]
    body = src[nl + 1:line_start]
    lines = []
    for line in body.splitlines():
        if line.startswith(indent):
            lines.append(line[len(indent):])
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def check_static_contracts() -> None:
    print("=== 1. Static M1-M5 & macOS 15 Compatibility Contracts ===")

    # 1. macOS 15.0 deployment target preserved in Package.swift & project.yml, plus M5 TF32-safe test target
    pkg = read("Package.swift")
    if ".macOS(.v15)" not in pkg:
        fail("Package.swift must keep `.macOS(.v15)` deployment target for M1-M4 / macOS 15 compatibility.")
    proj = read("project.yml")
    if 'macOS: "15.0"' not in proj:
        fail('project.yml must keep `macOS: "15.0"` deployment target.')
    mk = read("Makefile")
    if "TEST_RUNNER_MLX_ENABLE_TF32=0" not in mk:
        fail("Makefile `test` target must set `TEST_RUNNER_MLX_ENABLE_TF32=0` so M5 NAX fp32 tests match M1-M4 precision.")
    ok("Deployment targets pinned at macOS 15.0 (Package.swift, project.yml) and M5 TF32-safe `make test`")

    # 2. Runtime capability detection (no hardcoded chip names or macOS-26-only enum cases)
    ge = read("Sources/BamyanggangCore/GraphExecutor.swift")
    forbidden_chip_tokens = [
        "applegpu_g17g", "applegpu_g17", "applegpu_g18",
        '"Apple M1"', '"Apple M2"', '"Apple M3"', '"Apple M4"', '"Apple M5"',
    ]
    core_swift_files = sorted((ROOT / "Sources/BamyanggangCore").glob("*.swift"))
    for path in core_swift_files:
        src = path.read_text(encoding="utf-8")
        lines = code_lines_without_line_comments(src)
        for tok in forbidden_chip_tokens:
            if any(tok in line for line in lines):
                fail(
                    f"{path.relative_to(ROOT)} contains hardcoded chip/GPU identifier `{tok}` in executable code; "
                    "use MTLDevice.supportsFamily instead."
                )
        for bad_enum in ("supportsFamily(.apple10)", "supportsFamily(.metal4)", "MTLGPUFamily.apple10", "MTLGPUFamily.metal4"):
            if any(bad_enum in line for line in lines):
                fail(
                    f"{path.relative_to(ROOT)} uses `{bad_enum}`, which breaks compilation on macOS 15 SDKs; "
                    "use `MTLGPUFamily(rawValue: 1010)` / `MTLGPUFamily(rawValue: 5002)` instead."
                )
    if "MTLGPUFamily(rawValue: 1010)" not in ge or "MTLGPUFamily(rawValue: 5002)" not in ge:
        fail("GraphExecutor.hasNAX must query MTLGPUFamily(rawValue: 1010) and MTLGPUFamily(rawValue: 5002).")
    if "device.supportsFamily(" not in ge:
        fail("GraphExecutor.hasNAX must query GPU capabilities via MTLDevice.supportsFamily.")
    if "#available(macOS 26.2, *)" not in ge:
        fail("GraphExecutor.hasNAX must guard Metal 4 / Apple10 capability queries behind `#available(macOS 26.2, *)`.")
    if "BAMYANGGANG_NO_NAX" not in ge:
        fail("GraphExecutor.hasNAX must honor `BAMYANGGANG_NO_NAX=1` so M1-M4 non-NAX mode can be tested on M5+ hosts.")
    ok("Runtime GPU capability check (`supportsFamily(1010 && 5002)` + `#available(macOS 26.2, *)` + `BAMYANGGANG_NO_NAX`)")

    # 3. Cross-module NeuralError visibility & CPU-fallback detection
    nm = read("Sources/BamyanggangCore/NeuralModel.swift")
    if "NeuralError.tooSlow" not in nm or "slowestMs" not in nm:
        fail("NeuralModel.swift must preserve `slowestMs` / `NeuralError.tooSlow` to detect silent M1-M4 CPU fallbacks.")
    external_refs = []
    for folder in ("App", "Sources/BamyanggangServer"):
        d = ROOT / folder
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.swift")):
            lines = code_lines_without_line_comments(p.read_text(encoding="utf-8"))
            if any(re.search(r"\bNeuralError\b", line) for line in lines):
                external_refs.append(str(p.relative_to(ROOT)))
    if external_refs:
        if not re.search(r"^\s*public\s+enum\s+NeuralError\b", nm, re.M):
            fail(
                f"NeuralError in NeuralModel.swift must be `public` because {external_refs} references it across modules."
            )
        ok(f"`public enum NeuralError` accessible to cross-module callers ({', '.join(external_refs)})")
    else:
        ok("NeuralModel.swift preserves `slowestMs` / `NeuralError.tooSlow` M1-M4 CPU-fallback guard")

    # 4. M1/M2 ANE idle eviction-safe standByStep
    eng = read("Sources/BamyanggangServer/Engine.swift")
    m = re.search(r"standByStep\s*=\s*Duration\.seconds\(([0-9.]+)\)", eng)
    if not m or float(m.group(1)) > 1.5:
        fail("Engine.standByStep must stay <= 1.5s (default 1s) to prevent M1/M2 ANE idle eviction spikes.")
    ok(f"Engine.standByStep = {m.group(1)}s (M1/M2 ANE eviction-safe)")

    # 5. tools/coreml/convert.py stdlib + hash-pinned requirements.txt only, plus adaptive opt-out flags
    conv_src = read("tools/coreml/convert.py")
    req_src = read("tools/coreml/requirements.txt")
    pinned = set()
    for line in req_src.splitlines():
        m_pkg = re.match(r"^([A-Za-z0-9_.-]+)==", line.strip())
        if m_pkg:
            pinned.add(m_pkg.group(1).lower().replace("-", "_"))
    allowed_third_party = pinned | {"yaml"}
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names) | {
        "json", "struct", "sys", "pathlib", "os", "math", "re", "collections", "itertools",
        "functools", "typing", "dataclasses", "argparse", "subprocess", "tempfile", "shutil",
        "hashlib", "time", "copy", "io", "enum", "warnings", "logging",
    }
    tree = ast.parse(conv_src)
    for node in ast.walk(tree):
        mods = []
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods = [node.module.split(".")[0]]
        for mod in mods:
            if mod not in stdlib and mod.lower() not in allowed_third_party:
                fail(
                    f"tools/coreml/convert.py imports unpinned dependency `{mod}` "
                    "not in Python stdlib or tools/coreml/requirements.txt."
                )
    if "--float32" not in conv_src:
        fail("tools/coreml/convert.py must preserve `--float32` for CPU reference accuracy validation.")

    ms = read("App/ModelStore.swift")
    if "scaled_dot_product_attention" in conv_src:
        if "--no-sdpa" not in conv_src:
            fail("tools/coreml/convert.py uses `scaled_dot_product_attention` without a `--no-sdpa` opt-out flag.")
        for required in ("--no-sdpa", "NeuralError.tooSlow", "Task.checkCancellation()"):
            if required not in ms:
                fail(f"App/ModelStore.swift missing required M1-M4 Core ML SDPA retry safeguard: `{required}`.")
    if "constexpr_lut_to_dense" in conv_src:
        if "--no-lut8" not in conv_src:
            fail("tools/coreml/convert.py uses `constexpr_lut_to_dense` without a `--no-lut8*` opt-out flag.")
        if "--no-lut8" not in ms:
            fail("App/ModelStore.swift missing `--no-lut8*` fallback retry for LUT8 Core ML conversion.")
    ok("tools/coreml/convert.py uses only stdlib + hash-pinned requirements and meets opt-out/retry contracts")

    # 6. Safe Metal math mode & adaptive Metal4Executor multi-CB safety checks
    for path in core_swift_files:
        src = path.read_text(encoding="utf-8")
        lines = code_lines_without_line_comments(src)
        if any("MTLCompileOptions" in line for line in lines):
            if any(".fast" in line and "mathMode" in line for line in lines):
                fail(f"{path.relative_to(ROOT)} enables fast Metal math mode; custom shaders must use `.safe`.")
            if any("fastMathEnabled = true" in line for line in lines):
                fail(f"{path.relative_to(ROOT)} enables `fastMathEnabled = true`; custom shaders must stay IEEE-safe.")

    if exists("Sources/BamyanggangCore/Metal4Executor.swift"):
        m4 = read("Sources/BamyanggangCore/Metal4Executor.swift")
        if "GraphExecutor.hasNAX" not in m4:
            fail("Metal4Executor.swift must gate loading/execution behind `GraphExecutor.hasNAX`.")
        if "cb0.commit()" in m4:
            if "MTLSharedEvent" not in m4 or "cb0.waitUntilCompleted()" not in m4:
                fail("Metal4Executor.swift multi-CB split must use MTLSharedEvent and drain cb0.waitUntilCompleted() on error paths.")
        ok("Metal4Executor.swift gated on GraphExecutor.hasNAX (and multi-CB sync verified)")

    # 7. Repo hygiene: no tracked weights, mlmodelc/mlpackage bundles, or profraw
    tracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines()
    bad_exts = (".onnx", ".safetensors", ".mlmodelc", ".mlpackage", ".profraw")
    bad_files = [
        f for f in tracked
        if f.endswith(bad_exts) or "/.mlmodelc/" in f or ".mlmodelc/" in f or ".mlpackage/" in f
    ]
    if bad_files:
        fail(f"Tracked model/profile artifacts found in git index: {bad_files[:5]}")
    ok("Git index clean of model weights, .mlmodelc/.mlpackage bundles, and *.profraw")


def compile_metal(source: str, std: str, label: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="bamyanggang-metal-") as tmp:
        metal_file = Path(tmp) / f"{label}.metal"
        air_file = Path(tmp) / f"{label}.air"
        metal_file.write_text(source, encoding="utf-8")
        cmd = [
            "xcrun", "metal", f"-std={std}", "-fno-fast-math",
            "-Wall", "-Wextra", "-Werror",
            "-c", str(metal_file), "-o", str(air_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            if std == "metal4.0" and ("invalid value 'metal4.0'" in res.stderr or "unsupported" in res.stderr.lower()):
                warn(f"Host Metal toolchain does not support `-std={std}`; skipping offline Metal 4 check.")
                return False
            fail(f"Metal compile failed (`-std={std}` {label}):\n{res.stderr.strip()}")
    return True


def check_metal_shader_dialects() -> None:
    print("\n=== 2. Dual-Dialect Offline Metal Shader Compilation (M1-M4 Metal 3.2 & M5+ Metal 4.0) ===")
    probe = subprocess.run(["xcrun", "-f", "metal"], capture_output=True, text=True)
    if probe.returncode != 0:
        fail("`xcrun metal` not found; install MetalToolchain via `xcodebuild -downloadComponent MetalToolchain`.")

    ge = read("Sources/BamyanggangCore/GraphExecutor.swift")

    # Baseline Metal 3.2 smoke compilation verifies the offline compiler toolchain on all branches.
    smoke_tu = """#include <metal_stdlib>
using namespace metal;
kernel void bamyanggang_metal32_smoke(const device half* x [[buffer(0)]], device half* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = x[i];
}
"""
    compile_metal(smoke_tu, "metal3.2", "metal32_smoke")

    # Portable M1-M4 custom kernels in GraphExecutor.swift (auto-checked whenever present on a branch)
    portable_anchors = [
        ("depthwiseNorm4Source", "dw7x7_ln_4pix_fp16"),
        ("depthwiseNormPSource", "dw7x7_ln_ppix_fp16"),
        ("qkvNormHeader", "qkv_norm_header"),
        ("qkvNormSource", "qkv_norm_transpose_fp16"),
        ("splitResidualSource", "split_sum_residual_fp16"),
        ("splitBiasResidualSource", "split_sum_bias_residual_fp16"),
    ]
    present_portable = {a: (f"static let {a}" in ge) for a, _ in portable_anchors}

    if any(present_portable.values()):
        extracted = {}
        for anchor, _ in portable_anchors:
            if present_portable[anchor]:
                body = extract_swift_multiline_string(ge, f"static let {anchor}")
                for forbidden in ("MetalPerformancePrimitives", "mpp::", "matmul2d", "cooperative_tensor"):
                    if forbidden in body:
                        fail(f"Portable M1-M4 kernel `{anchor}` references Metal 4/MPP symbol `{forbidden}`!")
                extracted[anchor] = body

        parts = ["#include <metal_stdlib>", "using namespace metal;", extracted.get("qkvNormHeader", "")]
        insts = []
        if "depthwiseNorm4Source" in extracted:
            parts.append(f"""
template <int H, int W, int C, int TG>
[[kernel]] void dw7x7_ln_4pix_fp16(
    const device half* x [[buffer(0)]], const device half* weight [[buffer(1)]],
    const device half* bias [[buffer(2)]], const device half* norm_weight [[buffer(3)]],
    const device half* norm_bias [[buffer(4)]], constant float& eps [[buffer(5)]],
    device half* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups_per_threadgroup [[simdgroups_per_threadgroup]]) {{
{extracted["depthwiseNorm4Source"]}
}}""")
            insts.extend([
                'template [[host_name("dw4_s0")]] [[kernel]] decltype(dw7x7_ln_4pix_fp16<32, 64, 256, 64>) dw7x7_ln_4pix_fp16<32, 64, 256, 64>;',
                'template [[host_name("dw4_s1")]] [[kernel]] decltype(dw7x7_ln_4pix_fp16<16, 32, 512, 128>) dw7x7_ln_4pix_fp16<16, 32, 512, 128>;',
            ])
        if "depthwiseNormPSource" in extracted:
            parts.append(f"""
template <int H, int W, int C, int TG, int P>
[[kernel]] void dw7x7_ln_ppix_fp16(
    const device half* x [[buffer(0)]], const device half* weight [[buffer(1)]],
    const device half* bias [[buffer(2)]], const device half* norm_weight [[buffer(3)]],
    const device half* norm_bias [[buffer(4)]], constant float& eps [[buffer(5)]],
    device half* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups_per_threadgroup [[simdgroups_per_threadgroup]]) {{
{extracted["depthwiseNormPSource"]}
}}""")
            insts.extend([
                'template [[host_name("dwp_s2")]] [[kernel]] decltype(dw7x7_ln_ppix_fp16<8, 16, 1024, 128, 2>) dw7x7_ln_ppix_fp16<8, 16, 1024, 128, 2>;',
                'template [[host_name("dwp_s3")]] [[kernel]] decltype(dw7x7_ln_ppix_fp16<4, 8, 2048, 256, 1>) dw7x7_ln_ppix_fp16<4, 8, 2048, 256, 1>;',
                'template [[host_name("dwp_odd")]] [[kernel]] decltype(dw7x7_ln_ppix_fp16<5, 3, 1024, 128, 1>) dw7x7_ln_ppix_fp16<5, 3, 1024, 128, 1>;',
            ])
        if "qkvNormSource" in extracted:
            parts.append(f"""
template <int S, int H, int D>
[[kernel]] void qkv_norm_transpose_fp16(
    const device half* qkv [[buffer(0)]], const device half* q_weight [[buffer(1)]],
    const device half* q_bias [[buffer(2)]], const device half* k_weight [[buffer(3)]],
    const device half* k_bias [[buffer(4)]], constant float& q_eps [[buffer(5)]],
    constant float& k_eps [[buffer(6)]], device half* q [[buffer(7)]],
    device half* k [[buffer(8)]], device half* v [[buffer(9)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]) {{
{extracted["qkvNormSource"]}
}}""")
            insts.append(
                'template [[host_name("qkv_288")]] [[kernel]] decltype(qkv_norm_transpose_fp16<288, 8, 64>) qkv_norm_transpose_fp16<288, 8, 64>;'
            )
        if "splitResidualSource" in extracted:
            parts.append(f"""
template <int S, int M, int C>
[[kernel]] void split_sum_residual_fp16(
    const device half* parts [[buffer(0)]], const device half* bias [[buffer(1)]],
    const device float* gamma [[buffer(2)]], const device half* residual [[buffer(3)]],
    device half* y [[buffer(4)]], uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
{extracted["splitResidualSource"]}
}}""")
            insts.append(
                'template [[host_name("sres_s2")]] [[kernel]] decltype(split_sum_residual_fp16<8, 128, 1024>) split_sum_residual_fp16<8, 128, 1024>;'
            )
        if "splitBiasResidualSource" in extracted:
            parts.append(f"""
template <int S, int M, int C>
[[kernel]] void split_sum_bias_residual_fp16(
    const device half* parts [[buffer(0)]], const device half* bias [[buffer(1)]],
    const device half* residual [[buffer(2)]], device half* y [[buffer(3)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]) {{
{extracted["splitBiasResidualSource"]}
}}""")
            insts.append(
                'template [[host_name("sbres_pol")]] [[kernel]] decltype(split_sum_bias_residual_fp16<2, 288, 512>) split_sum_bias_residual_fp16<2, 288, 512>;'
            )

        compile_metal("\n".join(parts + insts) + "\n", "metal3.2", "portable_m1_m4_kernels")
        ok(f"Portable M1-M4 kernels ({len(insts)} instantiations) compile cleanly with `-std=metal3.2 -fno-fast-math -Wall -Wextra -Werror`")
    else:
        ok("Metal 3.2 offline compiler verified (no custom portable kernels in GraphExecutor.swift yet)")

    # Metal 4 / NAX kernels in GraphExecutor.swift (auto-checked whenever present on a branch)
    if "static let naxHeader" in ge and "static func naxSource(_ store: String)" in ge:
        nax_hdr = extract_swift_multiline_string(ge, "static let naxHeader")
        nax_body_raw = extract_swift_multiline_string(ge, "static func naxSource(_ store: String)")
        nax_lin = nax_body_raw.replace("\\(store)", """const float p = acc[i] + float(bias[c]);
      const float v = (ACT != 0 && fabs(p) > 65504.0f) ? copysign(INFINITY, p) : p;
      y[at] = half(ACT == 1 ? gelu_exact(v) : ACT == 2 ? gelu_tanh(v) : p);""")
        nax_res = nax_body_raw.replace("\\(store)", """const float p = acc[i] + float(bias[c]);
      y[at] = half((fabs(p) > 65504.0f ? copysign(INFINITY, p) : p) + float(residual[at]));""")
        nax_gam = nax_body_raw.replace("\\(store)", """const float p = acc[i] + float(bias[c]);
      const float v = fabs(p) > 65504.0f ? copysign(INFINITY, p) : p;
      y[at] = half(fma(v, gamma[c], float(residual[at])));""")
        nax_spk = nax_body_raw.replace("\\(store)", "y[ulong(s) * M * N + at] = half(acc[i]);")

        metal4_tu = f"""#include <metal_stdlib>
using namespace metal;
{nax_hdr}

template <int M, int N, int K, int S, int TM, int TN, int BK, int SG, int ACT>
[[kernel]] void nax_linear_fp16(const device half* a [[buffer(0)]], const device half* w [[buffer(1)]],
                                const device half* bias [[buffer(2)]], device half* y [[buffer(3)]],
                                uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
{nax_lin}
}}

template <int M, int N, int K, int S, int TM, int TN, int BK, int SG>
[[kernel]] void nax_linear_residual_fp16(const device half* a [[buffer(0)]], const device half* w [[buffer(1)]],
                                         const device half* bias [[buffer(2)]], const device half* residual [[buffer(3)]],
                                         device half* y [[buffer(4)]],
                                         uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
{nax_res}
}}

template <int M, int N, int K, int S, int TM, int TN, int BK, int SG>
[[kernel]] void nax_linear_gamma_residual_fp16(const device half* a [[buffer(0)]], const device half* w [[buffer(1)]],
                                               const device half* bias [[buffer(2)]], const device float* gamma [[buffer(3)]],
                                               const device half* residual [[buffer(4)]], device half* y [[buffer(5)]],
                                               uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
{nax_gam}
}}

template <int M, int N, int K, int S, int TM, int TN, int BK, int SG>
[[kernel]] void nax_splitk_parts_fp16(const device half* a [[buffer(0)]], const device half* w [[buffer(1)]],
                                      device half* y [[buffer(2)]],
                                      uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {{
{nax_spk}
}}

template [[host_name("nax_lin_s2")]] [[kernel]] decltype(nax_linear_fp16<128, 4096, 1024, 1, 64, 64, 128, 4, 1>) nax_linear_fp16<128, 4096, 1024, 1, 64, 64, 128, 4, 1>;
template [[host_name("nax_res_pol")]] [[kernel]] decltype(nax_linear_residual_fp16<288, 512, 512, 1, 32, 32, 128, 4>) nax_linear_residual_fp16<288, 512, 512, 1, 32, 32, 128, 4>;
template [[host_name("nax_gam_s0")]] [[kernel]] decltype(nax_linear_gamma_residual_fp16<2048, 256, 1024, 1, 64, 64, 64, 4>) nax_linear_gamma_residual_fp16<2048, 256, 1024, 1, 64, 64, 64, 4>;
template [[host_name("nax_spk_s3")]] [[kernel]] decltype(nax_splitk_parts_fp16<32, 2048, 8192, 16, 32, 64, 128, 2>) nax_splitk_parts_fp16<32, 2048, 8192, 16, 32, 64, 128, 2>;
"""
        if compile_metal(metal4_tu, "metal4.0", "nax_m5_kernels"):
            ok("Metal 4 NAX kernels compile cleanly with `-std=metal4.0 -fno-fast-math -Wall -Wextra -Werror`")


def run_step(cmd: list[str], env: dict[str, str] | None = None, label: str = "") -> None:
    print(f"  [RUN] {label}: {' '.join(cmd)}", flush=True)
    e = os.environ.copy()
    if env:
        e.update(env)
    res = subprocess.run(cmd, cwd=ROOT, env=e)
    if res.returncode != 0:
        fail(f"{label} failed with exit code {res.returncode}")
    ok(f"{label} passed")


def run_test_matrix(model_dir: str | None, with_app: bool) -> None:
    print("\n=== 3. Dual-Tier Build & Runtime Test Matrix (Native + Simulated M1-M4) ===")
    run_step(["make", "cli"], label="make cli (Release)")

    base_env = {}
    if model_dir:
        base_env["TEST_RUNNER_BAMYANGGANG_MODEL_DIR"] = model_dir

    run_step(["make", "test"], env=base_env, label="make test (Tier A: Native host GPU)")
    run_step(
        ["make", "test"],
        env={**base_env, "TEST_RUNNER_BAMYANGGANG_NO_NAX": "1"},
        label="make test (Tier B: Simulated M1-M4 via BAMYANGGANG_NO_NAX=1)",
    )

    if with_app:
        yml_dirty = bool(
            subprocess.check_output(["git", "-C", str(ROOT), "diff", "--", "project.yml"], text=True).strip()
        )
        pbx_before = subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "--", "Bamyanggang.xcodeproj/project.pbxproj"], text=True
        )
        run_step(["make", "app"], label="make app (Bamyanggang.app Release)")
        pbx_after = subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "--", "Bamyanggang.xcodeproj/project.pbxproj"], text=True
        )
        if not yml_dirty and pbx_after != pbx_before:
            subprocess.run(["git", "-C", str(ROOT), "checkout", "--", "Bamyanggang.xcodeproj/project.pbxproj"], check=True)
            ok("Restored xcodegen-touched Bamyanggang.xcodeproj/project.pbxproj")


def main() -> int:
    global ROOT
    parser = argparse.ArgumentParser(description="Bamyanggang M1-M5 compatibility & shader harness")
    parser.add_argument("--repo", default=str(ROOT), help="Repository root to inspect (default: script parent)")
    parser.add_argument("--run-tests", action="store_true", help="Run make cli + Native & Simulated M1-M4 make test")
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("TEST_RUNNER_BAMYANGGANG_MODEL_DIR"),
        help="Optional converted model directory (e.g. impala-1.2) for real-model tests",
    )
    parser.add_argument("--with-app", action="store_true", help="Also build Bamyanggang.app (`make app`)")
    args = parser.parse_args()
    ROOT = Path(args.repo).resolve()

    try:
        check_static_contracts()
        check_metal_shader_dialects()
        if args.run_tests:
            run_test_matrix(args.model_dir, args.with_app)
    except CheckFailure as exc:
        print(f"\n[FAIL] {exc}", file=sys.stderr)
        return 1

    print("\nAll M1-M5 compatibility checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
