# AGENTS.md — Bamyanggang Engineering & M1–M5 Compatibility Constitution

This repository (`1klabs/bamyanggang`) serves openpilot's large stateful driving models over KServe v2 / Open Inference Protocol (OIP) across **Apple Silicon M1 through M5+** and **macOS 15 through macOS 27+**, alongside the iOS/CarPlay companion app (`BamyanggangMobile`, iOS 18+). Every optimization MUST preserve broad M1–M5 compatibility, driving accuracy, and safety contracts.

---

## 1. End-to-End Verification & Harness Flow

SwiftPM's `swift build` cannot compile MLX's Metal shaders; always build and test through `Makefile` / `xcodebuild`:

```sh
make check-compat-static   # Stage 0 (<1s, Linux/macOS, PR CI): static M1–M5 / macOS 15 / iOS 18 contracts + convert.py + bench_abba & check_accuracy self-tests
make check-compat          # Stage 1 (~1–2s, macOS CPU-only): Stage 0 + offline Metal 3.2 / 4.0 shader compile
make check-compat-full     # Stage 2 (Apple Silicon full gate): Stage 1 + CLI + Native & Simulated M1–M4 (NO_NAX=1) tests + macOS & iOS apps
python3 tools/check_accuracy.py --graph-json MODEL/graph.json --ref fp32_ref.bin --base base.npy --cand cand.npy --min-frames 140  # Stage 3: all-slice accuracy & per-slice regression gate
python3 tools/bench_abba.py --preset profile-p50 --base-cmd "..." --cand-cmd "..."  # Stage 4: symmetric A1->B1->B2->A2 ABBA evidence
```

Individual build/test targets:

```sh
make cli                   # Release CLI (.build/xcode-pkg/Build/Products/Release/bamyanggang)
make test                  # Full SwiftPM test suite (sets TEST_RUNNER_MLX_ENABLE_TF32=0)
make app                   # Release macOS app (Bamyanggang.app via xcodegen + xcodebuild)
make mobile                # Release iOS/CarPlay app for iOS Simulator (BamyanggangMobile)
```

- Pass `TEST_RUNNER_BAMYANGGANG_MODEL_DIR=/path/to/model` with `make test` or `make check-compat-full` when running optional real-model integration tests.
- `project.yml` is the source of truth for `Bamyanggang.xcodeproj`. If `make app` or `make mobile` (`xcodegen generate`) modifies `Bamyanggang.xcodeproj/project.pbxproj` without a `project.yml` change, restore it with `git checkout -- Bamyanggang.xcodeproj/project.pbxproj` (`tools/check_compat.py` automates this).
- **0 errors and 0 project warnings** are strictly enforced across `Sources/`, `App/`, `Mobile/`, and `Tests/` by `tools/check_compat.py` locally (`make check-compat-full`). `.github/workflows/ci.yml` runs `python3 tools/check_compat.py --static-only` on GitHub-hosted `ubuntu-latest` (~5s, zero macOS or self-hosted runner required).
- Test runs verified through `tools/check_compat.py` inspect `.xcresult` summaries via `xcrun xcresulttool` and fail on zero executed tests (`passedTests == 0`), preventing silent filter/scheme misconfigurations.

---

## 2. M1–M5, macOS 15–27 & iOS 18 Compatibility Matrix

| Tier | Silicon / OS | `GraphExecutor.hasNAX` | GPU Execution Path | Core ML / ANE Path |
| --- | --- | :---: | --- | --- |
| **Portable (M1–M4 / macOS 15+)** | Apple GPU Family 7–9, Metal 3 | `false` | `GraphExecutor` (MLX + transposed matmul weight prep `matmulTransposed` + portable Metal 3 kernels only) | `NeuralModel` (`NeuralError.tooSlow` CPU-fallback guard, `standByStep <= 1.0 s`, `ct.target.macOS15`, opt-out MIL flags) |
| **NAX / Metal 4 (M5+ / macOS 26.2+)** | Apple GPU Family 10 (NAX), Metal 4 | `true` | `GraphExecutor` (`matmulNAX` + optional `hasNAX`-gated Metal 4 / MPP kernels or direct Metal 4 executors) | Same `NeuralModel` + multi-chip safe Core ML conversion |
| **iOS / CarPlay (`BamyanggangMobile`)** | iOS 18+ | N/A | `BamyanggangProtocol` only (zero `MLX`, `Metal`, `CoreML`, or `AppKit` imports) | N/A |

### Runtime Simulation Override (for M1–M5 Harness Testing on M5+ Hosts)
- `BAMYANGGANG_NO_NAX=1`: Forces `GraphExecutor.hasNAX = false` at runtime, exercising the full M1–M4 non-NAX GPU path (`prepareMatMulWeights` transposed weights, `matmulTransposed`, portable Metal 3 kernels only, and any Metal 4 / NAX paths disabled). Pass `TEST_RUNNER_BAMYANGGANG_NO_NAX=1 make test` when running via `xcodebuild`, or use `tools/bench_abba.py --compare-no-nax --cmd "..."` to benchmark both tiers directly.

### Non-Negotiable Compatibility Rules
1. **Runtime capability queries ONLY — never hardcode chip names**:
   - Gate Metal 4 / NAX features strictly on runtime `MTLDevice.supportsFamily(MTLGPUFamily(rawValue: 1010)!) && device.supportsFamily(MTLGPUFamily(rawValue: 5002)!)` behind `#available(macOS 26.2, *)` (`GraphExecutor.hasNAX`).
   - NEVER scrape GPU model/architecture strings (`applegpu_g17g`, `Apple M5`, etc.) to select ISA features.
   - Use `MTLGPUFamily(rawValue:)` rather than unguarded newer SDK enum cases (`.apple10`, `.metal4`), NEVER raise deployment targets above `macOS 15.0` / `iOS 18.0` in `Package.swift` or `project.yml`, and never break compilation against macOS 15 SDKs.
2. **Strict Metal 3 vs Metal 4 shader dialect isolation**:
   - Every custom Metal kernel reachable when `!hasNAX` MUST compile cleanly under `xcrun metal -std=metal3.2 -fno-fast-math -Wall -Wextra -Werror`, MUST NOT reference `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`, `mpp::`, `matmul2d`, or `cooperative_tensor`, and MUST stay at `<= 256` threads per threadgroup (8 SIMD groups) so M1–M5 occupancy stays healthy.
   - Metal 4 / MPP kernels MUST only compile or run behind `GraphExecutor.hasNAX`.
   - Any multi-command-buffer Metal execution path using untracked resources MUST synchronize buffers with `MTLSharedEvent` / `MTLFence` and drain earlier committed command buffers (`waitUntilCompleted()`) on error paths.
3. **Core ML / ANE multi-chip & multi-graph safety (`tools/coreml/convert.py`, `App/ModelStore.swift`, `NeuralModel.swift`)**:
   - Keep `opset_version=ct.target.macOS15`, `minimum_deployment_target=ct.target.macOS15`, `condition_limit` metadata, and `--float32` in `tools/coreml/convert.py`.
   - Every MIL optimization added to `tools/coreml/convert.py` MUST provide an opt-out `--no-<feature>` CLI flag and work safely across all supported openpilot model graphs (not only a single checkpoint).
   - Keep `NeuralModel.slowestMs` / `NeuralError.tooSlow` detection intact because M1–M4 ANE compilers can silently fall back to CPU (`~200+ ms/frame`) on unsupported graph patterns (e.g., SDPA or fp16 reductions on base M4). Whenever `App/ModelStore.swift` retries on `NeuralError.tooSlow`, declare `NeuralError` `public` in `BamyanggangCore` and check `Task.checkCancellation()` before retrying.
   - NEVER add Python dependencies to `tools/coreml/convert.py` outside the Python standard library and hash-pinned `tools/coreml/requirements.txt` (in-app venv install enforces `--require-hashes --only-binary :all:`).
   - Keep `Engine.standByStep <= 1.0 s` so M1/M2 Macs do not hit ANE idle eviction spikes.
   - Maintain backward compatibility with existing `neural.mlmodelc` packages (single `"outputs"` fp16 tensor and optional creator-defined metadata).
4. **iOS / CarPlay (`BamyanggangProtocol`) isolation**:
   - Keep `Sources/BamyanggangProtocol/` and `Mobile/` free of `MLX`, `Metal`, `CoreML`, and `AppKit` imports and dependencies.

---

## 3. Performance Optimization & Measurement Discipline

1. **Profile before editing, measure symmetrically after**:
   - Base optimizations on real stage/kernel measurements (Roofline bandwidth vs compute vs dispatch/host overhead), never hot-cache microbench guesses.
   - Validate wins with symmetric paired ABBA (`A1 -> B1 -> B2 -> A2`, via `python3 tools/bench_abba.py`) on an idle, AC-powered Mac under serial hardware exclusivity (never run concurrent GPU/ANE benchmarks or test runs).
   - Reject noisy results (`noise > 5%` = `INCONCLUSIVE`) and revert any change or refactor that regresses hot-path latency without a verified zero-overhead alternative.
2. **Verify BOTH hardware tiers**:
   - Any change touching `GraphExecutor.swift`, `DrivingModel.swift`, `Session.swift`, `NeuralModel.swift`, or Metal kernels MUST pass `make check-compat-full` (Native + Simulated M1–M4 `BAMYANGGANG_NO_NAX=1` tests + CLI + macOS app + iOS app).
3. **Avoid known Apple Silicon ANE / GPU traps**:
   - On Core ML / ANE, verify both segment placement (`MLComputePlan`) and multi-frame driving accuracy against `--float32` CPU reference — aggressive NCHW `layer_norm(axes=[1])`, dynamic-mask SDPA, or unvalidated weight quantization can either fracture the plan onto CPU or violate driving accuracy.

---

## 4. Driving Safety, Accuracy & Protocol Invariants (Zero Fake Speedups)

- **All-slice & long-horizon accuracy preservation (`tools/check_accuracy.py`)**:
  - Never trade driving accuracy for speed, and NEVER report `overall` error alone to hide a per-slice regression (e.g., `meta`, `action`, `pose`, `desire_pred`, `lane_lines_prob`, `lead_prob`, or `hidden_state`).
  - Always evaluate EVERY slice in `graph.json` (`metadata.output_slices`) against `--float32` CPU reference using `python3 tools/check_accuracy.py` (default caps: `overall <= +0.005%p`, every individual active slice `<= +0.010%p`).
  - Prefer long sequences (`--min-frames 140+`) that wrap past the 128-slot feature history ring (`state_feat_q`) and check early-vs-late quarter drift alongside multi-graph coverage (`NeuralModel.supported`) for Core ML MIL / quantization changes.
- **M5 TF32 precision parity**: Keep `MLX_ENABLE_TF32=0` defaulted across `Makefile` (`TEST_RUNNER_MLX_ENABLE_TF32=0`), `Sources/bamyanggang/Bamyanggang.swift`, and `App/BamyanggangApp.swift` so M5 NAX `float32` ops match M1–M4 precision across tests and shipped binaries.
- **Non-finite & overflow safety**:
  - Compile custom Metal libraries with `.safe` math mode (`-fno-fast-math`), avoiding fast-math shortcuts that hide `NaN` or `Inf`.
  - Check finiteness over the entire output tensor (including `hidden_state`) before advancing frame/history state; reset the session cleanly on any non-finite output or `conditionLimit` overflow.
  - Preserve intermediate fp16 overflow (`|p| > 65504`) before fused activations or residual additions so finite operands overflowing an intermediate linear cannot be masked by a negative residual.
- **KServe v2 OIP & Server concurrency**:
  - Preserve `/v2`, `/v2/health/{live,ready}`, `/v2/models/{model}[/ready|/infer]`, `binary_tensor_data`, and sequence semantics (`sequence_id`, `sequence_start`, `sequence_end`).
  - Keep session ordering, cancellation, and eviction handling race-free in `Engine`.

---

## 5. Repository Hygiene

- NEVER commit model weights or packages (`.onnx`, `.safetensors`, `.mlmodelc`, `.mlpackage`), `.build/`, `*.profraw`, `.DS_Store`, or `/tmp/` logs.
- Before finalizing any PR, run `make check-compat-full` (and verify clean `git status`).
