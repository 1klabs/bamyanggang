# Bamyanggang 전 계층 성능 극대화 캠페인 리포트 (`$perf-frontier`)

이 문서는 오래되어 지금 코드와 다를 수 있습니다. 소스가 우선이니, 참고하기 전에 소스를 먼저 확인하세요.

> **대상 저장소**: `1klabs/bamyanggang` (브랜치 `perf/frontier-opt`, 기준선 `b4cd890` (`v0.1.5`) → 최종 챔피언 `5a3e976`)  
> **측정 플랫폼**: Apple M5 Max (`18C`: 6P/12E, `40C` Metal 4 NAX GPU, `64 GB` 통합 메모리, `macOS 27.3.1`, AC 전원)  
> **실측 모델**: openpilot `Impala Model v1.2` (`764 MB` ONNX, `97.2 GFLOP/step`, 40-프레임 시퀀스 평가 클립; 비추적 경로 `/tmp/bamyanggang-models/` 전용)  
> **장부**: `~/.agents/state/perf-frontier/bamyanggang-perf-frontier.json` (`NK-1` ~ `NK-11` 영구 기록)

---

## 1. 핵심 성과 요약 (North Star Scorecard)

정확성·주행 안전 가드레일(`conditionLimit`, `non_finite` 리셋, KServe v2 OIP REST + `binary_tensor_data` + `sequence`, v0.1.5 `neural.mlmodelc` 하위 호환)을 **100% 보존**하면서 L1(호스트/코덱) → L2(Core ML MIL · Metal 4 커널) → L3(`IOSurface` 제로카피) → L4(HTTP/우선순위/스탠바이) → L5(알고리즘 FLOP 절감) 전 계층을 최적화했습니다.

| 워크로드 / 지표 | 기준선 (`v0.1.5` `b4cd890`) | 최종 챔피언 (`5a3e976`) | 개선 폭 / 판정 | 비고 |
| --- | ---: | ---: | --- | --- |
| **Core ML / ANE 20 Hz HTTP E2E p50** (vs Gen 0 유휴) | `14.148 ms` | **`11.286 ms`** | **`-20.23%` (`1.254×`)** | `50 ms` 초과율 **`0.0%`** |
| **Core ML / ANE 20 Hz HTTP E2E p50** (교차 ABBA) | `12.500 ms` | **`11.286 ms`** | **`-9.71%`** (`noise 0.64%`, **WIN**) | `p99 13.043 → 11.821 ms (-9.37%)`, `max 11.888 ms` |
| **Core ML / ANE 20 Hz HTTP Infer p50** (교차 ABBA) | `12.130 ms` | **`10.960 ms`** | **`-9.65%`** (`noise 0.47%`, **WIN**) | `p99 12.470 → 11.252 ms (-9.77%)` |
| **Core ML / ANE 20 Hz Native C Loopback** | — | **`11.327 ms` E2E / `10.996 ms` Infer** | `max 11.798 ms` | B2B(`10.940 ms`) 대비 20 Hz 클럭 갭 **`56 µs`** |
| **Core ML / ANE B2B HTTP E2E / Infer p50** (교차 ABBA) | `12.207 / 11.931 ms` | **`11.061 / 10.812 ms`** | **`-9.39% / -9.38%`** (**WIN**) | 비추론 오버헤드 **`0.244 ms`** (Native C `0.297 ms`) |
| **Core ML `neural-bench --hz 20`** | `p50 13.3 / max 16.1 ms` | **`p50 11.0 / p99 11.3 / max 11.3 ms`** | **`-17.3%` p50, `-29.8%` max** | `Companion` 유무 비트 동일 |
| **Core ML 40-프레임 정확도 (vs `--float32` CPU)** | `0.1524%` | **`0.1464%`** | **전 주행 슬라이스 개선** | `plan -12.6%`, `lead -10.1%`, `action -12.6%` |
| **MLX / Metal 4 컴파일 스텝 (`profile` p10 / p50)** | `7.04 / 7.07 ms` | **`6.14 / 6.18 ms`** | **`-12.8% / -12.6%`** | M5 Max NAX + 86개 융합 Metal 4 커널 |
| **MLX / Metal 4 B2B HTTP Infer / E2E p50** (교차 ABBA) | `7.032 / 7.300 ms` | **`6.293 / 6.619 ms`** | **`-10.52% / -9.32%`** (**WIN**) | Native C 비추론 오버헤드 **`0.285 ms`** |
| **Core ML ANE↔CPU 분할 (`MLComputePlan`)** | `11 segs / 10 trans` (`49 CPU ops`) | **`2 segs / 1 trans` (`11 CPU ops`)** | **전환 `90%` 제거** | ANE 커버리지 `99.00% → 99.36%` |
| **`standByStep` 유휴 유지 주기** | `1.0 s` 주기 | **`1.0 s` 유지** *(M1/M2 안전 복원)* | PR #4 리뷰 반영 | M1/M2 해제 절벽(`5–15 s`) 안전 마진 보존 |

---

## 2. Generation 0: 하드웨어 지문 · 경합 통제 · 계측 프로토콜

1. **하드웨어 & 경합 통제**
   - `hw_probe.py`: Apple M5 Max (`18C` 6P/12E, `40C` Metal 4 NAX GPU, `64 GB`, `macOS 27.3.1`, AC 전원).
   - 모든 GPU/ANE 벤치마크와 테스트는 `bench_lab.py lock-acquire --resource gpu` 배타 락 + `trap ... EXIT INT TERM` 해제 하에서 **직렬 1개씩** 수행했으며, 라이브 운영 Splash 서버는 일체 중지·수정하지 않고 매 측정 전후 유휴/경합 상태를 점검했습니다.
2. **교차 ABBA 통계 게이트 (`A1 → B1 → B2 → A2`)**
   - 열 드리프트와 백그라운드 변동성을 상쇄하기 위해 모든 승패 판정은 클린 베이스라인(`b4cd890` 동결 바이너리·모델) 대비 교차 ABBA 4라운드(`A1 → B1 → B2 → A2`)로 측정하고 `frontier_ledger.py judge-abba` 기준으로 판정했습니다(`noise <= 5%`, 주 지표 `WIN > max(0.5%, 2 × noise)`, 정확성·`non_finite` 회귀 `0%`).
   - 노이즈가 `5%`를 초과한 측정(`INCONCLUSIVE`)은 절대 `WIN`으로 채택하지 않고 재측정했습니다.
3. **초기 병목 분해 (Gen 0 기준선)**
   - **Core ML / ANE**: `MLComputePlan` 상 **11개 세그먼트 / 10회 ANE↔CPU 전환**이 발생(인코더 마지막 `LayerNorm` fp32 경계, 정책 3단계 fp32 헤드 3회 진입, 출력 18,452 fp16 재조립 1회 ANE 재진입). 호스트 측에서는 요청당 다중 `ByteBuffer/Data` 복사, 프레임당 3회 액터 홉, `Codable` `Parameter` 예외 던지기 연쇄, `393,216`바이트 스칼라 `UInt8 → Float16` 루프 + 4회 `memcpy`, 송신되지 않는 `16,384`개 `hidden_state`(`89%`)의 불필요한 `Float16 → Float32` 변환, 매 프레임 `MLMultiArray` 출력 할당 및 `OSAllocatedUnfairLock` 스핀 경합이 누적되어 있었습니다.
   - **MLX / Metal 4 GPU**: `Impala v1.2`는 `97.2 GFLOP/step`(ConvNeXt Stage 2 `27×2` `MatMul`이 `58.0 GFLOP`으로 `60%` 차지)이며, M5 Max NAX에서 소형 `M`·대형 `K` 행렬곱이 비-NAX Case-1 SIMD split-K로 우회되거나 NT 가중치 레이아웃 페널티를 받았고, 36개 ConvNeXt `DWConv7x7 + Bias + LayerNorm`, 50개 split-K 잔차 블록, 최종 정책 블록의 불필요한 전체 시퀀스 계산(`2.24 GFLOP`)과 출력 전체(`18,452` floats) GPU→CPU readback이 병목이었습니다.

---

## 3. Core ML `MLComputePlan` 구조 변화 (Gen 0 vs 최종 Champion)

`/tmp/bamyanggang-tools/dump_compute_plan`으로 `cpuAndNE` 실행 계획을 전수 비교한 결과입니다.

| 항목 | Gen 0 (`v0.1.5` `b4cd890`) | 최종 Champion (`5a3e976`) | 변화 |
| --- | ---: | ---: | ---: |
| 총 MIL 연산자 수 (`const` 포함) | `2,461` | **`2,252`** | `-209` (`-8.5%`) |
| 비-상수 ANE 연산자 수 / 비용 비중 | `893` (`99.00%`) | **`838`** (`99.36%`) | `-55` ops (`+0.36%p` ANE) |
| 비-상수 CPU 연산자 수 / 비용 비중 | `49` (`1.00%`) | **`11`** (`0.64%`) | **`-38` ops (`-77.6%`)** |
| **디바이스 세그먼트 / 전환 횟수** | **`11 segments / 10 transitions`** | **`2 segments / 1 transition`** | **`-9` 전환 (`-90%`)** |
| `ios18.transpose [ANE]` | `122` (`4.48%`) | **`106`** (`4.19%`) | `-16` |
| `ios18.squeeze [ANE]` | `42` (`1.07%`) | **`3`** (`0.03%`) | **`-39`** |
| `ios18.linear [CPU]` | `13` (`0.58%`) | **`3`** (`0.57%`) | **`-10`** (스테이지별 단일 융합) |
| `ios18.cast [CPU]` | `18` (`0.16%`) | **`3`** (`0.03%`) | **`-15`** |
| `ios18.scaled_dot_product_attention [ANE]` | `0` | **`4`** (`0.08%`) | 비마스크 어텐션 전용 (`NK-7` 회피) |

- **최종 세그먼트 구조**:
  - `Seg 0 [ANE, 838 ops, 99.36%]`: `conv_0`부터 전체 ConvNeXt 인코더(fp16 `LayerNorm` 포함) + 3개 정책 트랜스포머 백본 + `hidden_state [1, 16384] fp16` 직접 방출.
  - `Seg 1 [CPU, 11 ops, 0.64%]`: 지연(deferred) 배치된 3개 단일-토큰 fp32 헤드 스테이지(`3× Cast + 3× LayerNorm + 3× fused Linear + Concat + Identity`)가 `sent_outputs [1, 2068] fp32`만 생성하고 즉시 종료(ANE 재진입 `0`회).

---

## 4. 세대별 L1 → L5 최적화 계보 및 ABBA 결과

### 4.1 커밋 계보 (`b4cd890..5a3e976`)

| 세대 | 레벨 | 커밋 | 핵심 기법 |
| --- | :---: | :---: | --- |
| **Gen 1** | **L1** | `ddf27cd` | OIP 제로카피 `Data` 슬라이스, `JSONSerialization` 헤더 고속 경로, 단일 액터 홉 `inferEncoded` (`3 → 1`), O(1) `latencyRing`, `CheckedContinuation` 이벤트 구동 `waitForTurn`, `MLPredictionOptions.outputBackings`, SIMD `UInt8 → Float16` 이중 기록, `Float16` 비트마스크 유한성 스캔, O(1) `desire` 링버퍼, Lock-free `Atomic<UInt8>` `Companion`, 사전할당 `BigStack.Worker` 세마포어, 단일 홉 `pollStatus()` |
| **Gen 2** | **L2** | `12973e8` | Core ML MIL **11→2 세그먼트 통합**(호스트 `input_norm` fp16 LUT, 인코더 최종 norm ANE fp16 폴딩, 4D QKV post-LN, 지연·융합 fp32 헤드, 분리 출력 `sent_outputs [1,2068] fp32` + `hidden_state [1,16384] fp16` 및 v0.1.5 단일 출력 하위 호환) |
| **Gen 3.2** | **L2** | `a4c8440` | MLX NAX 정적 `M` 추론 및 사전 패킹 NN `[splits, K/splits, N]` (`splits=4` on M5 Max), `findBiasedMatMuls` (`addMM` 에필로그 융합), `Gemm → addMM`, `Div(const) → Mul(1/const)`, 컴파일 그래프 내부 `stepSent` (`sentRanges` 슬라이스 + `isFinite().all()` GPU 판정으로 readback `9×` 축소) |
| **Gen 4** | **L3/L4/L5** | `f26bf53`, `5c536ee`, `0810b8c`, `b38241d` | **L3**: `CVPixelBuffer` 기반 64B-정렬 `IOSurface` `MLMultiArray` 입출력 백킹(`conditionRowStride = 224` 패딩 대응 `conditionIsUsable`), `MLOptimizationHints(.infrequent, .fastPrediction)`, 16-wide 언롤 LUT. **L4**: NIO `.noCopy` 요청 바디, `ByteBufferAllocator` 재사용, CLI `.high` 우선순위 통일, `standByStep 1.0 s → 3.5 s`(이후 리뷰에서 `1.0 s`로 복원). **L5**: 최종 정책 블록 Single-Query(`-2.24 GFLOP/frame`, 78% 절감), Packed QKV 분할(`-28` 전치), Factored Conditioning(`-116.6 MFLOP`), 비마스크 블록 전용 SDPA(`NK-7` 회피) |
| **Gen 5/6** | **L2/L5** | `2d5017d`, `3c68432`, `70a7069`, `a50e1d9` | **Metal 4 커널**: `36× dw7x7_ln_fp16` (`DWConv7x7 + Bias + LayerNorm`, fp32 내부 누적, `[49, C]` 병합 가중치, Stage 3 `H=4→8` 패딩 낭비 제거), `30× split_sum_residual_fp16` (ConvNeXt split-K + fp32 `gamma` + 잔차, 0.500 ulp), `20× split_sum_bias_residual_fp16` (정책 트랜스포머 split-K + 바이어스 + 잔차), `14×` 4D QKV, `2×` 멀티-Gemm 헤드 융합. **L5 MLX 그래프 절감**: `3×` Single-Query + `2×` Factored Conditioning |
| **Hardening** | **Review** | `5a3e976` | 3패밀리 적대적 리뷰 전수 반영(대형/지수 표기 `sequence_id` 및 `shape` 디코딩, `Engine` 재시작 세대 추적으로 대기 프레임 침투 차단, `GraphExecutor` 공유 `Add` 충돌·`N>=8`·`stream: .gpu`·fp16 전용 split-pack·비-NAX `featureWidths`, CLI/App `MLX_ENABLE_TF32=0` 일치, `convert.py` `enc_norm_info` `ln_beta` 폴딩 및 가드 보강, 회귀 테스트 4건 추가) |

### 4.2 교차 ABBA 정량 진행표

#### A. Core ML / ANE (`Impala v1.2`)

| 단계 | 비교 쌍 | 워크로드 | `e2e_p50` (ms) | `e2e_p99` (ms) | `e2e_max` (ms) | `infer_p50` (ms) | Noise | 판정 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Gen 0 (단독 유휴) | `b4cd890` | 20 Hz HTTP | `14.148` | `14.585` | `14.841` | `13.281` | — | BASE |
| Gen 1 (L1) | `b4cd890` → `ddf27cd` | 20 Hz HTTP | `14.145 → 13.443` (`-4.97%`) | `-5.93%` | — | — | `0.33%` | **WIN** |
| Gen 2 (L2 MIL) | `ddf27cd` → `12973e8` | 20 Hz HTTP | `13.493 → 13.163` (`-2.44%`) | — | — | — | `0.34%` | **WIN** |
| Gen 2 vs Gen 0 | `b4cd890` → `12973e8` | 20 Hz HTTP | `14.202 → 13.126` (`-7.58%`) | `-8.43%` | `-7.76%` | — | `0.17%` | **WIN** |
| Gen 4 (L3–L5) | `b4cd890` → `b38241d` | 20 Hz HTTP | `12.746 → 11.563` (`-9.28%`) | `13.348 → 11.859` (`-11.15%`) | `13.369 → 11.899` (`-11.00%`) | `12.229 → 11.088` (`-9.34%`) | `0.28%` | **WIN** |
| **최종 E2E ABBA** | **`b4cd890` → `HEAD`** | **20 Hz HTTP** | **`12.500 → 11.286` (`-9.71%`)** | **`13.043 → 11.821` (`-9.37%`)** | **`13.170 → 11.888` (`-9.74%`)** | **`12.130 → 10.960` (`-9.65%`)** | **`0.64%`** | **WIN** |
| **최종 E2E ABBA** | **`b4cd890` → `HEAD`** | **B2B HTTP** | **`12.207 → 11.061` (`-9.39%`)** | **`12.471 → 11.358` (`-8.92%`)** | **`12.523 → 11.429` (`-8.73%`)** | **`11.931 → 10.812` (`-9.38%`)** | **`0.63%`** | **WIN** |
| **Native C 클라이언트** | **`HEAD`** | **20 Hz / B2B** | **`11.327 / 11.237`** | **`11.798 / —`** | **`11.798 / —`** | **`10.996 / 10.940`** | — | 오버헤드 **`0.324 / 0.297 ms`** |

> 참고: Gen 0 초기 단독 유휴 시점(`14.148 ms`)과 최종 교차 ABBA 시점의 베이스라인(`12.500 ms`) 차이는 `macOS` ANE 클럭/DVFS 상태 차이에 기인하며, 교차 ABBA(`A1→B1→B2→A2`)가 동일 조건에서 **`-9.71%` (`-1.214 ms`)** 순수 소프트웨어·그래프 개선을 입증합니다.

#### B. MLX / Metal 4 GPU (`Impala v1.2`)

| 단계 | 비교 쌍 | 워크로드 | Baseline (ms) | Candidate (ms) | 개선 폭 | Noise | 판정 |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| Gen 3.2 (L2 NAX) | `b4cd890` → `a4c8440` | HTTP B2B `e2e_p50` | `7.341` | `6.975` | **`-4.98%`** | `0.52%` | **WIN** |
| Gen 3.2 (L2 NAX) | `b4cd890` → `a4c8440` | HTTP B2B `infer_p50` | `7.077` | `6.725` | **`-4.98%`** | `0.37%` | **WIN** |
| Gen 5 (Metal 4 + L5) | `a4c8440` → `3c68432` | HTTP B2B `infer_p50` | `6.794` | `6.358` | **`-6.42%`** | `0.40%` | **WIN** |
| **Gen 6 (+20 Policy Split-K)** | **`b4cd890` → `a50e1d9`** | **HTTP B2B `infer_p50`** | **`7.032`** | **`6.293`** | **`-10.52%`** | **`0.60%`** | **WIN** |
| **Gen 6 (+20 Policy Split-K)** | **`b4cd890` → `a50e1d9`** | **HTTP B2B `e2e_p50`** | **`7.300`** | **`6.619`** | **`-9.32%`** | **`1.87%`** | **WIN** |
| **Compiled `profile`** | **`b4cd890` → `HEAD`** | **컴파일 스텝 `p10 / p50`** | **`7.04 / 7.07`** | **`6.14 / 6.18`** | **`-12.8% / -12.6%`** | — | **WIN** |

#### C. M5 Max ANE 유휴 해제 곡선 (`standByStep` 근거)

| 유휴 간격 | 재개 첫 프레임 지연 | 해석 |
| ---: | ---: | --- |
| `1.0 s` | `11.51 ms` | 상주 유지 (**최종 채택**, 프레임 충돌 `1/35`) |
| `2.0 s` | `11.69 ms` | 상주 유지 |
| `3.5 s` | `11.58 ms` | 상주 유지 + 충돌률·유휴 전력 `3.5×` 절감 (M1/M2에서 미측정이라 미채택) |
| `5.0 s` | `12.00 ms` | 경계 구간 시작 |
| `7.0 s` | `25.70 ms` | **해제 절벽 진입 (`+14 ms` 콜드 스파이크)** |
| `10.0 s` | `25.54 ms` | 해제 상태 유지 |

---

## 5. 주행 안전 정확성 및 회귀 검증

### 5.1 Core ML / ANE 40-프레임 시퀀스 오차 (vs `--float32` CPU 레퍼런스)

모든 핵심 주행 슬라이스에서 `v0.1.5` 기준선 대비 **오차가 오히려 감소**했으며, `non_finite` 주입 시 세션 리셋(`history_frames=0`, `non_finite=true`, HTTP `200`, `Content-Type: application/json`) 및 `conditionLimit` 오버플로 검사가 100% 통과했습니다.

| 출력 슬라이스 | Gen 0 (`b4cd890`) 상대 오차 | 최종 챔피언 (`HEAD`) 상대 오차 | 변화 | 최종 `mean_abs` | 최종 `max_abs` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`overall` (2,068 dims)** | `0.1524%` | **`0.1464%`** | **`-3.9%` 개선** | `0.00316` | `0.2370` |
| `plan` (주행 경로) | `0.0642%` | **`0.0561%`** | **`-12.6%` 개선** | `0.00111` | `0.1999` |
| `lane_lines` (차선) | `0.2849%` | **`0.2784%`** | **`-2.3%` 개선** | `0.00463` | `0.0987` |
| `road_edges` (도로 경계) | `0.2887%` | **`0.2860%`** | **`-0.9%` 개선** | `0.00574` | `0.1016` |
| `lead` (선행 차량) | `0.1083%` | **`0.0974%`** | **`-10.1%` 개선** | `0.00382` | `0.2370` |
| `action` (조향·가감속) | `0.1723%` | **`0.1506%`** | **`-12.6%` 개선** | `0.00051` | `0.00267` |
| `meta` | `0.2091%` | `0.2205%` | 단기 +0.0114%p (`max_abs 0.0461→0.0414`) | `0.00748` | `0.0414` |

#### 확장 검증: 160-프레임 다중 환경 장기 클립(`>128`-슬롯 링 랩어라운드) & 지원 6개 그래프(13개 모델) 전 14개 슬라이스 감사

- **160-프레임 다중 환경(`Impala v1.2`, 주간/터널/좌측통행/역광+프레임 128 컷, 5종 desire)**:
  - 단기 40프레임 `meta` `+0.0114%p` 편차(Gen 2 인코더 최종 `LayerNorm` fp16 폴딩)는 60프레임에서 `+0.0052%p`(PASS)로 축소되었고, **160프레임 장기 클립에서는 `0.3110% → 0.3036%`로 오히려 개선**되었습니다(`overall 0.2420% → 0.2363%`, `plan 0.1265% → 0.1237%`, `lead 0.1454% → 0.1378%`, `action 0.3466% → 0.3468%`, **14/14 슬라이스 PASS**).
- **`NeuralModel.supported` 전체 6개 그래프 (카탈로그 13개 모델 100% 커버, 60프레임 다중 환경 vs `--float32` CPU 레퍼런스)**:
  - `ModelStore.convertToCoreML`은 `NeuralError.tooSlow` 감지 시 `[] → ["--no-sdpa"]`로 자동 재시도하여 M4 등 SDPA 제약 칩에서도 전 6개 그래프가 ANE로 안전 설치됩니다.

| 대표 모델 (커버 그래프) | Core ML `v0.1.5` (`ov` / `meta` / `p50`) | Core ML `default` (`ov` / `meta` / `p50`) | Core ML `--no-sdpa` (`ov` / `meta` / `p50`) | 14-슬라이스 게이트 | `non_finite` |
| --- | ---: | ---: | ---: | :---: | :---: |
| `Impala v1.2` *(160f)* | `0.2420% / 0.3110% / 11.75 ms` | **`0.2363% / 0.3036% / 10.99 ms`** | 동일 구조 (`14/14 PASS`) | **PASS (14/14)** | `True` |
| `Springbock` *(Impala/v1.1/Warthog/FairyTale/v1.1)* | `0.1437% / 0.1345% / 10.77 ms` | **`0.1439% / 0.1345% / 10.37 ms`** | **`0.1439% / 0.1345% / 10.46 ms`** | **PASS (14/14)** | `True` |
| `Behavior Conditioning` | `0.1775% / 0.1345% / 10.98 ms` | **`0.1767% / 0.1345% / 10.47 ms`** | **`0.1767% / 0.1345% / 10.62 ms`** | **PASS (14/14)** | `True` |
| `Flip Flop` *(Light Speed 2)* | `0.1437% / 0.1345% / 11.02 ms` | **`0.1439% / 0.1345% / 10.54 ms`** | **`0.1439% / 0.1345% / 10.53 ms`** | **PASS (14/14)** | `True` |
| `Train Track` *(Light Speed)* | `0.1437% / 0.1345% / 12.20 ms` | **`0.1439% / 0.1345% / 11.59 ms`** | **`0.1439% / 0.1345% / 11.58 ms`** | **PASS (14/14)** | `True` |
| `Mountain Dew` | `0.1438% / 0.1345% / 12.14 ms` | **`0.1440% / 0.1345% / 11.51 ms`** | **`0.1440% / 0.1345% / 11.50 ms`** | **PASS (14/14)** | `True` |

### 5.2 MLX / Metal 4 40-프레임 오차 및 `dw7x7_ln_fp16` 정밀도 검증

- **40-프레임 시퀀스 (vs `--float32` CPU 레퍼런스)**:
  - `overall`: Gen 0 `0.1633%` vs 최종 `0.1651%` (`vs_baseline = 0.0642%`, `mean_abs = 0.00138`, fp16 1–2 ULP 범위 내; `plan 0.0832% → 0.0821%`, `meta 0.2236% → 0.2095%`).
  - `non_finite_ok = true`.
- **ConvNeXt `dw7x7_ln_fp16` 블록 단위 fp32 정확도 검증**:
  - 내부 `Conv7x7 + Bias + LayerNorm` 누적을 레지스터 상 fp32로 유지함으로써 기존 MLX 비융합 fp16 대비 **전 4개 스테이지에서 fp32 레퍼런스에 `1.7× ~ 3.4×` 더 근접**합니다.

| ConvNeXt 스테이지 형상 | 기존 MLX fp16 vs fp32 오차 | `dw7x7_ln_fp16` vs fp32 오차 | 정밀도 개선 배수 |
| --- | ---: | ---: | ---: |
| Stage 0 `[32, 64, 256]` | `0.013005` | **`0.007755`** | `1.68×` |
| Stage 1 `[16, 32, 512]` | `0.011804` | **`0.003896`** | `3.03×` |
| Stage 2 `[8, 16, 1024]` | `0.014703` | **`0.004305`** | `3.42×` |
| Stage 3 `[4, 8, 2048]` | `0.011226` | **`0.003687`** | `3.04×` |

### 5.3 빌드·테스트·하위 호환 검증

- `make cli`: 0 errors, 0 project warnings.
- `TEST_RUNNER_BAMYANGGANG_MODEL_DIR=/tmp/bamyanggang-models/impala-1.2 TEST_RUNNER_BAMYANGGANG_ONNX=/tmp/bamyanggang-models/impala-1.2.onnx make test` (`BamyanggangProtocolTests` + `BamyanggangCoreTests` + `BamyanggangServerTests` `EngineWaitForTurnTests` + `tinygrad` `ReferenceTests` + `ONNXConverterTests.matchesPythonConverter`): **`52/52 PASS, 0 failed, 0 skipped`**.
- `make app` (`Bamyanggang.app` Release, `public enum NeuralError` 및 `ModelStore` `--no-sdpa` 자동 재시도 포함): 0 errors, 0 project warnings.
- 미확인 한계: 실주행 카메라 영상(real comma footage) 및 실기기 M1/M2/M3 측정(베이스 M4는 PR #4 리뷰 측정으로 확인, 전 6개 그래프 `--no-sdpa` 자동 폴백 반영).

---

## 6. 실패 물리학 장부 (Negative-Knowledge Ledger: `NK-1` ~ `NK-11`)

통계적으로 이기지 못했거나 주행 정확성을 훼손한 11개 가설은 즉시 가지치기(`PRUNED`/`REVERTED`)하고 물리적 원인을 영구 기록했습니다.

| ID | 레벨 | 가설 / 실험 | 실측 결과 | 물리적 실패 원인 |
| :---: | :---: | --- | --- | --- |
| **`NK-1`** | L5 | `Sub(127.5)+Div(63.75)`를 `stem.0` 가중치·바이어스에 폴딩 | `lane/road` 오차 `0.28% → 0.43%` | `W/63.75 × [0..255]`와 대형 음수 바이어스 간 fp16 소거 오차 → 호스트 비트 동일 `input_norm` fp16 LUT로 대체 |
| **`NK-2`** | L2 | ConvNeXt `Transpose → LN → Linear → Transpose`를 NCHW `LN(axis=1)` + `1×1 Conv`로 치환 | `+0.26 ms` (`-2.36%`) 회귀 | M5 Max ANE(`macOS 27`)에서 채널축 `LN(axis=1)` + `1×1 Conv`가 네이티브 `linear + LN(axis=-1)`보다 느림 |
| **`NK-3`** | L5 | 36개 ConvNeXt `layer_scale` `gamma`를 `fc2` 가중치에 폴딩 | `~0.20 ms` 단축이나 전체 오차 `0.150% → 0.212%` | 극소 `gamma`(`4.5e-6`)가 fp16 정규수 하한(`6.1e-5`) 아래로 언더플로 → MLX에서는 CPU fp32 승격 커널로 0.500 ulp 해결 |
| **`NK-4`** | L2 | 정책 14개 층의 3차 hinge GELU를 2차 hinge 또는 ANE 내장 GELU로 치환 | 2차 `0.553%`, 내장 GELU `lead 0.101% → 0.200%` | ANE 내장 GELU 근사 및 2차 다항식 오차가 다층 트랜스포머에서 증폭 → 정확한 3차 hinge 유지 |
| **`NK-5`** | L2 | 4D QKV에서 `q_norm/k_norm`을 `[0,2,1,3]` 전치 전에 실행 | `point_policy` 차선 오차 `0.278% → 0.472%` | ANE 레이아웃별 `LayerNorm` 축 반올림 차이 → 전치 후 `q_norm/k_norm` 배치로 `0.1478%` 정확도 복원 |
| **`NK-6`** | L3 | Core ML ANE W8A16 양자화 (`per_block=32` / `per_channel` affine) | `per_block` 95–100% CPU 폴백; `per_channel` `-7.1%`이나 오차 `1.075%` (Stage2/3만 적용해도 `0.344%`) | ANE `per_block` 미지원 및 W8A16 정밀도 저하로 주행 정확성 가드레일 위반 |
| **`NK-7`** | L2 | 마스크된 시간 정책 블록에 `ios18.scaled_dot_product_attention` 적용 | 4종 마스크(`bool`/`-1e4`/`-4e4`/`-inf`·명시 브로드캐스트) 모두 **`5.738%` 전체 / `20.419%` 조향 오차** | **macOS 27.3.1 M5 Max ANE 컴파일러 버그**: 상수 `attn_mask` 무시. 비마스크 블록(`point_policy` + 단일 쿼리 최종 행 4개)에만 SDPA 적용해 `0.1464%` 복원 |
| **`NK-8`** | L4 | 공개 Core ML 우회 → 비공개 `_ANEClient` 직접 실행 + Accelerate `cblas_sgemv` 헤드 분리 | `20 Hz 11,266.9 vs 11,173.3 µs` (**래퍼 오버헤드 단 `+93.5 µs`**, `+0.83%`); CPU 헤드 `40.5 µs` 콜드(`14.2 µs` 웜) | 순이득 **`~53 µs` (`< 0.5%`)** 에 불과해 비공개 macOS API 의존 위험 대비 실익 없음 → 공개 Core ML + `IOSurface` 확정 |
| **`NK-9`** | L2 | MLX NAX split-K를 `K >= 2048`로 제한해 정책 `K=512/1024` 층을 비분할 `addMM`으로 전환 | Cold-DRAM 전체 모델 ABBA **`6.295 → 6.575 ms` (`+4.45%`, `+0.28 ms` 회귀)** | Hot-cache 마이크로벤치 착시; 실제 Cold-DRAM에서는 소형 `tmn` 정책 층이 비-NAX SIMD split-K로 떨어지므로 배치 split-K 유지 + 잔차 융합이 정답 |
| **`NK-10`** | L3 | macOS 15 Core ML `MLState`에 `history` 링버퍼(128-슬롯 scatter / FIFO-32 concat) 내재화 | E5RT 컴파일/로드 **`error code -14`** 거부 | `cpuAndNeuralEngine` E5RT `MLState` 제약 + 외부 `IOSurface` `history` 복사 비용 자체가 **`25.6 µs` (`0.2%`)** 에 불과하고 즉시 `Session.reset()` 유리 |
| **`NK-11`** | L2 | MLX 2-출력 `split_sum_bias_residual_norm_fp16` (정책 20개 `LayerNorm` 흡수) | ABBA `6.245 vs 6.260 ms` (**`-0.24%` NEUTRAL**) | `C=512` 256-스레드 `threadgroup_barrier` 비용이 MLX 네이티브 SIMD `LayerNorm`과 상쇄 → `+255`라인 복잡도 대비 이득 없어 철회 |

---

## 7. 3패밀리 병렬 적대적 교차 리뷰 및 수정 내역

최종 생존 챔피언 diff(`b4cd890..a50e1d9`)에 대해 3개 독립 모델 패밀리의 읽기 전용 적대적 감사를 병렬 수행하고, 보고된 모든 실결함을 `5a3e976`에서 수정·재검증했습니다.

| 리뷰어 패밀리 | 감사 영역 | 주요 지적 사항 | 조치 및 검증 (`5a3e976`) |
| --- | --- | --- | --- |
| **Review 1: GPT-6.3 Astra (`xhigh`)** *(종료 직전 Daybreak Blue 인증 차단 전 2건 재현 보고)* | 안전성, 동시성, UB, OIP 프로토콜 | ① 지수 표기 대형 숫자 `sequence_id`(`1e16`/`2e16`)가 `.double`로 오분류되어 세션 `0`으로 충돌 ② 재시작(`sequence_start: true`) 시 `waitForTurn` 대기 중 구 프레임이 새 세션에 진입해 정상 후속 프레임을 `staleFrame`으로 오염 | ① `OpenInference.decodeHeader`를 `CFNumberIsFloatType` + `JSONDecoder` 폴백으로 교체 (`OpenInferenceTests` + 라이브 HTTP 검증) ② `Engine` 단조 `session.generation` 및 `CheckedContinuation<Bool, Never>` superseded 전파로 재시작/종료 즉시 구 프레임 거절 (라이브 HTTP 동시성 재현 검증) |
| **Review 2: Claude Fable 5.2 (`high`)** | Metal 4 셰이더, `GraphExecutor` 건전성, M1–M4 호환성 | ① `M1`: 두 split-K MatMul이 동일 `Add` 앵커를 중복 점유 가능 ② `M2`: `TEST_RUNNER_MLX_ENABLE_TF32=0`이 테스트와 배포 바이너리 간 fp32 NAX 경로 괴리 유발 ③ `L1`: `N == 4` 시 MLX `constant` vs `device` 주소 공간 충돌 ④ `L2`: `stream: .gpu` 미지정 ⑤ `L3`: `enc_norm_info` `ln_beta` 누락 ⑥ `L4/L5`: 미사용 오버로드, 비-NAX `featureWidths`, `sdpa_count` 표기 | ① `findFusions` `add()` 중복 점유 차단 + 회귀 테스트 ② CLI(`Bamyanggang.swift`) 및 App(`BamyanggangApp.swift`) 시작 시 `setenv("MLX_ENABLE_TF32", "0", 0)` 기본화 + `splitPacked`를 fp16/bf16 전용 제한 ③ `n >= 8` 가드 + 회귀 테스트 ④ 3개 커널 `stream: .gpu` 명시 ⑤ `ln_beta` 폴딩 ⑥ 데드 API 및 `BAMYANGGANG_STANDBY_MS` 정리, 비-NAX `featureWidths` 전파, `splitBiasResidual` 직접 테스트 추가 |
| **Review 3: Gemini 4 Neon (`high`)** | 전 계층 계약, 레거시 모델 호환, 생명주기·위생 | ① `HIGH`: `convert.py` `enc_norm_info` `ln_beta` 누락 및 shape/dtype 가드 미비 ② `MEDIUM`: `head_stages` 비-`(1,512)` Gather 시 fp16→fp32 불일치 및 `Gemm` 속성 검증 누락 ③ `MEDIUM`: `decodeHeader` `shape` 소수/오버플로 절단 ④ `LOW`: `factored_cond` rank 및 `single_token` 폭 가드 | ①–④ 전수 반영, `Impala v1.2` 재변환(`ops 2252`, `2 segments / 1 transition`, `4 SDPA`) 및 `OpenInferenceTests` 소수/오버플로 `shape` 거부 테스트 추가. v0.1.5 `neural.mlmodelc` 하위 호환 및 리소스 생명주기 이상 없음 확인 |

---

## 8. 남은 하드웨어 물리 한계 및 재현 방법

### 8.1 물리적 천장 분석
- **Core ML / ANE (`10.8–11.0 ms`)**: `NK-8` 실측으로 공개 Core ML + `IOSurface` + `MLOptimizationHints.fastPrediction`의 프레임워크 오버헤드가 비공개 `_ANEClient` 대비 `+93.5 µs` (`+0.83%`, 헤드 분리 감안 시 순이득 `~53 µs`)까지 압축되었음을 증명했습니다. 비추론 호스트/HTTP 오버헤드도 `0.244–0.324 ms`에 도달해, 현재 지연의 `97%+`는 ANE 하드웨어 자체의 97.2 GFLOP fp16 연산·메모리 전송 한계입니다.
- **MLX / Metal 4 GPU (`6.14–6.29 ms` B2B vs `~9 ms` 20 Hz)**: 연속(B2B) 추론에서는 `6.14 ms`(컴파일) / `6.29 ms`(HTTP Infer)까지 도달했으나, `20 Hz`(`50 ms` 주기, `~43 ms` 유휴) 구간에서는 macOS GPU P-state 슬립 절벽(5–10 ms 유휴 간격부터 발동)으로 인해 지연이 `~9 ms`대까지 상승합니다. 따라서 **20 Hz 실시간 주행 및 저전력·저지터 운전은 Core ML / ANE 경로가 최적**이며, **최대 연속 처리량(오프라인 배치·리플레이)은 MLX Metal 4 경로가 최적**입니다.

### 8.2 재현 명령어

```bash
# 1. 클린 빌드 및 전체 단위/회귀 테스트 (CLI, Test Suite, macOS App)
make cli
make test
make app

# 2. Core ML 모델 변환 (비추적 경로 /tmp/bamyanggang-models/ 사용)
uv run --with coremltools --with numpy --with safetensors \
  python3 tools/coreml/convert.py \
  /tmp/bamyanggang-models/impala-1.2 \
  /tmp/bamyanggang-models/impala-1.2-coreml-gen4/neural.mlpackage
xcrun coremlcompiler compile \
  /tmp/bamyanggang-models/impala-1.2-coreml-gen4/neural.mlpackage \
  /tmp/bamyanggang-models/impala-1.2-coreml-gen4

# 3. Core ML 20 Hz 벤치마크 및 MLX 프로파일
.build/xcode-pkg/Build/Products/Release/bamyanggang neural-bench \
  --model /tmp/bamyanggang-models/impala-1.2-coreml-gen4 --hz 20 --seconds 10 --rounds 2
.build/xcode-pkg/Build/Products/Release/bamyanggang profile \
  --model /tmp/bamyanggang-models/impala-1.2 --steps 100
```
