<p align="center">
  <img src="docs/banner.expanded.svg" alt="bamyanggang(밤양갱): runs openpilot's big driving model on a Mac on the same network" width="1280" />
</p>

# 이 브랜치: 큰 주행 모델을 뉴럴 엔진(ANE)으로

openpilot의 큰 주행 모델(Springbok, Impala v1.2)을 GPU 대신 애플 실리콘의 뉴럴 엔진에서 돌립니다. M2 맥북 에어에서 한 장을
**약 19ms**에 계산하고, 칩 전체 소비 전력은 약 4W입니다. 같은 모델을 v0.1.1처럼 GPU(MLX)로 돌리면 50ms에 11W입니다.

> **In short:** this branch runs openpilot's big driving model on the Apple Neural Engine through Core ML. On an M2 MacBook Air a frame takes
> about 19 ms at about 4 W for the whole chip, against 50 ms and 11 W through MLX on the GPU. Most of the last third came from one finding: at 20 Hz
> the Neural Engine is a third slower unless a performance core stays awake while it works. Outputs are close to the fp16 model's, not the same bits.
> The rest of the original README follows [below](#bamyanggang).

## 결과

M2 맥북 에어(10코어 GPU, 16GB), 20Hz로 한 장씩.

| Springbok 한 장 계산 | 평균 | P95 | 칩 전체 전력 | 20Hz |
| --- | --- | --- | --- | --- |
| GPU, MLX fp16 (v0.1.1) | 50.0ms | 51.2ms | 11.0W | 못 따라감 |
| 뉴럴 엔진, 코어를 깨워 두지 않음 | 29.7ms | 31.4ms | 약 3.2W | 따라감 |
| **뉴럴 엔진, 이 브랜치** | **18.6ms** | **19.0ms** | **4.3W** | 따라감 |

마지막 줄은 앱에 실제 주행 프레임을 HTTP로 보내 잰 값이고, 나머지는 명령줄 도구로 쟀습니다.

comma 3X를 USB 이더넷으로 연결해 실제로 주행하며 콤마가 직접 기록한 값입니다. 카메라 변환부터 전송, 계산, 결과 해석까지 모두 포함합니다.

| 콤마 로그의 `modelExecutionTime` | 코어를 깨우기 전 (Impala, 8분) | 이 브랜치 (Springbok, 27분) |
| --- | --- | --- |
| 큰 모델이 처리한 프레임 | 9,572 (100%) | 32,333 (100%) |
| 중간값 / P95 / P99 | 46.1 / 60.0 / 64.7ms | **35.4 / 40.2 / 43.2ms** |
| 놓친 카메라 프레임 | 3.38% | **0.12%** |

27분 동안 느려지지 않았습니다. 맥의 계산 시간은 첫 3분 평균 19.1ms, 마지막 3분 평균 19.5ms였고, 칩 온도는 평균 46℃, 최고 55℃였습니다.
드물게 튀는 프레임은 있습니다. 1,608초 중 7초에 30ms를 넘는 프레임이 있었고, 가장 느린 한 장은 223ms였습니다.

## 왜 이렇게 빨라졌나

두 가지가 겹쳤습니다.

### 1. GPU에는 넘을 수 없는 바닥이 있었습니다 (50ms → 약 30ms)

Springbok의 영상 인코더는 ConvNeXt-XL이고 파라미터가 3억 4,900만 개입니다([comma 모델 카드](https://blog.comma.ai/1.0release-model-card/)).
계산의 대부분이 행렬곱과 합성곱입니다. 비슷한 크기의 Impala v1.2는 한 장에 약 97 GFLOP이 드는데, M2의 10코어 GPU는 이론상 최대가 약 3.6 TFLOPS라
완벽하게 짜도 27ms 아래로 내려갈 수 없습니다. 뉴럴 엔진은 바로 이런 계산만 하도록 따로 만든 회로라서 그 한계와 상관이 없고, 같은 일을 훨씬 적은 전력으로 합니다.
GPU는 그동안 비어 있습니다.

### 2. 뉴럴 엔진은 CPU가 자면 느려집니다 (약 30ms → 19ms)

영상을 쉬지 않고 연달아 넣으면 처음부터 18~20ms였습니다. 그런데 실제 주행처럼 50ms마다 한 장씩 넣으면 29~30ms로 늘어났습니다.
뉴럴 엔진이 일하는 동안 CPU는 결과만 기다리며 잠드는데, 그러면 칩의 공용 회로와 메모리 클럭이 최고 단계를 유지하지 못합니다.
그래서 **계산하는 동안만 고성능 코어 하나를 깨워 둡니다**(`NeuralModel.swift`의 `Companion`). 계산 내용은 바뀌지 않아 출력은 비트까지 같습니다.

`tools/power/clocks.c`로 칩의 클럭 단계를 직접 재면서 확인했습니다. 네 경우를 돌아가며 두 번씩 쟀고, 첫 번째 값을 적습니다(두 번째도 같은 양상입니다).

| 20Hz, 코어를 깨우는 기능은 두 번째 줄에서만 켬 | 한 장 | 메모리 클럭이 위쪽 두 단계(5단계 중)였던 시간 | 뉴럴 엔진 전력 |
| --- | --- | --- | --- |
| 아무것도 안 함 | 29.7ms | 22% | 1.4W |
| 계산하는 동안 고성능 코어 하나를 깨워 둠 (이 브랜치) | 20.5ms | 49% | 1.4W |
| 전혀 다른 프로그램(`yes`)이 고성능 코어를 계속 씀 | 18.8ms | 100% | 2.6W |
| 전혀 다른 프로그램이 효율 코어를 계속 씀 | 29.8ms | 23% | 1.4W |

아무 관계 없는 프로그램이 고성능 코어를 쓰기만 해도 빨라지고, 효율 코어로는 효과가 없습니다. 뉴럴 엔진을 프레임 직전에 미리 깨워 두는 방법도 시험했지만 효과가 없었습니다(29.2ms).
macOS가 클럭을 정하는 내부 규칙까지 확인한 것은 아니고, 위 측정에서 나온 결론입니다.

### 예전 ANE 시험과의 차이

2026년 9월에 다른 큰 모델로 했던 시험도 평균 19.3ms였습니다. 이번 계산이 그때보다 빨라진 것은 아닙니다. 그때는 저장된 영상을 연달아 넣었고,
한 장씩 들어오는 실제 주행 조건에서는 같은 방식이 29ms로 느려졌습니다. 이 브랜치는 연달아 돌릴 때의 속도를 실제 주행에서도 내게 한 것입니다.

직접 확인하려면 켜고 끄기를 번갈아 재면 됩니다. 출력이 비트까지 같은지도 함께 봅니다.

```sh
bamyanggang neural-bench --model Models/springbok-neural
# core kept awake |  mean   p50   p95   p99   max ms | outputs
# yes             |  20.3 ...
# no              |  29.3 ...                        | the same bits
```

## 정확도

뉴럴 엔진은 반올림 방식이 달라서 fp16 모델과 비트까지 같지는 않습니다. 녹화된 주행을 fp16 모델(v0.1.1의 MLX, Impala는 그와 비트까지 같은 엔진)과 똑같이 재생해 비교했습니다.

| fp16과의 차이 (평균 / 최대) | Springbok, 7,050장 | Impala v1.2, 실차 9,572장 |
| --- | --- | --- |
| 조향 출력(횡가속도) | 0.0008 / 0.018 m/s² | 0.0009 / 0.010 m/s² |
| 가감속 출력 | 0.0011 / 0.015 m/s² | 0.0006 / 0.013 m/s² |
| 3초 뒤 예상 경로 | 3mm / 9cm | 4mm / 4cm |
| 50m 앞까지 차선 위치 | 4mm / 4cm | 10mm / 23cm |

- 차이는 변환이 아니라 반올림에서 나옵니다. 같은 변환을 32비트로 만들어 CPU에서 돌리면 fp16 모델과 평균 0.13% 차이입니다(Impala). 비교 기준인 fp16 모델은 ONNX Runtime과 평균 0.14% 차이입니다(Springbok).
- 같은 입력에는 항상 같은 비트가 나옵니다. Impala로 30분(36,000장) 돌려 확인했습니다. Impala 수치와 이 시험은 마지막 층을 32비트로 바꾸기 전의 변환본으로 잰 것입니다.
- 뉴럴 엔진은 넘침과 NaN을 숨기고 그럴듯한 숫자를 내놓습니다. 그래서 앱이 입력을 먼저 검사해, fp16에서 비정상(`non_finite`)이 되는 입력이면 똑같이 비정상으로 답하고 기억을 초기화합니다.

## 쓰는 법

변환은 Xcode가 있는 맥에서 모델마다 한 번만 합니다. 먼저 [아래](#model) 방법으로 comma의 ONNX를 `graph.json`과 `weights.safetensors`로 바꿔 둡니다.
Springbok(2026년 12월 8일)은 `96459b27-133d-440c-9c50-3eb0f95bcb58/32768`, Impala v1.2는 `0468a55e-bf03-45c9-a32e-e5d05f42b412/24576`입니다.

```sh
mkdir -p Models/springbok-neural && cp Models/springbok/graph.json Models/springbok-neural/
uv run --no-project --python 3.12 --with coremltools==9.0 tools/coreml/convert.py Models/springbok .build/neural.mlpackage
xcrun coremlcompiler compile .build/neural.mlpackage Models/springbok-neural/
```

그다음 앱의 Settings → Model → + → Use Existing Folder…에서 `Models/springbok-neural`을 고르거나, `make serve ARGS="--model Models/springbok-neural"`로 띄웁니다.
콤마 쪽 설정은 그대로입니다. 처음 열 때는 macOS가 이 맥에 맞게 한 번 더 컴파일하느라 시간이 걸립니다.

## 바뀐 것

- `Sources/BamyanggangCore/NeuralModel.swift`: 뉴럴 엔진 모델 실행, 영상·특징·조향 의도의 기억, 입력 검사, 코어 깨우기
- `tools/coreml/convert.py`: `graph.json` + 가중치 → Core ML. 인코더 마지막 층과 마지막 토큰만 보는 층은 어차피 CPU에서 돌아서 32비트로 계산합니다
- `bamyanggang neural-bench`: 코어 깨우기를 켜고 끄며 속도와 출력 비트를 비교
- `tools/power/`: 관리자 권한 없이 전력(`power.c`)과 클럭 단계(`clocks.c`)를 재는 도구
- 앱: 모델마다 FP16, INT8, Neural Engine 중 무엇으로 도는지 표시. GPU로 도는 기존 모델은 v0.1.1과 같은 방식입니다

## 한계

- M2 맥북 에어 한 대와 comma 3X 한 대에서만 확인했습니다. 다른 칩에서는 속도와 코어 깨우기의 효과가 다를 수 있습니다.
- Impala v1.2와 Springbok(12월 8일) 두 모델만 됩니다. 다른 모델은 `convert.py`와 `NeuralModel.supported`에 구조를 추가해야 합니다.
- 앱 안에서 바로 변환할 수는 없습니다(coremltools가 필요합니다).

---

# Bamyanggang

Bamyanggang (밤양갱): chestnut(밤) without the Chestnut. Runs openpilot's big driving model on a Mac on the same network
("GPU on LAN"), so you don't need a Chestnut eGPU.

## How it works

```
comma (modeld)                                      Mac (Bamyanggang.app)
  warp ─┬─ submit new_img + desire/tc/action_t ──HTTP──▶ POST /v2/models/driving_policy/infer
        │                                               state_* kept per sequence, next_state_* fed back
        └─ local model (~28ms on mici)                  big model on MLX (~26ms on M5)
  collect (≤40ms after submit) ◀──────────────────────  outputs (18452 x fp32)
  big outputs if warm & on time, else local
```

- Protocol: [KServe v2 / Open Inference Protocol](https://kserve.github.io/website/latest/modelserving/data_plane/v2_protocol/)
  REST with the binary tensor data extension and Triton's sequence extension
  (`sequence_id`, `sequence_start`). Inputs are exactly the non-state inputs of openpilot's
  stateful driving ONNX; the `state_*` tensors live on the server (Triton-style implicit state).
- The remote model runs in parallel with the on-device one, so the modeld cycle is
  ~max(local, remote + network) instead of the sum. A frame submitted while the previous one
  is still in flight is skipped; the server tolerates the gap like modeld tolerates dropped
  camera frames.
- `GET /v2/models/driving_policy` returns `output_slices` / `model_checkpoint` in
  `parameters` so the device parses outputs with its existing `Parser`.

Device side: openpilot branch `feature/gpu-on-lan` (`selfdrive/modeld/gpu_on_lan.py`,
Settings → lan gpu on both mici and tici UIs).

## Model

The ONNX graph is executed as-is on MLX (`GraphExecutor`), traced once with `mx.compile`
(on a big-stack thread: mlx's compile recursion overflows default stacks on this graph).
Checked against tinygrad, i.e. what openpilot runs: outputs within ~0.15% mean abs error
(fp16), image/desire state queues bit-exact.

In the app, Settings → Model downloads and converts the models comma published and switches between them (when
the comma isn't driving). The list is `CatalogModel.all` in `App/ModelStore.swift`; add a model there once it
passes the reference test. Advanced Options → Quantization stores a model's matmul weights in 8 bits in a folder of its
own (`impala-1.2-int8`): about half the size and ~3% faster on an M4, but outputs move by ~1%. By hand, or for the CLI:

```sh
# comma publishes the big models' ONNX at huggingface.co/commaai/openpilot_driving_models, one folder per checkpoint
# (the end of the model_checkpoint that openpilot reports). Fairy Tale:
curl -fL --create-dirs -o Models/fairy_tale.onnx \
  https://huggingface.co/commaai/openpilot_driving_models/resolve/main/3f1a78e6-9a79-4d85-b796-1cd573bd5a3a/32768/big_driving_supercombo.onnx
uv run --no-project --with onnx==1.19.0 --with numpy==2.3.3 tools/onnx2mlx.py Models/fairy_tale.onnx Models/fairy_tale \
  --name "Fairy Tale Model"
# optional, for the reference test (needs openpilot master's tinygrad):
DEV=METAL PYTHONPATH=<openpilot>/tinygrad_repo python tools/make_reference.py Models/fairy_tale.onnx Models/fairy_tale/reference.safetensors
TEST_RUNNER_BAMYANGGANG_MODEL_DIR=$PWD/Models/fairy_tale make test
```

Point the app at `Models/fairy_tale` (Settings → Model → + → Use Existing Folder…) or `make serve ARGS="--model Models/fairy_tale"`.

## Build & run

Mac app (menu bar + dashboard): start/stop, port, LAN addresses to type into the comma,
live session/latency stats, and an idle-sleep assertion while serving.

```sh
xcodebuild -downloadComponent MetalToolchain   # one-time; swift build can't make MLX's metallib
make open                     # build + launch Bamyanggang.app (or open Bamyanggang.xcodeproj in Xcode)
make serve ARGS="--model Models/fairy_tale --port 9000" # headless CLI server
make bench                    # synthetic 877M fp16 weight-streaming benchmark
make test
```

`Bamyanggang.xcodeproj` is generated from `project.yml` (`make project`); the app links the
`BamyanggangServer` / `BamyanggangCore` products from this package.

## iPhone / CarPlay dashboard

`Mobile/` is an iPhone app (`make mobile` builds it for the simulator) that shows the server's own
metrics: state, model, rate, p50/p99 latency, history, client, and graphs of latency and
bandwidth. In its Settings tab, connect over the network (the Mac's `host` or `host:port`, default 8000; it
reads `GET /bamyanggang/v1/status` once a second) or over Bluetooth LE, straight to the Mac nearby
with no network (the Mac app publishes the same status as one readable GATT characteristic, see
`ServerStatus+Compact.swift`).

On CarPlay it's a Driving Task app: CarPlay's list template, with each metric's recent history drawn
into the item's image. Try it in the simulator with I/O → External Displays → CarPlay. On a device,
Apple has to grant your team the CarPlay Driving Task entitlement
(`com.apple.developer.carplay-driving-task`) first; pick the team in Xcode.
Until then, `make phone TEAM=<team id> DEVICE=<id from xcrun devicectl list devices>` builds and
installs it on your phone without CarPlay.
