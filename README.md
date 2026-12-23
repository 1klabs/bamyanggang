<p align="center">
  <img src="docs/banner.expanded.svg" alt="bamyanggang(밤양갱): runs openpilot's big driving model on a Mac on the same network" width="1280" />
</p>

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
