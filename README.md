<p align="center">
  <img src="docs/banner.expanded.svg" alt="bamyanggang(밤양갱): runs openpilot's big driving model on a Mac on the same network" width="1280" />
</p>

밤양갱: chestnut(밤) without the Chestnut. Runs openpilot's big driving model on a Mac on the same network
("GPU on LAN"), so you don't need a Chestnut eGPU.

## How it works

```
comma (modeld)                                      Mac (Bamyanggang.app)
  warp ─┬─ submit new_img + desire/tc/action_t ──HTTP──▶ POST /v2/models/driving_policy/infer
        │                                               state_* kept per sequence, next_state_* fed back
        └─ local model (~28ms on mici)                  big model on MLX (~34ms on M5)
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

```sh
# the big model ONNX was removed from openpilot master in 6080cc6168; fetch it from LFS
git -C <openpilot> show 6080cc6168^:openpilot/selfdrive/modeld/models/big_driving_supercombo.onnx \
  | git -C <openpilot> lfs smudge openpilot/selfdrive/modeld/models/big_driving_supercombo.onnx > Models/big_driving_supercombo.onnx
uv run --no-project --with onnx==1.19.0 --with numpy==2.3.3 tools/onnx2mlx.py Models/big_driving_supercombo.onnx Models/big_driving \
  --name "Cinque Terre Model v2"
# optional, for the reference test (needs openpilot master's tinygrad):
DEV=METAL PYTHONPATH=<openpilot>/tinygrad_repo python tools/make_reference.py Models/big_driving_supercombo.onnx Models/big_driving/reference.safetensors
```

Point the app at `Models/big_driving` (Dashboard → Model → Choose…) or `make serve`.

## Build & run

Mac app (menu bar + dashboard): start/stop, port, LAN addresses to type into the comma,
live session/latency stats, and an idle-sleep assertion while serving.

```sh
xcodebuild -downloadComponent MetalToolchain   # one-time; swift build can't make MLX's metallib
make open                     # build + launch Bamyanggang.app (or open Bamyanggang.xcodeproj in Xcode)
make serve ARGS="--model Models/big_driving --port 9000" # headless CLI server
make bench                    # synthetic 877M fp16 weight-streaming benchmark
make test
```

`Bamyanggang.xcodeproj` is generated from `project.yml` (`make project`); the app links the
`BamyanggangServer` / `BamyanggangCore` products from this package.

Release: `make signed-app dmg` (`pip install dmgbuild`) puts the app, signed with the keychain's
Developer ID Application (else ad hoc), in `.build/bamyanggang.dmg`. A `v*` tag does the same on CI
(`.github/workflows/release.yml`), notarizes it and publishes the release; secrets `MACOS_CERT_P12`,
`MACOS_CERT_PASSWORD`, `NOTARY_KEY`, `NOTARY_KEY_ID`, `NOTARY_ISSUER`, as inaba's.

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
