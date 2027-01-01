<p align="center">
  <img src="docs/banner.expanded.svg" alt="bamyanggang(밤양갱): runs openpilot's big driving model on a Mac on the same network" width="1280" />
</p>

# Bamyanggang

Bamyanggang (밤양갱): chestnut(밤) without the Chestnut. Runs openpilot's big driving model on a Mac on the same network
("GPU on LAN"), so you don't need a Chestnut eGPU.

## How it works

```
comma (modeld)                                      Mac (Bamyanggang.app)
  warp ─┬─ submit new_img + desire/tc/action_t ──HTTP──▶ POST /v2/models/driving_policy/infer
        │                                               state_* kept per sequence, next_state_* fed back
        └─ local model (~28ms on mici)                  big model on MLX (~26ms on M5)
  collect (≤100ms after submit) ◀─────────────────────  outputs (2068 x fp32)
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
- If the model metadata advertises `clear_turn_desire: true`, setting that boolean in a frame's request
  parameters clears the two turn columns of that sequence's desire history before the new input is appended.
  This preserves lane-change, image and feature history. Omitting it keeps the usual behavior.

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

Some models sunnypilot publishes only compiled (a `.pkl`, no ONNX): Ass Driving and Ass Driving v1.4, Impala v1.3. They have
Impala v1.2's architecture, so their weights are found by where Impala v1.2's sit in its own compiled model, and checked
against the step the `.pkl` was compiled with. The app does this when one of them is chosen in Settings → Model; it
downloads both `.pkl` files, and Impala v1.2's ONNX unless Impala v1.2 is installed in the same place. By hand:

```sh
# the .pkl URLs are in sunnypilot's driving_models_chestnut_v28.json; Models/impala-1.2 is Impala v1.2 converted as above
bamyanggang import Models/pkl/ass_driving_v1_4.pkl --reference Models/impala-1.2 --reference-artifact Models/pkl/impala_v1_2.pkl \
  --name "Ass Driving Model v1.4" --out Models/ass_driving_v1_4
```

## Neural Engine

The big models since October 2026 can run on the Apple Neural Engine (ANE) through Core ML instead of on the GPU. On an M2 MacBook Air a frame takes
**about 22 ms** and the whole chip draws about 4 W. The same model through MLX on the GPU, as in v0.1.1, takes 50 ms and 11 W.

### Results

M2 MacBook Air (10-core GPU, 16 GB), one frame at a time at 20 Hz. The tables here and the explanation below them are from v0.1.2, before the changes
under [Accuracy](#accuracy), which take about 1 ms more a frame.

| Springbock, one frame | Mean | P95 | Whole chip | Keeps up with 20 Hz |
| --- | --- | --- | --- | --- |
| GPU, MLX fp16 (v0.1.1) | 50.0 ms | 51.2 ms | 11.0 W | no |
| Neural Engine, no core kept awake | 29.7 ms | 31.4 ms | about 3.2 W | yes |
| **Neural Engine, as in v0.1.2** | **18.6 ms** | **19.0 ms** | **4.3 W** | yes |

The last row was measured in the app, with frames of a real drive sent over HTTP; the others with the command line tools.

From a comma 3X connected over USB Ethernet, on real drives, as logged by the comma itself. This covers the camera warp, the transfer both ways,
the model and parsing its outputs.

| `modelExecutionTime` in the comma's log | Before keeping a core awake (Impala, 8 min) | Keeping it awake (Springbock, 27 min) |
| --- | --- | --- |
| Frames the big model handled | 9,572 (100%) | 32,333 (100%) |
| Median / P95 / P99 | 46.1 / 60.0 / 64.7 ms | **35.4 / 40.2 / 43.2 ms** |
| Camera frames missed | 3.38% | **0.12%** |

It did not slow down over the 27 minutes: the Mac's part averaged 19.1 ms in the first three and 19.5 ms in the last three, with the chip at 46 °C on
average and 55 °C at most. There are rare outliers: 7 of 1,608 seconds had a frame over 30 ms, and the slowest single frame took 223 ms.

### Why it is so much faster

Two things add up.

#### 1. The GPU has a floor (50 ms to about 30 ms)

Springbock's image encoder is a ConvNeXt-XL with 349M parameters ([comma's model card](https://blog.comma.ai/1.0release-model-card/)), so nearly all of
the work is matrix products and convolutions. Impala v1.2, which is about the same size, needs about 97 GFLOP a frame. The 10-core GPU of an M2 peaks
at about 3.6 TFLOPS, so even perfect code could not go below 27 ms on it. The Neural Engine is a separate unit built for exactly this kind of work: it
isn't bound by that limit, uses far less power, and leaves the GPU free.

#### 2. The Neural Engine slows down when the CPU sleeps (about 30 ms to 19 ms)

Fed one frame right after another, it took 18 to 20 ms from the start. Fed one every 50 ms, as on a real drive, it took 29 to 30 ms. While the
Neural Engine works, the CPU has nothing to do but wait, so its cores go to sleep, and then the clocks of the chip's shared logic and memory don't hold
their top state. Bamyanggang **keeps one performance core awake, only while a frame is being computed** (`Companion` in `NeuralModel.swift`). The
computation itself doesn't change: the outputs are the same bits.

`tools/power/clocks.c` reads the chip's clock states directly. Each case was measured twice, in turn; these are the first values, and the second ones
show the same pattern.

| At 20 Hz; only the second row has the feature on | One frame | Time memory spent in the top two of its five clock states | Neural Engine power |
| --- | --- | --- | --- |
| Nothing else running | 29.7 ms | 22% | 1.4 W |
| A performance core kept awake while computing | 20.5 ms | 49% | 1.4 W |
| An unrelated program (`yes`) busy on a performance core | 18.8 ms | 100% | 2.6 W |
| An unrelated program busy on an efficiency core | 29.8 ms | 23% | 1.4 W |

Any program that keeps a performance core busy makes the Neural Engine faster, even one that has nothing to do with it; an efficiency core has no effect.
Waking the Neural Engine just before each frame was tried too and didn't help (29.2 ms). This is what the measurements show; how macOS decides on the
clocks internally was not looked into.

#### Compared with our earlier Neural Engine test

A test in September 2026, with a different big model, averaged 19.3 ms, so the computation itself is not faster than it was then. That test ran recorded
video through back to back. With frames arriving one at a time, as on a drive, the same approach took 29 ms. Keeping a core awake gets the back-to-back
speed on a real drive.

To see it for yourself, measure with the feature on and off in turn. It also checks that the outputs are the same bits.

```sh
bamyanggang neural-bench --model Models/springbock-coreml
# core kept awake |  mean   p50   p95   p99   max ms | outputs
# yes             |  20.3 ...
# no              |  29.3 ...                        | the same bits
```

### Other programs on the Neural Engine

macOS uses the Neural Engine too. On a drive with v0.1.3, the Mac closed and on a charger, a frame about once a second suddenly took 157 ms, for 41
seconds, and the comma reported a lagging model. macOS's log shows what it was: when a Mac is on external power and nobody has used it for five minutes,
`mediaanalysisd` analyzes the photos and videos on it, on the Neural Engine, in jobs of over 100 ms. Since v0.1.4 that doesn't hold up a frame:

- **Frames go first.** The Neural Engine serves requests by the quality of service class of the thread that makes them. The thread that ran the model was
  a real-time one, which gets a CPU core at once on a busy Mac but has no such class, so its frames waited in line with everyone else's work. Now a thread
  of the highest class makes the request, and the real-time one waits for a lock which that thread holds: macOS lends the holder of a lock the priority of
  whoever waits for it (`Caller` in `NeuralModel.swift`).
- **The analysis doesn't start.** On external power, while frames come in, the app tells macOS that the Mac is in use; the analysis then doesn't begin,
  and one that runs is suspended. With the lid closed on a charger, macOS's log shows it waiting for that reason (`deviceActivity == 1`) for the twelve
  minutes that frames came, and starting seconds after they stopped. For a Neural Engine model this begins when a comma connects, as macOS takes 2 to 4 s to
  suspend what runs. This keeps the display on. Settings → General turns it off.

Both versions as servers on the M2, one at a time in turns, with frames of a real drive sent over HTTP at 20 Hz (400 to 600 a cell):

| Round trip, with this going on beside it | v0.1.3: median, P99, over 50 ms | v0.1.4 |
| --- | --- | --- |
| Nothing | 22.1 ms, 25.7 ms, 0% | 21.5 ms, 24.8 ms, 0% |
| A 150 ms job on the Neural Engine once a second | 21.2 ms, 200.5 ms, 4.5% | 22.6 ms, **36.8 ms, 0.3%** |
| That, and 8 busy programs on the CPU | 23.1 ms, 219.6 ms, 4.8% | 23.7 ms, **34.9 ms, 0.2%** |

The job and the programs are stand-ins that run at utility, as `mediaanalysisd` does. On two drives with the M2 and v0.1.4 since (85 and 30 minutes, 137,777
frames, the Mac's own log), the model took 20.3 ms on average. After the first frame, and one more after 15 s without any, no step took longer than 30 ms.
v0.1.5 has not been driven with yet.

### Other programs on the CPU

Around the model's step the app takes a frame in, decodes it and sends the answer. Until v0.1.4 that ran at the priority of any other program; now it goes
before them. Both versions on the M2, in turns, with 8 busy programs beside them (1,320 frames each; here a frame arrives over 3.4 ms, as through a cable):

| | v0.1.4: median, P99, longest | v0.1.5 |
| --- | --- | --- |
| Round trip | 26.4 ms, 32.9 ms, 42.0 ms | 26.3 ms, **26.7 ms, 26.9 ms** |
| Of it outside the model and the cable | 0.5 ms, 4.2 ms, 10.8 ms | 0.3 ms, **0.4 ms, 0.5 ms** |

### The first frame of a drive

A comma connects up to 24 seconds before it sends its first frame. When nothing has asked for a Neural Engine model for a while, macOS lets go of its memory,
and the next frame has to wait until it is back. Springbock on the M2, seven tries each:

| Pause | The frame after it |
| --- | --- |
| Up to 5 s | 21 to 31 ms |
| 15 s | 38 to 64 ms |
| 30 s | 62 to 79 ms |

After hours it is longer: a drive with the M2 that began seven hours after the last one had to wait 351 ms for its first frame.

So from a comma's connection until its first frame such a model runs on zeros once a second, for two minutes at most (`standBy` in `Engine.swift`). With 24 s
in between, over HTTP on the M2 itself, the first answer takes **31 ms on average (28 to 39) instead of 67 (61 to 77)**, five tries each in turns. modeld
waits 100 ms for an answer. Then the comma's own small model drives, and it takes the big one back only after more than six seconds in which every answer came
before the next frame.

On an M1 MacBook Air with 8 GB and v0.1.4, the first frame took 80 to 434 ms in each of four drives, and in three of them the big model never got to drive: 5 to 10%
of the answers came just after the next frame. This has not been tried there yet. It only takes care of the first frame: a later answer that is late for another
reason leaves that M1 where it was.

### Accuracy

The Neural Engine rounds in its own way, so its outputs are not the fp16 model's bit for bit. But they are as close to exact arithmetic as those are.
Recorded drives were replayed through both, and through the same graph in 32 bits on the CPU, which is the reference here. Springbock was compared on
3,150 frames, Impala v1.2 on 12,722, of which 9,572 are one real drive.

| Average distance from exact (99th percentile) | Springbock: GPU, v0.1.1 | Neural Engine | Impala v1.2: GPU, v0.1.1 | Neural Engine |
| --- | --- | --- | --- | --- |
| Lane lines up to 50 m ahead, mm | 1.5 (6.4) | **0.8** (3.7) | 2.2 (12) | 2.0 (12) |
| Road edges up to 50 m ahead, mm | 7.7 (27) | **3.8** (21) | 13 (57) | 13 (57) |
| Planned path after 3 s, mm | 1.8 (15) | 1.9 (17) | 1.3 (9) | 2.4 (15) |
| Steering output (lateral acceleration), mm/s² | 0.25 (2.3) | 0.23 (2.2) | 0.31 (1.8) | 0.44 (2.5) |
| Longitudinal acceleration output, mm/s² | 0.54 (3.2) | 0.49 (3.6) | 0.41 (2.4) | 0.43 (2.5) |

With v0.1.2's conversion, Springbock's path, steering and acceleration were about twice as far off, and its lane lines and road edges 1.1 to 1.4 times.
Three things on the Neural Engine cost far more than rounding, and `tools/coreml/convert.py` works around each:

- **GELU and sigmoid are coarse tables on the Neural Engine**, off by up to 0.006 and 0.003. For GELU that is about 100 times fp16's own rounding. The
  policy's are written out as `max(x, 0) - |x| * exp(polynomial)` instead, which is exact to rounding. The encoder keeps the built-in GELU: writing it
  out takes 14 ms more, and its features would be 0.32% off instead of 0.35%.
- **Attention scores are rounded to fp16 before the softmax**, which the GPU doesn't do. Impala's scores reach 971, where fp16 has steps of 0.5. The mean
  key is subtracted from every key first. That changes no attention weight, but the scores stay around 10.
- **What reads a single token runs on the CPU either way**, and the CPU's fp16 matrix products are rough, so those layers are in 32 bits, as in v0.1.2.

This takes 1.2 ms a frame more for Springbock (20.5 to 21.7 ms at 20 Hz) and 0.8 ms for Impala.

Six models were compared on the same 240 frames of a real drive. All of a model's outputs together are this far from exact, relative to their size:

| | Neural Engine | GPU, MLX fp16 |
| --- | --- | --- |
| Impala v1.2 | 0.085% | 0.093% |
| Springbock | 0.064% | 0.091% |
| Behavior Conditioning | 0.063% | 0.092% |
| Warthog | 0.064% | 0.091% |
| Flip Flop | 0.064% | 0.091% |
| Mountain Dew | 0.065% | 0.091% |

Impala, Impala v1.1, both Fairy Tales, both Light Speeds and Train Track were run on an M4 instead, over 30 seconds of a recorded drive: steering and
acceleration stay within 0.002 m/s² of the GPU's.

- The same inputs always give the same bits.
- The Neural Engine hides overflow and NaN and answers with plausible numbers. So the app checks the inputs first: any that would make the fp16
  model's outputs non-finite are answered as `non_finite` here too, and the history is reset.

### How to use it

In the app: Settings → Model → **+**, choose a model, turn on Advanced Options → **Use Core ML**, and continue. It shows what is
there and what it will download, converts the model, and tries it on this Mac's Neural Engine; a model that would run on the CPU instead isn't
installed. It uses Homebrew's Python 3.12 or 3.13 if you have it, or downloads its own, and puts that and coremltools (both pinned) in
`~/Library/Application Support/Bamyanggang/coreml-tools`; delete that folder to be rid of them. Xcode isn't needed. Nothing changes on the comma.

By hand, from `graph.json` and `weights.safetensors` made as described [above](#model):

```sh
mkdir -p Models/springbock-coreml && cp Models/springbock/graph.json Models/springbock-coreml/
uv run --no-project --python 3.13 --with-requirements tools/coreml/requirements.txt tools/coreml/convert.py Models/springbock .build/neural.mlpackage
xcrun coremlcompiler compile .build/neural.mlpackage Models/springbock-coreml/
make serve ARGS="--model Models/springbock-coreml"
```

If the server says that this Mac's Neural Engine doesn't take the model, convert it again with `--no-sdpa` at the end. Some chips refuse Core ML's own
attention operation in some models: an M4 takes it in Impala v1.2, but not in the others. The app does this by itself.

### Where it is in the code

- `Sources/BamyanggangCore/NeuralModel.swift`: runs the model, keeps the image, feature and desire history, checks the inputs, keeps a core awake
- `tools/coreml/convert.py`: `graph.json` and weights to Core ML, with the changes described under [Accuracy](#accuracy)
- `bamyanggang neural-bench`: compares speed and output bits with the core kept awake and not
- `tools/power/`: reads power (`power.c`) and clock states (`clocks.c`) without root
- `App/CoreMLTools.swift`: installs coremltools and converts, for Settings → Model

### Limits

- Driven with on an M2 MacBook Air, and for a few minutes on an M1 MacBook Air with 8 GB, where the big model failed in three of four drives (see
  [The first frame of a drive](#the-first-frame-of-a-drive)). On an M4, with recorded drives, a round trip takes 23 to 26 ms. Speed, and what keeping a
  core awake gains, may differ on other chips.
- A model with a new graph is refused until it is checked: that `convert.py` converts it faithfully (`--float32`), and that its queues are the ones
  `NeuralModel` keeps. Then add its digest to `NeuralModel.supported`.
- `tools/power/power.c` reads only the GPU on an M4.

## Build & run

Mac app (menu bar + dashboard): start/stop, port, LAN addresses to type into the comma,
live session/latency stats, and an idle-sleep assertion while the server runs. **Stay Awake with the Lid Closed**, in its menu and in Settings → General, keeps
a closed Mac awake too. macOS lets only an administrator do that, so it asks for a password once each time the app opens (`LidHold` in
`App/SleepAssertion.swift`). It ends when the server stops or the app quits. On battery, both end at 10% once no frame has
come for five minutes, and the switch at 3% in any case. macOS keeps the setting it uses (`pmset disablesleep`) on disk: if the Mac loses its power or
crashes meanwhile, it doesn't sleep after that either, and the app offers to end that, in the menu and in Settings → General. The switch also ends a
`pmset disablesleep 1` of your own.

It is in English or Korean: in the Mac's language, or in the one chosen in Settings → General, which it changes to at once, with the server running on.
The Korean texts are in `App/Localizable.xcstrings`; states (Serving, Idle) and names (Neural Engine) stay as they are. A text that code makes as a
`String` has to be made with `String(app:)` to follow (`App/Language.swift`).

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
