# AGENTS.md

Bamyanggang runs openpilot's big driving model on a Mac and answers a comma over the network. A car is steered with what it answers.

- Wrong or late output is worse than no output.
- It has to work on M1 to M5 with macOS 15 or later, and the iPhone app on iOS 18 or later.
- When this file and the source disagree, the source comes first. Fix this file in the same change.

## Where things are

| Folder | What it is | May import |
| --- | --- | --- |
| `Sources/BamyanggangCore` | Loads and runs the models: MLX on the GPU, Core ML on the Neural Engine | MLX, Metal, Core ML |
| `Sources/BamyanggangServer` | HTTP server, sessions, frame order, temperatures | Core, Protocol |
| `Sources/BamyanggangProtocol` | Messages, shared with the iPhone app | No MLX, Metal, Core ML or AppKit |
| `Sources/bamyanggang` | Command line tool | |
| `App` | Mac app | |
| `Mobile` | iPhone and CarPlay dashboard | No MLX, Metal, Core ML or AppKit |
| `tools` | Model conversion, checks, measurements | |

`project.yml` makes `Bamyanggang.xcodeproj`. Change `project.yml`, never the project itself.

## Build and check

`swift build` can't compile MLX's shaders. Use `make`.

| Command | What it does |
| --- | --- |
| `make cli`, `make app`, `make mobile` | Build the command line tool, the Mac app, the iPhone app for the simulator |
| `make test` | All tests |
| `make check-compat-static` | Rules that can be read from the source. Runs on every pull request |
| `make check-compat` | The same, and compiles our Metal kernels as Metal 3.2 |
| `make check-compat-full` | The same, all builds, and the tests twice: as usual, and with our M5 code off |

Before a pull request:

- Any change: `make check-compat`.
- Swift code: `make check-compat-full`, with no warnings from our code.
- Anything that can change the model's output: also the accuracy check below.
- Say in the pull request which chips you ran it on, and what you did not test.

Tests that need a model are skipped unless `TEST_RUNNER_BAMYANGGANG_MODEL_DIR` is the folder of a converted one.

## Chips and macOS versions

### GPU

- Ask what the GPU can do with `MTLDevice.supportsFamily`, as `GraphExecutor.hasNAX` does. Never decide from a chip's name whether a feature is there.
  The name may only choose between two ways that both work, as `isLargeGPU` does for speed.
- Write newer GPU families as `MTLGPUFamily(rawValue:)`, so that the macOS 15 SDK still compiles them.
- A kernel that runs without `hasNAX` has to compile as Metal 3.2, without Metal Performance Primitives.
- Add every new kernel to `tools/check_compat.py`. The check fails on one it doesn't know.
- Never turn on fast math. It hides NaN and infinity.
- Keep `MLX_ENABLE_TF32=0` in the app, the command line tool and the tests. Without it an M5 calculates fp32 less precisely.

`BAMYANGGANG_NO_NAX=1` turns off **our** M5 code. MLX still uses the M5's matrix units, and the Neural Engine is not affected.
A pass with it on an M5 is not a test on an M1 to M4.

### Neural Engine

- What it accepts depends on the model and on the chip. What runs on an M5 may not run on an M4.
- Core ML doesn't say when it refuses a model: it runs it on the CPU, at about 200 ms a frame. `NeuralModel.check` finds that out. Keep it.
- An optimization in `tools/coreml/convert.py` needs a `--no-…` option. If a chip may refuse it, `ModelStore.convertToCoreML` has to try again without it.
- Try such a change on all graphs in `NeuralModel.supported`, not on one.
- Models that people have already converted have to keep working.
- `convert.py` may only import Python's standard library and what `tools/coreml/requirements.txt` pins.
- `Engine.standByStep` stays at 1 s or less. macOS unloads an idle model, and the first frame of a drive would be late.

## Accuracy and safety

- Never trade accuracy for speed without saying so.
- Compare every output slice with the fp32 reference, not only the total. A better total can hide a worse `action`:

  ```sh
  python3 tools/check_accuracy.py --graph-json MODEL/graph.json --ref ref.bin --base before.npy --cand after.npy
  ```

- Use 140 frames or more. The model remembers 128, and mistakes can show up only after that.
- Check the whole output for NaN and infinity, `hidden_state` too, before it becomes history. If there is one, the session starts over.
- Frames of one drive run in order. A late frame of an earlier drive must never get into a new one.
- Requests come from the network. Check sizes and types before using them.
- The comma's software is updated separately. Don't change what existing requests mean. Announce new abilities in the model's metadata, and leave requests that don't use them as they were.

## Speed

- Measure before changing anything, and again after, with nothing else running and the Mac plugged in.
- `python3 tools/bench_abba.py` runs old, new, new, old, so that a Mac getting warmer doesn't favor one of them. Above 5% noise its result says nothing.
- Give the chip and the macOS version with every number. A number from an M5 Max is not one for an M1.

## Mac, iPhone and CarPlay apps

- Read the current [Human Interface Guidelines](https://developer.apple.com/design/human-interface-guidelines/) before placing a control. Don't go by memory: it is older than macOS 26 and iOS 26.
- Look at how Apple's own apps, such as Settings, Mail and Files, do the same thing today.
- Use SwiftUI's components. Don't draw your own or go to AppKit or UIKit for something SwiftUI has. CarPlay is the exception: it only takes CarPlay's templates.
- Search for an existing solution before writing a long one.
- Leave navigation, gestures, windows and notifications as the system has them. If what we want clashes with that, say so and propose another design.
- For something Apple has no pattern for, use the closest thing in Apple's own apps.
- What needs a newer system than macOS 15 or iOS 18 goes behind `#available`, with something that works on the older one.

### What the screen shows

- Follow the system's design. Don't invent one.
- Write only what the person needs to decide or do. Reasons for our design, internals and instructions given to an agent don't belong on the screen.
  - Bad: "This will send a request to the inference server" under a Start button.
- Don't put many actions in a row. Group them, and put those for the whole page in a `…` menu, with icons.
- An action that deletes something or interrupts a drive gets the destructive role, and asks first.

## Languages

The Mac app speaks English and Korean. The code has the English text, and `App/Localizable.xcstrings` the Korean. A text that is a `String` is made with `String(app:)`.
A new text needs its Korean in the same change.

- **Write what a Korean app would say there**, not a translation of the words. Look at how local apps that do the same thing say it.
  - "direct" for a connection: `직접 연결`, not `직결`.
- **Look at where the text is shown before translating it.**
  - "Auto" in a setting: `자동`, not `자동차`.
  - "{hostname} asks" over a website's message: `이 사이트의 메시지`, not `사이트가 묻습니다`.
- **Say what an idiom means.**
  - "Something went wrong": `오류가 발생했습니다`, not `무언가 잘못되었습니다`. In Japanese, `エラーが発生しました`.
  - "You're all caught up!": `새로운 알림이 없습니다`, not `모두 따라잡았습니다`.
- **Keep buttons short.**
  - "Save Changes": `변경사항 저장`.
- **Leave technical terms in English unless a local word is in common use.**
  - Stay: MCP, Core ML, Neural Engine. The states Serving and Idle stay as well.
  - Common: token `토큰`, host `호스트`, Settings `설정`.

## Docs

- `README.md` and `docs/*.md` are for people: short and plain, only what someone needs to set up and use Bamyanggang. No internals, no list of every edge case, nothing the code already says.
- Handovers, context for the next session and how a part works go in `docs/ai/`.
  - Start such a note by saying that it may be out of date and that the source comes first.
  - Read the source before acting on one.
  - People review these too: short sentences, headings and lists, no walls of text.
- Don't advertise. No headings like "How it works" or "Why Bamyanggang?".
- Add a heading only where the topic changes, and name it after the topic.

## What not to commit

Model files (`.onnx`, `.safetensors`, `.mlmodelc`, `.mlpackage`), `.build/`, `*.profraw`, `.DS_Store`, logs.
