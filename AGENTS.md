# AGENTS.md

Bamyanggang runs openpilot's big driving model on a Mac and answers a comma over the network. A car is steered with what it answers.

- Wrong or late output is worse than no output.
- It has to work on M1 to M5 with macOS 15 or later, and the iPhone app on iOS 18 or later.
- When this file or `docs/ai/` disagrees with the source, the source comes first. Fix the file in the same change.

## Read before you change something

The rules are in `docs/ai/`. **Before you change anything, open every file whose row fits your change, and read all of it.** This file doesn't repeat them.
If more than one row fits, read them all. If you hand work to another agent, tell it which ones to read.

| You change | Read first |
| --- | --- |
| GPU code, Metal kernels, `tools/coreml`, or anything that depends on the chip or the macOS version | [docs/ai/compatibility.md](docs/ai/compatibility.md) |
| What the model gets or answers, sessions, frame order, the server's requests | [docs/ai/accuracy.md](docs/ai/accuracy.md) |
| Something to make it faster, or a number about speed | [docs/ai/speed.md](docs/ai/speed.md) |
| `App` or `Mobile` | [docs/ai/apple.md](docs/ai/apple.md) and [docs/ai/design.md](docs/ai/design.md) |
| Any text a user sees | [docs/ai/design.md](docs/ai/design.md) and [docs/ai/l10n.md](docs/ai/l10n.md) |
| `README.md`, `docs`, this file | [docs/ai/docs.md](docs/ai/docs.md) |

Other files in `docs/ai/` are notes and reports on earlier work. Look there before starting on the same thing again.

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
- Anything that can change the model's output: also the accuracy check in [docs/ai/accuracy.md](docs/ai/accuracy.md).
- Say in the pull request which chips you ran it on, and what you did not test.

Tests that need a model are skipped unless `TEST_RUNNER_BAMYANGGANG_MODEL_DIR` is the folder of a converted one.

## What not to commit

Model files (`.onnx`, `.safetensors`, `.mlmodelc`, `.mlpackage`), `.build/`, `*.profraw`, `.DS_Store`, logs.
