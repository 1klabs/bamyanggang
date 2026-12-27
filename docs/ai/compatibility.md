# Chips and macOS versions

This may be out of date. The source comes first: read it before relying on a name or a number here.

## GPU

- Ask what the GPU can do with `MTLDevice.supportsFamily`, as `GraphExecutor.hasNAX` does. Never decide from a chip's name whether a feature is there.
  The name may only choose between two ways that both work, as `isLargeGPU` does for speed.
- Write newer GPU families as `MTLGPUFamily(rawValue:)`, so that the macOS 15 SDK still compiles them.
- A kernel that runs without `hasNAX` has to compile as Metal 3.2, without Metal Performance Primitives.
- Add every new kernel to `tools/check_compat.py`. The check fails on one it doesn't know.
- Never turn on fast math. It hides NaN and infinity.
- Keep `MLX_ENABLE_TF32=0` in the app, the command line tool and the tests. Without it an M5 calculates fp32 less precisely.

`BAMYANGGANG_NO_NAX=1` turns off **our** M5 code. MLX still uses the M5's matrix units, and the Neural Engine is not affected.
A pass with it on an M5 is not a test on an M1 to M4.

## Neural Engine

- What it accepts depends on the model and on the chip. What runs on an M5 may not run on an M4.
- Core ML doesn't say when it refuses a model: it runs it on the CPU, at about 200 ms a frame. `NeuralModel.check` finds that out. Keep it.
- An optimization in `tools/coreml/convert.py` needs a `--no-…` option. If a chip may refuse it, `ModelStore.convertToCoreML` has to try again without it.
- Try such a change on all graphs in `NeuralModel.supported`, not on one.
- Models that people have already converted have to keep working.
- `convert.py` may only import Python's standard library and what `tools/coreml/requirements.txt` pins.
- `Engine.standByStep` stays at 1 s or less. macOS unloads an idle model, and the first frame of a drive would be late.
