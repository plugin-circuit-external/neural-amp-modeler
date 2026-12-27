# Neural Amp Modeler

A WCLAP port of [NeuralAmpModelerPlugin](https://github.com/sdatkinson/NeuralAmpModelerPlugin) by Steven Atkinson (MIT, release v0.8.2). It is not an official build.

Build: `scripts/build-port.sh ../neural-amp-modeler` in `circuit-forge`. It needs the submodules `iPlug2`, `eigen`, `AudioDSPTools` and `NeuralAmpModelerCore`,
but none of iPlug2's own. How iPlug2 plugins are ported is in circuit-forge's `docs/iplug2.md`.

## How it is built

Both programs contain the whole plugin. `module.wasm` plays and has no graphics (`NO_IGRAPHICS`), `ui.wasm` has the original editor, drawn with NanoVG on WebGL, and
makes no sound. A chosen file is loaded by the editor's plugin first, which reports errors as the original does. If that went well, the module loads it, too.
A session carries the model and the impulse response themselves, not only their paths.

## What was changed

- Models and impulse responses that were replaced are deleted in `OnIdle()`, not on the audio thread. The Slim knob is applied there, too.
- The gate and the filters allocate their buffers in `OnReset()` instead of in the first block.
- A sample at the input that is no finite number counts as 0, and none is louder than +40 dBFS. What a model or impulse response gives is made finite before it gets to the filters,
  and the output stays below +40 dBFS, too. The filters always get two channels, a mono signal twice, since they allocate when the number changes.
- Damaged models are refused with a message. `CheckModel.h` goes through the file and the models inside of it before the core library builds anything: the number of weights, sizes, groups,
  kernels, dilations, a PReLU's slopes and how they fit together, finite weights, the sample rate (1 to 768 kHz), the nesting. The original crashes, or reads and writes past the end of its memory.
  Limits no real model is known to reach: 4096 channels, 2^20 samples of history, 8 models inside of each other.
- A model's loudness, input and output level are limited to ±200 dB. Damaged ones made the gain infinite.
- A state without a model or impulse response removes the one from before. In the original it goes on playing, though the state has no name for it.
- After a reset nothing of the old sound is left. In the original the DC blocker, the gate and the tone stack keep theirs.
- The browser can't list a folder. The arrows and the menu beside a name go through the files chosen since the last loaded state; several can be chosen at once.
- The about box says "WASM WEB" for the plugin format.

NeuralAmpModelerCore is a submodule and unchanged. These files of it are compiled from `wclap/NAM` instead, so that nothing is allocated or freed while playing. They sound the same to the last bit.

- `convnet.cpp`, `convnet.h`: a ConvNet's matrices get their size in the reset. The original allocated them in every block.
- `wavenet/slimmable.cpp`, `wavenet/slimmable.h`: the model that Slim replaces goes to a slot, which `OnIdle()` empties through the interface in `retiring.h`. The original deleted it in `process`.
- `conv1d.cpp`, `dsp.cpp`: the matrix products of very wide models (128 channels, but not yet 64) go through `product.h`, as Eigen takes memory from the heap for them.

Parameters, ids and the plugin's part of the state are the original's.

## What to know

- The host's `reset` only clears the sound and doesn't allocate. It takes 0.1 to 0.3 ms with WaveNet models and with impulse responses of 10 s. LSTM models, models with a model for the
  condition and sequences of models can only be cleared by playing silence: 0.4 to 3 ms for those tried. `activate` prepares everything anew and allocates.
- With a slimmable WaveNet, a new size waits until `OnIdle()` has deleted the model it replaced before. Containers of several models only switch.
- Not tested: the page in a native host, long sessions. Nobody has listened to it.

## Licences in the source tree

The plugin is under MIT, and so are NeuralAmpModelerCore and AudioDSPTools. iPlug2 and WDL have a zlib-like licence, Eigen is under MPL-2.0. The fonts are Roboto (Apache-2.0)
and Michroma (OFL-1.1). The bundle has no models and no impulse responses.
