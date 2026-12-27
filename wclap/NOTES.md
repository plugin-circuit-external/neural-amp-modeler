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
  and the output stays below +40 dBFS, too.
- Damaged models are refused with a message: weights that aren't finite, a sample rate below 1 kHz or above 768 kHz, too few weights for an LSTM, sizes that can't be allocated.
  The original crashes, reads past the end of the weights or stays silent.
- The browser can't list a folder. The arrows and the menu beside a name go through the files that were chosen so far; several can be chosen at once.
- The about box says "WASM WEB" for the plugin format.

Parameters, ids and the plugin's part of the state are the original's.

## What to know

- `reset` prepares the model anew, as in the original. It allocates and took up to 2.3 ms for the models tried.
- A model with two outputs that is loaded while playing makes the filters allocate in one block, as in the original.
- Not tested: the page in a native host, long sessions. Nobody has listened to it.

## Licences in the source tree

The plugin is under MIT, and so are NeuralAmpModelerCore and AudioDSPTools. iPlug2 and WDL have a zlib-like licence, Eigen is under MPL-2.0. The fonts are Roboto (Apache-2.0)
and Michroma (OFL-1.1). The bundle has no models and no impulse responses.
