# Agent guide — ext-ort-vision

Instructions for AI agents (and contributors) working in this repository. Read
this before changing the decoders, image preprocessing, model-head decoders, the
core bridge, adapters, or the CI release gates.

## What this is

A Zend C++ satellite extension (`ort_vision`) built on top of the `onnxruntime`
core extension. It decodes JPEG/PNG/WebP/GIF/AVIF into an owned RGB buffer,
letterbox/resizes and NCHW-normalizes, runs inference through the core ABI
bridge, and decodes model heads: YOLO detection, PP-OCR detection/recognition,
BlazeFace, MoveNet pose, YOLOv8-seg masks, classification, image embeddings,
face recognition alignment, document quad/mask, and a greedy IoU cross-frame
tracker.

It does **not** link ORT or the core binary: the versioned core C ABI is
resolved at runtime. A missing or incompatible core degrades to a clear error
instead of failing at load time. Public namespace `OnnxRuntime\Vision`.

## Repository layout

- `src/`
  - Decoders / buffer: `decoder.cpp`, `image_buffer.cpp`, `jpeg_decoder.cpp`,
    `png_decoder.cpp`, `webp_decoder.cpp`, `gif_decoder.cpp`,
    `avif_decoder.cpp`, `exif_orientation.cpp`.
  - Preprocessing: `preprocess.cpp` (letterbox/normalize), `warp.cpp`
    (perspective/rectification).
  - Head decoders: `detection.cpp` (YOLOv8/v10/v11 + NMS), `db_detection.cpp`,
    `recognition.cpp` (CTC), `classify.cpp`, `embedding.cpp`, `face_align.cpp`,
    `blazeface.cpp`, `movenet.cpp`, `segmentation.cpp`, `document.cpp`,
    `tracker.h` (pure C++ cross-frame tracker).
  - Bridge / adapters: `core_bridge.cpp/.h` (runtime core symbol resolution),
    `gd_adapter.cpp`, `imagick_adapter.cpp`, `dl_sym.h`.
  - `vision.cpp` (module entry, PHP methods, arginfo), `vision_error.h`,
    `php_ort_vision.h`.
- `include/` is not shipped here; the core ABI header
  (`php_ort_core_api.h`) comes from the sibling core checkout
  (`../ext-onnxruntime/include`) at build time.
- `tests/*.phpt` — PHPT suite. Real-model e2e tests skip cleanly when their
  fixtures are absent.
- `tests/run-tests.sh` — loads the already-built core and vision modules through
  a `-n` wrapper and runs the PHPT suite against the sibling core.
- `tests/fetch-model-fixtures.sh` — downloads pinned third-party model weights
  and samples, verifying each SHA-256; these are gitignored and not packaged.
- `tests/run-sanitizers.sh` — Zend-free native harness for the decoder and
  resampler under ASan/UBSan (LSan on Linux; unavailable on macOS).
- `tests/check-package-contents.sh` — fails when `package.xml` and the tracked
  tree drift apart.
- `docs/` — worked examples; `benchmarks/` — local timing notes.

## Public PHP surface

`Image`, `Detector`, `Detection`, `DetectionResult`, `TextRegion`, `TextLine`,
`Ocr`, `Tracker`, `Classifier`, `Embedder`, `Document`, `Face`, `Pose`,
`Segmenter`. Errors throw `OnnxRuntime\Vision\DecodeException` (extends
`\RuntimeException`).

## Build (local)

```sh
# 1. Build the sibling core extension first (see ext-onnxruntime/AGENT.md).
# 2. Then in this repo:
phpize
./configure --with-webp --with-gif --with-avif   # omit a flag to compile that codec out
make -j8
```

- JPEG, PNG and zlib are required; WebP / GIF / AVIF are optional and compile to
  a stub that reports unavailable at runtime when omitted.
- `--with-webp[=DIR]`, `--with-gif[=DIR]`, `--with-avif[=DIR]` follow the
  three-state model: `=DIR` SDK root, bare option searches the system package
  (giflib has no pkg-config file; common prefixes are probed directly).
- Install `modules/ort_vision.so` into the matching PHP build's `extension_dir`
  and load it **after** the core extension.
- `configure` locates the core ABI header (`php_ort_core_api.h`) in the
  sibling/nested checkout or the installed include dir and aborts if absent.
  Whether core is currently loaded is only an informational probe; the ABI is
  resolved lazily at first use, so a build-only checkout without loaded core
  still compiles.

System decode libraries:

- macOS Homebrew: `brew install jpeg-turbo libpng pkg-config webp giflib libavif`
- Debian/Ubuntu: `sudo apt-get install pkg-config libjpeg-turbo8-dev libpng-dev zlib1g-dev libwebp-dev libgif-dev libavif-dev`

## Test

```sh
bash tests/fetch-model-fixtures.sh     # only if running the real-model e2e PHPTs
bash tests/run-tests.sh                # PHPT suite (core ABI + model gates)
bash tests/run-sanitizers.sh           # native decoder/resize ASan/UBSan stress
bash tests/check-package-contents.sh    # package.xml <-> tree agreement
```

`run-tests.sh` expects both modules already built:
`$CORE_ROOT/modules/onnxruntime.so` and `$ROOT/modules/ort_vision.so`. Point at
the sibling core with `CORE_ROOT=...` if it is not beside the repo.

Missing optional adapters (GD, Imagick) and missing model fixtures skip; they
are not failures. A real-model PHPT that fails to load its pinned fixture is a
fetch/hash problem, not a model-behavior result.

### Known coverage gaps

- Session-path overflow guards (`Ocr::detectLines` / `recognize`) reuse the
  shared `decodeDbHead` / `decodeRecognitionHead` shape validation covered by
  `073-head-shape-overflow.phpt`. A dedicated session-path overflow test would
  require a model whose output descriptor is pathological; that cannot be
  produced from PHP, so the session wrapper's validation branch is not
  directly exercised.
- The value-object clone handlers' null-member path is covered by `072`; the
  deep-copy branch of a populated `Detection` / `DetectionResult` /
  `TextRegion` / `TextLine` is not cloned in a PHPT (only the populated
  `Image` clone is asserted there).

## CI gates (`.github/workflows/`)

- `ci.yml`
  - `smoke`: Linux + macOS, NTS PHP 8.6, full PHPT against the released core
    ABI baseline (`0.5.17`), plus the package-contents check.
  - `compat`: PHP 8.0–8.5 build-only against the baseline core ABI header.
  - `core-main`: advisory, forward-compat against core HEAD; a red job is not a
    release blocker.
  - `windows`: advisory NTS compile/link on windows-2025 (no PHPT model gates).
  - `sanitizer`: Linux + macOS native ASan/UBSan harness.
- `release-windows.yml`: on release, build NTS and ZTS x64 PIE zips for PHP
  8.0–8.6 and upload them to the GitHub release.

The push/PR Linux/mac matrix runs NTS. ZTS is produced by the Windows release
matrix only; there is no Linux/mac ZTS gate yet.

## Core bridge / ABI

- `core_bridge.cpp` resolves the entry symbol `php_ort_get_core_api_v1` at
  runtime (`dlsym` / `GetProcAddress`), checks `abi_version` and `struct_size`,
  and calls the core C table. An incompatible or absent core is rejected at
  load time with a clear error.
- Adapter and bridge caches are per-thread (`thread_local`); there is no shared
  mutable global state.
- The bridge never links the core module; it consumes the public header only.
  Do not include ORT headers or call ORT C++ APIs from the vision source.

## Behavior contracts to preserve

- Decode budgets (pixel/byte limits) are gated **before** pixel allocation;
  size products are guarded against overflow.
- Option thresholds (conf, iou, score, mask/keypoint/person, minScore,
  unclipRatio, scale) are validated finite and in range; non-finite or out-of-range
  values are rejected.
- The letterbox keeps aspect ratio, centers the pad, and maps detections back
  through the same scale/padding; geometry and source-pixel coordinates are
  exact.
- Resize matches OpenCV's 8-bit `INTER_LINEAR` separable fixed-point bilinear
  pipeline; `tests/020-resize-linear.phpt` compares byte-for-byte against
  committed reference fixtures. The resampler keeps a two-row horizontal cache.
- Animated GIF and AVIF decode the **first frame only**; animated WebP is
  rejected. No frame-sequence accessor is exposed.
- Model weights and natural-photo samples are never packaged; the source
  registry and per-file SHA are in `tests/fixtures/README.md`.

## Conventions

- PHP-facing code follows PSR; class/method names should be self-explanatory.
  Comments are short; reserve a paragraph comment for distinct functional blocks.
- Lazy adapter resolution: a missing/unloadable GD or Imagick module must
  degrade to an unavailable probe, never abort the request or the build.
- Keep the Zend object lifecycle explicit: `clone_obj` handlers are required,
  refcounts are freed on every error path, and accessors null-check their object.
- A new decoder/codec path must ship an availability probe and a sanitizer path
  alongside the PHPTs.

## Before finishing a change

1. Clean build; `run-tests.sh` passes (real-model tests skip only when fixtures
   are genuinely absent); `run-sanitizers.sh` clean; `check-package-contents.sh`
   agrees.
2. New PHPTs, docs and fixtures must be registered in `package.xml`; run the
   contents check after adding a tracked file under `src/` or `tests/`.
3. Do not claim a model head, EP offload, threading/ZTS, or cross-platform result
   without running it on the real target. Real-model recognition quality and
   thresholds are calibrated against committed fixtures on the target backend;
   a synthetic sample does not replace that.
4. Tag/publish only after the Release CI is green.
