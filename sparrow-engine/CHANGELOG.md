# Changelog

All notable changes to sparrow-engine (libsparrow_engine, sparrow-engine-cli, sparrow-engine-server, sparrow-engine-python)
are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- GPU flavor: JPEG 2000 (`.jp2` / `.j2k`) and TIFF images are decoded on the
  GPU with NVIDIA nvJPEG2000 and nvTIFF (0.8 or newer, CUDA 12). Both are
  optional and loaded on first use: `pip install nvidia-nvjpeg2k-cu12
  nvidia-nvtiff-cu12`, or set `SPARROW_ENGINE_NVJPEG2K_LIBRARY_PATH` /
  `SPARROW_ENGINE_NVTIFF_LIBRARY_PATH`. Limits are listed in the user manual
  §2.5.

## v0.1.34

- Build the Apple Silicon wheel and CLI on macOS 15. The deployment target
  remains macOS 11. This release includes the unpublished v0.1.33 package changes.
- Package the server containers with the ONNX Runtime 1.25.1 libraries from
  the CPU and GPU wheels instead of the unavailable GitHub archives.

## v0.1.33

- Python: `detect()` accepts RGB `uint8` NumPy images and batches directly.
  Use `channel_order="bgr"` for OpenCV frames. Existing file and folder calls
  retain their previous behavior.
- Audio: reject windows larger than 2^24 samples before allocating buffers.
- Update the built-in model catalogue to zoo 0.34.0.

## v0.1.32

Security fixes from a Microsoft Security repository scan (#21).

### Security

- Installers (`sparrow-engine-install.sh` / `.ps1`, CWE-345): the CLI archive
  is verified against the canonical GitHub release `.sha256`, or against an
  operator pin in `SPARROW_ENGINE_SHA256`. A mirror's own sidecar is never
  trusted. `SPARROW_ENGINE_RELEASE_BASE` and `SPARROW_ENGINE_HELPER_BASE` must
  be `https://` unless `SPARROW_ENGINE_ALLOW_INSECURE_BASE=1` is set, and curl
  refuses https→http redirects. **Mirror users:** set `SPARROW_ENGINE_SHA256`,
  or allow the installer to reach `github.com` for the checksum; air-gapped
  installs are covered in the user manual §2.7.
- `pw-tools convert model` (CWE-502): checkpoints load with
  `torch.load(weights_only=True)`. Loading a fully pickled module now needs
  `--trust-pickle`, used only for files you trust.
- Audio detection (CWE-770): a `stride` giving more than 64× window overlap
  (`stride < window / 64`) is rejected on the CPU, GPU and mobile paths, which
  bounds the work one request can trigger.
- Release workflow (CWE-494): uv and rustup are downloaded at pinned versions
  and checked against SHA-256 rather than piped from `curl` into `sh`.

### Fixed

- `sparrow-engine-install.sh`: an error raised while resolving the release or
  helper base URL was ignored and the install continued with an empty URL. It
  now stops the install.

## v0.1.31

Python model download, video and webcam inference, per-result `path` with
caller-ordered lists, content-based image decoding, and Model Zoo v0.31.0
(OWL-D, DroneMegaDetector); the `pytorchwildlife` alias package is removed.

### Added

- Published Sparrow Model Zoo v0.31.0 at
  [10.5281/zenodo.23492166](https://doi.org/10.5281/zenodo.23492166) with 82
  packages: 54 runtime packages and 28 link-only metadata packages. It adds
  two overhead detectors: OWL-D (Microsoft AI for Good Lab, DINOv3 ViT-H+/16,
  CC-BY-NC-SA-4.0, hosted with usage restrictions) and DroneMegaDetector
  (ConservationDrones, RF-DETR Medium, MIT).
- Added the `heatmap_lmds` postprocess used by OWL-D: tiled inference over a
  point-density heatmap, then local-maximum detection, with a fixed-size box
  per peak.
- Added the `torch_bilinear` resize mode and ImageNet-normalized
  `rtdetr_topk` support on the GPU path, used by DroneMegaDetector.
- Python: every per-file result (`DetectResult`, `ClassifyResult`,
  `PipelineResult`, `AudioResult`, `AudioEventResult`) has a `path` field
  naming its source file. Unreadable files are still skipped, so match results
  by `path`, not by position. `visualize`, `visualize_audio` and `export`
  accept results directly as well as `(path, result)` pairs.
- Python: `DetectResult.with_path()` and `PipelineResult.with_path()` return a
  copy with a different `path`. Video and webcam frame results use it:
  `path` is `"<source>#frame=<index>"` (for example `clip.mp4#frame=42` or
  `camera:0#frame=42`), not the deleted temporary frame JPEG. Credentials in a
  stream URL (`rtsp://user:password@host/...`) are removed from the label. A
  frame path is not a file, so draw frame results with `draw_detections` on
  `FrameResult.frame` rather than passing them to `visualize`.
- Python: model download from the Sparrow Model Zoo (Zenodo), no CLI or shell
  script needed. `download_model(model, **kwargs) -> Path` installs one model;
  `download_models(models=None, *, dest=None, all_models=False, force=False,
  verify=True, catalog=None, record=None, quiet=False) -> list[Path]` installs
  several. `models` takes model ids or old aliases. `None` selects the default
  set (hosted desktop ONNX models without a precision flavor), and
  `all_models=True` selects every hosted runtime package. Each model is unpacked
  into `<dest>/<model id>/`. `dest` defaults to `SPARROW_ENGINE_MODEL_DIR`, or
  `~/.sparrow-engine/models` when that variable is unset, which is the directory
  the engine reads; if you call `init(model_dir=...)`, pass the same path. With
  `verify=True` each ZIP is checked against the MD5 that the Zenodo record API
  publishes, and the checksum is recorded in the installed directory.
  - A model that is already installed is skipped unless `force=True`.
  - With `verify=True`, a copy whose recorded checksum differs from the
    catalog's is downloaded again.
  - A copy with no recorded checksum is kept as it is.

  Unknown ids, link-only or pending-rights entries, network errors and failed
  checksums raise `ZooError`; a failed model leaves no partial directory.
  `zoo_models()` lists the catalog entries. Progress goes to stderr
  (`quiet=True` silences it).
- Python: video and live-camera inference. `iter_video(path, model=None, ...)`
  yields a `FrameResult` (`index`, `timestamp_s`, `result`, optional `frame`)
  per sampled frame, one batch at a time; `detect_video(...)` returns them all
  as a list; `detect_webcam(source=0, model=None, ...)` streams from a device
  index or a stream URL such as `rtsp://...`. Frames go through `detect`, or
  through `pipeline` when `classifier` or `pipeline_id` is given. Sampling:
  `every_n` or `fps` (not both; `detect_webcam` takes `every_n` only),
  `max_frames`, and `batch_size` for files. `draw_detections` draws a result on
  a frame. Argument rules, checked before the video or camera is opened:
  `model` and `pipeline_id` cannot be combined (a named pipeline sets its own
  detector), `classifier` and `pipeline_id` cannot be combined, and
  `max_detections` is rejected on the classifier/pipeline path. These functions
  need OpenCV, installed with the `video` extra
  (`pip install 'sparrow-engine[video]'` or `'sparrow-engine-gpu[video]'`,
  which adds `opencv-python-headless>=4.8`); without it they raise
  `ImportError` with that hint.

### Changed

- Python: `detect`, `classify`, `pipeline`, `detect_audio` and
  `detect_audio_events` return results for a list input in the caller's order. Before, the whole result list was
  sorted by path. Directory and glob inputs are still sorted; in a list that
  mixes directories and files, each directory's files are sorted in place and
  the list order is kept (duplicates are not removed). Code that passed
  an unsorted list and relied on sorted output must sort the input itself.

### Fixed

- CPU detection, classification and `visualize()` now detect the image format
  from the file content instead of the extension. A PNG saved as `.JPG`
  (common in camera-trap exports, including the Pytorch-Wildlife demo images)
  used to fail with "Illegal start bytes". The GPU path already sniffed the
  content.
- GPU JPEG decode now matches PIL exactly for 4:2:0 and 4:2:2 JPEGs.
  nvjpeg's interleaved output replicated chroma samples; decode now applies
  libjpeg-turbo's fancy chroma upsampling.

### Removed

- Removed the `pytorchwildlife` alias package (`pytorchwildlife-compat/`) and
  the release-time check that its `sparrow-engine==` pin matches the engine
  version. PytorchWildlife users move to `sparrow-engine` directly; a final
  PytorchWildlife release points them there. `clean_room_test.sh` now runs a
  CLI × Python matrix (`--only shim` is gone).

## v0.1.30

Quickstart and first-run corrections plus the installer cuDNN probe fix; no
engine inference behavior changes.

### Fixed

- The post-download hints printed by `scripts/download_models.sh` and the
  CLI tarball `README.md` quickstart now use the released interface
  (`SPARROW_ENGINE_MODEL_DIR`, `spe models list`, positional image paths
  with `--model <id>`); the previously shipped forms were rejected by `spe`.
- The CLI first-run hint fetches `download_models.sh` from
  `microsoft/SPARROW-Engine` `main` instead of the retired Pytorch-Wildlife
  branch, whose frozen copy serves a stale model catalog.
- Fixed the Linux installer GPU-quality probe so a documented
  `uv pip install --target ~/.local/cudnn ...` layout reads the adjacent
  `nvidia_cudnn_cu12-*.dist-info` version instead of reporting an unnecessary
  "version metadata missing" warning.

## v0.1.29

### Added

- Published Sparrow Model Zoo v0.30.0 at
  [10.5281/zenodo.22711452](https://doi.org/10.5281/zenodo.22711452) with 80
  packages: 52 runtime packages and 28 link-only metadata packages. The five
  newly active entries are PlantCLEF DINOv2, the DeepForest NEON classifier
  and tree-species pipeline, HawkEars v2, and BatDetect2 v2.
- Added schema-1.2 model-zoo rights metadata and fail-closed downloader
  routing. Active hosted packages remain downloadable; link-only entries
  report the original source or rights-holder contact route, and unpublished
  candidates cannot be fetched until their Zenodo release is active.
- Added manifest-driven time-frequency audio event detection on CPU and GPU.
  The shared Rust frontend implements clip-local SciPy-compatible resampling,
  periodic-Hann short-time Fourier transform, PCEN, denoising, and resize;
  the shared decoder returns physical time/frequency events with ranked class
  probabilities. New CLI, Python, HTTP, and native entry points expose the
  result without changing `AudioDetectResult`; the CPU/GPU native ABI grows
  additively from 39 to 41 identical symbols.
- Added manifest-driven recording-level audio frame ensembles on CPU and GPU.
  `ensemble.toml` can pin cached centered-STFT assets, schedule independently
  phased member graphs, stitch calibrated frame maps, average complete member
  grids, and merge an auxiliary frame map by label name. CLI, Python, HTTP,
  catalog discovery, lazy loading, idle unloading, verification, and the
  existing C audio functions accept the new model kind without changing
  `AudioDetectResult` or any existing native symbol.
- Added a classifier-owned `[crop]` manifest contract for detector-to-classifier
  pipelines. It preserves legacy edge rounding by default and adds exact
  DeepForest `truncate_extent` windows, context expansion, CPU/GPU crop
  batching, explicit per-crop failures, stage artifact provenance, named
  pipeline support in CLI/Python, and detailed pipeline result fields across
  HTTP, Python, CLI, the HTTP client, and a new C ABI `_v2` result.
- Added `multi_label` raw-audio postprocessing on CPU and GPU. Manifests
  declare whether the graph emits logits or probabilities, a per-class
  threshold, a result cap, and an optional fixed sub-frame axis. HTTP, CLI,
  Python, and FFI v2 preserve the existing `AudioClass` vectors.
- Added PyTorch tensor-compatible nearest-neighbor image resizing on CPU and
  GPU. `[inference.trt].cuda_tf32 = false` lets parity-sensitive FP32 models
  disable TensorFloat-32 CUDA convolution math without changing other models.

### Fixed

- TensorRT warm-up attempts now retain one immutable terminal result per
  generation. Polling, blocking waits, retries, unload/reload, and the reaper
  cannot overwrite a timeout or commit a retired worker's model.
- `MDV6-yolov10-c` uses TensorRT builder optimization level 2, keeping cold
  builds below the 300-second release deadline while retaining the validated
  CUDA agreement gate.
- Multi-label CLI range merging now uses half a frame as the adjacency
  threshold, so a below-threshold frame remains a real gap instead of being
  merged across by the previous `frame_duration + 1 ms` rule.
- Recording-level audio ensembles use an aligned high-quality sinc resampler
  for source-rate WAV input; retaining the startup delay matches the frame
  alignment used by BriteKit's librosa/SoXR decode path.
- Resize-plus-center-crop preprocessing now uses torchvision's ties-to-even
  center offset instead of integer floor. Odd resize/crop differences no
  longer shift the crop by one pixel on CPU or GPU. GPU bicubic
  resize-plus-crop uses the shared CPU reference filter before tensor upload,
  preventing model-amplified CPU/GPU score divergence.

## v0.1.28

### Added

- Added BioCLIP 2.5 Huge as a separate opt-in 1024-dimensional image encoder.
  It passed a predeclared IDLE-OO, Rare Species, and NeWT frozen-feature
  battery by 3.43 percentage points. Sparrow Model Zoo v0.28.0 is published
  at DOI `10.5281/zenodo.21890514`. Existing `bioclip-2-v1` 768-dimensional
  embeddings and indexes remain unchanged.

### Fixed

- CPU sessions for FP16 image encoders now use ONNX Runtime level-2 graph
  optimization. ONNX Runtime 1.25.1 level-3 layout optimization segfaulted
  during session creation for both `bioclip-2-fp16` and BioCLIP 2.5; all other
  CPU model paths retain full graph optimization.
- CPU `resize_min_max` preprocessing now preserves float resize values, matching
  torchvision tensor resize and the GPU path for DuckNet's threshold-sensitive
  RetinaNet Soft-NMS contract.

## v0.1.27

### Added

- Added `PyEngine.embed_aligned()`, which returns one optional result per input
  path and preserves the original batch positions across unreadable files.
- Added `EmbedPartialFailureError` and `EmbedAllFailedError` so callers can
  distinguish partial input failure from complete batch failure.

### Fixed

- `PyEngine.embed()` now raises on a partial batch failure instead of returning
  a shortened result list that callers could misattach to later input paths.

## v0.1.26

### Added

- Added `resize_min_max` image preprocessing for dynamic NCHW detector inputs
  that preserve aspect ratio using torchvision-style minimum/maximum side
  bounds.
- Added `retinanet_soft_nms` postprocessing for packed `[N,6]` RetinaNet
  candidates. It supports class-aware Gaussian Soft-NMS, original-score
  restoration, a class-agnostic hard-suppression pass, and a manifest cap.
- Added model-zoo entries for DeepForest tree crowns, DeepForest aerial birds,
  DuckNet waterfowl, and BuzzDetect acoustic events. Sparrow Model Zoo
  v0.27.0 is published at DOI `10.5281/zenodo.21864316`.

### Fixed

- Image-encoder batch requests now fall back to per-image inference when an
  ONNX encoder declares a fixed batch axis of 1, instead of submitting an
  invalid multi-row input tensor.

## v0.1.25

### Added

- Three MIT-licensed MegaFishDetector v0 catalog entries: YOLOv5s/640 for
  speed and download size, YOLOv5l/640 for the strongest measured fish recall,
  and the upstream-native YOLOv5m/1280 alternative. All use the shared
  `megadet_v5a` engine-side NMS contract.

### Fixed

- Linux GPU release artifacts now build with Rust 1.96.0 and a CUDA 12.8
  toolkit matching cudarc's `cuda-12080` ABI. The PyPI 0.1.24 GPU wheel built
  under Rocky with unpinned Rust 1.97.1 failed both GPU mel models at
  `cuBLAS sgemm` with `CUBLAS_STATUS_INVALID_VALUE`; the reproduced
  manylinux_2_28 wheel built with Rust 1.96.0 passes MD Audio Birds, the Orca
  detector, and a vision control. A fail-closed build guard rejects future
  CUDA toolkit/feature mismatches.

## v0.1.24

### Added

- **Control-plane management-token authorization** (`sparrow-engine-server`).
  The model and pipeline management routes now enforce a bearer credential in
  the server itself, replacing the external reverse proxy Sparrow Studio used
  to front the engine with.

  - New `SPARROW_ENGINE_MANAGEMENT_TOKEN`. When set, `/v1/models`,
    `/v1/models/load`, `/v1/models/{id}`, `/v1/models/{id}/trt-warmup`,
    `/v1/pipelines`, `/v1/pipelines/load` and `/v1/pipelines/{id}` require
    `Authorization: Bearer <token>`. The scheme is matched case-insensitively
    per RFC 7235 and the comparison is constant-time.
  - `/v1/catalog` and `/v1/health` remain open. Studio and its workers poll
    both without credentials, so gating them would break catalogue listing.
    They are separate router groups, so a management route added later is
    protected by construction rather than by remembering a path pattern.
  - New `SPARROW_ENGINE_MANAGEMENT_AUTH` (`auto` | `disabled`, default
    `auto`). With `auto` and no token, the bind address decides: bound to
    loopback the control plane is served open (frictionless local
    development); bound to any off-host address, management routes return 401
    naming both remedies. An unset-but-reachable control plane therefore fails
    closed instead of silently accepting anonymous model load/unload. An empty
    or whitespace-only token counts as unset, so a declared-but-unpopulated
    variable does not authorize against the empty string.
  - Inference, embedding, and the CLI / Python / FFI consumers are unaffected:
    they either use non-management routes or link the engine crates directly
    rather than going over HTTP.

### Changed

- **Breaking (library)**: `Config` gains `management_token` and
  `management_auth_mode`. Code constructing a `Config` literal must add both
  fields; `Config::from_env()` is unaffected.

## v0.1.23

- security: update `crossbeam-epoch` 0.9.18→0.9.20 and `quinn-proto`
  0.11.14→0.11.16 to resolve their RustSec advisories.
- security: update PyO3 0.25→0.29 with matching `numpy` and `pyo3-log`
  versions to resolve two PyO3 RustSec advisories.
- security: update `anyhow` 1.0.102→1.0.103 and `serial_test` 3.4.0→3.5.0
  to clear two newer RustSec unsoundness advisories before publication.
- fix: the model downloader now keeps already-installed models usable when the
  Zenodo checksum API is unavailable, while refusing any new unverified download
  unless the operator explicitly passes `--no-verify`; the CLI bootstrap hint
  now uses the evergreen model-zoo concept DOI.
- chore: remove the unused six-model placeholder Python downloader; the
  catalog-driven downloader is the single supported path and its checksum,
  stamp, stale-install, force, and cleanup branches now run in `scripts/test.sh`.
- docs: document the five distributed TFLite model artifacts, the validated
  Orca-cascade and MDV6 image-detection paths, and deferred mobile classification.
- fix: align the mobile MSVC export definition with the current generic
  18-symbol ABI instead of the removed Orca-specific API, with symbol-drift tests.
- test: isolate CPU, GPU, and mobile test targets, enforce the built mobile
  export gate in the canonical suite, and validate each flavor against its own
  `exports.def`.
- docs: update the public C ABI inventory from 32 to the current 37 desktop
  exports and correct generated mobile header support notes.

## v0.1.22

- release: rebuild and publish the complete release artifact set at version
  0.1.22.
- fix: default section-less ONNX manifests to on-demand TensorRT through one
  shared resolver used by the catalog and GPU warm-up path.
- fix: refresh stale local model installations when the current catalogue MD5
  differs from the verified installation stamp.
- chore: update the Homebrew formula templates for the SPARROW-Engine release
  repository and version 0.1.21 assets.

## v0.1.21

- fix: GPU audio-detector models now return the class label (was `null` on the GPU flavor; CPU was correct).
- fix: `model_info()` and `detect()`/`classify()` resolve a model by the same id (the on-disk directory name),
  so a model whose manifest id drifts from its directory no longer disagrees between the two APIs.
- fix: an explicitly-named id in `SPARROW_ENGINE_PRELOAD` that is unsupported by the running server flavor
  (e.g. a TFLite id on the desktop server) is skipped with a warning instead of aborting boot.
- ci: the Docker Hub dual-image release no longer fails on a GHCR build-cache permission error (the buildcache
  export is now non-fatal).

## v0.1.20

- fix: the server no longer segfaults on shutdown while a TensorRT warm-up is active; the TensorRT HTTP
  warm-up hang is resolved with a timeout + error detail.
- fix: `SPARROW_ENGINE_PRELOAD=all` is flavor-aware — it skips catalog models unsupported by the running flavor
  instead of aborting boot.
- fix: the GPU classifier accepts `normalization = "none"` (CPU/GPU parity for graph-normalized models).
- fix: CLI batch commands surface the specific per-file failure cause instead of a generic message.

## v0.1.19

- feat: MegaDetector v6 variant onboarding (ONB-2) — the RT-DETRv2 `rtdetr_topk` detector postprocess contract
  plus 9 new catalog variants; cv2-compatible bilinear (non-antialias) preprocessing for detector fidelity.
- fix: audit-fix behavioral fixes (TrtState token mapping consolidated into `as_token()`).

## v0.1.18

- chore: maintenance release (version bump).

## v0.1.17

<one-line summary — filled by release agent at SKILL.md Stage 10d>


## v0.1.16

<one-line summary — filled by release agent at SKILL.md Stage 10d>


### Added

- **RP-5 — Cross-repo CI image-pin auto-PR**, landed v0.1.15 (2026-05-29).
  Replaces the operator-manual `sync_sparrow_engine.sh` flow with CI:
  - `release.yml` gains `build-and-push-docker-{cpu,gpu}` jobs that push
    CPU + GPU images to `ghcr.io/microsoft/sparrow-engine-server[-gpu]:vX.Y.Z`
    on prod tag-push (skip on hyphenated tags). GitHub-hosted `ubuntu-latest`
    runner builds both flavors (RP-19 precedent: cudarc fallback-dynamic-loading
    + nvjpeg-sys pre-generated bindings + ort load-dynamic skip the build-time
    CUDA Toolkit requirement). Separate `sparrow-engine-server-buildcache:{cpu,gpu}`
    registry caches keep the runtime image tag list clean. Auth via `GITHUB_TOKEN`
    + `packages: write` — zero secrets to manage.
  - `publish-cli-release-assets` now gates GH Release publish on docker push
    success — sparrow's auto-PR (lives on `Clamps251/sparrow @ sparrow-engine-dev`)
    polls `/releases/latest` and is therefore race-free w.r.t. image availability.
  - Design + impl artifacts live in the companion repo at
    `zhmiao/sparrow-engine-dev:docs/{design,implement}/rp-5-image-pin-auto-pr/`.

### Fixed

- **Phase 4.5 audit-fix Phase F (CI + Docker + release plumbing) — Round 1**
  2026-05-28 (HEAD `3052a70`, `6c6bbaf`); Round 2 hardening 2026-05-28.
  - **B-03**: new `check-version-consistency` preflight job in `.github/workflows/release.yml`
    enforces `git tag ↔ sparrow-engine-cli/Cargo.toml [package].version ↔
    sparrow-engine-python/pyproject.toml [project].version` agreement on tag-push.
    Round 2 (F-R2-4) extended enforcement to `workflow_dispatch` for the cli ↔ py pair
    so manual release rehearsals catch drift before tag-push time. All 8 release build
    jobs gain `needs: check-version-consistency`. `scripts/package_cli_tarball.sh`
    defaults VERSION from `cargo metadata` on `sparrow-engine-cli/Cargo.toml` when the
    caller doesn't set it, anchoring the tarball name on the same SSOT.
  - **B-04**: PyPI wheels (`sparrow-engine`, `sparrow-engine-gpu`) are decided Python-API
    only — the CLI binaries (`spe`, `spe-gpu`) and `sparrow-engine-server` do NOT ship
    via `pip`. Decision rationale in `sparrow-engine-python/pyproject.toml` `[tool.maturin]`
    comment (3 alternatives investigated, rejected on wheel-size + per-platform-binary
    grounds). Round 2 (F-R2-2) extended `[project].description` with the warning so the
    routing is visible on the PyPI project page; install via brew, system installer
    (`sparrow-engine-install.{sh,ps1}`), or GitHub Release tarball.
  - **B-06**: CPU Docker image (`docker/Dockerfile.cpu`) — bumped `ARG ORT_VERSION`
    from `1.24.2` → `1.25.1` (aligns with `onnxruntime>=1.25.1,<1.26` pin in
    `pyproject.toml` and the `api-24` ORT API the `sparrow-engine-cpu` Rust binding
    requires post commit `5c86dbf`). Added
    `RUN ln -sf libonnxruntime.so.1 /usr/local/lib/libonnxruntime.so && ldconfig`
    after the existing `RUN ldconfig` so `dlopen("libonnxruntime.so")` (bare unversioned
    name emitted by `ort/load-dynamic` when `ORT_DYLIB_PATH` is unset) resolves via
    `/usr/local/lib` filesystem search. Symlink anchored on the ldconfig-managed SONAME
    `libonnxruntime.so.1` — version-bump-resilient.
  - **B-07**: GPU Docker image (`docker/Dockerfile.gpu`) — same ORT bump `1.24.2` →
    `1.25.1` (root cause identical to B-06: `api-24` Rust binding ↔ ORT 1.24.2 runtime
    mismatch caused the GPU server to boot and list models, then silently spin on the
    first CUDA EP / Session creation call). Same defensive
    `ln -sf libonnxruntime.so.1 /usr/local/lib/libonnxruntime.so && ldconfig` for parity
    with B-06. Round 2 verified end-to-end via CPU + GPU image rebuilds + `/healthz` +
    `/v1/health` smoke
    + GPU `POST /v1/detect` against MDv6 — see
    `docs/review/phase4.5-cleanup-audit-fix-f/round_02/docker_smoke_results.txt`.
  - **F-R2-6** (round 2): new `check-version-consistency` step asserts
    `ARG ORT_VERSION` matches across `Dockerfile.cpu` and `Dockerfile.gpu`. Cheap grep
    guard against future ORT-bump drift (root cause family for B-06/B-07).
  - **build.sh / package_cli_tarball.sh observability** (round 1 `6c6bbaf`):
    `build.sh` post-build prints `[project.scripts]` entry-point names extracted from
    the built wheel via `wheel unpack` (returns 0 on absence — pure diagnostic).
    `package_cli_tarball.sh` defaults `VERSION` from `cargo metadata` when unset
    (CI callers pass explicit VERSION; the default keeps local invocations consistent).

### Changed

- **Phase 4 (Sparrow Engine-side data primitives for sibling integration) substantively complete**
  2026-05-07; audit-fix R1-R4 CONVERGED at HEAD `9c632e1` per `audit-fix r4 (lead-direct)`
  apply (Trajectory A; binding verdict at
  `docs/review/phase4-audit-fix/round_04/inquisitor_phase2_review.md`). 4 workstreams
  W1-W4 landed: manifest `[provenance]` (3 optional `Option<String>` fields:
  `training_dataset_id`, `training_experiment_id`, `training_repo_commit`) +
  `[drift_reference]` (`BTreeMap<String, f32>`) round-trip (W1); `InferenceLogRecord` +
  `DriftMetrics` wire types + `SCHEMA_VERSION="1.0"` constant in `sparrow-engine-types` (W2 + W4);
  `?store=true` + `halt_on_store_failure` per-request query params on detect/classify/
  audio/pipeline + `InferenceLogSink` trait + `StderrJsonLinesSink` default sink +
  `compute_drift_metrics` (PSI `eps=1e-4`, nearest-rank percentile, `image_count.max(1)`
  denom) in `sparrow-engine-server` (W3). Verification gate at HEAD `9c632e1`: sparrow-engine-types 113/0
  + sparrow-engine-server lib 16/0 + sparrow-engine-server `store_flow` 6/0 + sparrow-engine-cpu 50/0 + sparrow-engine-core
  158/0 = **343 PASS, 0 FAIL**; both `--features cpu/gpu` builds clean; clippy clean;
  banned-phrase grep ZERO Phase-4-scoped matches. 11 LOW future-work observations
  P4-AF-1..11 docketed at `docs/ideas.md § "Phase 4 Audit-Fix LOW Future-Work
  Observations"` (post-R3 close commit `0ef26a3`); all deferrable, none block Phase 4
  sign-off. Phase 4.1 manual test plan READY at commit `f1428b9`; manual test execution
  NOT STARTED. See `docs/design/phase4/{schema.md, README.md}` + `docs/changelog.md`
  2026-05-07 entry + `docs/master_plan.md § Phase 4`.

- **Phase 3.8 Step 2 (audio GPU pipeline) substantively complete** 2026-05-05;
  audit-fix R1-R5 CONVERGED (`512c6d5`) with 21 named items applied;
  9/9 audio parity tests pass; clippy clean. Wave 5 JpegDecoder hoist +
  per-model FP16 audits remain held for Phase B per Step 1 wrap-up; the
  Step 2 audio audit-fix codebase-janitor docket holds 8 line-level
  SKIP items (3 code-level + 5 already closed via this doc-fix cycle).
  Architecture: GPU mel pipeline (cuFFT R2C → power → cuBLAS sgemm
  Slaney mel filterbank → power_to_db → col→row transpose) + ORT
  IoBinding bound to CUDA compute stream + `Mutex<AudioWorkspace>`
  high-water-mark device-buffer cache. Strategies: `Strategy::SingleCall`
  (production default for non-streaming detect) / `Strategy::HybridA{16}`
  (streaming default) / `Strategy::PerBatchB` (memory-constrained
  fallback). See `docs/design/phase3.8/step2/{final_design,implementation_plan}.md`.

- **MD_AudioBirds_V1 default precision flipped to FP16** (Phase 3.8 Step 2
  post-STRETCH re-audit, 2026-05-05). Production manifest
  `sparrow-engine/models/audiobirds.toml` set `[inference] precision = "fp16"`.
  Empirical (RTX 6000 Ada, DUNAS_20230925_090000 60 s real audio, 5
  fresh × 10 inner iters): sparrow-engine-gpu FP16 8.52 ms p50 (stddev 0.07 ms);
  FP32 14.71 ms p50 (stddev 0.28 ms); FP16 is 1.71× faster than FP32 +
  2.10× faster than PW (torchaudio + onnxruntime-gpu 1.25.1 reference at
  17.94 ms) + 315.5× faster than sparrow-engine-cpu (2688.2 ms). §2.2 R2 FP16
  numerical-accuracy gates (max-abs ≤ 1e-2, mean-abs ≤ 2e-3, rel ≤ 5%,
  label flips=0) all met; W1.7-anchored FP32 parity gates (mel ≤ 5e-3
  dB, logit ≤ 3.0e-3, conf ≤ 7.5e-4, label flips=0, range exact) all
  met. FP16 verdict FLIPPED (Wave 3 HOLD-on-FP32 superseded post Fix A's
  per-call ORT setup overhead collapse). See
  `docs/research/phase3.8/step2/fp16_audit.md`.

- **Phase 3.8 Step 1 (Waves 1-4) substantively complete** 2026-05-04;
  audit-fix R1-R5 CONVERGED (`0ff0483`) with 18 named code fixes;
  tests 40/0/13 pass, clippy clean. Wave 5 JpegDecoder hoist +
  per-model FP16 audits deferred per design.

- **4 of 5 image models default to FP16 quantization; DeepFaune held on FP32** (Phase 3.8 Step 1 final,
  2026-05-04). Production manifests for MegaDetector v6, HerdNet,
  OWL-T, and Amazon Camera Trap v2 set `[inference] precision = "fp16"`; DeepFaune holds on the default FP32 (Path A per `docs/ideas.md` P3.8-1; P3.8-7 audit closed 2026-05-06 ruled out nvjpeg as a recovery lever).
  **Both sparrow-engine-gpu and sparrow-engine-cpu engines load the FP16 ONNX file**; sparrow-engine-gpu
  uses ORT CUDA EP Tensor Cores for hardware FP16; sparrow-engine-cpu uses ORT CPU EP's
  software FP16 path. Detection counts on sparrow-engine-gpu may differ from FP32 by
  0-1 detection per 100 images at the 0.2 confidence threshold (DeepFaune:
  160 → 159 on one borderline image; MDv6/HerdNet/OWL-T/Amazon: drift 0).
  Cross-engine count drift between sparrow-engine-gpu FP16 and sparrow-engine-cpu FP16 can reach
  2 / 100 images on DeepFaune because the two ORT EPs round FP16 ops differently
  — Tensor Core hardware FP16 and software FP16 are not bit-equivalent. Per-model
  speedups (sparrow-engine-gpu FP16 vs FP32 medians, RTX 6000 Ada): MDv6 1.59× (21.37 →
  13.46 ms), HerdNet 1.24× (585.88 → 473.22 ms), DeepFaune 1.16× (4.16 →
  3.60 ms, measured in audit but DeepFaune holds on FP32 in production manifest), Amazon 1.04× (1.84 → 1.76 ms). **Users who need FP32 numerical
  fidelity can override per-model by setting `[inference] precision = "fp32"`
  in the manifest** (the FP32 ONNX is preserved alongside the FP16 ONNX in
  every model directory). Gate G2 parity test thresholds in
  `sparrow-engine-gpu/tests/integration_yolo.rs` re-spec'd to count drift ≤ 2, IoU min
  ≥ 0.90 (was ≤ 1, ≥ 0.91) to match the measured cross-EP FP16 quantization
  characteristic. Full bench: `docs/research/phase3.8/step1/full_bench.md`.

### Added

- **sparrow-engine-types: `ProvenanceRecord` (W1) + `DriftReference` (W4) manifest sections**
  (Phase 4, 2026-05-07). 3 optional `Option<String>` fields on `[provenance]`
  (`training_dataset_id`, `training_experiment_id`, `training_repo_commit`);
  `BTreeMap<String, f32>` per-class frequency on `[drift_reference]`. All
  optional; manifests without these sections load unchanged (`#[serde(default)]`).
  Sparrow Engine round-trips the values; never interprets them. Sibling repos (`sparrow-data`,
  `bongo-fine-tuning`) populate from their own state. `Eq` derived on
  `ProvenanceRecord` (all-Option-String); `Serialize` derived because the same
  struct embeds in `InferenceLogRecord` on the wire (single canonical type, no
  parallel definitions).

- **sparrow-engine-types: `InferenceLogRecord` wire schema + `DriftMetrics` per-request metrics**
  (Phase 4 W2 + W4, 2026-05-07). New modules `inference_log.rs` + `drift_metrics.rs`.
  `SCHEMA_VERSION = "1.0"` constant. Fields: `schema_version`, `request_id` (UUID v4
  hex), `timestamp_utc` (RFC3339 millis UTC), `media_hash` (SHA-256 lowercase hex),
  `model_id` (pipeline_id for `/v1/pipeline`, not a constituent step's model id),
  `model_version` (reserved for `sparrow-data` to populate, currently always `None`),
  `device` (never `"auto"` — `Engine::active_device` resolves Auto), `inference_ms`
  (f64 widened from engine f32; engine processing time on `/v1/detect` single +
  `/v1/classify` + `/v1/audio/detect` + `/v1/pipeline`; wall-clock end-to-end on
  `/v1/detect/batch`), `result` (full HTTP response payload), `provenance` (manifest
  snapshot — classifier-step preferred for `/v1/pipeline`, detector-step fallback),
  `drift_metrics` (Tier-1/2 per-request). Schema-version policy: additive optional
  field changes keep "1.0"; rename / type / semantic-shift bumps to "2.0" with
  coordinated `sparrow-data` ingester change. `DriftMetrics` carries `confidence_p50`
  + `confidence_p95` (nearest-rank, NaN dropped) + `detections_per_image` (count /
  `image_count.max(1)`) + optional `class_distribution_psi` (PSI vs `[drift_reference]`,
  `eps = 1e-4` smoothing on both observed + reference, union-of-keys support; returns
  `None` when both observed and reference are empty).

- **sparrow-engine-server: `InferenceLogSink` trait + `StderrJsonLinesSink` default sink**
  (Phase 4 W3, 2026-05-07). New `sparrow-engine-server/src/sink.rs` defines
  `pub trait InferenceLogSink: Send + Sync { fn emit(&self, record:
  &InferenceLogRecord) -> Result<(), SinkError>; }` (sync emit; future HTTP / network
  sinks must internally `tokio::task::spawn_blocking`). Default `StderrJsonLinesSink`
  writes one JSON line per record under stderr lock. `Arc<dyn InferenceLogSink>`
  lives on `AppState`, default-wired to the stderr sink. The trait shape forecloses
  async sinks until upgrade to `async fn emit` is committed.

- **sparrow-engine-server: `?store=true` + `halt_on_store_failure` query params on
  detect/classify/audio/pipeline** (Phase 4 W3, 2026-05-07). Per-request,
  default-false flags. Existing clients see no change. Emit happens AFTER inference
  returns successfully; never on the error path. `store=true + halt=false` → 200
  even if sink errs (warn-log via `tracing`); `store=true + halt=true` → 500
  INTERNAL_ERROR if sink errs. Idempotency is a storage-layer property
  (`sparrow-data` sibling), not enforced by the default stderr sink.
  `media_hash` SHA-256 lowercase hex over request bytes (single image, audio
  bytes, batch first image). `provenance` populated from
  `handle.manifest().provenance.clone()` at all 5 handler call sites; for
  `/v1/pipeline`, the classifier-step manifest is preferred (detector-step
  fallback via `and_then` chain).

- **sparrow-engine-server: `compute_drift_metrics` Tier-1/2 drift compute path**
  (Phase 4 W3, 2026-05-07). New `sparrow-engine-server/src/drift.rs` defines
  `pub fn compute_drift_metrics(confidences, image_count, class_labels, reference)
  -> DriftMetrics`. PSI uses `eps = 1e-4` smoothing on observed + reference
  frequencies, summed `Σ (p_i - q_i) * ln(p_i / q_i)` over the union of class
  buckets. Nearest-rank percentile (NaN-filtered, sorted ascending).
  `image_count.max(1)` denom prevents div-by-zero on `0` (treated as `1`).
  Stateless — every request computes its own snapshot; Tier-3 (cross-request
  reference + CUSUM + alarm path) lives in the eventual `sparrow-ops` sibling.

- **sparrow-engine-server: `tests/store_flow.rs` integration suite** (Phase 4 W3, 2026-05-07).
  6 tests covering the Sink contract: collecting + failing sink fakes; round-trip
  serde; schema-version stability; T-3a NIST SHA-256 vector; T-3b SHA-256
  idempotency.

- **libsparrow_engine: manifest `[inference] precision` + `[model] file_fp16` fields**
  (Phase 3.8 pre-Phase-A, 2026-05-01, commit `5b5d3fd`). New optional manifest
  fields enable opt-in FP16 inference. `[inference] precision` accepts `"fp32"`
  (default, preserves pre-3.8 behaviour) or `"fp16"`. When `precision = "fp16"`,
  the engine loads `[model] file_fp16` instead of `[model] file`. Required for
  the FP16 path; manifest validation rejects `precision = "fp16"` without a
  `file_fp16` value. Backed by ORT's `transformers.float16` converter with
  `keep_io_types=True` (preprocess + postprocess code unchanged when switching
  precision). New `Precision` enum + `model_file_fp16: Option<String>` field on
  `ModelManifest`. Helper script `sparrow-engine/tools/convert_fp16.py` produces FP16
  ONNX files. 4 new unit tests verify default, fp16 with file, fp16 without
  file (rejected), unknown precision (rejected). 211/211 libsparrow_engine tests pass.
  Empirical bench: MDv6 CUDA-EP FP16 hits 11.11 ms median (1.69× over FP32)
  with detection-count parity preserved (244 detections, IoU mean 0.9964).
  Hardware: requires Tensor Cores (Ampere sm_80+ for fast FP16; sm_75 RTX
  20-series slower; pre-Volta has no Tensor Cores). Per-model verification
  gate is required before flipping any manifest's `precision` to `"fp16"`;
  Phase 3.8 ships MDv6 verified, others (DeepFaune, HerdNet, OWL-T, SpeciesNet,
  MD_AudioBirds) deferred to Phase 3.8 B/D per design.
  See `docs/lessons.md § "Model Onboarding & Inference Engine" → "FP16 is
  essentially free for YOLO-family detection on Tensor Cores"` for the
  durable lesson + 6-axis TRT cost matrix that justifies CUDA-EP FP16 over
  TensorRT FP16. Per-model audit gate items: `docs/ideas.md § "Phase 3.8
  Follow-ups (per-model FP16 + per-model channel-order audit)" → P3.8-1
  Per-model FP16 verification audit`.

- **libsparrow_engine: manifest `[preprocessing] channel_order` field** (Phase 3.8
  pre-Phase-A, 2026-05-01, commit `52ab55b`). New optional manifest field
  selects RGB or BGR plane ordering on the preprocess output tensor.
  `channel_order = "rgb"` (default, preserves pre-3.8 behaviour for legacy
  classifiers + ImageNet-pretrained models) or `"bgr"` for YOLO-family models
  trained via Ultralytics (which uses OpenCV's BGR convention). New
  `ChannelOrder` enum + `channel_order: Option<ChannelOrder>` field on
  `ModelManifest`. Backward-compatible: pre-3.8 manifests without the field
  parse and behave identically (default RGB). Sparrow Engine decodes images to RGB
  internally; when `Bgr` is specified, channels are swapped before tensor
  construction. New unit test
  `test_channel_order_swap_rgb_vs_bgr` verifies plane assignment in
  `preprocess::build_tensor`. **MDv6 + DeepFaune test-fixture manifests
  (under `test_files/sparrow_engine_models/`) opted into `channel_order = "bgr"`**
  — fixes a pre-existing pre-3.8 bug where sparrow-engine fed RGB tensors to
  BGR-trained YOLO models. Other model manifests (HerdNet, OWL-T,
  SpeciesNet) untouched pending per-model verification. Empirical
  evidence: stage-by-stage diagnostic on a 100-image MDv6 corpus reduces
  detection count from 249 (pre-fix) to 244 (post-fix), matching PW's 243
  within filter-implementation tolerance — closes the previously-documented
  "+2.9% sparrow-engine-vs-PW correctness axis" from Phase 3.7 R5.
  See `docs/lessons.md § "Model Onboarding & Inference Engine" → "YOLO
  models trained via Ultralytics expect BGR, not RGB"` for the durable
  lesson — when on-boarding a new YOLO-family ONNX export, default to
  `channel_order = "bgr"` and verify via stage diagnostic. Per-model audit
  gate items: `docs/ideas.md § "Phase 3.8 Follow-ups (per-model FP16 +
  per-model channel-order audit)" → P3.8-2 Per-model channel-order audit`
  + `→ P3.8-3 CPU-mode channel-order implementation defensive test`.

### Changed

- **libsparrow_engine: viz text labels lifted from compile-time feature to runtime
  flag** (Phase 3.7, 2026-04-28). The `viz-text` Cargo feature is retired.
  `ab_glyph` is now an unconditional dep; DejaVu Sans is always embedded.
  Toggle text labels per call via `RenderOpts.show_labels: bool` (default
  `false`). sparrow-engine-cli exposes `--show-labels` (default off) on `detect`,
  `classify`, `pipeline`. sparrow-engine-python `visualize()` accepts the matching
  `show_labels: bool = False` kwarg. Net cost: ~+1-2 MB binary (the font
  + glyph rasteriser are now always linked) in exchange for runtime
  toggle without rebuild. Two libsparrow_engine viz tests guard both directions
  of the toggle. Rationale: rebuilding to flip a presentation knob was
  poor UX; the user explicitly asked to lift it. See Phase 3.7 master
  plan entry.

### BREAKING

- **`spe detect-audio` default output changed** (Phase 3.5, S5 / item #6).
  The default output no longer emits one row per sliding-window segment
  (~198 rows for a 60 s recording at 1.0 s window, 0.3 s stride). It now
  emits merged confidence ranges instead: consecutive windows whose
  confidence exceeds the threshold and whose gap is less than a
  configurable merge threshold (default stride + 1 ms — computed in the
  CLI; callers of `detect_audio::merge_segments` pass `gap_s` directly)
  are collapsed into a single `(start_time_s, end_time_s,
  max_confidence)` range. The default confidence threshold for merging
  is **0.9** (per `sparrow-engine/models/audiobirds.toml`; raised from 0.5 after
  manual-test §3.3 surfaced a saturation problem — a 60 s clip
  collapsed into a single 0.0–60.0 s range under 0.5 because
  MD_AudioBirds_V1 returns ~1.0 confidence on continuous bird audio).
  Scripts that parse the old per-window output MUST
  pass `--raw-segments` to opt back in to the previous format, which is
  preserved bit-for-bit. JSON and CSV schemas both change: JSON emits a
  `ranges` array (fields: `start_time_s`, `end_time_s`, `max_confidence`,
  `class`) by default; `--raw-segments` restores the old `segments` array
  (fields: `start_time_s`, `end_time_s`, `confidence`). CSV header flips
  between `start_time_s,end_time_s,max_confidence,class` and
  `start_time_s,end_time_s,confidence` the same way. `class` is `null`
  for binary audio detectors (MD_AudioBirds_V1, the Phase 1 default); it
  is reserved for future multiclass audio models.

  **Migration**: add `--raw-segments` to any script consuming the old
  output. No library-side breakage — `detect_audio::detect_audio()` and
  `AudioDetectResult::segments` remain unchanged; only the CLI default
  flips.

### Added

- **`spe detect-audio --visualize / --output-dir`** (Phase 3.6 micro).
  Mirrors the existing `--visualize` flag on `detect`/`classify`/`pipeline`.
  Writes one `{stem}_viz.png` per audio input. The backdrop is the
  **real mel spectrogram** of the input audio (computed via the same
  DSP path as inference, using the model's manifest preprocessing
  config), with the per-window confidence heatmap (inferno colormap)
  overlaid on top; in the default merged-range mode, cyan vertical
  bars mark each range's start/end and a bottom band reflects each
  range's `max_confidence`. `--raw-segments --visualize` skips the
  cyan overlay. JSON output is unchanged (additive). New library
  surface: `sparrow_engine::viz::render_range_overlay()` + `RangeOverlayOpts`
  + `sparrow_engine::viz::render_mel_spectrogram()` + a public
  `ModelHandle::audio_preprocess_config()` accessor.

- **Canonical audio manifest** at `sparrow-engine/models/audiobirds.toml`,
  mirroring the post-Phase-3.5 herdnet/owlt template pattern. Encodes
  the production-default `confidence_threshold = 0.9`.

- **CLI progress bar** (Phase 3.5, S5 / item #1-cli). `spe detect`,
  `spe classify`, `spe detect-audio`, and `spe pipeline` now render
  an `indicatif` 0.17 progress bar on stderr showing position, bar, ETA,
  and per-second throughput. The bar is suppressed automatically when
  stderr is not a TTY (piped / redirected) and can be suppressed explicitly
  via the new global `--quiet` flag. Replaces the earlier
  `eprint!("\r[{i}/{n}] {path}")` progress line, which is now removed.

- **libsparrow_engine**: `detect_audio::merge_segments(&[AudioSegment], gap_s: f32)
  -> Vec<AudioRange>` — public helper that collapses consecutive windows
  into merged ranges. `AudioRange` is a new public type in
  `libsparrow_engine::detect_audio` with fields `start_time_s`, `end_time_s`,
  `max_confidence`, and `class: Option<String>` (None for binary
  detectors).

- **libsparrow_engine: viz dispatches on `ModelType`, not bbox pixel size**
  (Phase 3.5, S3 / item #3, MT-9 fix). New `ModelSubtype` enum
  (`Standard` | `Overhead`) in `libsparrow_engine::types`, new
  `ModelType::OverheadDetector` variant, new `RenderOpts.model_type`
  field (default `Detector`). The TOML manifest gains a `[model].subtype`
  key accepting `"standard"` | `"overhead"`; missing field defaults to
  `"standard"` for backward compatibility with pre-3.5 manifests.
  `viz::render` now dispatches to the centroid-dot path iff
  `opts.model_type == ModelType::OverheadDetector`, replacing the
  pre-S3 heuristic that compared bbox pixel size against
  `2 * point_radius` (which false-negatived for overhead models on
  high-resolution images). Canonical overhead manifests added at
  `sparrow-engine/models/herdnet.toml` and `sparrow-engine/models/owlt.toml`.

- **sparrow-engine-python: per-file `progress_callback` + `tracing` →
  `logging` bridge** (Phase 3.5, S6 / item #1-py + #9).
  `sparrow-engine.detect`, `sparrow-engine.classify`, `sparrow-engine.detect_audio`, and
  `sparrow-engine.pipeline` accept an optional
  `progress_callback: Callable[[int, int, str], None]` kwarg
  invoked once per input file after its inference attempt resolves
  (success or failure), with `(index, total, filename)`. Raising
  from the callback aborts the batch and propagates the exception
  to Python. Separately, Rust-side diagnostics now emit via
  `tracing::warn!(target: "sparrow_engine::python", …)` and are bridged into
  Python's `logging` module by `pyo3-log` at module init — events
  surface on `logging.getLogger("sparrow_engine.python")` (a child of
  `"sparrow-engine"`). This removes all former `eprintln!` writes in
  `sparrow-engine-python`, which were invisible inside Jupyter kernels
  (PyO3 #2247). Consumers that want to see Rust-side warnings
  should configure the `"sparrow-engine"` logger, e.g.
  `logging.getLogger("sparrow_engine").setLevel(logging.DEBUG)`.

- **libsparrow_engine: viz text labels behind `viz-text` feature flag** (Phase 3.5,
  S4 / item #4). **Superseded by the Phase 3.7 lift in § Changed above**
  — `viz-text` Cargo feature retired 2026-04-28; `ab_glyph` is now an
  unconditional dep; DejaVu Sans always embedded; toggle is runtime
  via `RenderOpts.show_labels`. The original W3 entry below is preserved
  as the historical landing record.

  Original W3 landing: new optional Cargo feature `viz-text` adds an
  `ab_glyph` dep and embeds DejaVu Sans at compile time. When active,
  `viz::render()` draws `"{label} {conf:.2}"` above each bbox in the
  Detector/Classifier/AudioDetector/AudioClassifier paths (overhead-dot
  path is NOT labeled — S4 scope-out). Default build is unchanged:
  `ab_glyph` is not linked, the font is not embedded. Font lives at
  `sparrow-engine-core/assets/fonts/DejaVuSans.ttf` with `LICENSE` (Bitstream
  Vera permissive license) alongside.

- **libsparrow_engine: audio heatmap end-to-end test** (Phase 3.5, S9 / item #12).
  New integration test `sparrow-engine-core/tests/audio_heatmap_e2e.rs` with
  three committed WAV fixtures under
  `sparrow-engine-core/tests/fixtures/audio/` (`short_2s.wav`, `medium_10s.wav`,
  `long_30s.wav` — synthetic, ≤960 KB each). Exercises
  `viz::render_audio_heatmap` against each fixture and asserts dimensional
  correctness, monotonic confidence→heat mapping, and inferno-warm pixel
  presence in the high-confidence band. Output PNGs land under
  `test_outputs/libsparrow_engine/audio_heatmap_e2e/` for the visual-inspection
  pass protocol documented at
  `docs/review/phase3.5-manual-test/manual_test_plan.md` §8.2 (originally
  lived under `docs/review/phase3.5-audio-heatmap/`; merged 2026-04-28 to
  keep manual testing in a single doc). ORT-free (no engine, no models).

- **Head-to-head PyTorch vs ONNX benchmark** (Phase 3.5, S10 / item #11).
  New benchmark script `scripts/bench_head_to_head.py` (~240 LOC) measures
  MegaDetector v6 through two independent inference stacks on the same
  image set: libsparrow_engine (`.onnx` via PyO3) and PytorchWildlife (`.pth` via
  `torch.hub`). Records per-image mean/median/stddev, cold start, peak
  RSS, detection count, decode time. Results (MDv6, RTX 6000 Ada, 100
  images, N=3) committed to `docs/benchmarks.md` §8. Summary: libsparrow_engine
  43.86 ms/img, PW 24.76 ms/img, +2.9 % detection delta in favor of
  libsparrow_engine (no redundant NMS). Asymmetry caveat (S5 item #6 shapes only
  the sparrow-engine column; PW uses its own defaults) is reproduced across
  the script module docstring, the `ASYMMETRY_CAVEAT` runtime-printed
  constant, and the `docs/benchmarks.md` §8.1 table caption.

- **W5 clean-room local install test pipeline** (Phase 3.5, S11 /
  item #5). New developer tool at
  `sparrow-engine/scripts/clean_room_test.sh` (~280 LOC bash orchestrator) plus
  two minimal Dockerfiles (`sparrow-engine/scripts/clean_room/Dockerfile.ubuntu22`,
  `Dockerfile.ubuntu24`) and review directory
  `docs/review/phase3.5-clean-room/` (README, GPU manual checklist,
  auto-appended results log, manual test plan). Runs the 2×3 CPU
  install matrix (Ubuntu 22.04 + 24.04 × CLI + sparrow-engine Python wheel +
  pytorchwildlife-compat shim wheel) inside throwaway Docker containers
  that pre-install only `python3 python3-pip python3-venv
  ca-certificates libssl3 libstdc++6 libgcc-s1`. Smoke tests verify
  INSTALL only (`spe --version`, `spe models list`, `python -c "import sparrow_engine"`,
  `python -c "import pytorchwildlife"`); inference is intentionally out of
  scope. Caveats:
  - **Not a CI job.** No GitHub Actions workflow, no push-tests.
  - **No PyPI install testing.** PyPI publish pipeline is deferred to
    Phase 4.5+ per `docs/design/phase3.5/final_design.md` §7.1; the
    matrix runs against locally-built wheels via mounted-volume.
  - **No GH Releases asset push-tests.** Artifacts are read from the
    dev box's `sparrow-engine/target/release/` and `sparrow-engine/sparrow-engine-python/dist/`.
  - **Local-only developer tool.** Run it before a colleague handoff
    or any internal user delivery; do not run on every commit.
  - **Static-CLI ship story** ("~35MB with static ORT" per CLAUDE.md)
    depends on a static-link build pipeline not yet in place — see
    `docs/ideas.md` ticket T-2 (Phase 3.5 follow-up). Today the
    dev-built CLI is dynamic (`readelf -d` shows
    `NEEDED [libonnxruntime.so.1]`); the matrix surfaces this as a
    faithfully-reproduced dev-env leak per the Wave 5 R1 inquisitor
    HYBRID interpretation, rather than masking it with an
    in-container ORT mount.

  GPU coverage is manual via `checklist_gpu.md` (no NVIDIA Container
  Toolkit dependency in this wave).

- **docs: S12 GPU CI runner provisioning ADR** (Phase 3.5, contingent,
  user-ratified 2026-04-22, **deferred indefinitely 2026-04-23**). New
  ADR at `docs/design/phase3.5/adrs/s12_gpu_ci_provisioning.md`
  (10 sections, 430 lines) covering provider comparison (GitHub-hosted
  GPU, self-hosted on-prem, self-hosted cloud VM, third-party), OS
  choice, token-rotation cadence, supply-chain surface (Shai-Hulud class
  attacks), maintenance burden, and alternatives rejected.
  Recommendation (historical, now parked): self-hosted on-prem RTX 6000
  Ada dev box with Docker-per-job `--ephemeral` runner on Ubuntu 24.04,
  transitioning to a hybrid (GitHub-hosted for fork PRs + self-hosted
  for trusted workflows) when the repo goes public. Eight open questions
  preserved in §10 pending user input (org placement, OSS-release
  timeline, budget cap, GPU-fidelity tolerance, etc.). **Status flipped
  to "do not implement" on 2026-04-23**: user reiterated the strict
  order `development → internal delivery → public release (source only,
  no services)` and excluded CI / GPU-runner work until development is
  fully complete; the 2026-04-22 ratification is superseded. ADR
  preserved on disk as parked research only; `final_design.md §7.2` and
  `master_plan.md` Phase 3.5 W3 entry record the deferral.

### Notes

- **Wire-format addition: `"overhead_detector"`**. `ModelType::as_str()`
  returns a new value `"overhead_detector"` for the new
  `OverheadDetector` variant. This string surfaces at six external
  boundaries: FFI (`sparrow_engine_list_models`, `sparrow_engine_engine_model_info`,
  `sparrow_engine_engine_list_models_extended`), HTTP (`GET /v1/models` via
  sparrow-engine-server), Python (`PyEngine.list_models()` / `model_info()`),
  and CLI (`spe models list` / `spe models info` JSON output). The
  CLI, sparrow-engine-python, and sparrow-engine-server each maintain a duplicated `match`
  rather than calling `ModelType::as_str()` — at
  `sparrow-engine-cli/src/main.rs:497`, `sparrow-engine-python/src/lib.rs:347`, and
  `sparrow-engine-server/src/handlers/models.rs:55`. Any future string change
  MUST update all four sites (the canonical `types.rs:222` plus the
  three duplicates). The canonical `sparrow-engine/models/herdnet.toml` and
  `sparrow-engine/models/owlt.toml` already set `subtype = "overhead"`, so
  consumers that pull W2 will see the new value immediately.
  Consumer switches that treat `model_type` as a closed enum MUST add
  the `"overhead_detector"` arm. Consumers that only care about the
  vision / audio / classifier taxonomy can map
  `"overhead_detector"` to the same handling as `"detector"`. Not an
  ABI break (no struct layout or function signature change).

- FFI: no ABI changes in this release. `sparrow_engine_detect_batch` (`ffi.rs`,
  near line 970) gains a doc comment formalizing the per-image callback
  contract so follow-up work (S6 Python progress bridge) can extend the
  payload additively without breaking existing C callers.

- Semver: this release predates 0.1.0. Consumers should pin to the exact
  commit or tagged build; the `--raw-segments` opt-in is a compatibility
  bridge, not a long-term guarantee.
