# Sparrow Engine — User Manual

**For**: anyone using Sparrow Engine (you, teammates, future maintainers).
**Style**: plain words, bite-size sections, one diagram per topic.

**Status**: Sparrow Engine development signed off (Phase 1 → Phase 4.4). Sparrow Studio Web integration shipped 2026-05-14..16. Sparrow Studio Local integration is the active downstream effort on the Windows machine.

---

## Reading guide — words you'll see a lot

Plain definitions before the first technical sentence.

| Term | Plain meaning |
|---|---|
| **sparrow-engine** | The whole system: a Rust library that loads ML models and runs them on images and audio. |
| **ONNX** | A common file format for trained ML models. Sparrow Engine only loads ONNX, nothing else. |
| **ORT** (onnxruntime) | The C++ library that actually executes ONNX models. Sparrow Engine wraps it; ORT does the math. |
| **CUDA EP / CPU EP** | "Execution provider" — the ORT module that runs the model on a GPU (CUDA EP) or CPU (CPU EP). |
| **cuDNN** | NVIDIA's deep-learning library that ORT's CUDA EP needs. Must be 9.10+ on RTX 6000 Ada. |
| **manifest** | A small TOML file (one per model) that tells sparrow-engine how to run the model — input size, normalization, postprocessing, labels. |
| **detector** | A model that finds bounding boxes around things in an image (e.g., MegaDetector v6). |
| **classifier** | A model that takes a single image (or a crop) and returns a label + score. |
| **pipeline** | Detector → crop each box → classifier on each crop. |
| **flavor** | One of two builds of sparrow-engine: `cpu` (no GPU code) or `gpu` (CUDA EP compiled in). |
| **cdylib** | A shared library file: `libsparrow_engine.so` on Linux, `sparrow_engine.dll` on Windows, `libsparrow_engine.dylib` on macOS. Both flavors ship this file under the same name. |
| **C ABI / FFI** | "Foreign Function Interface" — the C-compatible function set that other languages (C#, Python via PyO3) call. Sparrow Engine exports 41 `sparrow_engine_*` functions. |
| **PyO3** | The Rust library that builds Python bindings. The sparrow-engine Python wheel uses it. |
| **csbindgen / cbindgen** | Auto-generators that turn Rust function signatures into a C# `NativeMethods.g.cs` file (csbindgen) and a C `sparrow_engine.h` header (cbindgen). |
| **NCHW** | Tensor layout: Batch × Channels × Height × Width. Sparrow Engine mandates this; NHWC models must be re-exported. |
| **NMS** | Non-Maximum Suppression — the cleanup step that removes duplicate detector boxes. End-to-end models keep it in the graph; documented raw-head lanes run their declared NMS in Sparrow Engine. |
| **letterbox** | Resize-with-padding. Keeps aspect ratio by adding gray bars. MegaDetector's preprocessing. |
| **wheel** | A Python package file (`.whl`). Sparrow Engine ships two: `sparrow-engine` (CPU) and `sparrow-engine-gpu` (GPU). Both import as `sparrow-engine`. |
| **idempotent** | Running it twice has the same effect as running it once. |

---

## Top-level overview

```
               sparrow-engine (Rust workspace, 7 crates)                                                                
                                   │                                                                                    
       ┌───────────────────────────┼───────────────────────────┐                                                        
       │                           │                           │                                                        
       v                           v                           v                                                        
       sparrow-engine-types        sparrow-engine-core         sparrow-engine-cpu / sparrow-engine-gpu                  
       (shared data                (shared logic               (engine flavors;                                         
        types — no                  — no ORT, no                each ships libsparrow_engine.so                         
        ORT, no CUDA)               CUDA)                       with 41 sparrow_engine_* exports)
                                                               │                                                        
                                 ┌─────────────────────────────┼─────────────────────────────┐                          
                                 │                             │                             │                          
                                 v                             v                             v                          
                                 sparrow-engine-server         sparrow-engine-cli            sparrow-engine-python      
                                 (HTTP API, 15 routes)         (CLI binary)                  (Python wheel)             
                                 │                             │                             │                          
                                 │                             └──────────────┬──────────────┘                          
                                 v                                            v                                         
                                 Sparrow Studio Web                           Sparrow Studio Local                      
                                 (Flask + workers, Docker)                    (Avalonia / .NET desktop;                 
                                                                               loads sparrow_engine.dll via P/Invoke)   

Five ways to call Sparrow Engine:                                                                                       
  CLI binary · Python wheel · HTTP SDK (sparrow-engine-client) · HTTP API (sparrow-engine-server) · Native DLL (C ABI)  

Two device flavors, never co-located in one binary:                                                                     
  cpu  → ORT CPU EP only,  Python wheel "sparrow-engine",     CLI binary "spe"                                          
  gpu  → ORT CUDA EP added, Python wheel "sparrow-engine-gpu", CLI binary "spe-gpu"                                     
```

Both flavors export the same 41 `sparrow_engine_*` symbols and ship as `libsparrow_engine.so` — Sparrow Studio Local's `[DllImport("sparrow_engine")]` resolves either flavor.

---

## 1. What Sparrow Engine is

### Section overview

```
                   ┌────────────────────────────────────────┐                                                           
                   │             sparrow-engine             │                                                           
                   │   Loads ONNX models, runs inference.   │                                                           
                   │      That's it. No annotation, no      │                                                           
                   │   training, no storage, no registry.   │                                                           
                   └────────────────────┬───────────────────┘                                                           
                                        │                                                                               
          ┌─────────────────────────────┼─────────────────────────────┐                                                 
          │                             │                             │                                                 
          v                             v                             v                                                 
          Sparrow Studio                sparrow-data sibling          sparrow-ops sibling                               
          (consumer; uses               (DEFERRED — data              (DEFERRED — registry,                             
           sparrow-engine HTTP           substrate, ingestion,         drift Tier-3, CI/CD,                             
           API + native DLL)             logging, snapshots)           monitoring)                                      
```

**Why**: Sparrow Engine exists so wildlife-conservation teams can run camera-trap and bioacoustic models fast, in production, without re-implementing inference per consumer.
**What**: a Rust library that loads ONNX models and returns predictions. Engine only.
**How**: TOML manifests describe each model; Sparrow Engine handles preprocessing, inference via ORT, and postprocessing. Consumers (CLI, Python, HTTP, native DLL) wrap the engine.

**Plain words**: "engine only" = Sparrow Engine does not store data, train models, or manage deployments. Sibling repos (deferred) handle those.

---

### 1.1 Origin

```
PytorchWildlife (Python)         sparrow-engine (Rust)
  ┌───────────────┐               ┌───────────────┐   
  │ ~6× slower    │  ── rewrite ─►│ Sub-100 ms    │   
  │ Multi-GB env  │               │ Single binary │   
  │ Python-only   │               │ + 4 consumers │   
  └───────────────┘               └───────────────┘   
```

**Why**: PytorchWildlife (Python + Triton) was slow and hard to ship. Sparrow Studio needed an engine that could be embedded as a DLL.
**What**: a from-scratch Rust rewrite preserving the same models and detection accuracy (`+~4%` more detections than Triton thanks to no redundant NMS).
**How**: ONNX everywhere, NCHW layout, NMS-in-graph, single-binary distribution.

**Cite**: `docs/master_plan.md § Phase 1, Phase 2`; benchmark headline `docs/benchmarks.md § 8.1` (libsparrow_engine 43.86 ms/img median vs PW PyTorch 24.76 ms — note: PW has the cold-start advantage; sparrow-engine is 1.96× faster than PW's FP16 on Phase 3.8 numbers per `docs/master_plan.md`).

---

### 1.2 Locked invariants — never violated by user code

The following constraints are baked into the engine. If you onboard a new model, it must satisfy all of them.

| # | Invariant | What happens if violated |
|---|---|---|
| 1 | ONNX only (vision + audio). | Manifest load fails. |
| 2 | NCHW layout (Batch × Channels × Height × Width). | ORT CUDA EP can crash; sparrow-engine rejects at load. |
| 3 | NMS lives in the ONNX graph, not in sparrow-engine (for detectors). | Sparrow Engine refuses non-conforming detectors. |
| 4 | Normalized bbox `[0,1]` at every public boundary. | Sparrow expects normalized; raw pixels would break consumers. |
| 5 | TOML manifests, not YAML. | `serde_yaml` is deprecated; sparrow-engine only parses TOML. |
| 6 | `Engine` is a singleton (process-global). | Second `Engine::new()` returns error. Python multiprocessing must use `spawn`, not `fork`. |
| 7 | sparrow-engine owns preprocessing + postprocessing. | Eliminates the old Sparrow Local vs Web divergence. |

**Cite**: `README.md:66-75`, `docs/master_plan.md § Locked-in design decisions`.

---

## 2. Installation

### Section overview

```
                       installer/sparrow-engine-install.{sh,ps1}             
                                    │                                        
                  ┌─────────────────┴─────────────────┐                      
                  │           Layer 1 probe           │                      
                  │  nvidia-smi · libcuda.so.1 ·      │                      
                  │  WMI Win32_VideoController        │                      
                  └─────────────────┬─────────────────┘                      
                                    │ found NVIDIA?                          
                           yes ─────┴───── no                                
                            │              │                                 
                            v              v                                 
                      Layer 2 probe     CPU flavor                           
                      (cuDNN ≥9.10)        │                                 
                            │              │                                 
                       pass │ fail         │                                 
                            │   └─exit 11──┘                                 
                            v                                                
                       GPU flavor                                            
                            │                                                
       ┌────────────────────┼─────────────────────────┐                      
       │                    │                         │                      
       v                    v                         v                      
   CLI tarball         pip wheel                Docker image                 
   ~/.sparrow-engine/bin    active Python env       sparrow-engine:cpu / :gpu
```

**Why**: one wrapper hides the GPU-detection complexity. The user runs one command and gets the right build.
**What**: a layered probe + downloader that installs into `~/.sparrow-engine/` (Linux/macOS) or `%USERPROFILE%\.sparrow-engine\` (Windows).
**How**: layer-1 detects NVIDIA hardware; layer-2 verifies cuDNN quality; the wrapper picks `cpu` or `gpu` flavor and fetches the matching artifact.

**Cite**: `installer/sparrow-engine-install.{sh,ps1}` + `installer/probe.{sh,ps1}` + `installer/probe_gpu_quality.{sh,ps1}`.

---

### 2.1 Quickstart per platform

```
┌────────────────────┬─────────────────────────────────────────────────────┐                                            
│ Linux x86_64       │ bash installer/sparrow-engine-install.sh            │                                            
│ macOS arm64/x86_64 │ bash installer/sparrow-engine-install.sh (CPU only) │                                            
│ Windows x86_64     │ installer\sparrow-engine-install.ps1                │                                            
└────────────────────┴─────────────────────────────────────────────────────┘                                            
```

**Why**: same script, same flags, different shell.
**What**: from a clone of the repo, run the wrapper with no flags; it auto-picks flavor.
**How**: the wrapper writes binaries to `~/.sparrow-engine/bin/` and (if Python is active) installs the matching wheel into that environment.

**Piped one-liner** (as of v0.1.13+; works on macOS / Linux / Windows):

```
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/microsoft/SPARROW-Engine/refs/tags/v0.1.34/installer/sparrow-engine-install.sh | bash

# Windows
iwr -useb https://raw.githubusercontent.com/microsoft/SPARROW-Engine/refs/tags/v0.1.34/installer/sparrow-engine-install.ps1 | iex
```

Under the stdin-pipe form the wrapper detects that `$0` is the shell name and skips the on-disk lookup; it fetches `probe.sh` + `probe_gpu_quality.sh` from the matching `refs/tags/v<ver>/installer/` raw URL into `${XDG_CACHE_HOME:-~/.cache}/sparrow-engine/v<ver>/` (Linux/macOS) or `%LOCALAPPDATA%\sparrow-engine\cache\v<ver>\` (Windows) on first invocation. Override the helper URL via `SPARROW_ENGINE_HELPER_BASE` for internal mirrors (must be `https://` unless `SPARROW_ENGINE_ALLOW_INSECURE_BASE=1`).

---

### 2.2 Flags you'll use

| Flag | Purpose |
|------|---------|
| `--flavor cpu` / `--flavor gpu` | Skip the probe and force a flavor. |
| `--docker` | Install the HTTP-server image (`sparrow-engine:cpu` or `:gpu`) instead of CLI + wheel. |
| `--cli` | Install only the CLI binary (skip the Python wheel). |
| `--pip` | Install only the wheel (skip the CLI). |
| `--reprobe` | Uninstall the current flavor and re-detect. Use after a driver upgrade. |
| `--force-rc-overwrite` | Let the wrapper rewrite your shell rc-file block even if you edited it manually. |

---

### 2.3 What lands on disk

```
~/.sparrow-engine/                                            
├── bin/                                                      
│   ├── spe                    (or spe-gpu on the GPU flavor) 
│   └── (symlink helpers, ort-env.sh)                         
├── lib/              (any extra .so files the wrapper places)
└── current_flavor    (one line: "cpu" or "gpu")              

~/.bashrc / ~/.zshrc:                                         
  # >>> sparrow_engine >>>                                    
  export PATH="$HOME/.sparrow-engine/bin:$PATH"               
  # <<< sparrow_engine <<<                                    
```

**Why**: predictable footprint so uninstall is one `rm -rf ~/.sparrow-engine` and one rc-file block delete.
**What**: a single directory + a single rc-file fenced block. No system-wide files.
**How**: tarball extraction + optional pip install + optional Docker image pull.

**Plain words**: rc-file = the shell startup file (`~/.bashrc`, `~/.zshrc`, or PowerShell profile) that runs when you open a new terminal.

> **Note — calling the CLI binary by full path**
>
> The release tarballs ship as `<install-prefix>/bin/spe` (or `spe-gpu`) with the matching `lib/libonnxruntime.so.X.Y.Z` next to them. The `spe` binary discovers this `lib/` directory at startup via `ort_resolver::init_ort_env()` (relative to `current_exe()`), so calling it by full path (e.g. `~/.sparrow-engine/bin/spe detect …`) works without any `LD_LIBRARY_PATH` shell setup. The legacy `ort-env.sh` wrapper is dev-only — production users do not need to source anything. **Caveat**: if you copy `bin/spe` somewhere ELSE without also copying the sibling `lib/` directory, the resolver falls through silently and ORT cannot dlopen; set `ORT_DYLIB_PATH=/abs/path/to/libonnxruntime.so.X.Y.Z` to point at any libonnxruntime install of your choice.

---

### 2.4 The 5 install paths

| Path | Best for | Command |
|------|----------|---------|
| **Homebrew tap** | End users on macOS arm64 + brew-Linux x86_64; zero setup | `brew tap microsoft/sparrow-engine && brew install sparrow-engine` (CPU) or `brew install sparrow-engine-gpu` (Linux + NVIDIA only — auto-discovers cuDNN / nvJPEG; see §2.5) |
| Clean-room from-source build | Developers; reproducibility | `cd sparrow-engine && ./scripts/build_all_flavors.sh` (workspace root) |
| GitHub Releases binary | End users; production | `bash installer/sparrow-engine-install.sh --cli` |
| pip install Python wheel | Notebook + script users (Python API only — no `spe` CLI binary; use the Homebrew, installer, or tarball rows above for the CLI) | `pip install sparrow-engine` (CPU) or `pip install sparrow-engine-gpu` |
| Docker image | Server deployments | `docker pull zhongqimiao/sparrow-engine-server:latest` (CPU, ~61 MB compressed) or `docker pull zhongqimiao/sparrow-engine-server-gpu:latest` (GPU, ~2.2 GB compressed, requires NVIDIA Container Toolkit) — published on Docker Hub on every prod tag. Versioned tags `:vX.Y.Z` also available. See §2.8 for the full flow. |

**Cite**: `sparrow-engine/scripts/build_all_flavors.sh`; `installer/homebrew/{sparrow-engine,sparrow-engine-gpu}.rb` + `installer/homebrew/README.md` (Homebrew tap source-of-truth).

---

### 2.5 GPU install (`sparrow-engine-gpu`)

The `sparrow-engine-gpu` wheel requires CUDA 12 nvjpeg at runtime. Use one of these install paths.

#### Option A — System CUDA 12 toolkit (preferred for servers)

```bash
sudo apt install nvidia-cuda-toolkit  # Debian/Ubuntu, brings libnvjpeg-12-*
pip install sparrow-engine-gpu
```

Use this path when the host already manages NVIDIA drivers and CUDA packages at the system level.

#### Option B — Python sidecar wheels (no root, no system CUDA)

```bash
pip install sparrow-engine-gpu nvidia-nvjpeg-cu12 nvidia-cuda-runtime-cu12
```

`import sparrow_engine` auto-preloads `libnvjpeg.so.12` from the sidecar wheel with `ctypes.CDLL(..., RTLD_GLOBAL)`. The `sparrow-engine-gpu` wheel does not bundle `libnvjpeg.so.12`.

For the standalone CLI binary `spe-gpu`, the Python preload does not run. The release tarball bundles `libonnxruntime.so.X.Y.Z` + the CUDA provider sidecars under `lib/` (auto-resolved by `ort_resolver`), but does NOT bundle `libnvjpeg.so.12` (host responsibility). Point the dynamic linker at the sidecar library directory before invoking the CLI:

```bash
NVJPEG_DIR=$(python -c "from importlib.resources import files; print(files('nvidia.nvjpeg') / 'lib')")
export LD_LIBRARY_PATH="$NVJPEG_DIR:${LD_LIBRARY_PATH:-}"
spe-gpu --help
```

#### Option C — Manual override

```bash
export SPARROW_ENGINE_NVJPEG_LIBRARY_PATH=/abs/path/to/libnvjpeg.so.12
python -c "import sparrow_engine; sparrow_engine.Engine(...)"
```

`SPARROW_ENGINE_NVJPEG_LIBRARY_PATH` is the nvjpeg loader override. When set, Sparrow Engine tries exactly that path first; use it for non-standard CUDA layouts or CI negative tests.

#### nvjpeg error messages

| Error text | Meaning | Fix |
|---|---|---|
| `RuntimeError: libnvjpeg.so.12 could not be loaded: <dlerror>. ...` | `LibraryNotFound`: CUDA 12 nvjpeg was not found through the sidecar, SONAME lookup, or known CUDA paths. | Install `nvidia-nvjpeg-cu12`, install a system CUDA 12 package such as `libnvjpeg-12-*`, or set `SPARROW_ENGINE_NVJPEG_LIBRARY_PATH=/abs/path/to/libnvjpeg.so.12`. |
| `RuntimeError: libnvjpeg major version <N> found; sparrow-engine-gpu requires CUDA 12.` | `IncompatibleMajor`: a CUDA 11/13 nvjpeg library was found. | Install CUDA 12 nvjpeg and remove or override the wrong-major library. |
| `RuntimeError: libnvjpeg loaded but missing symbol '<name>'; CUDA installation appears corrupt or pre-CUDA-12.0.` | `SymbolMissing`: `dlopen` succeeded, but a required nvjpeg symbol was absent. | Reinstall the CUDA 12 nvjpeg package or the `nvidia-nvjpeg-cu12` sidecar wheel. |

#### Optional — JPEG 2000 and TIFF

JPEG 2000 (`.jp2` / `.j2k`) and TIFF images are decoded on the GPU by NVIDIA nvJPEG2000 and nvTIFF (each 0.8 or newer, for CUDA 12), recognised by their content. Both libraries are loaded on first use, so other formats work without them.

```bash
pip install nvidia-nvjpeg2k-cu12 nvidia-nvtiff-cu12
```

`import sparrow_engine` finds these pip packages. Otherwise (for example with `spe-gpu`), set `SPARROW_ENGINE_NVJPEG2K_LIBRARY_PATH` / `SPARROW_ENGINE_NVTIFF_LIBRARY_PATH` to the libraries' absolute paths; when unset, they are loaded by name (`libnvjpeg2k.so.0` / `libnvtiff.so.0`, on Windows `nvjpeg2k_0.dll` / `nvtiff_0.dll`) from the system library search path.

Limits:

- There is no CPU decoder for these formats. They fail wherever the engine decodes on the CPU: with `SPARROW_ENGINE_GPU_FORCE_CPU_DECODE=1`, in detect-then-classify pipelines, and with models that set `banner_crop`.
- JPEG 2000: every component must be unsigned 8-bit at full resolution.
- TIFF: only the first image is decoded, and the orientation tag is ignored. Deflate-compressed TIFF also needs NVIDIA nvCOMP, and JPEG-compressed TIFF needs nvJPEG. Bilevel (1-bit) TIFF is not supported.
- Directory and glob inputs pick up `.tif` / `.tiff` but not `.jp2` / `.j2k` files; pass JPEG 2000 files by name.

To check both decoders from a source checkout, install the two packages, set both variables, and run this in `sparrow-engine/`. It decodes the samples in `sparrow-engine-gpu/tests/fixtures/jpeg2000_tiff` and compares them with PNG references:

```bash
cargo test -p sparrow-engine-gpu --lib jpeg2000_and_tiff_samples -- --ignored
```

---

### 2.6 Exit codes you might see

| Code | Meaning |
|------|---------|
| 0 | Success |
| 2 | User aborted (Ctrl-C) |
| 3 | `--flavor gpu` requested on a host with no NVIDIA hardware |
| 4 | Network failure after retries |
| 5 | Python too old (< 3.11) |
| 6 | sha256 mismatch (transit corruption or tampering) |
| 8 | Required tool missing (curl, tar, docker, or pip) |
| 9 | Platform unsupported (e.g., GPU on macOS) |
| 11 | cuDNN < 9.10 — BLOCKING; see Gotchas §13.1 |
| 12 | Cross-flavor install attempted without `--reprobe` |

**Cite**: `installer/sparrow-engine-install.{sh,ps1}` (exit-code definitions).

---

### 2.7 Air-gapped install

```
ONLINE machine:                        OFFLINE machine:                                                                 
┌────────────────────────┐             ┌────────────────────────┐                                                       
│ Build / download       │             │ Receive tarball        │                                                       
│ sparrow-engine tarball │             │ + sha256               │                                                       
│ + sparrow_engine.dll   │   USB ─►    │                        │                                                       
│ + sha256               │             │ Verify + extract       │                                                       
│                        │             │ into ~/.sparrow-engine/│                                                       
└────────────────────────┘             └────────────────────────┘                                                       
```

**Why**: many camera-trap deployments are in field sites with no internet.
**What**: a documented manual path that copies a tarball or `docker save` archive onto the offline host.
**How**: download once from a connected machine; transfer via USB; point the wrapper at the local copy with a `file://` URL in `SPARROW_ENGINE_RELEASE_BASE`. Non-https bases are refused unless `SPARROW_ENGINE_ALLOW_INSECURE_BASE=1` is set. The archive is checked against the sha256 published on the GitHub release, never against a sidecar from the mirror itself; an offline host cannot reach GitHub, so pin the digest you copied from the release page with `SPARROW_ENGINE_SHA256`:

```bash
SPARROW_ENGINE_RELEASE_BASE=file:///media/usb/sparrow-engine \
SPARROW_ENGINE_ALLOW_INSECURE_BASE=1 \
SPARROW_ENGINE_SHA256=<64-hex digest from the release .sha256 file> \
  sh installer/sparrow-engine-install.sh --cli
```

**Cite**: `installer/sparrow-engine-install.{sh,ps1}` (`SPARROW_ENGINE_RELEASE_BASE`, `SPARROW_ENGINE_ALLOW_INSECURE_BASE`, `SPARROW_ENGINE_SHA256` handling).

---

### 2.8 Docker image deployment

Sparrow Engine ships as a self-contained HTTP server in two Docker flavors. Operators running a sparrow stack, or anyone who wants the engine on a remote server, typically use this path.

#### Image inventory

| Image | Compressed download | Loaded size | GPU |
|---|---|---|---|
| `sparrow-engine-server:sparrow-combined` | ~43 MB | ~170 MB | CPU only |
| `sparrow-engine-server-gpu:sparrow-combined` | ~1.5 GB | ~3.7 GB | CUDA 12 + cuDNN bundled; requires NVIDIA Container Toolkit on the host |

Both flavors expose the same axum HTTP API on port 8080 — **17 paths / 18 operations**: inference (`/v1/detect`, `/v1/detect/batch`, `/v1/embed`, `/v1/embed/batch`, `/v1/classify`, `/v1/pipeline`, `/v1/audio/detect`), management (`/v1/catalog`, `/v1/models`, `/v1/models/load`, `/v1/models/{id}`, `/v1/models/{id}/trt-warmup`, `/v1/pipelines`, `/v1/pipelines/load`, `/v1/pipelines/{id}`), and health (`/v1/health`, `/healthz`). The Phase 4 inference-log + drift hooks ride on the inference endpoints as `?store=` / `?halt_on_store_failure=` query params. See §7 for the full request / response schemas.

#### Option A — `docker pull` from Docker Hub (recommended)

Simplest path. No build toolchain, no clones, no separate downloader. Published on every prod tag via `release.yml`.

```bash
# CPU image (~61 MB compressed, ~170 MB extracted)
docker pull zhongqimiao/sparrow-engine-server:latest         # moving tag
docker pull zhongqimiao/sparrow-engine-server:v0.1.34        # version pin (recommended for prod)

# GPU image (~2.2 GB compressed, ~3.7 GB extracted; requires NVIDIA Container Toolkit on host)
docker pull zhongqimiao/sparrow-engine-server-gpu:latest
docker pull zhongqimiao/sparrow-engine-server-gpu:v0.1.34
```

Public repos (anonymous pull, no Docker Hub login required):

- https://hub.docker.com/r/zhongqimiao/sparrow-engine-server
- https://hub.docker.com/r/zhongqimiao/sparrow-engine-server-gpu

Heads-up: anonymous Docker Hub pulls are rate-limited (100 pulls / 6 hr / source IP). For CI behind shared NAT, run `docker login` with a free Docker Hub account to lift the limit to 200/6 hr.

#### Option B — offline via saved image archives (air-gapped)

No build toolchain and no internet on the target host. On a connected machine, pull the image (Option A) and export it to a tarball; transfer the tarball; load it on the offline host.

```bash
# On a connected host:
docker pull zhongqimiao/sparrow-engine-server:v0.1.34
docker save zhongqimiao/sparrow-engine-server:v0.1.34 | zstd -o sparrow-engine-server-v0.1.34.tar.zst

# Transfer the archive (USB, internal mirror, …), then on the offline host:
zstd -dc sparrow-engine-server-v0.1.34.tar.zst | docker load
```

Use the `sparrow-engine-server-gpu` image for the GPU flavor. See §2.7 for the full air-gapped flow (CLI + wheel + Docker together).

#### Option C — build from source

~10 min the first time; cached layers on subsequent builds. Always reflects the current source tree at HEAD. Recommended when you need fixes that post-date the latest published image.

```bash
git clone https://github.com/microsoft/SPARROW-Engine.git
cd SPARROW-Engine/sparrow-engine
docker build -f docker/Dockerfile.cpu -t sparrow-engine-server:sparrow-combined .
docker build -f docker/Dockerfile.gpu -t sparrow-engine-server-gpu:sparrow-combined .  # GPU only
```

The Dockerfiles are multi-stage:
- `Dockerfile.cpu`: builder stage = `rust:bookworm`; runtime stage = `debian:bookworm-slim` + bundled `libonnxruntime.so.1.25.1`. No CUDA dependencies. Outputs a 170 MB image.
- `Dockerfile.gpu`: builder stage = `rust:bookworm`; runtime stage = `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04` + bundled `libonnxruntime.so.1.25.1` + CUDA provider sidecars. Requires NVIDIA Container Toolkit at run time. Outputs a 3.7 GB image.

ORT version is centralized at `docker/.ort-version` (single source of truth; both Dockerfiles default `ARG ORT_VERSION` agrees with it; CI gate at `release.yml § Compare ORT_VERSION` enforces the 3-way agreement).

#### Run the server

After Option A, B, or C. The container expects models mounted read-only at `/models` (see [Model zoo](#model-zoo) for the download path).

```bash
# CPU — minimal
docker run -d --rm --name sparrow-engine -p 8080:8080 \
  -v $HOME/.sparrow-engine/models:/models:ro \
  -e SPARROW_ENGINE_DEVICE=cpu \
  sparrow-engine-server:sparrow-combined

# GPU — requires NVIDIA Container Toolkit installed on the host
docker run -d --rm --name sparrow-engine-gpu -p 8080:8080 --gpus all \
  -v $HOME/.sparrow-engine/models:/models:ro \
  -e SPARROW_ENGINE_DEVICE=cuda:0 \
  sparrow-engine-server-gpu:sparrow-combined

# Verify
curl -fsS http://localhost:8080/healthz                         # liveness → {"alive":true}
curl -fsS http://localhost:8080/v1/health | jq                  # readiness + catalog_size + version
curl -fsS -X POST -F "image=@test.jpg" "http://localhost:8080/v1/detect?model=MDV6-yolov10-e"
```

#### Or use the bundled `docker-compose.yml`

Includes Docker-Compose-best-practices defaults: resource limits (4 GB / 4 CPU for CPU, 8 GB / 4 CPU + GPU reservation for GPU), `init: true` for proper signal handling, `restart: unless-stopped`, `read_only: true` filesystem, `no-new-privileges: true`, JSON log rotation (50 MB × 5 files), 30s graceful stop.

```bash
cd SPARROW-Engine/sparrow-engine/docker
docker compose --profile cpu up -d                # CPU
docker compose --profile gpu up -d                # GPU (requires nvidia-container-toolkit)
docker compose --profile cpu logs -f              # tail logs
docker compose --profile cpu down                 # stop
```

The Compose file mounts `${SPARROW_ENGINE_MODEL_DIR:-./models}` read-only into the container. Set the env var to point at an absolute models path, or place the models under `sparrow-engine/docker/models/` before bringing the stack up. Both flavors share the same 8080 host port via `profiles:` so only one can run at a time per host.

#### Operator env vars

| Variable | Default | Notes |
|---|---|---|
| `SPARROW_ENGINE_DEVICE` | `cpu` / `cuda:0` | Image-dependent — CPU image uses `cpu`; GPU image uses `cuda:0`. Override for multi-GPU hosts. |
| `SPARROW_ENGINE_MODEL_DIR` | `/models` (inside container) | The Compose file maps the host directory to this path. |
| `SPARROW_ENGINE_LOG_FORMAT` | `pretty` (Compose) / `json` (raw `docker run`) | `json` for production log aggregation; `pretty` for dev. |
| `SPARROW_ENGINE_BIND_ADDR` | `0.0.0.0:8080` | Override for non-standard ports. |
| `SPARROW_ENGINE_LOG_LEVEL` | `info` | `debug` for boot-trace + per-request tracing. |

#### Cross-references
- Full HTTP API + request/response schemas: §7
- Server boot lifecycle + cold-start characteristics: §11
- Sparrow Studio Web stack consumes these images via digest pin: `sparrow/sparrow-engine/sparrow-engine.version` + `sparrow/scripts/sync_sparrow_engine.sh` in the companion repo

**Cite**: `sparrow-engine/docker/{Dockerfile.cpu,Dockerfile.gpu,docker-compose.yml,.ort-version}`; `.github/workflows/release.yml` (Docker Hub publish).

---

## 3. Hardware + system requirements

### Section overview

```
┌─────────────────────────────────────────────────────────────┐
│                       CPU flavor                            │
│  Any x86_64 / arm64 Linux · macOS · Windows                 │
│  No GPU needed; ORT runs on CPU EP                          │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                       GPU flavor                            │
│  NVIDIA driver  ≥ 550.x                                     │
│  CUDA runtime    12.6                                       │
│  cuDNN          ≥ 9.10  ← layer-2 probe blocks 9.8          │
│  ORT version     1.25.x (NOT 1.26+; see Gotchas §13.2)      │
└─────────────────────────────────────────────────────────────┘
```

**Why**: ORT's CUDA EP refuses to load without cuDNN, and cuDNN 9.8 has a bug on sm_89 that crashes SpeciesNet.
**What**: a minimum-supported stack documented per platform.
**How**: the layer-2 probe in `installer/probe_gpu_quality.sh` verifies cuDNN ≥ 9.10 before installing the GPU flavor; failure produces exit 11.

---

### 3.1 GPU prerequisites in detail

| Component | Minimum | Why this version |
|-----------|---------|------------------|
| NVIDIA driver | 550.x | Compatible with CUDA 12.6 runtime per NVIDIA's matrix. |
| CUDA runtime | 12.6 | What `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04` ships; matches ORT's build. |
| cuDNN | ≥ 9.10 | 9.8 hits "No valid engine configs for ConvFwd_" on SpeciesNet (sm_89 RTX 6000 Ada). Fixed in 9.10. |
| GPU memory | ~2 GB headroom | MegaDetector v6 fits in ~1.2 GB; pipeline (detect + classify) ~2 GB peak. |

**Cite**: `docs/lessons.md § cuDNN 9.8 has a Conv engine bug`; `installer/probe_gpu_quality.{sh,ps1}` (cuDNN ≥ 9.10 gate).

---

### 3.2 The `spe device` trap

```
spe device  →  prints "cuda:0"   ← compile-time check only
                    │                                     
                    │ does NOT verify:                    
                    │  • GPU hardware present             
                    │  • driver loaded                    
                    │  • cuDNN findable                   
                    │  • CUDA runtime accessible          
                    v                                     
              Real GPU check: run an inference and watch  
              `nvidia-smi --query-compute-apps=...`       
```

**Why**: `ort::ep::CUDA::is_available()` only checks "was ORT built with CUDA EP support" — not that the GPU works.
**What**: a known footgun. `spe device` saying `cuda:0` is necessary, not sufficient.
**How**: to verify GPU is actually being used, run inference and check `nvidia-smi` shows the sparrow-engine process consuming GPU memory.

**Cite**: `docs/lessons.md § "spe device" alone is NOT a GPU check` (MT-14).

---

### 3.3 OS support matrix

| OS | CPU flavor | GPU flavor |
|----|------------|------------|
| Linux x86_64 (Ubuntu 22.04+, 24.04 tested) | YES | YES |
| macOS arm64 (Apple Silicon) | YES | NO (no NVIDIA) |
| macOS x86_64 (Intel) | YES | NO (eGPU not auto-detected) |
| Windows x86_64 | YES | YES |
| Linux arm64 | NOT YET TESTED | NO |

---

## 4. Five ways to call sparrow-engine

### Section overview

```
                                  Same engine, same models, five surfaces                                               

        spe                   sparrow_engine         sparrow_engine_client  sparrow-engine-server libsparrow_engine.so  
        (CLI binary)          (Python pkg)           (HTTP SDK)             (HTTP API)            (C ABI DLL)           
        │                     │                      │                      │                     │                     
        v                     v                      v                      v                     v                     
        └─────────────────────┴──────────────────────┼──────────────────────┴─────────────────────┘                     
                                                     │                                                                  
                                                     v                                                                  
                                         ┌──────────────────────┐                                                       
                                         │    sparrow-engine    │                                                       
                                         │  sparrow-engine-cpu  │                                                       
                                         │          OR          │                                                       
                                         │  sparrow-engine-gpu  │                                                       
                                         └──────────────────────┘                                                       
```

**Why**: different consumers need different surfaces. A scientist wants the CLI; a notebook wants Python; Sparrow Web wants HTTP; Sparrow Local wants native DLL.
**What**: five surfaces sharing one engine.
**How**: each surface depends on either `sparrow-engine-cpu` or `sparrow-engine-gpu` via a Cargo feature flag (`--features cpu` or `--features gpu`, mutually exclusive, default = cpu).
**Examples**: [SPARROW Playground](https://github.com/microsoft/SPARROW-Playground) has runnable examples for the Python package (`notebooks/`), the CLI (`interfaces/cli/`), the HTTP server and its client (`notebooks/16_http_server.ipynb`), and the C library (`interfaces/c/`).

---

### 4.1 Functionality consistency rule

Both CLI and Python expose the **same** function set with the same conventions. If you can `detect` in Python, you can `detect` in the CLI with the same flags.

| Function | CLI | Python | HTTP | Native DLL |
|----------|-----|--------|------|------------|
| Detect | `spe detect` | `sparrow_engine.detect()` | `POST /v1/detect` | `sparrow_engine_detect()` |
| Classify | `spe classify` | `sparrow_engine.classify()` | `POST /v1/classify` | `sparrow_engine_classify()` |
| Detect audio | `spe detect-audio` | `sparrow_engine.detect_audio()` | `POST /v1/audio/detect` | `sparrow_engine_detect_audio()` |
| Detect audio events | `spe detect-audio-events` | `sparrow_engine.detect_audio_events()` | `POST /v1/audio/events` | `sparrow_engine_detect_audio_events()` |
| Pipeline | `spe pipeline` | `sparrow_engine.pipeline()` | `POST /v1/pipeline` | `sparrow_engine_run_pipeline()` |
| Embed | `spe embed` | `sparrow_engine.embed()` | `POST /v1/embed` | `sparrow_engine_embed()` |
| List models | `spe models list` | `sparrow_engine.list_models()` | `GET /v1/models` | `sparrow_engine_list_models()` |
| Model info | `spe models info <id>` | `sparrow_engine.model_info()` | (part of `/v1/models`) | `sparrow_engine_engine_model_info()` |
| Hash file | `spe hash` | `sparrow_engine.hash_file()` | (n/a) | `sparrow_engine_hash_file()` |
| Day/night | `spe day-night` | `sparrow_engine.day_night()` | (n/a) | `sparrow_engine_day_night()` |
| Verify model | `spe models verify` | `sparrow_engine.verify_model()` | (n/a) | `sparrow_engine_verify_model()` |
| Active device | `spe device` | `sparrow_engine.active_device()` | (n/a) | (n/a) |
| Initialize | `spe init` | `sparrow_engine.init()` | (server boots) | `sparrow_engine_engine_new()` |

**Cite**: `docs/master_plan.md § Phase 2.5`; `sparrow-engine/sparrow-engine-cli/src/main.rs:96-119`; `sparrow-engine/sparrow-engine-python/python/sparrow_engine/__init__.py:127-340`.

---

### 4.2 Device selection

```
                        Device::Auto  (default)                                                                         
                                   │                                                                                    
                    ┌──────────────┴──────────────┐                                                                     
                    │                             │                                                                     
                    v                             v                                                                     
                    CPU flavor                    GPU flavor                                                            
                    │                             │                                                                     
                    v                             v                                                                     
                    Cpu                           Cuda(0)                                                               
                    (always)                      (always)                                                              

   Device::Cpu        →   Cpu (both flavors)                                                                            
   Device::Cuda(N)    →   Cuda(N) on GPU flavor;                                                                        
                          warns + coerces to Cpu on CPU flavor                                                          
```

**Why**: post-MT-4.1-2, `Device::Auto` is **flavor-strict** — the CPU wheel never opportunistically grabs CUDA via runtime ORT, even if `LD_LIBRARY_PATH` exposes a GPU ORT.
**What**: each flavor has a fixed device set; cross-flavor requests are coerced with a `tracing::warn!` instead of failing.
**How**: sparrow-engine-cpu's `Device::Auto | Cpu` resolves to `Cpu`; `Device::Cuda(_)` gets silently coerced to `Cpu` with a warn-log. sparrow-engine-gpu's `Device::Auto | Cpu` coerces to `Cuda(0)`.

**Cite**: `docs/master_plan.md § Engine + safety invariants`, MT-4.1-2.

---

### 4.3 Future surfaces — R + Julia bindings (planned, not built yet)

```
            Today (5)                             Future (planned)                  
   ─────────────────────────────────         ─────────────────────────────────      
   CLI · Python · HTTP SDK · HTTP API        R bindings  (via `extendr` or          
   · Native DLL (C ABI)                       direct C ABI from R's                 
                                              `.Call` interface)                    
                                             Julia bindings (via `ccall` on         
                                              the existing libsparrow_engine cdylib)
```

**Why**: the camera-trap + ecology research community uses R and Julia heavily; sparrow-engine's C ABI is already the right substrate for both.
**What**: planned R + Julia consumers that wrap the existing 41 `sparrow_engine_*` exports. No new Sparrow Engine-side code expected — the cdylib + C header are the integration point.
**How (planned)**: both languages call the cdylib directly. R via `.Call` + a thin shim package; Julia via `ccall` (zero extra build artifacts beyond `libsparrow_engine.so` itself).

**Status**: NOT YET STARTED. No timeline. Tracked as user-directed future scope (review-round-1 comment 2026-05-19). When kicked off, file under `docs/master_plan.md § Future consumer surfaces`.

**Plain words**: "binding" = a small adapter package in the host language that translates the host's data types (R vectors, Julia arrays) to/from the C ABI sparrow-engine exposes.

---

**Status (revision 2, 2026-05-19)**: ADDRESSED — see new §4.3 "Future surfaces — R + Julia bindings (planned, not built yet)".

---

## 5. CLI — `sparrow-engine`

### Section overview

```
sparrow-engine [GLOBAL FLAGS] <COMMAND> [COMMAND FLAGS] [INPUT...]           

Global flags:                                                                
  --device {auto,cpu,cuda:N}    default: auto                                
  --model-dir <PATH>            default: SPARROW_ENGINE_MODEL_DIR or ~/.sparrow-engine/models
  --quiet                       suppress progress bars                       

Commands:                                                                    
  detect          Object detection on images                                 
  classify        Single-label classification on images                      
  embed           Image embeddings
  detect-audio    Sliding-window audio detection                             
  detect-audio-events  Localized time-frequency audio events
  pipeline        detect → classify on each crop                             
  models list     List loaded models                                         
  models info     Show info for one loaded model                             
  models verify   Verify ONNX SHA-256 against manifest                       
  device          Print the active device label                              
  init            Pre-load the engine (uses global flags)                    
  hash            SHA-256 of one file                                        
  day-night       Day/night classification (BT.709 brightness)               
```

**Why**: a CLI that mirrors the Python API one-for-one so scripts and notebooks stay consistent.
**What**: 11 commands; all batch-capable accept files, directories, or mixed; output goes to stdout (JSON / CSV) or per-file visualization.
**How**: clap-derived parser; engine is initialized lazily on first inference command.

**Plain words**: "lazy" = the engine doesn't actually load ORT or any model until you run a command that needs it. `spe --help` exits without touching the GPU.

---

### 5.1 `spe detect` — bounding-box detection

```
$ spe detect IMG1.jpg IMG2.jpg \                          
    --model MDV6-yolov10-e \
    --threshold 0.2 \                                     
    --export-format coco --export-output detections.json \
    --visualize --output-dir viz_out/ --show-labels       
```

**Why**: find boxes (animals, vehicles, people) in camera-trap images.
**What**: per-image list of `{bbox: {x_min,y_min,x_max,y_max} normalized [0,1], label, confidence}`; optional COCO/megadet/CSV export; optional bbox overlay.
**How**: sparrow-engine loads the manifest, runs ORT, parses the in-graph NMS output, returns normalized boxes.

| Flag | What |
|------|------|
| `--model <id>` | Optional. If omitted, resolve the engine's catalog/env default detector, else fall back to `MDV6-yolov10-e`. |
| `--threshold <f>` | Drop detections below this confidence. |
| `--max-detections <n>` | Cap per image. |
| `--print` | Stream JSON/CSV per file to stdout (default off). |
| `--format {json,csv}` | Format for `--print`. |
| `--recursive` | Recurse into input directories. |
| `--summary` | Print batch statistics (counts per class, etc.). |
| `--export-format {megadet,coco,csv}` | Consolidated batch export. |
| `--export-output <path>` | Where to write the export (else stdout). |
| `--visualize` | Render annotated images. |
| `--output-dir <dir>` | Where to write visualization (required with `--visualize`). |
| `--show-labels` | Render `"{label} {conf:.2}"` text above each box (default off). |
| `--root <dir>` | Folder to sort; use with `--sort-output` instead of positional inputs. |
| `--sort-output <dir>` | Copy each image to `<dir>/detected/<relative path>` (at least one detection at or above `--threshold`) or `<dir>/empty/<relative path>`. |

**Sorting a folder** (copies only; the input folder is never changed):

```
$ spe detect --root camera_card/ --sort-output sorted/ --recursive --threshold 0.2
```

| Rule | Behavior |
|---|---|
| Buckets | `detected/` when the image has at least one detection that passed `--threshold`; otherwise `empty/`. The relative folder structure under `--root` is kept. |
| Originals | Copied byte for byte; nothing under `--root` is moved, renamed or edited. |
| Existing files | Every destination is checked before the first copy. If any already exists the command fails, names that path, and copies nothing. Files are created with create-new semantics, so a file is never overwritten. |
| Destination inside the input | Allowed (`--root photos --sort-output photos/sorted`); the destination folder is skipped while scanning. `--sort-output` may not be `--root` itself or one of its parents. |
| Symlinks | Followed for reading like normal inputs; every write is checked to resolve inside `--sort-output`. |
| `--recursive` | Without it only the top level of `--root` is sorted. |
| Failed files | Images that fail to decode are skipped with a warning and not copied. |

There is no graphical sorter in Sparrow Engine. Users who prefer a graphical interface can review detections in Sparrow Studio.

**Cite**: `sparrow-engine/sparrow-engine-cli/src/main.rs` (`DetectArgs`, `SortPlan`); tests `sparrow-engine/sparrow-engine-cli/tests/test_detect_sort_output.rs`.

### 5.1.1 `spe detect-video` — video detection with MegaDetector video export

```
$ spe detect-video --model MDV6-yolov10-e --every-n 3 \
    --export-format megadet --export-output video_results.json clip1.mp4 clip2.avi
```

**Why**: Timelapse and other MegaDetector-compatible tools read one JSON file describing detections across video frames.
**What**: one `images` entry per video with `file` (the path as given), `frame_rate` (from the container), `frames_processed` (every sampled 0-based frame index, including frames with no detections), `max_detection_conf`, and `detections` in the same category/`bbox` (normalized `[x, y, width, height]`) format as image `megadet` export, plus `frame_number`. Categories are `1` animal, `2` person, `3` vehicle; `info.format_version` is `"1.5"`. Image `megadet` export is unchanged and has no video fields.
**How**: the `ffprobe` and `ffmpeg` programs (FFmpeg, must be on `PATH`) read the frame rate and decode frames to an in-memory pipe one frame at a time; frames are not written to disk. Paths are passed directly to the programs, never through a shell.

| Flag | What |
|------|------|
| `--model <id>` | Optional; same default as `spe detect`. |
| `--threshold <f>` / `--max-detections <n>` | Same as `spe detect`, per frame. |
| `--every-n <n>` | Run the model on frames 0, n, 2n, … (default 1 = every frame). |
| `--export-format megadet` | The only video export format. |
| `--export-output <path>` | Where to write the JSON (else stdout). |

Any decode or inference error stops the command with a non-zero exit code.

**Cite**: `sparrow-engine/sparrow-engine-cli/src/main.rs` (`cmd_detect_video_with_engine`); `sparrow-engine/sparrow-engine-core/src/export.rs` (`to_megadet_video`); tests `sparrow-engine/sparrow-engine-cli/tests/test_detect_video_export.rs`.

---

### 5.2 `spe classify` — single-label classification

```
$ spe classify crops/*.jpg \ 
    --model SpeciesNet-Crop \
    --top-k 3 \              
    --print --format json    
```

**Why**: assign a species label to a pre-cropped image.
**What**: per-image list of top-k `{label, confidence}` pairs.
**How**: ORT softmax → top-k.

| Flag | What |
|------|------|
| `--model <id>` | Required (no default classifier). |
| `--top-k <n>` | How many predictions per image. |
| `--print / --format / --recursive / --visualize / --output-dir / --show-labels` | Same semantics as `detect`. |

---

### 5.3 `spe detect-audio` — audio detection and frame ensembles

```
$ spe detect-audio recordings/*.wav \
    --model md-audiobirds-v1 \       
    --threshold 0.9 \                
    --raw-segments                   
```

**Why**: detect birds (or other audio classes) in WAV recordings.
**What**: by default, **merged time ranges** `{start_time_s, end_time_s, max_confidence, class}`. Multi-label models merge each class independently, so secondary labels are not discarded. With `--raw-segments`, JSON includes every above-threshold class; multi-label CSV emits one row per segment/class pair.
**How**: sparrow-engine decodes WAV and runs either the engine mel front end, a
raw-audio ONNX graph, or a recording-level frame ensemble. Frame ensembles own
cached spectrogram preprocessing, per-member temporal phases, global frame
stitching, and optional auxiliary score-map merging.

| Flag | What |
|------|------|
| `--model <id>` | Audio model. Catalog includes `md-audiobirds-v1` (default binary bird detector), `perch-v2` (14795-class bird species classifier), `orca-detector-dclde2026-v5` (DCLDE 2026 Stage 1 orca screener), and `orca-ecotype-dclde2026-v1` (DCLDE 2026 Stage 2 ecotype classifier). Locally installed frame ensembles use the same flag. |
| `--threshold <f>` | Binary-detection or per-class multi-label threshold. Softmax classifiers ignore it. |
| `--raw-segments` | Emit pre-merge per-window rows. |
| `--visualize --output-dir <dir>` | Render spectrogram + confidence heatmap PNGs. |
| `--smooth` | Apply Gaussian blur to the heatmap visualization. |
| `--show-windows` | Add the per-window placement diagnostic band. |
| `--stride` / `--segment-duration` | Runtime overrides for ordinary sliding-window models. Recording-level frame ensembles reject them because member phases are fixed by `ensemble.toml`. |

**Cite**: `sparrow-engine/sparrow-engine-cli/src/main.rs:206-254`.

---

### 5.3.1 `spe detect-audio-events` — localized time-frequency events

```bash
$ spe detect-audio-events ultrasonic.wav \
    --model batdetect2-uk-v2 \
    --threshold 0.01 \
    --classification-threshold 0.1 \
    --max-events 200 \
    --print --format json
```

**Why**: some acoustic models localize calls on both the time and frequency
axes rather than assigning one score to a whole window.
**What**: events contain start/end/peak time in seconds, low/high/peak
frequency in hertz, detection confidence, and ranked class probabilities.
**How**: the engine slices complete source-rate clips first, resamples each
clip independently, runs the manifest-defined PCEN frontend and ONNX graph,
then applies deterministic peak suppression and top-k decoding.

| Flag | What |
|------|------|
| `--model <id>` | Optional only when the catalog contains a default audio-event model. |
| `--threshold <f>` | Override the event detection threshold. |
| `--classification-threshold <f>` | Override the per-class probability threshold. |
| `--max-events <n>` | Truncate the final recording-level event vector. |
| `--print --format {json,csv}` | Emit per-file results. |
| `--recursive` | Recurse into input directories. |

Incomplete final clips are omitted; `analyzed_duration_s` reports the duration
actually processed.

---

### 5.4 `spe pipeline` — detector → classifier

```
$ spe pipeline IMG.jpg \                            
    --detector MDV6-yolov10-e \
    --classifier SpeciesNet-Crop \
    --threshold 0.2 --top-k 3 \                     
    --export-format megadet --export-output out.json
```

**Why**: most camera-trap workflows are "find the animal, then identify the species".
**What**: per-image detections with an optional classification, the normalized
crop actually used, explicit per-crop failure details, and detector/classifier
artifact provenance.
**How**: sparrow-engine runs the detector, applies the classifier manifest's
optional `[crop]` convention, batches valid crops, then preserves one result
slot per detection.

**Adhoc form**: no separate pipeline manifest needed — pass `--detector` and `--classifier` IDs and sparrow-engine wires them at runtime.

**Named form**: `spe pipeline IMG.jpg --pipeline PIPELINE_ID`, where
`PIPELINE_ID` names an installed pipeline descriptor.
Named and ad-hoc forms read crop and batch behavior from the classifier
manifest, so their inference semantics are identical.

---

### 5.5 Model management subcommands

| Subcommand | Behavior |
|------------|----------|
| `spe models list` | List loaded ORT sessions. |
| `spe models info <id>` | Show one model's manifest fields. |
| `spe models verify [--write]` | Re-hash each model's ONNX and compare to manifest. `--write` updates the manifest if hash is stale. |

---

### 5.6 Utility commands

| Command | What it does |
|---------|--------------|
| `spe device` | Print `cpu` / `cuda:N` (compile-time only; not a real GPU check — see §3.2). |
| `spe init` | Initialize the engine without running inference (warms ORT for the next command). |
| `spe hash <file>` | SHA-256 of one file. |
| `spe day-night <image>` | Print `classification=<day\|night>` and `brightness=<mean brightness>` for one image. |

---

### 5.7 `spe-mobile` — the mobile-flavor CLI (separate binary, LiteRT backend)

`spe-mobile` is a **separate binary** for the third engine flavor, peer to `spe` (CPU) and
`spe-gpu` (GPU), built for ARM edge devices (Raspberry Pi; Android via the cdylib). It uses a
TensorFlow Lite / **LiteRT** backend instead of ONNX Runtime, and ships as a cross-compiled
`aarch64` cdylib (`libsparrow_engine.so`) plus the `spe-mobile` CLI. **No Python wheel** — mobile
consumers call the cdylib over native FFI (ctypes / JNI / Swift).

**Scope (generic, manifest-driven).** As of RP-25-FU-1 (2026-06-13), `spe-mobile` runs the **same
generic, manifest-driven engine** as the CPU/GPU flavors — `engine_new` → `load_pipeline_by_id` →
`run_pipeline` over an 18-symbol C FFI (`sparrow_engine_*`). The orca two-stage cascade
(DCLDE 2026 detector → ecotype) is shipped as a manifest-described `pipeline.toml` in the model
catalog, **not** hardcoded C. The model zoo distributes five TFLite model artifacts — one
MegaDetector image model and four Orca audio variants — plus the `orca-cascade` descriptor.
The validated mobile execution paths today are the Orca cascade and single-shot
`MDV6-yolov10-c-tflite` image detection (`yolo_e2e`). Mobile image classification remains
unavailable because no TFLite classifier is onboarded; `sparrow_engine_classify` returns a clear
unsupported error, and the implementation is tracked as **RP-42-FU-1**.

```
$ spe-mobile detect-audio \
    --model-dir /path/to/model_catalog \
    --pipeline orca-cascade \
    --threads 4 --labels SRKW,TKW,SAR,NRKW,OKW \
    recording.wav
```

**Why**: run the orca cascade on a low-power device (e.g. a 512 MB Pi Zero 2W buoy) with no ONNX
Runtime and no Python.
**What**: per-window + per-file results (text, or `--format json`) — detector probability, orca
gate, ecotype argmax + probabilities, and an abstention-aware file verdict.
**How**: loads BOTH `.tflite` models into one shared LiteRT runtime (4-thread XNNPACK), slides
3 s / 1.5 s windows over each WAV, computes one dB-mel per window in `sparrow-engine-core`, runs
the detector then (only when positive) the ecotype.

| Flag | What |
|------|------|
| `--model-dir <path>` | Model catalog dir (`{model_dir}/{id}/manifest.toml`, `ensemble.toml`, or `{pipeline}/pipeline.toml`). |
| `--pipeline <id>` | Pipeline id to load + run (default `orca-cascade`). |
| `--threads <N>` | LiteRT CPU threads (default 4; 0 = LiteRT default). |
| `--window-sec` / `--overlap-sec` | Sliding-window length / overlap (default: pipeline manifest values). |
| `--abstention <f>` | Ecotype abstention threshold; max prob below this → `Unassigned`. |
| `--labels a,b,…` | Optional ecotype label names (else class indices). |
| `--format text\|json` | Output format (default text). |

**Build + deploy**: cross-build with `cross build -p sparrow-engine-mobile --features cli --release
--target aarch64-unknown-linux-gnu` (use `--features ffi` for the cdylib). The cdylib finds its
`libLiteRt.so` via `RUNPATH=$ORIGIN`, so co-locate the two. Validated on a Raspberry Pi Zero 2W:
both fp16 models use ~282 MB resident memory (~297 MB observed peak), ≤ 2 s/segment with
4-thread XNNPACK.

**Plain words**: `spe-mobile` is not a `spe` subcommand — it's its own program for phones/Pis. The
engine itself is generic (the same manifest-driven API as CPU/GPU). The zoo includes five TFLite
model files. The mobile engine runs the Orca whale cascade and
`MDV6-yolov10-c-tflite` image detection today. Image classification remains unavailable until a
TFLite classifier is onboarded (RP-42-FU-1).

**Cite**: `sparrow-engine/sparrow-engine-mobile/src/{engine.rs,pipeline.rs,ffi.rs,bin/spe_mobile.rs}`.

---

## 6. Python package — `sparrow-engine`

### Section overview

```
                       pip install sparrow-engine            (CPU; depends on onnxruntime>=1.25.1,<1.26)    
                       pip install sparrow-engine-gpu        (GPU; depends on onnxruntime-gpu>=1.25.1,<1.26)

                       Both wheels:                                                                         
                                  import sparrow_engine                                                     
                                       │                                                                    
                                       v                                                                    
                       _sparrow_engine_core.cpython-3X.so       (PyO3 native module)                        
                                       │                                                                    
                                       v                                                                    
                                sparrow-engine-cpu or sparrow-engine-gpu Rust crate                         
                                       │                                                                    
                                       v                                                                    
                                    ORT (CPU or CUDA EP)                                                    
```

**Why**: scientists work in notebooks. A Python wheel removes the install friction of the CLI.
**What**: a single `import sparrow_engine` exposing the functions in §6.1, plus IDE-ready type stubs (`_core.pyi`).
**How**: PyO3 0.29 builds the Rust → Python bridge; the GIL is released during inference (`py.allow_threads`).

**Plain words**: "GIL" (Global Interpreter Lock) is the Python rule that only one thread can run Python bytecode at a time. Releasing it during inference means other threads keep working.

**Examples**: [SPARROW Playground](https://github.com/microsoft/SPARROW-Playground) has notebooks for each function below (quickstart, model zoo, detection, classification, audio, embeddings, export, video and webcam) and small scripts you can copy into your own code.

---

### 6.1 Public functions

| Function | Returns |
|----------|---------|
| `init(device="auto", model_dir=None)` | `None`; explicitly initializes the engine (optional — auto-inits on first call). |
| `detect(input, model=None, threshold=None, max_detections=None, recursive=False, progress_callback=None)` | `list[DetectResult]`. `model` optional (CLI-aligned default `MDV6-yolov10-e`). |
| `classify(input, model, top_k=5, recursive=False, progress_callback=None)` | `list[ClassifyResult]`. `model` **required**. |
| `detect_audio(input, model=None, threshold=None, recursive=False, stride_s=None, segment_duration_s=None, progress_callback=None)` | `list[AudioResult]`. `model` optional (CLI-aligned default `md-audiobirds-v1`). |
| `pipeline(input, detector=None, classifier=None, threshold=None, top_k=5, recursive=False, progress_callback=None, *, pipeline_id=None)` | `list[PipelineResult]`. Supply `pipeline_id` or both `detector` + `classifier`. |
| `detect_video(path, model=None, *, classifier=None, pipeline_id=None, threshold=None, max_detections=None, top_k=5, every_n=None, fps=None, max_frames=None, batch_size=16, keep_frames=False)` | `list[FrameResult]` — one per sampled frame (§6.8). Needs the `[video]` extra. |
| `iter_video(path, model=None, **same_kwargs)` | `Iterator[FrameResult]` — streaming form of `detect_video` (§6.8). |
| `detect_webcam(source=0, model=None, *, classifier=None, pipeline_id=None, threshold=None, max_detections=None, top_k=5, every_n=1, max_frames=None, keep_frames=True)` | `Iterator[FrameResult]` from a camera index or stream URL (§6.8). |
| `draw_detections(frame, result, *, show_labels=True, color=(0, 255, 0), thickness=2)` | `np.ndarray` — copy of a BGR frame with boxes drawn (§6.8). |
| `export_video(videos, output=None, model_id=None)` | `str` — MegaDetector video JSON for `[(path, list[FrameResult]), ...]`; also written to `output` when set (§6.8). `model_id` required. |
| `embed(input, model, *, recursive=False, progress_callback=None)` | `np.ndarray` (`[dim]` single / `[N, dim]` many, float32; fails closed). `model` **required**. |
| `embed_with_meta(input, model, *, recursive=False, progress_callback=None)` | `EmbedResult` or `list[EmbedResult]` (keeps identity metadata). |
| `embed_aligned(input, model, *, recursive=False, progress_callback=None)` | `list[Optional[np.ndarray]]` — one slot per input, `None` per failed file. |
| `embed_aligned_with_meta(input, model, *, recursive=False, progress_callback=None)` | `list[Optional[EmbedResult]]` — identity-preserving aligned variant. |
| `list_models()` | `list[ModelInfo]` |
| `list_models_extended()` | `list[ModelInfo]` (with encoder metadata when present) |
| `model_info(model_id)` | `ModelInfo` |
| `active_device()` | `str` (`"cpu"`, `"cuda:0"`, …) |
| `hash_file(path)` | `str` (lowercase hex SHA-256) |
| `day_night(path)` | `dict`: `{"classification": "day"\|"night", "mean_brightness": float}` |
| `verify_model(model_id, model_dir=None)` | `dict` with `"status"` (`"ok"`, `"no_checksum"`, `"size_mismatch"`, `"checksum_mismatch"`) |
| `summarize(results)` | `dict` of detection statistics |
| `visualize(items, output_dir=None, show_labels=False)` | `list[bytes]` (encoded image bytes; also writes to `output_dir` if set). Items are results or `(path, result)` pairs |
| `visualize_audio(items, output_dir=None, smooth=False, show_windows=False, show_ranges=True)` | `list[list[bytes]]` (per input → per-layer PNG bytes; also writes if `output_dir` set) |
| `export(items, format, output=None, model_id=None)` | `str` (formatted content; also writes to `output` if set; `model_id` required for `megadet`). Items are results or `(path, result)` pairs |
| `zoo_models(*, catalog=None, record=None)` | `list[ZooModel]` — the Sparrow Model Zoo catalog (§6.7). Needs network unless `catalog` is a local file. |
| `download_models(models=None, *, dest=None, all_models=False, force=False, verify=True, catalog=None, record=None, quiet=False)` | `list[Path]` — installed model directories (§6.7). |
| `download_model(model, **kwargs)` | `Path` — one installed model directory (§6.7). |

Plus one public attribute: `sparrow_engine.__version__` (`str`) — the installed wheel's version, single-sourced from PyPI metadata via `importlib.metadata.version(...)`. Resolves the GPU distribution name first, then the CPU name, then falls back to `"unknown"` on a broken install. Lets a tester confirm the wheel they just installed without grepping `pip show`.

**Cite**: `sparrow-engine/sparrow-engine-python/python/sparrow_engine/__init__.py` (`__all__` + per-function defs); `_core.pyi` (types); `__version__` resolver via `importlib.metadata`.

---

### 6.2 Inputs — flexible at every call

`detect`, `classify`, `embed`, `detect_audio`, and `pipeline` accept any of:

```
Path-like               → sparrow_engine.detect("img.jpg", ...)           
List of path-likes      → sparrow_engine.detect(["a.jpg", "b.jpg"], ...)  
Directory               → sparrow_engine.detect("/photos/", ...)          
List of directories     → sparrow_engine.detect(["/A/", "/B/"], ...)      
Mixed                   → sparrow_engine.detect(["img.jpg", "/dir/"], ...)
```

**Why**: lets you script the same way you'd hand someone a folder.
**What**: a single input parameter that handles single files, lists, and folders.
**How**: `_resolve_inputs()` walks any directory entries; non-image / non-audio files are skipped silently.

---

### 6.3 Progress callback

```python
def on_progress(index: int, total: int, filename: str) -> None:
    print(f"[{index}/{total}] {filename}")                      

sparrow_engine.detect("/photos/", progress_callback=on_progress)
```

**Why**: notebook UIs need a hook to draw progress bars; the CLI uses indicatif, Python needs its own.
**What**: optional kwarg on the batch inference functions (`detect`, `classify`, the `embed` family, `detect_audio`, `pipeline`).
**How**: invoked once per input file after its inference attempt resolves, with `(index, total, filename)` — `index` is 0-based. Raising from the callback aborts the batch.

---

### 6.4 Two wheels, one import

| Wheel | onnxruntime dep | Device::Auto behavior |
|-------|-----------------|------------------------|
| `sparrow-engine` (CPU) | `onnxruntime>=1.25.1,<1.26` | Resolves to `cpu`. `cuda:N` coerces to `cpu` with `tracing::warn!`. |
| `sparrow-engine-gpu` (GPU) | `onnxruntime-gpu>=1.25.1,<1.26` | Resolves to `cuda:0`. `cpu` coerces to `cuda:0` with `tracing::warn!`. |

**Footgun**: never install both. `pip uninstall sparrow-engine` before `pip install sparrow-engine-gpu`.

**Plain words**: "wheel" = a Python package file with a `.whl` extension. The two wheels share an importable module name (`sparrow-engine`); only one can be installed in any environment.

---

### 6.5 Logging bridge

```python
import logging
logging.getLogger("sparrow_engine.python").setLevel(logging.DEBUG)
```

Sparrow Engine's Rust `tracing` events are bridged to the Python `logging` module via `pyo3-log`. The logger name is `sparrow_engine.python`. Set its level to see ORT initialization, model load events, and inference timings.

**Cite**: Phase 3.5 S6 (`docs/master_plan.md § Phase 3.5 Wave 2`); `sparrow-engine/sparrow-engine-python/src/lib.rs`.

### 6.6 Example — MegaDetector v6 on a folder of camera-trap images

End-to-end script: enumerate a folder, run MegaDetector v6, save annotated copies, and emit a CSV of detections.

```python
from pathlib import Path
import sparrow_engine

image_dir = Path("./trail_cam_2024")
out_dir = Path("./trail_cam_2024_out")
out_dir.mkdir(parents=True, exist_ok=True)

# Run detection. `detect()` accepts a directory (sorted; add `recursive=True`
# to walk subfolders), a glob, a file, or a list of paths (kept in list order).
# Files that fail to decode are skipped with a warning, so always use
# `r.path` to identify a result rather than its position.
results = sparrow_engine.detect(
    image_dir,
    model="MDV6-yolov10-e",
    threshold=0.20,
    max_detections=100,
)

# Each result carries its source path, so `visualize` and `export` take the
# results directly (`(path, result)` pairs are also accepted).
sparrow_engine.visualize(results, output_dir=out_dir, show_labels=True)

# Emit a flat CSV (one row per detection) suitable for spreadsheet review.
sparrow_engine.export(results, format="csv", output=out_dir / "detections.csv")

# Inspect a single result programmatically.
for r in results[:3]:
    print(f"{Path(r.path).name}: {len(r.detections)} dets, {r.processing_time_ms:.1f} ms")
    for d in r.detections:
        print(f"  {d.label} ({d.confidence:.2f}) bbox={d.bbox.x_min:.3f},"
              f"{d.bbox.y_min:.3f},{d.bbox.x_max:.3f},{d.bbox.y_max:.3f}")
```

**Knobs**

| Parameter | Default | Typical use |
|---|---|---|
| `model` | optional (default `MDV6-yolov10-e`) | Detector ID from the local registry; omit to use the CLI-aligned default. |
| `threshold` | `None` (manifest default = 0.20 for MDv6) | Raise to 0.30+ to cut false positives; lower to recall more borderline boxes. |
| `max_detections` | manifest default (300 for MDv6) | Hard cap per image after NMS. |
| `recursive` | `False` | Pass a directory + `True` to walk subfolders. |
| `format` | required | `export` accepts `"megadet"` (Microsoft AI for Earth JSON; requires `model_id=`), `"coco"`, or `"csv"`. No other values are valid. |

**Result shape**

`DetectResult` exposes `path`, `model_id`, `image_size`, `processing_time_ms`, and `detections: list[Detection]`. Each `Detection` carries `label: str`, `label_id: int`, `confidence: float`, and `bbox: BBox` with normalized `[0, 1]` `x_min/y_min/x_max/y_max`. Use `bbox.to_pixels(width, height)` for pixel coordinates. `path` is the source file as passed to the engine. `ClassifyResult`, `PipelineResult`, `AudioResult` and `AudioEventResult` carry the same field.

**First-run note**

If you have not run MDv6 before, download it once with `sparrow_engine.download_model("MDV6-yolov10-e")` (§6.7). Inference calls never download implicitly.

**Cite**: `sparrow-engine/sparrow-engine-python/python/sparrow_engine/__init__.py` (`detect`, `visualize`, `export`); `_core.pyi` (`DetectResult`); `sparrow-engine/sparrow-engine-python/src/lib.rs` (export format whitelist); `sparrow-engine/tools/examples/megadetector-v6.toml` (model + threshold defaults).

---

### 6.7 Model zoo downloads

```python
import sparrow_engine as spe

for m in spe.zoo_models():                     # the published catalog
    print(m.id, m.domain, m.task, m.license, m.downloadable, m.default)

spe.download_model("MDV6-yolov10-e")           # one model (old aliases also resolve)
spe.download_models(["MDV6-yolov10-c", "AI4G-Amazon-V2"])
spe.download_models()                          # default set: hosted desktop ONNX models
spe.download_models(all_models=True)           # every hosted runtime package
spe.list_models()                              # what is installed now
```

**Why**: notebooks and scripts need the model zoo without the bash downloader (`scripts/download_models.sh` needs bash ≥ 4, curl, unzip and md5sum, so it does not run on stock macOS or Windows).
**What**: a pure-Python port of `download_models.sh` (standard library only) with the same selection rules, on-disk layout and install stamp. Models land in `SPARROW_ENGINE_MODEL_DIR` or `~/.sparrow-engine/models`, the directory the engine reads by default; pass `dest=` to install elsewhere (and the same path to `init(model_dir=...)`).
**How**:

| Step | Behavior |
|---|---|
| Catalog | `catalog=` path, else `SPARROW_CATALOG`, else `catalog.toml` from the pinned Zenodo record (`sparrow_engine.zoo.ZENODO_RECORD`, overridable with `record=` or `ZENODO_RECORD`). The remote catalog is MD5-checked. |
| Selection | No ids: active, hosted, `format == "onnx"`, no precision `flavor`. `all_models=True`: every active hosted package. Explicit ids and old aliases are accepted. Unknown ids, candidates, and `link_only` / `pending_rights` entries raise `ZooError` (the message names the original source). |
| Integrity | Each ZIP is checked against the MD5 published by the Zenodo record API. A ZIP without a published MD5 is refused unless `verify=False`. |
| Re-runs | An installed model whose `.sparrow_zip_md5` stamp matches is skipped; a stale stamp triggers a re-download; an unstamped install is kept unless `force=True`. |
| Atomicity | Each ZIP is unpacked in a `.stage.*` directory and moved into place only on success, so a failure leaves no partial model directory. |

Progress goes to stderr; `quiet=True` silences it.

**Cite**: `sparrow-engine/sparrow-engine-python/python/sparrow_engine/zoo.py`; `sparrow-engine/scripts/download_models.sh`; `sparrow-engine/scripts/catalog.toml`; tests `sparrow-engine/sparrow-engine-python/tests/test_zoo.py`.

---

### 6.8 Video and webcam inference

```bash
pip install 'sparrow-engine[video]'    # adds opencv-python-headless
```

```python
import sparrow_engine as spe

# Video file: about 1 frame per second, MegaDetector only
for f in spe.detect_video("trail.mp4", "MDV6-yolov10-e", fps=1):
    print(f.index, f"{f.timestamp_s:.1f}s", [(d.label, d.confidence) for d in f.result.detections])

# Detector + classifier on every 10th frame (returns PipelineResult per frame)
frames = spe.detect_video("trail.mp4", classifier="AI4G-Amazon-V2", every_n=10)

# Webcam (device 0) or a stream URL such as "rtsp://..."; stop with break or max_frames
for f in spe.detect_webcam(0, every_n=5, max_frames=100):
    annotated = spe.draw_detections(f.frame, f.result)   # BGR ndarray, ready for display
```

**Why**: camera-trap video and live feeds are common inputs, and notebooks should not have to write their own frame-extraction loop.
**What**: thin wrappers over `detect` / `pipeline`. Each sampled frame becomes a `FrameResult(index, timestamp_s, result, frame)`; `result` is the same `DetectResult` or `PipelineResult` that an image would produce, with the same model defaults and thresholds. `result.path` is `"<source>#frame=<index>"` (for example `clip.mp4#frame=42`, or `camera:0#frame=42` for a webcam index); the temporary frame JPEG used for inference is already deleted. Credentials in a stream URL are removed from the label (`rtsp://user:pw@cam/s` becomes `rtsp://cam/s`). Because a frame path is not a file, `visualize()` cannot load it; draw on `FrameResult.frame` with `draw_detections` instead (use `keep_frames=True` for files).
**How**:

| Item | Behavior |
|---|---|
| Decoding | OpenCV `VideoCapture`, imported only when a video function is called. Without OpenCV the call raises `ImportError` naming the `[video]` extra. Any package providing `cv2` works. |
| Sampling | `every_n` keeps every n-th frame; `fps` keeps about that many frames per second of video (falls back to every frame if the container reports no frame rate); give at most one. `max_frames` caps the frames run through the model. |
| Batching | Video frames are written as JPEG (quality 95) to a private temporary directory and run `batch_size` at a time; files are deleted after each batch and the directory on exit. The webcam path runs one frame at a time for latency. |
| Timestamps | Video: frame index ÷ container frame rate. Camera: seconds since capture started. |
| Models | No `classifier` / `pipeline_id`: `detect(model=...)`. With `classifier`: `pipeline(detector=model or the default detector, classifier=...)`. With `pipeline_id`: the named pipeline, which sets its own detector, so `model` must be left unset. `max_detections` applies to detection only. These combinations raise `ValueError`. |
| Resources | Arguments are checked before the source is opened. The capture is released when the iterator finishes, raises, or is closed (`break` out of a `for` loop). |

The JPEG round trip adds a re-encode per frame; detection on decoded frames is equivalent in practice, but results can differ slightly from running the model on lossless extracted frames.

**Export for Timelapse**: `export_video` writes the MegaDetector video JSON described in §5.1.1 (`frame_rate` read from the file with OpenCV, `frames_processed` = the sampled `FrameResult.index` values, detections with `frame_number`, same categories and boxes as `export(..., "megadet")`):

```python
frames = spe.detect_video("trail.mp4", "MDV6-yolov10-e", every_n=3)
spe.export_video([("trail.mp4", frames)], output="trail.json", model_id="MDV6-yolov10-e")
```

**Cite**: `sparrow-engine/sparrow-engine-python/python/sparrow_engine/video.py`; `sparrow-engine/sparrow-engine-python/pyproject.toml` (`[project.optional-dependencies] video`); tests `sparrow-engine/sparrow-engine-python/tests/test_video.py`, `sparrow-engine/sparrow-engine-python/tests/test_video_export.py`.

---

## 7. HTTP API server — `sparrow-engine-server`

### Section overview

```
                 sparrow-engine-server (axum HTTP API — 17 paths / 18 operations)

  Inference (7)                    Management (8 paths / 9 ops)          Health (2)
  -------------                    ----------------------------          ----------
  POST /v1/detect                  GET    /v1/catalog        (open)      GET /v1/health
  POST /v1/detect/batch            GET    /v1/models                     GET /healthz
  POST /v1/embed                   POST   /v1/models/load
  POST /v1/embed/batch             DELETE /v1/models/{id}
  POST /v1/classify                POST   /v1/models/{id}/trt-warmup
  POST /v1/pipeline                GET    /v1/pipelines
  POST /v1/audio/detect            POST   /v1/pipelines
                                   POST   /v1/pipelines/load
                                   DELETE /v1/pipelines/{id}

  Per-request query params (Phase 4):  ?store=true / ?halt_on_store_failure=true
  All management routes except /v1/catalog require a bearer token when enforced (see 7.8).
```

**Why**: a network-callable surface for Sparrow Studio Web and any HTTP consumer.
**What**: 17-path / 18-operation REST API; JSON responses (inference requests are `multipart/form-data`), configurable through `SPARROW_ENGINE_*` env vars.
**How**: axum + tower-http; one ORT engine per process; an inference log sink + drift metrics fold in via Phase 4.

**Cite**: `sparrow-engine/sparrow-engine-server/src/router.rs`.

---

### 7.1 Configuration — `SPARROW_ENGINE_*` env vars

| Variable | Default | Purpose |
|----------|---------|---------|
| `SPARROW_ENGINE_BIND_ADDR` | `0.0.0.0:8080` | TCP listen address. |
| `SPARROW_ENGINE_MODEL_DIR` | `/models` | Directory scanned for manifests at boot. |
| `SPARROW_ENGINE_LOG_FORMAT` | `json` | `json` (Docker) or `pretty` (dev). |
| `SPARROW_ENGINE_LOG_LEVEL` | `info` | Standard tracing level. |
| `SPARROW_ENGINE_MAX_BODY_SIZE` | `100mb` | Per-request body limit. |
| `SPARROW_ENGINE_MAX_CONCURRENT_INFERENCE` | `32` | Tokio semaphore around inference. |
| `SPARROW_ENGINE_MAX_BATCH_SIZE` | `64` | `/v1/detect/batch` cap. |
| `SPARROW_ENGINE_REQUEST_TIMEOUT` | `120` (s) | Per-request timeout. |
| `SPARROW_ENGINE_DRAIN_TIMEOUT` | `10` (s) | Graceful-shutdown drain. |
| `SPARROW_ENGINE_DEVICE` | `auto` | `auto`/`cpu`/`cuda:N` (flavor-strict per §4.2). |
| `SPARROW_ENGINE_INTER_THREADS` / `SPARROW_ENGINE_INTRA_THREADS` | unset | ORT thread tuning. |
| `SPARROW_ENGINE_IDLE_UNLOAD_SEC` | `1800` (30 min) | Idle-reaper threshold; set to `0` to disable. |
| `SPARROW_ENGINE_IDLE_UNLOAD_KEEP_LAST_N` | `1` | Keep the N most-recently-used even if idle. |
| `SPARROW_ENGINE_PRELOAD` | unset | Comma-separated model IDs to eagerly load at boot. Unknown IDs fail boot. |
| `SPARROW_ENGINE_MANAGEMENT_TOKEN` | unset | Bearer token for `/v1/models*` + `/v1/pipelines*` (see §7.8). |
| `SPARROW_ENGINE_MANAGEMENT_AUTH` | `auto` | `auto` (enforce when a token is set, else fail closed off-loopback) or `disabled`. |

**Cite**: `sparrow-engine/sparrow-engine-server/src/config.rs`.

---

### 7.2 Phase 4.4 boot-time CLI

```
$ sparrow-engine-server --help        # exit 0, lists every SPARROW_ENGINE_* env var
$ sparrow-engine-server --version     # exit 0                                      
$ sparrow-engine-server healthcheck   # Docker HEALTHCHECK probe                    
$ sparrow-engine-server               # serve (no positional args)                  
$ sparrow-engine-server --unknown     # exit 2, clap error message                  
```

**Why**: `--help` and `--version` used to be silently ignored (the server booted ORT before checking argv). Phase 4.4 fixes that.
**What**: clap parses argv BEFORE the tokio runtime, ORT engine, or TCP bind exist. `EADDRINUSE` now logs cleanly and exits 1 instead of panicking with a stack trace.
**How**: `sparrow-engine/sparrow-engine-server/src/cli.rs` (new module); `main.rs` switched from `#[tokio::main]` to sync `fn main()`.

**Cite**: `docs/master_plan.md § Phase 4.4`.

---

### 7.3 Inference endpoints (8)

All inference requests are `multipart/form-data` (there is no JSON-body / base64
path). All responses are JSON. Every endpoint also accepts the Phase 4
`?store=` / `?halt_on_store_failure=` query params (§7.4).

| Endpoint | Query params | Multipart field(s) | Response |
|----------|--------------|--------------------|----------|
| `POST /v1/detect` | `model` (req), `threshold`, `max_detections` | `image` | `DetectResponse` |
| `POST /v1/detect/batch` | `model` (req), `threshold`, `max_detections`, `batch_size` | `images` (repeated) | `BatchDetectResponse` |
| `POST /v1/embed` | `model` (req) | `image` | `EmbedResponse` |
| `POST /v1/embed/batch` | `model` (req) | `images` (repeated) | `EmbedBatchResponse` |
| `POST /v1/classify` | `model` (req), `top_k` | `image` | `ClassifyResponse` |
| `POST /v1/pipeline` | `pipeline` OR `detector`+`classifier` (req); `threshold`, `max_detections`, `top_k` | `image` | `PipelineResponse` |
| `POST /v1/audio/detect` | `model` (req), `threshold`, `segment_duration`, `stride` | `audio` | `AudioDetectResponse` |
| `POST /v1/audio/events` | `model` (req), `threshold`, `classification_threshold`, `max_events` | `audio` | `AudioEventDetectResponse` |

`POST /v1/pipeline` selects EITHER a named alias (`?pipeline=<id>`, registered
via `POST /v1/pipelines`) OR an ad-hoc pair (`?detector=<id>&classifier=<id>`) —
never both.

**Example — detection**

```bash
curl -X POST -F "image=@photo.jpg" \
  "http://localhost:8080/v1/detect?model=megadetector-v6&threshold=0.2"
```
```json
{
  "model_id": "megadetector-v6",
  "image_size": [1920, 1080],
  "processing_time_ms": 13.4,
  "detections": [
    {"label": "animal", "label_id": 0, "confidence": 0.97,
     "bbox": {"x_min": 0.31, "y_min": 0.42, "x_max": 0.58, "y_max": 0.79}}
  ]
}
```

`bbox` is an object with normalized `[0,1]` `x_min/y_min/x_max/y_max` (not an
`[x,y,w,h]` array). `POST /v1/detect/batch` wraps per-image results:
`{"model_id", "count", "processing_time_ms", "results": [{"index", "image_size", "detections": [...]}]}`.

**Example — classify**

```json
{
  "model_id": "SpeciesNet-Crop",
  "image_size": [640, 640],
  "processing_time_ms": 5.1,
  "classifications": [{"label": "deer", "label_id": 12, "confidence": 0.88}]
}
```

**Example — pipeline** (detect → classify; each detection carries an optional `classification`)

```json
{
  "pipeline_id": "adhoc:MDV6-yolov10-e+SpeciesNet-Crop",
  "image_size": [1920, 1080],
  "processing_time_ms": 21.7,
  "stage_provenance": {
    "detector": {"model_id": "MDV6-yolov10-e", "model_hash": "..."},
    "classifier": {"model_id": "SpeciesNet-Crop", "model_hash": "..."}
  },
  "detections": [
    {"label": "animal", "label_id": 0, "confidence": 0.96,
     "bbox": {"x_min": 0.31, "y_min": 0.42, "x_max": 0.58, "y_max": 0.79},
     "classification": {"label": "deer", "label_id": 12, "confidence": 0.81},
     "crop": {
       "bbox": {"x_min": 0.31, "y_min": 0.42, "x_max": 0.58, "y_max": 0.79},
       "width_px": 518, "height_px": 400,
       "coordinate_source": "normalized_bbox"
     }}
  ]
}
```

When a crop or classifier step fails, `classification` is `null` and the same
detection carries `failure: {stage, code, model_id?, message}`. The request
still succeeds unless image decode, detector inference, pipeline loading, or
shared model setup fails.

**Example — audio** (`classes` is present only for multi-class segments)

```json
{
  "model_id": "md-audiobirds-v1",
  "duration_s": 60.0,
  "sample_rate": 48000,
  "processing_time_ms": 8.5,
  "segments": [
    {"start_time_s": 3.0, "end_time_s": 6.0, "confidence": 0.93,
     "classes": [{"class_idx": 0, "label": "sparrow", "probability": 0.71}]}
  ]
}
```

**Example — embed** (identity metadata travels with the vector)

```json
{
  "embed_schema_version": "1.0",
  "model_id": "bioclip-2-v1",
  "embedding_version": "bioclip-2-space-1",
  "model_hash": "…",
  "embedding_dim": 768,
  "normalized": true,
  "metric": "cosine",
  "image_size": [224, 224],
  "processing_time_ms": 4.0,
  "embedding": [0.013, -0.041]
}
```

`POST /v1/embed/batch` returns the identity fields plus `"count"`,
`"processing_time_ms"`, and `"results": [{"index", "image_size", "processing_time_ms", "embedding"}]`.

**Cite**: `sparrow-engine/sparrow-engine-server/src/router.rs`; `sparrow-engine/sparrow-engine-server/src/response.rs` (response structs); `sparrow-engine/sparrow-engine-server/src/handlers/*.rs`.

---

### 7.4 Per-request log + drift query params (Phase 4)

```
POST /v1/detect?model=<id>&store=true&halt_on_store_failure=false                   
                                  │            │                                    
                                  │            └── if sink errs:                    
                                  │                  false → 200 + warn-log         
                                  │                  true  → 500 INTERNAL_ERROR     
                                  └── emit InferenceLogRecord (schema_version="1.0")
                                       AFTER successful inference                   
```

**Why**: sparrow-data (deferred sibling) will ingest these records; this is the pre-positioning hook.
**What**: two optional query params on every inference endpoint, both default false.
**How**: emit happens AFTER inference returns successfully; never on the error path. The default sink writes one JSON line per record to stderr; future sinks plug in via the `InferenceLogSink` trait.

**Cite**: `sparrow-engine/sparrow-engine-server/src/sink.rs`, `sparrow-engine/sparrow-engine-types/src/inference_log.rs`, `docs/design/phase4/schema.md`.

---

### 7.5 Phase 4.2 catalog + lazy-load endpoints

```
GET /v1/catalog            → all discovered models + pipelines + loaded state        
GET /v1/models             → only currently-loaded ORT sessions                      
POST /v1/models/load       → load by id (idempotent: get_or_load)                    
DELETE /v1/models/{id}     → unload one model
POST /v1/models/{id}/trt-warmup → kick a TensorRT warm-up (202 started / 200 already-ready)

GET /v1/pipelines          → list registered alias pipelines                         
POST /v1/pipelines         → create named alias — JSON body {id, detector, classifier, replace?, persist?}
POST /v1/pipelines/load    → load all component models of an existing alias          
DELETE /v1/pipelines/{id}  → remove an alias                                         
```

**Why**: Phase 4.2 made the server boot fast (no eager model load) and added alias management so consumers can register pipelines at runtime.
**What**: catalog discovery + lazy load + runtime alias CRUD.
**How**: discovery scans `SPARROW_ENGINE_MODEL_DIR/<id>/manifest.toml` and
`ensemble.toml` at boot; models load on first inference request (or on explicit
`POST /v1/models/load`); `SPARROW_ENGINE_PRELOAD=id1,id2` restores explicit
eager load.

**Cite**: `docs/master_plan.md § Phase 4.2`; `sparrow-engine/sparrow-engine-server/src/handlers/{catalog,models,pipelines_mgmt}.rs`.

---

### 7.6 Idle-reaper

```
loop every clamp(SPARROW_ENGINE_IDLE_UNLOAD_SEC, 1, 60) seconds:
  for each loaded model:                                        
    if last_used_age > SPARROW_ENGINE_IDLE_UNLOAD_SEC           
       and model not in MRU keep_last_N:                        
       Engine::unload_model_by_id(model)                        
       tracing::info!("unloaded: {model_id}")                   
```

**Why**: long-running servers with many models leak GPU memory if nothing unloads sessions; eager unload would thrash the cache; idle-with-keep-N is the middle ground.
**What**: a background tokio task that drops idle models, except the N most-recently-used.
**How**: `LoadedModel.last_used` (Arc<AtomicU64>) updates on every `get_model_handle`; the reaper compares against `SPARROW_ENGINE_IDLE_UNLOAD_SEC`.

**Default**: 30 min idle, keep 1 most-recently-used. Set `SPARROW_ENGINE_IDLE_UNLOAD_SEC=0` to disable.

**Cite**: `docs/changelog.md § 2026-05-15` (commit `1a92413`).

---

### 7.7 Health endpoints

| Endpoint | Returns |
|----------|---------|
| `GET /v1/health` | `{status, models_loaded, pipelines_loaded, catalog_size, version}`. `status` is `"ready"` when the discovered catalog is non-empty (`catalog_size > 0`) and `"no_models"` when it is empty. Lazy boot means models load on demand, so `ready` does **not** require a loaded model — `models_loaded` may be `0`. |
| `GET /healthz` | `{"alive": true}` — process liveness; passes even with an empty catalog. |

**Cite**: `sparrow-engine/sparrow-engine-server/src/handlers/health.rs`.

---

### 7.8 Management API authorization

The management routes (`/v1/models*`, `/v1/pipelines*`) can load/unload models
and create/delete pipeline aliases. `/v1/catalog` is read-only and stays **open**;
Sparrow Studio and its workers poll it without credentials.

| Variable | Effect |
|----------|--------|
| `SPARROW_ENGINE_MANAGEMENT_TOKEN` | Bearer token required on the management routes. Empty/unset = no token. |
| `SPARROW_ENGINE_MANAGEMENT_AUTH` | `auto` (default) or `disabled`. |

The effective policy resolves from the mode, the token, and the bind address:

| Mode | Token | Bind | Result |
|------|-------|------|--------|
| `auto` | set | any | Enforce — `Authorization: Bearer <token>` required (scheme case-insensitive). |
| `auto` | unset | loopback (`127.0.0.1` / `::1`) | Open — local-dev convenience. |
| `auto` | unset | non-loopback (`0.0.0.0`, a routable IP) | **Deny-all** — every management request gets `401`, failing closed so a deployment that forgot the token does not silently expose an open control plane. |
| `disabled` | — | — | Open — explicit opt-out for trusted networks. |

Because the container default bind is `0.0.0.0:8080`, a served deployment with no
token configured resolves to deny-all. Set `SPARROW_ENGINE_MANAGEMENT_TOKEN`, or
set `SPARROW_ENGINE_MANAGEMENT_AUTH=disabled` to accept an open control plane.

```bash
curl -X POST -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -d '{"model_id":"megadetector-v6"}' \
  http://localhost:8080/v1/models/load
```

**Cite**: `sparrow-engine/sparrow-engine-server/src/auth.rs`; `sparrow-engine/sparrow-engine-server/src/config.rs` (`resolve_management_auth`).

---

## 8. HTTP SDK — `sparrow-engine-client`

### Section overview

```
sparrow-engine-client (Python package — separate from sparrow-engine)                                                   
  ┌───────────────────────────────────────────────────────┐                                                             
  │ from sparrow_engine_client import SparrowEngineClient │                                                             
  │                                                       │                                                             
  │ c = SparrowEngineClient("http://server:8080")         │                                                             
  │ result = c.detect(open("img.jpg","rb"),               │                                                             
  │                   model="MDV6-yolov10-e")             │
  └───────────────────────────────────────────────────────┘                                                             
                              │                                                                                         
                              v                                                                                         
                    HTTP POST /v1/detect                                                                                
                              │                                                                                         
                              v                                                                                         
                    sparrow-engine-server                                                                               
```

**Why**: Sparrow Studio Web and other operators run sparrow-engine as a remote service. A Python SDK saves them writing HTTP clients.
**What**: a thin Python wrapper that mirrors sparrow-engine-server's endpoints.
**How**: ~385 LOC, 20 tests; uses `requests` under the hood.

**Plain words**: `sparrow-engine-client` ≠ `sparrow-engine` (PyO3). The two coexist by design — `sparrow-engine` is for local inference; `sparrow-engine-client` is for talking to a remote server.

**Cite**: `docs/master_plan.md § Phase 2`.

---

### 8.1 When to use which Python package

| You want to... | Package | Why |
|----------------|---------|-----|
| Run inference locally in a notebook | `sparrow-engine` (PyO3) | No server needed; lower latency. |
| Run against a remote sparrow-engine-server | `sparrow-engine-client` (HTTP) | No GPU needed locally; lets ops centralize inference. |
| Run inside Sparrow Studio Web | `sparrow-engine-client` | Sparrow's stack is HTTP-first. |
| Build a desktop GUI with embedded inference | `sparrow-engine` (PyO3) OR the C ABI cdylib | Pick based on Python vs .NET host. |

---

## 9. Native DLL — C ABI cdylib

### Section overview

```
                          libsparrow_engine.so / sparrow_engine.dll / libsparrow_engine.dylib          
                                          │                                                            
                                  41 exported symbols
                                  (all begin with `sparrow_engine_`)                                   
                                          │                                                            
        ┌─────────────────────────────────┼─────────────────────────────────┐                          
        v                                 v                                 v                          
   sparrow_engine.h (auto-generated by      NativeMethods.g.cs (auto-       Avalonia / .NET desktop app
   cbindgen, in repo)              generated by csbindgen)        uses `[DllImport("sparrow_engine")]` 
                                                                  to call the 41 exports
```

**Why**: Sparrow Studio Local is a cross-platform desktop app written in C# (Avalonia). It can't link Rust directly; it needs a stable C ABI.
**What**: a single shared library with a fixed 41-symbol surface, validated byte-identical across both flavors.
**How**: `sparrow-engine-cpu/Cargo.toml` and `sparrow-engine-gpu/Cargo.toml` both set `[lib] name = "sparrow_engine"`, producing `libsparrow_engine.so` (or `.dll`/`.dylib`). `cbindgen` emits the C header; `csbindgen` emits the C# P/Invoke file.

**Plain words**: "P/Invoke" = .NET's mechanism for calling native shared libraries. `[DllImport("sparrow_engine")]` tells .NET to load `sparrow_engine.dll` (Windows) or `libsparrow_engine.so` (Linux).

**Cite**: `docs/master_plan.md § Sparrow Studio Local Integration`; `sparrow-engine/sparrow-engine-cpu/src/ffi.rs`.

---

### 9.1 The 41 exported functions

| Category | Functions |
|----------|-----------|
| Engine lifecycle + diagnostics (4) | `sparrow_engine_engine_new`, `sparrow_engine_engine_free`, `sparrow_engine_version`, `sparrow_engine_last_error` |
| Model + pipeline management (7) | `sparrow_engine_load_model`, `sparrow_engine_load_model_by_id`, `sparrow_engine_unload_model`, `sparrow_engine_load_pipeline`, `sparrow_engine_load_pipeline_by_id`, `sparrow_engine_unload_pipeline`, `sparrow_engine_list_models` |
| Inference (11) | `sparrow_engine_detect`, `sparrow_engine_detect_raw`, `sparrow_engine_detect_batch`, `sparrow_engine_classify`, `sparrow_engine_embed`, `sparrow_engine_run_pipeline`, `sparrow_engine_run_pipeline_v2`, `sparrow_engine_detect_audio`, `sparrow_engine_detect_audio_v2`, `sparrow_engine_detect_audio_streaming`, `sparrow_engine_detect_audio_events` |
| Result deallocators (11) | `sparrow_engine_detections_free`, `sparrow_engine_classify_result_free`, `sparrow_engine_embedding_free`, `sparrow_engine_pipeline_result_free`, `sparrow_engine_pipeline_result_v2_free`, `sparrow_engine_audio_result_free`, `sparrow_engine_audio_result_v2_free`, `sparrow_engine_audio_event_result_free`, `sparrow_engine_hash_result_free`, `sparrow_engine_verify_result_free`, `sparrow_engine_free_string` |
| Utility + introspection (8) | `sparrow_engine_health`, `sparrow_engine_hash_file`, `sparrow_engine_day_night`, `sparrow_engine_image_brightness`, `sparrow_engine_verify_model`, `sparrow_engine_engine_verify_model`, `sparrow_engine_engine_model_info`, `sparrow_engine_engine_list_models_extended` |

Total: 41. Both `libsparrow_engine.so` flavors must export this exact set.

**Cite**: `sparrow-engine/sparrow-engine-cpu/src/ffi.rs`; G5 gate at `docs/review/phase3.8-phase-c/round_01/acceptance_gates.md`.

---

### 9.2 Memory ownership rules

```
Returns from sparrow-engine:                          You must call:                                    
  *mut SparrowEngine   (from engine_new)          ──► sparrow_engine_engine_free                        
  *mut SparrowEngineDetections                    ──► sparrow_engine_detections_free                    
  *mut SparrowEngineClassifyResult                ──► sparrow_engine_classify_result_free               
  *mut SparrowEnginePipelineResult                ──► sparrow_engine_pipeline_result_free               
  *mut SparrowEnginePipelineResultV2              ──► sparrow_engine_pipeline_result_v2_free
  *mut SparrowEngineAudioResult                   ──► sparrow_engine_audio_result_free                  
  *mut SparrowEngineAudioEventResult              ──► sparrow_engine_audio_event_result_free
  *mut c_char (strings)                           ──► sparrow_engine_free_string                        
  Verify result                                   ──► sparrow_engine_verify_result_free                 

Errors:                                                                                                 
  After ANY *_new / *_load / *_detect that returns NULL or non-zero error,                              
  call `sparrow_engine_last_error()`                → returns *const c_char (read-only, no free needed).
```

**Why**: Rust frees what it allocates; C# / C / C++ must hand pointers back to sparrow-engine to free.
**What**: a strict ownership model — every `*mut T` returned has a matching `*_free` function.
**How**: `Drop` is not exposed across FFI. Calling the wrong free function (or none) leaks or crashes.

**Plain words**: "ownership" = who is responsible for freeing memory. Across an FFI boundary, you must hand pointers back to the side that allocated them.

---

### 9.3 Opaque handle safety

```
SparrowEngine          = c_void   (opaque)                                                                              
SparrowEngineModel     = c_void   (opaque)                                                                              
SparrowEnginePipeline  = c_void   (opaque)                                                                              
```

**Why**: the C side never sees Rust's struct layout, so structs can evolve without an ABI break.
**What**: opaque types — you only ever hold `*mut SparrowEngine`, never an instance.
**How**: every function that touches an engine/model/pipeline takes the opaque pointer and Rust looks up the real object.

**ABI evolution**: when the surface changes, new functions get `_v2` suffix; old functions stay frozen. There are no "reserved" fields in any FFI struct.

**Cite**: `docs/master_plan.md § Engine + safety invariants`.

---

### 9.4 Both flavors export the same symbols

```
libsparrow_engine.so (CPU flavor):                        libsparrow_engine.so (GPU flavor):                            
  41 sparrow_engine_* symbols                               41 sparrow_engine_* symbols   ◄── byte-identical
  sparrow-engine-cpu/Cargo.toml:                            sparrow-engine-gpu/Cargo.toml:                              
    [lib] name = "sparrow_engine"                             [lib] name = "sparrow_engine"                             
  cdylib filename:                                          cdylib filename:                                            
    libsparrow_engine.so                                      libsparrow_engine.so                                      
```

**Why**: Sparrow Studio Local's `[DllImport("sparrow_engine")]` must resolve regardless of which flavor is installed.
**What**: the cdylib filename invariant + the 41-symbol invariant + the byte-identical-signature invariant (the implementation differs, but the symbol table is the same).
**How**: G5 acceptance gate diffs `nm -D` output between the two `libsparrow_engine.so` files; a mismatch fails the gate.

**Practical constraint**: never co-locate both flavors in the same `target/release/`. Per-flavor target dirs (`target-cpu/`, `target-gpu/`) are mandatory. Phase 3.8 Phase C's `scripts/build_all_flavors.sh` enforces this.

**Cite**: `docs/master_plan.md § Phase 3.8 Phase A C8 + Phase C Wave 4b`; G5 gate.

---

## 10. Models, catalogs, and TOML manifests

### Section overview

```
$MODEL_DIR/                       (SPARROW_ENGINE_MODEL_DIR)                           
├── MDV6-yolov10-e/
│   ├── manifest.toml             (canonical schema)                                   
│   ├── *.onnx                    (model file)                                         
│   ├── *_fp16.onnx               (optional FP16 file)                                 
│   └── *_labels.txt              (class names)                                        
├── SpeciesNet-Crop/
│   ├── manifest.toml                                                                  
│   ├── ...                                                                            
├── mdv6-speciesnet/
│   └── pipeline.toml             (named pipeline alias)                               
├── bird-frame-ensemble/
│   ├── ensemble.toml             (recording-level audio frame ensemble)
│   ├── *.onnx                    (member graphs)
│   ├── *-window.f32              (pinned frontend windows)
│   ├── *-filterbank.f32          (pinned frontend filterbanks)
│   └── labels.txt
└── ...                                                                                

Sparrow Engine discovers each directory whose name matches the descriptor's id.
Mismatch → directory skipped + tracing::warn.                                          
```

**Why**: Sparrow Engine is model-agnostic. Onboarding a new model = writing a manifest, not patching the engine.
**What**: a directory-per-model convention; one model or ensemble TOML per
model; optional pipeline TOMLs at the same level.
**How**: at boot, sparrow-engine-server scans `SPARROW_ENGINE_MODEL_DIR` and
parses every `manifest.toml`, `ensemble.toml`, and `pipeline.toml`; CLI/Python
honor `--model-dir` / `init(model_dir=)`.

**Cite**: `sparrow-engine/sparrow-engine-server/src/discover.rs`; `sparrow-engine/models/*.toml`.

---

### 10.1 Manifest schema (TOML)

```toml
[model]                                                                                                  
id              = "MDV6-yolov10-e"               # MUST match the parent directory name
format          = "onnx"                                                                                 
file            = "model.onnx"                                                                           
file_fp16       = "model_fp16.onnx"               # optional                                             
onnx_sha256     = "9a9f22b8..."                   # used by `spe models verify`                          
onnx_size_bytes = 118484529                       # additional integrity field                           

[inference]                                                                                              
precision = "fp16"                                 # "fp16" or "fp32"; default fp32                      
strategy  = "single"                               # "single" or "tiled" (HerdNet, OWL-T)                
# cudnn_search_mode = "exhaustive"                 # (planned, P3.8-8) — not in current schema           

[inference.trt]
mode        = "on_demand"                          # "off", "on_demand", or "always"
cuda_tf32   = true                                 # false forces full-mantissa CUDA FP32 math
builder_optimization_level = 3                     # 1..=5; default 3, per-model builder effort

[preprocessing]                                                                                          
input_size      = [1280, 1280]                                                                           
layout          = "nchw"                           # mandatory; NHWC rejected                            
channel_order   = "bgr"                            # "rgb" (default) or "bgr"                            
method          = "letterbox"                      # "letterbox" or "resize"                             
normalization   = "unit"                           # "unit" (/255) or "imagenet"                         
interpolation   = "bilinear"                       # also "nearest", "bicubic", "lanczos", "cv2_bilinear"
pad_value       = 0.447                                                                                  

[postprocessing]                                                                                         
method                = "yolo_e2e"                  # see methods table below                            
confidence_threshold  = 0.2                                                                              
iou_threshold         = 0.45                        # for megadet_v5a (class-aware NMS in sparrow-engine)

[labels]                                                                                                 
file   = "labels.txt"                                                                                    
format = "name_index_csv"                                                                                

[provenance]   # OPTIONAL; round-tripped on output; sparrow-engine never interprets                      
training_dataset_id    = "..."                                                                           
training_experiment_id = "..."                                                                           
training_repo_commit   = "..."                                                                           

[drift_reference]   # OPTIONAL; per-class frequency for PSI computation                                  
buffalo  = 0.32                                                                                          
elephant = 0.20                                                                                          
empty    = 0.48                                                                                          
```

**Cite**: `sparrow-engine/sparrow-engine-types/src/manifest.rs`; canonical examples at `sparrow-engine/models/audiobirds.toml`, `sparrow-engine/models/herdnet.toml`, `sparrow-engine/models/owlt.toml`.

**Why**: TensorRT builder effort trades first-build time against the optimization
of the resulting engine. Less search can shorten a cold build but increase
inference latency; the effect depends on the model, hardware and runtime.

**What**: `[inference.trt].builder_optimization_level` accepts integers **1 through
5**, with engine-wide default **3**. A package may select **2** when its own
measurements justify that tradeoff. It is not a universal performance setting
and does not change the model weights.

**How**: set the field in that model's `manifest.toml`. Changing it selects a
different TensorRT cache key. Measure first-build time with an empty cache and
cached inference separately; keep real validation and the **300-second active-build
deadline** intact.

---

### 10.2 Postprocessing methods

| Method | What | Used by |
|--------|------|---------|
| `yolo_e2e` | YOLO with NMS-in-graph; output is `[N, 6]` boxes directly. | MDv6, DeepFaune, Amazon CT v2 |
| `megadet_v5a` | YOLOv5 raw rows `[N, 5+C]`; sparrow-engine does cxcywh→xyxy + class-aware NMS in Rust. | `MDV5a` (legacy) |
| `retinanet_soft_nms` | RetinaNet `[N,6]` candidates; class-aware Gaussian Soft-NMS, original-score restoration, then class-agnostic hard suppression. | DuckNet |
| `softmax` | Single-image softmax → top-k. | SpeciesNet-Crop |
| `sigmoid` | Per-window binary sigmoid with a confidence threshold. | md-audiobirds-v1 |
| `multi_label` | Independent per-class probabilities for raw-audio models. `activation = "sigmoid"` applies sigmoid to logits; `activation = "none"` validates in-graph probabilities. `max_classes` bounds each segment and `frames_per_window` optionally splits one window into fixed sub-frames. | Multi-label audio classifiers |
| `tiled_dual_heatmap` | Two-output heatmap (animal mask + class). HerdNet. | HerdNet |
| `tiled_single_heatmap` | One-output heatmap (binary). OWL-T. | OWL-T |

**Cite**: `sparrow-engine/sparrow-engine-types/src/manifest.rs::PostprocessMethod`.

Raw-audio multi-label manifests use:

```toml
[preprocessing]
method = "raw_audio"
sample_rate = 24000
window_samples = 120000

[inference]
strategy = "sliding_window"
segment_duration_s = 5.0
segment_stride_s = 5.0

[postprocessing]
method = "multi_label"
confidence_threshold = 0.5
activation = "none"       # model already emits probabilities
max_classes = 12
frames_per_window = 1     # defaults to 1
```

When `frames_per_window > 1`, stride must equal window duration so overlapping
windows cannot duplicate sub-frame predictions. The ONNX output must be
`[batch, classes]` for one frame or `[batch, frames, classes]`.

For whole-frame image classifiers and encoders, `[preprocessing]` accepts
`banner_crop = { top = 0.03, bottom = 0.035 }`. The fractions refer to the
original image height. The engine rounds each row count to the nearest
integer (ties to even), removes those rows, then resizes the remaining image.
Omit this option if the model graph already removes the banner.

To normalize with the checkpoint's own statistics, set `normalization = "mean_std"`
and provide `mean` and `std`, each with three channel values in `[preprocessing]`.
The engine computes `(pixel / 255 - mean) / std` per channel; do not also fold
that operation into the graph.

Image classifiers used after a detector may declare:

```toml
[crop]
window = "truncate_extent" # or round_clamp (default)
expand_pixels = 0
batch_size = 4
```

`round_clamp` retains the original rounded-edge, minimum-2-pixel crop.
`truncate_extent` requires detector source-pixel geometry and reproduces the
DeepForest/rasterio origin-and-extent truncation rule with a 1-pixel minimum.
`square_expand` extends the shorter side of the detection box on both ends,
then clips it at the image boundary (DeepFaune). Omit `expand_pixels` for this mode.
The section affects pipeline crops only; standalone classification is unchanged.

---

### 10.3 Recording-level audio frame ensembles

`ensemble.toml` describes an audio model made from several independently
scheduled frame-output graphs. It is a separate manifest kind because one
logical model owns multiple ONNX sessions and shared preprocessing assets.

```toml
[ensemble]
id = "bird-frame-ensemble"
kind = "audio_frame_ensemble"
frame_rate_hz = 4.0
frames_per_window = 12
class_count = 388
confidence_threshold = 0.7
max_classes = 388
inference_batch_size = 200
combine = "mean"
labels_file = "labels.txt"
labels_sha256 = "..."

[frontend]
sample_rate = 28000
n_fft = 3248
win_length = 1624
hop_length = 218
filter_rows = 192
filter_columns = 1625
chunk_samples = 252000
chunk_columns = 1152
window_duration_s = 3.0
window_columns = 384
min_coverage_columns = 128
audio_power = 0.7
channel_selection = "lower_spectrogram_energy"
channel_check_seconds = 6.0
short_window = "stop"
window_file = "main-window.f32"
window_sha256 = "..."
filterbank_file = "main-filterbank.f32"
filterbank_sha256 = "..."

[[member]]
id = "01-bk5"
file = "01-bk5.onnx"
sha256 = "..."
size_bytes = 23155685
input_name = "spectrogram"
output_name = "frame_probabilities"
offset_s = 0.0
lead_window = false
```

Each member emits `[batch, frames, classes]` calibrated probabilities. Sparrow
Engine computes the cached spectrogram once, slices each member's phased
windows, stitches each member onto a global frame grid using float64
accumulation, then combines complete grids. An optional `[auxiliary]` model can
use a second frontend and merge selected labels by name with `operation =
"max"`. With `short_window = "stop"`, an insufficient non-negative tail ends
that member's schedule; an insufficient prepended negative lead is skipped so
later windows still run.

Both CPU and GPU flavors use the same CPU cached-spectrogram implementation;
the GPU flavor runs member ONNX sessions through the CUDA execution provider.
The public output remains `AudioDetectResult`. Frame-ensemble scheduling is
fixed, so runtime stride and segment-duration overrides return an error.

**Cite**: `sparrow-engine/sparrow-engine-types/src/audio_ensemble.rs`;
`sparrow-engine/sparrow-engine-core/src/{cached_spectrogram,audio_ensemble,frame_grid}.rs`.

---

### 10.4 Catalog at a glance (production set)

| Model ID | Type | Resolution | Default precision |
|----------|------|------------|-------------------|
| `MDV6-yolov10-e` | Detector (animals/vehicles/people) | 1280×1280 | FP16 |
| `deepfaune-yolo8s` | Detector | 1280×1280 | FP32 (HELD; FP16 audit fails on a borderline image — see Gotchas §13.5) |
| `HerdNet_General_Dataset_2022` | Overhead-detector (dual heatmap) | tiled 512×512 | FP16 |
| `OWL` | Overhead-detector (single heatmap) | tiled 512×512 | FP16 |
| `SpeciesNet-Crop` | Classifier | 480×480 | FP32 |
| `AI4G-Amazon-V2` | Detector | 1280×1280 | FP16 |
| `md-audiobirds-v1` | Audio binary detector | 1.0s window, 0.3s stride | FP16 |
| `orca-detector-dclde2026-v5` | Orca audio detector (Stage 1, DCLDE 2026) | 3.0s window @ 24 kHz, 1.5s stride, `fill_highfreq` | FP32 |
| `orca-ecotype-dclde2026-v1` | Orca ecotype audio classifier (Stage 2, DCLDE 2026) | 3.0s window @ 24 kHz raw audio (in-graph mel + fill_highfreq) | FP32 |
| `MDV5a` | Legacy YOLOv5 detector | 1280×1280 | FP32 |

**Why these defaults**: each is the result of the Phase 3.8 per-model FP16 audit (`docs/research/phase3.8/step1/fp16_audit.md`, `step2/fp16_audit.md`). DeepFaune stays on FP32 pending P3.8-7 closure.

**Cite**: `test_files/sparrow_engine_models/*/manifest.toml`.

---

### 10.5 Pipeline manifests

```toml
[pipeline]                        
id = "mdv6-speciesnet"

[[pipeline.steps]]                
role  = "detector"                
model = "MDV6-yolov10-e"

[[pipeline.steps]]                
role  = "classifier"              
model = "SpeciesNet-Crop"
```

**Why**: named aliases let consumers say "run pipeline X" instead of specifying both models per request.
**What**: a tiny TOML mapping an alias ID to a sequence of `(role, model_id)` steps.
**How**: discovered at boot like model manifests; sparrow-engine validates compatibility (detector before classifier, no audio-after-image, etc.) via `sparrow-engine-core/src/pipeline_compat.rs`. Phase 4.2 also lets you `POST /v1/pipelines` to register an alias at runtime without writing a file.

**Cite**: `docs/design/phase4.2-cold-start/pipeline_compatibility.md`.

---

### 10.6 Onboarding a new model — the checklist

1. Export to ONNX with **NCHW** layout (use `tf2onnx --inputs-as-nchw` if upstream is NHWC).
2. Confirm NMS is **inside** the graph (detectors). Run `onnxsim` to make sure.
3. Place under `$MODEL_DIR/<your-id>/<files>`.
4. Write `manifest.toml` for one graph or `ensemble.toml` for a recording-level
   frame ensemble; the directory name MUST equal the descriptor id.
5. Compute SHA-256 for every model and frontend asset; put each hash in the descriptor.
6. Validate: `spe models verify` (CLI) or `sparrow_engine.verify_model("<id>")` (Python). If the hash drifts, you have a transit corruption.
7. Smoke test: `spe detect <one-image>.jpg --model <your-id>`.
8. If audio, smoke `spe detect-audio <one-clip>.wav --model <your-id>`.

---

## 11. Phase 4 surface — inference log, drift, provenance

### Section overview

```
                    Per-request opt-in:  ?store=true         
                                  │                          
                                  v                          
                  ┌────────────────────────────────┐         
                  │      InferenceLogRecord        │         
                  │      schema_version = "1.0"    │         
                  │                                │         
                  │  request_id   (UUID v4)        │         
                  │  timestamp_utc (RFC3339 ms)    │         
                  │  media_hash   (sha256-hex)     │         
                  │  model_id                      │         
                  │  device       ("cuda:0", ...)  │         
                  │  inference_ms (f64)            │         
                  │  result       (full payload)   │         
                  │  provenance   (optional)       │         
                  │  drift_metrics (optional)      │         
                  └────────────────┬───────────────┘         
                                   │                         
                                   v                         
                          InferenceLogSink trait             
                                   │                         
                          ┌────────┴────────┐                
                          │                 │                
                          v                 v                
                  StderrJsonLines     (future: sparrow-data  
                  (default sink)       HTTP sink, filesystem,
                   JSON line per       etc.)                 
                   record, stderr-                           
                   locked emit                               
```

**Why**: sparrow-data (deferred sibling) needs a wire-format to ingest from. Phase 4 freezes that format so sparrow-data work doesn't churn sparrow_engine.
**What**: a per-request, opt-in log emission + per-request drift metrics, both shaped by the canonical `InferenceLogRecord`.
**How**: the default sink writes JSON lines to stderr; alternative sinks plug in via the `InferenceLogSink` trait.

**Cite**: `sparrow-engine/sparrow-engine-types/src/inference_log.rs`; `sparrow-engine/sparrow-engine-server/src/sink.rs`; `docs/design/phase4/schema.md`.

---

### 11.1 `?store=true` — the opt-in

```
POST /v1/detect?model=<id>                                 # no log                
POST /v1/detect?model=<id>&store=true                      # emit; warn on sink err
POST /v1/detect?model=<id>&store=true&halt_on_store_failure=true                   
                                                            # emit; 500 on sink err
```

**Why**: most requests don't need a log. Storing every request is expensive and noisy.
**What**: two query params, both default false. `store=true` triggers emit; `halt_on_store_failure=true` makes sink failure surface as HTTP 500 instead of a silent warn.
**How**: emit happens AFTER inference returns successfully. On the error path (model load failure, etc.) no record is emitted.

**Plain words**: "sink" = the destination that receives each log record. The default is "print to stderr"; a future sparrow-data sink might POST to an HTTP endpoint.

---

### 11.2 InferenceLogRecord fields

| Field | Type | Notes |
|-------|------|-------|
| `schema_version` | string | Always `"1.0"`. Additive changes keep "1.0"; renames/type-changes bump to "2.0". |
| `request_id` | string | UUID v4, lowercase hex. |
| `timestamp_utc` | string | RFC3339 millis UTC, e.g. `"2026-05-07T12:34:56.789Z"`. |
| `media_hash` | string | Lowercase hex SHA-256 of the request media bytes. Batch detect uses the first image. |
| `model_id` | string | For `/v1/pipeline`, this is the **pipeline_id** — the dedup key, not the detector or classifier. |
| `model_version` | optional string | Always `None` today; reserved for sparrow-data to populate. |
| `device` | string | `"cpu"` or `"cuda:N"`. Never `"auto"` — `Engine::active_device` resolves Auto first. |
| `inference_ms` | f64 | Engine processing time on single-image endpoints; wall-clock on `/v1/detect/batch`. |
| `result` | JSON | The full HTTP response payload, round-tripped unchanged. |
| `provenance` | optional `ProvenanceRecord` | From the manifest `[provenance]` block; omitted if manifest has none. |
| `drift_metrics` | optional `DriftMetrics` | Per-request Tier-1/2 metrics; only populated under `?store=true`. |

**Cite**: `sparrow-engine/sparrow-engine-types/src/inference_log.rs`.

---

### 11.3 DriftMetrics — Tier-1/2 per-request

| Field | What |
|-------|------|
| `confidence_p50` | Median confidence across this request's predictions (nearest-rank percentile, NaN-filtered). |
| `confidence_p95` | 95th percentile confidence. |
| `detections_per_image` | `total_predictions / image_count.max(1)`. |
| `class_distribution_psi` | Optional. PSI vs the manifest's `[drift_reference]` distribution; eps=1e-4 smoothing on both sides; summed `Σ (p_i - q_i) * ln(p_i / q_i)` over the union of class buckets. |

**Why**: Sparrow Web operators want a per-request drift signal that doesn't require talking to a remote service.
**What**: 3 always-on metrics + 1 optional (PSI requires the manifest to declare a reference distribution).
**How**: computed inside the handler after inference; embedded in the InferenceLogRecord.

**Plain words**: "PSI" (Population Stability Index) = a number that says "how different is today's class mix from the training-time class mix". Higher = more drift.

**Tier-3 drift** (reference distributions managed centrally, CUSUM alarms, etc.) is intentionally OUT of sparrow-engine — it lives in the deferred `sparrow-ops` sibling.

**Cite**: `sparrow-engine/sparrow-engine-types/src/drift_metrics.rs`; `sparrow-engine/sparrow-engine-server/src/drift.rs`.

---

### 11.4 Provenance round-trip

```
Manifest:                                         InferenceLogRecord:                     
  [provenance]                                      "provenance": {                       
  training_dataset_id    = "ct-2024"      ───►        "training_dataset_id":    "ct-2024",
  training_experiment_id = "exp-7"                    "training_experiment_id": "exp-7",  
  training_repo_commit   = "abc123"                   "training_repo_commit":   "abc123"  
                                                    }                                     
```

**Why**: when sparrow-data eventually exists, it needs to map each prediction back to the exact model build that produced it. Provenance fields are the join key.
**What**: 3 optional `Option<String>` fields on the manifest, never interpreted by sparrow-engine, faithfully round-tripped.
**How**: `#[serde(default)]` for backward compat; `#[serde(skip_serializing_if = "Option::is_none")]` so absent fields don't bloat the wire.

---

### 11.5 Idempotency at the storage layer (not in sparrow-engine)

```
sparrow-engine (engine):                sparrow-data (deferred sibling):   
  emit one JSON line             treats (media_hash, model_id) as UNIQUE   
  every request                  silently drops duplicates on second insert
        │                              ▲                                   
        └────── HTTP / FS sink ────────┘                                   
```

**Why**: sparrow-engine should not maintain a "did I already see this" cache — that's storage's job.
**What**: sparrow-engine emits a duplicate line on retry; the storage layer (sparrow-data) enforces the UNIQUE constraint.
**How**: the default `StderrJsonLinesSink` does NOT enforce uniqueness; future HTTP sinks will rely on the upstream DB's constraint.

**Cite**: `docs/design/phase4/schema.md § Idempotency`.

---

## 12. Cold-start + lazy load (Phase 4.2)

### Section overview

```
                    Server boot (cold)                                                                                  
                            │                                                                                           
                            │  Phase 4.2 contract:                                                                      
                            │    1. Scan <id>/{manifest,ensemble}.toml → Catalog
                            │    2. Bind TCP listener                                                                   
                            │    3. Become ready (GET /v1/health → "no_models")                                         
                            │    4. DO NOT load any ORT sessions yet                                                    
                            │                                                                                           
                            v                                                                                           
      ┌───────────────────────────────────────────┐           ┌──────────────────────────────────────────────┐          
      │              GET /v1/catalog              │           │          SPARROW_ENGINE_PRELOAD set          │          
      │             returns all models            │           │              → eager-load those              │          
      │             + `loaded: false`             │           │                 IDs at boot                  │          
      └─────────────────────┬─────────────────────┘           └──────────────────────────────────────────────┘          
                            │                                                                                           
                            v                                                                                           
                  Lazy-load triggers (catalog members only):                                                            
                    • POST /v1/models/load   (explicit eager load)                                                      
                    • POST /v1/detect        (load on first inference request)                                          
                    • POST /v1/pipeline      (load all detector + classifier step models)                               
```

**Why**: Phase 4.1 §8.13 surfaced that boot used to eager-load every model, which made server startup take minutes when the catalog had 14 models.
**What**: server now boots in seconds; ORT sessions load on demand (or when explicitly listed in `SPARROW_ENGINE_PRELOAD`).
**How**: `Engine::get_or_load_model` is idempotent and is the single load path for the catalog, `/v1/models/load`, FFI `sparrow_engine_load_model_by_id`, and all 5 CLI inference sites.

**Cite**: `docs/master_plan.md § Phase 4.2`; `docs/design/phase4.2-cold-start/`.

---

### 12.1 What lazy-loads vs. what doesn't

| Action | Triggers load? |
|--------|----------------|
| Server boot | NO (catalog only) |
| `SPARROW_ENGINE_PRELOAD=id1,id2` | YES, those IDs only, at boot |
| `GET /v1/catalog` | NO |
| `GET /v1/models` | NO (lists already-loaded only) |
| `POST /v1/models/load` | YES (explicit, idempotent) |
| `POST /v1/pipeline?detector=&classifier=` | YES (both step models) |
| `POST /v1/pipeline?pipeline=<id>` | YES (all step models of the alias) |
| `POST /v1/detect` etc. (non-pipeline) | **(Phase 4.2)** NO — requires explicit `POST /v1/models/load` first |
| `POST /v1/detect` etc. (2026-05-14 follow-up `d31f33b`) | YES — lazy `get_or_load_model` inside `run_blocking` |

**Phase 4.2 nuance**: original Phase 4.2 kept non-pipeline endpoints requiring explicit load. The 2026-05-14 follow-up extended lazy-load through `/v1/detect`, `/v1/classify`, `/v1/audio/detect` for Sparrow Web worker compatibility.

**Cite**: `docs/changelog.md § 2026-05-14` (commit `d31f33b`).

---

### 12.2 `SPARROW_ENGINE_PRELOAD` semantics

```
SPARROW_ENGINE_PRELOAD=MDV6-yolov10-e,md-audiobirds-v1 sparrow-engine-server
                        │                                                             
                        v                                                             
   Boot: load both models eagerly (parallel, blocking until both succeed).            
   Unknown ID → fail boot with a clear log line.                                      
   Empty      → no preload (default).                                                 
```

**Why**: production deployments often have a known "hot" subset that should always be ready.
**What**: a comma-separated list of model IDs to load at boot.
**How**: validated against the catalog; any unknown ID aborts boot.

---

### 12.3 Runtime pipeline aliases

```
POST /v1/pipelines                                            
{                                                             
  "id": "my-alias",                                           
  "steps": [                                                  
    {"role": "detector", "model": "MDV6-yolov10-e"},
    {"role": "classifier", "model": "SpeciesNet-Crop"}
  ]                                                           
}                                                             
```

| Behavior | Detail |
|----------|--------|
| Slug validation | ID must be `[a-z0-9-]+`. |
| Idempotent same-def | Posting the same definition again → 200. |
| Conflict on different-def | Posting a different definition under the same ID → 409. |
| `?replace=true` | Override an existing alias with a different definition. |
| Per-alias write lock | Concurrent creates against the same ID are serialized. |
| Optional persistence | If a `pipeline.toml` is written under `SPARROW_ENGINE_MODEL_DIR/<id>/`, the alias survives restart. |

**Cite**: `sparrow-engine/sparrow-engine-server/src/handlers/pipelines_mgmt.rs`; manual test rows in `docs/review/phase4.2-manual-test/round_01/manual_test_plan.md § §4`.

---

### 12.4 `GET /v1/catalog` shape

```json
[                                                                                                            
  {"model_id": "MDV6-yolov10-e",   "model_type": "detector",   "framework": "onnx",  "loaded": true},
  {"model_id": "SpeciesNet-Crop",  "model_type": "classifier", "framework": "onnx",  "loaded": false},
  {"model_id": "md-audiobirds-v1", "model_type": "audio",      "framework": "onnx",  "loaded": false},
  {"model_id": "mdv6-speciesnet",  "model_type": "pipeline",   "framework": "alias", "loaded": false}
]                                                                                                            
```

**Note**: response is a **flat JSON array**, not an envelope. (Phase 4.2 manual test MT-4.2-7 corrected docs that had assumed an envelope shape.)

**Cite**: `sparrow-engine/sparrow-engine-server/src/handlers/catalog.rs`.

---

## 13. Gotchas + edge cases (the real-world traps)

### Section overview

```
        ┌───────────────────────────────────────────────────────┐
        │  Things that look fine but break in production:       │
        │                                                       │
        │  1. cuDNN 9.8 Conv bug (must be ≥ 9.10)               │
        │  2. ORT ABI version pin (<1.26)                       │
        │  3. GPU teardown heap corruption (MT-17)              │
        │  4. fork() vs the Engine singleton                    │
        │  5. DeepFaune FP16 borderline detection loss          │
        │  6. LD_LIBRARY_PATH for CLI binaries                  │
        │  7. NHWC ONNX models                                  │
        │  8. eza/exa aliases capturing icons in path vars      │
        │  9. `--flavor gpu` install on no-GPU host             │
        │  10. ORT 1.26.x dropping symbol version VERS_1.25.1   │
        │  11. Dependency version pins — today vs. planned      │
        └───────────────────────────────────────────────────────┘
```

**Why this section exists**: each item below cost a real session to track down. Reading them saves you the next session.

---

### 13.1 cuDNN 9.8 vs ≥ 9.10

```
Session creation crashes:                                       
  "[E:onnxruntime:default] No valid engine configs for ConvFwd_"
  + dozens of engine-config dumps                               
  → SpeciesNet fails to load on RTX 6000 Ada (sm_89)            
```

**Why**: cuDNN 9.8 has a Conv-engine bug with asymmetric padding; PyTorch and TensorFlow wheels both bundle cuDNN 9.8 by default, so the dev box picks one and silently breaks.
**What**: sparrow-engine requires cuDNN ≥ 9.10. The installer's layer-2 probe enforces this (exit 11).
**Fix**: `uv pip install --target ~/.local/cudnn 'nvidia-cudnn-cu12>=9.10'`. `scripts/ort-env.sh` searches `~/.local/cudnn/nvidia/cudnn/lib` before falling back to PyTorch's bundle.

**Cite**: `docs/lessons.md § cuDNN 9.8 has a Conv engine bug` (MT-15).

---

### 13.2 ORT ABI version pin (`<1.26`)

```
  nm -D --with-symbol-versions libonnxruntime.so.1.25.1   → VERS_1.25.1   present                   
  nm -D --with-symbol-versions libonnxruntime.so.1.26.0   → VERS_1.25.1   DROPPED                   
                                                          (new VERS_1.26.0 namespace)               

If your wheel was compiled against the `ort` Rust crate's 1.25.x ABI:                               
  installing onnxruntime 1.26+ at runtime                 → ImportError on `_sparrow_engine_core.so`
```

**Why**: ORT bumps its symbol-version namespace between minor releases. The `ort` Rust crate compiles against a specific ORT minor; running against a different one breaks linking.
**What**: the sparrow-engine Python wheels pin `onnxruntime>=1.25.1,<1.26` (CPU) and `onnxruntime-gpu>=1.25.1,<1.26` (GPU).
**Fix**: do NOT bump onnxruntime past 1.25.x until the `ort` Rust crate ships an rc.13+ targeting 1.26+ (tracked at `docs/master_plan.md § P4D-RT-1`).

**Cite**: MT-4.1-14; memory note `ORT ABI versioning`.

---

### 13.3 GPU teardown heap corruption (MT-17)

```
$ spe pipeline IMG.jpg --device cuda:0                                 
... inference completes correctly ...                                  
*** corrupted double-linked list (SIGABRT, exit 134)  ← at PROCESS EXIT
```

**Why**: ORT's CUDA EP retains hooks into `libonnxruntime_providers_cuda.so`. glibc's `_dl_fini` can finalize the shared object BEFORE Rust's field-drops fire, so the session-drop path reads freed memory.
**What**: sparrow-engine applies a Drop-order mitigation (explicit `HashMap::clear()` inside `Drop::drop` + leak the SessionBuilder Arc). Pre-mitigation: 10–33% per process; post: ~5% residual.
**Fix**: nothing you can do at the call site; the residual is upstream (pykeio/ort #564, closed `not_planned`). Reliability-sensitive paths should prefer CPU or subprocess-per-call.

**Cite**: `docs/lessons.md § MT-17`; `docs/bugs.md MT-17`.

---

### 13.4 fork() + Engine singleton

```
import multiprocessing as mp                                                 
import sparrow_engine                                                        
sparrow_engine.init(device="cuda:0")                                         

# Spawning a child process:                                                  
ctx = mp.get_context("fork")   ← BREAKS: ENGINE_EXISTS bool leaks into child;
                                  child's Engine::new() returns error.       

ctx = mp.get_context("spawn")  ← OK: child has a fresh process state.        
```

**Why**: `ENGINE_EXISTS` is an `AtomicBool` that prevents two engines in one process. `fork()` duplicates it into the child, which then thinks an engine already exists.
**What**: a hard constraint: Python multiprocessing MUST use `spawn`, not `fork`, when Sparrow Engine is loaded in the parent.
**Fix**: `mp.set_start_method("spawn", force=True)` early in your script.

**Cite**: `docs/master_plan.md § Engine + safety invariants`.

---

### 13.5 DeepFaune FP16 borderline detection loss

```
DeepFaune FP32:                    DeepFaune FP16:
  244 detections on test set         243 detections (loses one borderline)
```

**Why**: a single image's lowest-confidence detection drops below threshold under FP16 quantization. The change-decoder experiment (P3.8-7) proved it's NOT a JPEG-decoder issue.
**What**: DeepFaune stays HELD on FP32 by default in the manifest. All other vision + audio models defaulted to FP16 in Phase 3.8.
**Fix**: don't flip DeepFaune to FP16 without re-running the per-model audit.

**Cite**: `docs/ideas.md § P3.8-1, P3.8-7`.

---

### 13.6 CLI binary cannot find libonnxruntime

```
$ /home/me/.sparrow-engine/bin/spe detect IMG.jpg
error while loading shared libraries: libonnxruntime.so.1: cannot open shared object file
```

**Why**: the release tarball normally places `bin/spe` and `lib/libonnxruntime.so.X.Y.Z` next to each other under the same install prefix; `ort_resolver::init_ort_env()` walks one directory up from `current_exe()` to find that `lib/`. If you moved `bin/spe` somewhere else without the sibling `lib/`, the resolver falls through silently and the `ort` crate has no path to dlopen.
**What**: either restore the `<prefix>/bin/spe` ↔ `<prefix>/lib/libonnxruntime.so.X.Y.Z` pairing (the layout the tarball + `installer/sparrow-engine-install.sh --cli` produces), or set `ORT_DYLIB_PATH` to an explicit absolute path.
**Fix**: `ORT_DYLIB_PATH=/abs/path/to/libonnxruntime.so.X.Y.Z spe detect IMG.jpg`. Original Phase 4.2 MT-4.2-12 surfaced the underlying constraint; RP-4 (2026-05-26) closed the common-case path via the in-binary resolver.

---

### 13.7 NHWC ONNX models

```
ORT CUDA EP + NHWC + dynamic shapes  →  SafeInt overflow in Conv
                                         (ORT issues #27912, #12288)
```

**Why**: ORT's CUDA EP has known bugs with NHWC + dynamic shapes.
**What**: sparrow-engine rejects non-NCHW models at manifest load.
**Fix**: re-export with `tf2onnx --inputs-as-nchw` and run through `onnx-simplifier`. Two of the catalog models (`SpeciesNet-Crop`, `MDV5a`) need this re-emission step; sparrow-engine refuses them otherwise.

**Cite**: `docs/master_plan.md § Format + interface invariants`; sparrow integration's `manifest_reemit_*.sh` scripts.

---

### 13.8 eza/exa aliases corrupting paths

```
$ GPU_WHL=$(ls -t target/wheels/*.whl | head -1)         
$ pip install "$GPU_WHL"                                 
Error: Expected package name, found '-I'                 

# Reason: zsh aliased `ls` to `eza --git --icons=always`.
# `$GPU_WHL` captured "-I <icon> target/wheels/...whl"   
```

**Why**: zsh/bash users alias `ls` to `eza` or `exa`, which inject git-status flags + nerd-font icons before file names. When you capture `$(ls ...)` in a variable, you capture the noise too.
**What**: a paste-block trap surfaced in MT-4.2-18.
**Fix**: use `\ls` (backslash-ls) to bypass aliases. Same applies to `\grep`, `\cat`, etc. inside test paste-blocks.

**Cite**: memory note `manual test paste-blocks`.

---

### 13.9 SIGPIPE

```
$ spe detect /photos/ --print --format json | head -1
# spe crashes with SIGPIPE  ← old behavior
```

**Why**: when the downstream pipe closes early (e.g., `| head`), the writer side of the pipe gets SIGPIPE; Rust's default handler kills the process.
**What**: sparrow-engine installs a SIGPIPE handler that translates the signal into a graceful exit.
**Fix**: nothing you need to do at the call site; this is just informational.

**Cite**: `docs/tech_report/06_gotchas_and_constraints.md`.

---

### 13.10 Cross-flavor refusal

```
$ bash installer/sparrow-engine-install.sh --flavor gpu          
# Current install is CPU.                                        
Error: cross-flavor install attempted without --reprobe (exit 12)
```

**Why**: switching between CPU and GPU flavors requires uninstalling the current one first (different ORT runtime deps; cross-contamination crashes).
**What**: the wrapper refuses cross-flavor installs unless `--reprobe` is passed.
**Fix**: `bash installer/sparrow-engine-install.sh --reprobe --flavor gpu` (or `--flavor cpu`). The reprobe runs the GPU quality check BEFORE the destructive uninstall, per `F-R3-1`.

---

### 13.11 Dependency version pins — what's enforced today vs. what's planned

```
ENFORCEMENT TIERS (today)                                                              
   1. Wheel METADATA Requires-Dist:                  ENFORCED at pip install           
        sparrow-engine:     onnxruntime>=1.25.1,<1.26         (pip refuses out-of-range
        sparrow-engine-gpu: onnxruntime-gpu>=1.25.1,<1.26      installs)               
   2. installer/probe_gpu_quality.{sh,ps1}:          ENFORCED at install               
        cuDNN >= 9.10                                 (exit 11 if violated)            
   3. NVIDIA driver >= 550.x                         ENFORCED via cuDNN probe          
                                                      side-effect; weak                
   4. Provides-Dist (GPU wheel only)                 ADVISORY ONLY in pip ≥22
                                                      (does not block install)         
```

**Why**: people installing sparrow-engine into mismatched environments produce the worst-class of "it loads but crashes" bugs (MT-4.1-14 ORT 1.26 symbol-namespace drop; cuDNN 9.8 Conv crash; CPU/GPU wheel coexistence).
**What**: today's enforcement leans on pip's hard `Requires-Dist` ceiling for ORT + the installer's cuDNN probe for the GPU stack. It does NOT yet enforce: matched sparrow-engine CPU/GPU vs. installed ORT EP, runtime detection of an ORT version drift after install, or refusal-to-import when both `sparrow-engine` and `sparrow-engine-gpu` are present.
**How (today)**: trust pip's resolver + the installer probe. The user manual (this doc) is the secondary safety net — readers see §3.1, §6.4, §13.2 before they hit production.

**Open work — STRICTER enforcement (planned, not built; review-round-1 comment 2026-05-19)**:

| ID | Planned guard | Where it would live | Today's gap it closes |
|----|---------------|----------------------|-----------------------|
| STR-1 | Runtime ORT-version check inside `Engine::new`; refuse to initialize if `OrtGetVersionString()` is outside the pinned range. | `sparrow-engine-core/src/engine.rs` + flavor crates | Catches the case where a user `pip install onnxruntime==1.26.0` AFTER installing sparrow-engine (pip's pin protects the install moment, not subsequent upgrades). |
| STR-2 | Refuse-to-import guard inside `sparrow_engine/__init__.py` if `sparrow_engine_gpu` package is also resolvable in `sys.modules` / `sys.path`. | `sparrow-engine-python/python/sparrow_engine/__init__.py` | Catches the two-wheels-in-one-env footgun. |
| STR-3 | Driver-version probe at install (not just cuDNN). | `installer/probe_gpu_quality.{sh,ps1}` | Drivers older than 550.x can load CUDA EP but crash inside cuDNN; today this only surfaces as a runtime "no valid engine configs" message. |
| STR-4 | Manifest schema pin in catalog (manifest declares `min_sparrow_engine_version`); engine refuses to load if the running sparrow-engine is older. | `sparrow-engine-types/src/manifest.rs` | Catches the case where a manifest is updated for a new sparrow-engine feature but the deploying env is on an older sparrow_engine. |
| STR-5 | `spe doctor` CLI subcommand that prints + checks every enforced pin in one place. | `sparrow-engine-cli/src/main.rs` | Diagnostic; not a guard. Surfaces drift before it bites. |

**Disposition**: STR-1..STR-5 captured here for the release-prep cycle (`docs/release_dev_plan.md`); none are blockers for today's dev-cycle handoff. The user requested they land before public release so the wrong-version footgun never reaches production users.

**Cite**: user directive (review-round-1, 2026-05-19); existing pin sites — `sparrow-engine/sparrow-engine-python/pyproject.toml:55`, `sparrow-engine/sparrow-engine-python/build.sh` GPU sed pattern, `installer/probe_gpu_quality.{sh,ps1}`.

---

> the LD_LIBRARY_PATH issue is also worth mentioning upfront when release

**Status (revision 2, 2026-05-19)**: BOTH ADDRESSED.
> (a) Strict version enforcement → new §13.11 "Dependency version pins — what's enforced today vs. what's planned" with the planned guards (STR-1..STR-5) docketed for the release-prep cycle.
> (b) LD_LIBRARY_PATH upfront → callout added to §2.3 (right under the install footprint diagram), cross-linking §13.6.

---

## 14. Performance characteristics

### Section overview

```
                    Workload                       Latency (RTX 6000 Ada)              
   ─────────────────────────────────────────────  ───────────────────────────          
   sparrow-engine-gpu  MDv6 (yolov10-e) FP16               13.46 ms / image (median)   
   sparrow-engine-gpu  MD_AudioBirds_V1 FP16                8.52 ms / 1.0s window (p50)
   sparrow-engine-gpu  Pipeline (MDv6 → SpeciesNet)        ~60 ms / image              
   sparrow-engine-cpu  MDv6 FP32 (debian:bookworm-slim)    ~1.9 s  / image             
   sparrow-engine-gpu  Cold start (CUDA EP init + load)    ~2.8 s  (first request only)
   sparrow-engine-server  HTTP cold boot (no preload)      Sub-second to ready         
```

**Why**: production deployments care more about p95 latency than peak GPU FLOPs.
**What**: representative numbers from the Phase 3.8 benchmarks; not contractual SLOs.
**How**: full methodology in `docs/benchmarks.md`; each row reproducible via `scripts/bench_*.py`.

**Comparative**: 1.96× faster than PytorchWildlife FP16 on MDv6 (Phase 3.8 numbers); 2.10× faster than PW on audio (post-FP16).

**Cite**: `docs/benchmarks.md § 8, § 11, § 12`; `docs/master_plan.md § Benchmarks` paragraph.

---

### 14.1 Where Rust wins

| Axis | Rust win | Why |
|------|----------|-----|
| Cold start (cdylib load) | ~2.8s vs ~10s Python | No interpreter startup, no `import torch` overhead. |
| Per-image steady-state | 1.5×–2.1× vs PW PyTorch | No Python GIL contention; ORT FP16 + IoBinding (GPU). |
| Docker image size | 167 MB CPU vs ~2 GB PyTorch | No Python runtime, no PyTorch wheel; just the cdylib + minimal deps. |
| Memory footprint | ~1.2 GB peak RSS vs ~2.7 GB PW | No Python heap, no PyTorch tensor cache. |

---

### 14.2 Where Rust does NOT win

| Axis | Notes |
|------|-------|
| Numerical accuracy | Exact parity with PytorchWildlife on detection counts within FP16/FP32 noise. |
| Algorithmic optimization | Same ONNX → ORT path; ORT does the heavy lifting either way. |
| Multi-batch GPU throughput | sparrow-engine runs one image at a time (single-image latency-optimized). Batch is FYI per-image with sequential dispatch. |

---

### 14.3 Idle reaper memory behavior

```
Long-running sparrow-engine-server with 14 models:                           
  Without reaper:  all 14 sessions resident → ~10 GB GPU memory (and growing)
  With reaper (default 30 min, keep 1):                                      
     14 sessions briefly, then drops to 1 + whatever's in active use         
                                            → ~1.5–2 GB steady-state         
```

**Why**: ORT sessions hold GPU memory until dropped. A server that's been up for hours can pin out the GPU.
**What**: the reaper drops idle sessions, keeping the keep-last-N most-recently-used. Default 30 min / keep 1.
**How**: `Engine::reap_idle_models` runs in a background tokio task; tunable via `SPARROW_ENGINE_IDLE_UNLOAD_SEC` and `SPARROW_ENGINE_IDLE_UNLOAD_KEEP_LAST_N`.

---

## 15. Sparrow Studio integration (Web + Local)

### Section overview

```
                    Sparrow Studio                                                           
        ┌────────────────────┴────────────────────┐                                          
        │                                         │                                          
   Sparrow Web                              Sparrow Local                                    
   (server, multi-user)                     (desktop, single-user)                           
        │                                         │                                          
   HTTP API                                  Native DLL                                      
        │                                         │                                          
        v                                         v                                          
   sparrow-engine-server                              libsparrow_engine.{so,dll,dylib}       
   (Docker, CPU + GPU images)                (cdylib + sparrow_engine.h + NativeMethods.g.cs)
```

**Why**: sparrow-engine has two primary consumers with very different deployment models. Each has its own integration contract.
**What**: Web ships as a Docker image consumed via HTTP; Local ships as a native DLL consumed via `[DllImport("sparrow_engine")]`.
**How**: Web went live 2026-05-14..16; Local is the current downstream effort on a Windows machine.

---

### 15.1 Sparrow Studio Web — what's locked in

```
sparrow/sparrow-engine/                     (image-pin contract)                                                        
├── sparrow_engine.version                  tag + digest pin + ORT version                                              
├── sparrow-engine-source.toml              human-readable provenance                                                   
├── sync.lock                               machine-checkable hashes                                                    
└── docker-compose.override.yaml.example    dev bind-mount template                                                     
```

| Item | Status |
|------|--------|
| Image: `sparrow-engine-server:sparrow-combined` (CPU 168 MB) | LIVE 2026-05-14 |
| Image: `sparrow-engine-server-gpu:sparrow-combined` (GPU 3.67 GB) | LIVE 2026-05-14 |
| ORT runtime | 1.25.1 |
| `ort` Rust crate | `2.0.0-rc.12` |
| Cutover mode | **Combined cutover** (NOT two-cutover — see Phase 4.1's design rev) |
| Pin-sync workflow | Manual `sparrow/scripts/sync_bongo.sh` (Option A) — Option C CI auto-PR DEFERRED as SW-1 |
| 14/14 catalog models | PASS verified against real cameratrap image 2026-05-15 |

**Cite**: `docs/master_plan.md § Sparrow Studio Web Integration`; `docs/design/sparrow-web-integration/final.md`.

---

### 15.2 Sparrow Studio Local — what's in flight

```
Linux side (sparrow-engine-dev):                  Windows side (Sparrow Local):                                         
┌──────────────────────────────────┐              ┌──────────────────────────────────────┐                              
│ libsparrow_engine.{so,dylib}     │              │ sparrow_engine.dll (build)           │                              
│ sparrow_engine.h (cbindgen)      │              │ NativeMethods.g.cs                   │                              
│ NativeMethods.g.cs (csbindgen)   │  port ─►     │ Avalonia desktop app                 │                              
│ 41 sparrow_engine_* exports      │              │ [DllImport("sparrow_engine")]        │
│ G5 invariant                     │              │ G5-equivalent check                  │                              
└──────────────────────────────────┘              └──────────────────────────────────────┘                              
```

| Step | Status |
|------|--------|
| Sparrow Engine-side primitives | READY 2026-05-06 (Phase 3.8 Phase C Wave 5 + Phase 4.1 §1.11 §9.1) |
| C# `NativeMethods.g.cs` | Auto-generated from csbindgen; checked in |
| Windows `sparrow_engine.dll` build | IN PROGRESS on Windows machine |
| Linux-mocked C ABI smoke | SIGNED OFF in Phase 4.1 §1.11 + §9.1 |
| End-to-end desktop-app smoke | NOT YET (the Windows hands-on goal) |
| MT-SL ticket prefix | Reserved for any Sparrow Engine-side defects found on Windows |

**Why this is separate from Web**: Web consumes sparrow-engine via HTTP (long-running multi-tenant server). Local consumes sparrow-engine as a native DLL (per-process single-user desktop). Different latency profile, different distribution, different platform priority.

**Cite**: `docs/master_plan.md § Sparrow Studio Local Integration`; `docs/ideas.md § Sparrow Studio Local Integration follow-ups`.

---

### 15.3 What happens if Windows surfaces a sparrow-engine defect

```
Windows hands-on finds defect                                 
            │                                                 
            v                                                 
File MT-SL-N ticket in:                                       
   docs/ideas.md § Sparrow Studio Local Integration follow-ups
            │                                                 
            v                                                 
If defect is in sparrow-engine (not Sparrow app):             
   → branch off main                                          
   → fix                                                      
   → re-run Linux G5 + Phase 4.1 §1.11 + §9.1                 
   → cross-build on Windows                                   
   → close ticket                                             
```

**Why**: every Windows-surfaced sparrow-engine defect should be reproducible on Linux first, fixed on Linux, then re-tested on Windows.
**What**: a ticket lifecycle that uses the existing MT-N convention from Phase 4.1.
**How**: ticket IDs are `MT-SL-1`, `MT-SL-2`, … parallel to `MT-4.1-N`. Sparrow Local desktop app issues stay in the `sparrow_studio_local` repo.

---

## Summary

```
                                         The sparrow-engine surface at a glance                                         

    What it is                      How you call it                     What it produces                                
    ────────────────────            ───────────────────────────         ────────────────────────                        
    Rust ML engine for              1. sparrow-engine CLI (spe)         Normalized bbox [0,1]                           
    ONNX vision + audio             2. sparrow-engine Python wheel      + class + confidence                            
    (camera-trap species,           3. sparrow-engine-client (HTTP SDK)   or                                            
      bioacoustics)                 4. sparrow-engine-server (HTTP API) Audio time-ranges                               
                                    5. libsparrow_engine.so (C ABI DLL) + max_confidence                                
                                                                          or                                            
                                                                        Pipeline crops                                  
                                                                        + top_k labels                                  
```

| Metric | Value |
|--------|-------|
| Workspace crates | 7 (types, core, cpu, gpu, server, cli, python) |
| Device flavors | 2 (cpu, gpu — mutually exclusive at build time) |
| C ABI exports | 41 `sparrow_engine_*` symbols (byte-identical across flavors) |
| HTTP endpoints | 18 (8 inference + 8 management + 2 health) |
| CLI commands | 11 (detect, classify, embed, detect-audio, detect-audio-events, pipeline, models, device, init, hash, day-night) |
| Python public functions | 21 |
| Catalog models (production) | 9 image/audio + 1 pipeline alias + 2 legacy + 2 quarantined (NHWC, yolo_v5) |
| `SPARROW_ENGINE_*` env vars (server) | 14 |
| Install paths | 4 (from-source, GH Releases, pip, Docker) |
| OS support | Linux x86_64, macOS arm64/x86_64, Windows x86_64 |
| Default GPU | NVIDIA RTX 6000 Ada (sm_89); driver ≥550, CUDA 12.6, cuDNN ≥9.10 |
| Headline latency (MDv6 FP16, RTX 6000 Ada) | 13.46 ms / image median |
| Headline audio latency (MD_AudioBirds_V1 FP16) | 8.52 ms / 1.0s window p50 |
| Wheel ORT pin | `>=1.25.1, <1.26` |

**Next steps** (none of these block normal use of sparrow-engine):

- Sparrow Studio Local Windows hands-on (in progress)
- File `MT-SL-N` tickets for any Sparrow Engine-side defects surfaced on Windows
- Sibling repos (`sparrow-data`, `sparrow-ops`) — DEFERRED until forcing-function triggers per `docs/master_plan.md § Sibling Projects`
- Public release prep (`docs/release_dev_plan.md`) — held until all dev + sibling work converges

---
