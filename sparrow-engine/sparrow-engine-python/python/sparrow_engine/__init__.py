"""sparrow_engine: Camera trap animal detection powered by sparrow-engine (CPU or GPU flavor)."""
from __future__ import annotations

import glob
import logging
import os
import sys
import threading
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np


# Public package version. Single-sourced from the wheel METADATA (which
# itself comes from sparrow-engine-python/pyproject.toml). Tries the GPU
# distribution name first because the GPU wheel is the more specific
# install — if both were ever resolvable in the same env (Provides-Dist
# advisory only; not a hard guard per Phase 3.8 Phase C `feedback_no_soft_tolerance_framing_on_gates.md`),
# preferring GPU is the safer reflection of what's actually loaded.
def _resolve_version() -> str:
    for dist in ("sparrow-engine-gpu", "sparrow-engine"):
        try:
            return _pkg_version(dist)
        except PackageNotFoundError:
            continue
    return "unknown"


__version__ = _resolve_version()


# S6: per-file progress callback. Invoked once per input file, AFTER the
# file's inference attempt resolves (success or failure), with
# ``(index, total, filename)`` positional args. ``index`` is 0-based.
ProgressCallback = Callable[[int, int, str], None]


def _runtime_flavor() -> str:
    try:
        from sparrow_engine._flavor import FLAVOR as flavor  # type: ignore[import-not-found]
    except ImportError:
        flavor = os.environ.get("SPARROW_ENGINE_FLAVOR", "")
    return str(flavor).lower()


def _preload_nvjpeg_sidecar() -> None:
    """Preload nvidia-nvjpeg-cu12's libnvjpeg for the GPU Linux wheel."""
    if sys.platform != "linux" or _runtime_flavor() != "gpu":
        return

    import ctypes
    from importlib.resources import files

    override = os.environ.get("SPARROW_ENGINE_NVJPEG_LIBRARY_PATH")
    if override:
        try:
            ctypes.CDLL(override, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
        return

    try:
        lib_dir = files("nvidia.nvjpeg") / "lib"
        candidate = lib_dir / "libnvjpeg.so.12"
        if candidate.is_file():
            ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
    except (ModuleNotFoundError, FileNotFoundError, OSError, TypeError):
        pass


def _preload_cuda_runtime_sidecars() -> None:
    """Preload CUDA runtime libs (cuDNN, cuBLAS, cuRAND, cuFFT) for the
    GPU Linux wheel from `nvidia-*-cu12` PyPI packages.

    ORT's CUDA EP dlopens `libcudnn.so.9` + `libcublas.so.12` +
    `libcurand.so.10` + `libcufft.so.11` at first inference. Without these
    preloads end users would need to set LD_LIBRARY_PATH manually at every
    launch (the gap surfaced when E.7 of the Phase E manual test ran against
    the TestPyPI wheel in a fresh venv, 2026-05-25). Mirrors the nvjpeg
    sidecar pattern.

    Preload semantics: `ctypes.CDLL(path, mode=RTLD_GLOBAL)` registers the
    library's symbols in the global symbol table, so ORT's subsequent
    `dlopen("libcudnn.so.9")` (by SONAME, no path) finds the already-loaded
    handle without needing the directory on LD_LIBRARY_PATH.

    Override via `SPARROW_ENGINE_CUDA_RUNTIME_PATH` (colon-separated list of
    lib dirs) — useful for system-CUDA installs or non-standard layouts.
    """
    if sys.platform != "linux" or _runtime_flavor() != "gpu":
        return

    import ctypes
    from importlib.resources import files

    def _preload_dir(d: Union[str, Path]) -> None:
        p = Path(d)
        if not p.is_dir():
            return
        # Sort so `libfoo.so.<major>` loads after any sub-libs the resolver
        # needs (alphabetical ordering does this reliably for the cuDNN /
        # cuBLAS family — `libcudnn_adv.so.9` precedes `libcudnn.so.9`).
        for entry in sorted(p.iterdir()):
            name = entry.name
            if name.startswith("lib") and ".so." in name and entry.is_file():
                try:
                    ctypes.CDLL(str(entry), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    override = os.environ.get("SPARROW_ENGINE_CUDA_RUNTIME_PATH")
    if override:
        for d in override.split(os.pathsep):
            _preload_dir(d)
        return

    for pkg in ("nvidia.cudnn", "nvidia.cublas", "nvidia.curand", "nvidia.cufft"):
        try:
            _preload_dir(str(files(pkg) / "lib"))
        except (ModuleNotFoundError, FileNotFoundError, OSError, TypeError):
            pass


def _configure_nvjpeg2k_nvtiff_paths() -> None:
    """Point GPU JPEG 2000 / TIFF decoding at the optional pip packages
    `nvidia-nvjpeg2k-cu12` / `nvidia-nvtiff-cu12`, if installed.

    The native module loads nvJPEG2000 / nvTIFF on first use from
    `SPARROW_ENGINE_NVJPEG2K_LIBRARY_PATH` / `SPARROW_ENGINE_NVTIFF_LIBRARY_PATH`.
    A user-set value is left alone. Silent on failure.
    """
    if _runtime_flavor() != "gpu":
        return

    from importlib.resources import files

    windows = sys.platform == "win32"
    for env_var, pkg, filename in (
        ("SPARROW_ENGINE_NVJPEG2K_LIBRARY_PATH", "nvidia.nvjpeg2k",
         "nvjpeg2k_0.dll" if windows else "libnvjpeg2k.so.0"),
        ("SPARROW_ENGINE_NVTIFF_LIBRARY_PATH", "nvidia.nvtiff",
         "nvtiff_0.dll" if windows else "libnvtiff.so.0"),
    ):
        if os.environ.get(env_var):
            continue
        try:
            candidate = files(pkg) / ("bin" if windows else "lib") / filename
            if candidate.is_file():
                os.environ[env_var] = str(candidate)
        except (ModuleNotFoundError, FileNotFoundError, OSError, TypeError):
            pass


_preload_nvjpeg_sidecar()
_preload_cuda_runtime_sidecars()
_configure_nvjpeg2k_nvtiff_paths()


# -------------------------------------------------------------------------
# RP-3 (2026-05-23): ORT dylib discovery shim.
#
# The native `_sparrow_engine_core` cdylib is built with `ort/load-dynamic`,
# which makes the `ort` crate dlopen `libonnxruntime` at first ORT call
# rather than DT_NEEDED-linking it at process load. With no env override
# `ort` falls back to a bare name (`libonnxruntime.so` / `.dylib` /
# `onnxruntime.dll`) — none of which pip wheels for `onnxruntime` ship
# directly (pip ships `libonnxruntime.so.X.Y.Z` only on Linux), so an
# unaided import would dlopen-fail.
#
# Fix: locate the versioned ORT dylib inside the user's pip-installed
# `onnxruntime` (or `onnxruntime-gpu`) and set ``ORT_DYLIB_PATH`` to its
# absolute path BEFORE the native module is imported. This eliminates the
# MT-4.1-15 manual ``ln -sf libonnxruntime.so.X.Y.Z libonnxruntime.so.1``
# workaround that every end user used to have to run by hand.
#
# Respects an explicit user override: if ``ORT_DYLIB_PATH`` is already set
# in the environment (any non-empty value), we leave it alone. This lets
# users point at a custom-built ORT, a system package, or a manylinux
# wheel sitting outside `site-packages`.
# -------------------------------------------------------------------------

def _discover_ort_dylib() -> Optional[str]:
    """Locate the versioned `libonnxruntime` shipped by pip's onnxruntime.

    Returns the absolute path as a string, or ``None`` if discovery fails
    (e.g. ``onnxruntime`` not installed, unknown layout). Caller is
    responsible for the fallback: leaving ``ORT_DYLIB_PATH`` unset lets
    ``ort`` try its platform-default name and surface a clearer error than
    a path we guessed wrong.
    """
    try:
        import onnxruntime  # type: ignore[import-not-found]
    except ImportError:
        return None

    ort_pkg = Path(onnxruntime.__file__).parent  # .../site-packages/onnxruntime
    capi = ort_pkg / "capi"
    if not capi.is_dir():
        return None

    # ort 2.0.0-rc.12 dlopens via libloading; on each platform it expects
    # the platform-specific extension. pip wheels ship versioned files:
    #   Linux   : libonnxruntime.so.X.Y.Z      (e.g. libonnxruntime.so.1.25.1)
    #   macOS   : libonnxruntime.X.Y.Z.dylib   (e.g. libonnxruntime.1.25.1.dylib)
    #   Windows : onnxruntime.dll              (no version suffix; ships as-is)
    if sys.platform == "win32":
        candidate = capi / "onnxruntime.dll"
        return str(candidate) if candidate.is_file() else None

    if sys.platform == "darwin":
        # Match libonnxruntime.<version>.dylib OR libonnxruntime.dylib.
        # pip's onnxruntime ships the versioned form; bare form is rare.
        for pattern in ("libonnxruntime.*.dylib", "libonnxruntime.dylib"):
            matches = sorted(capi.glob(pattern))
            if matches:
                return str(matches[-1])  # highest version
        return None

    # Linux + other ELF platforms.
    # Glob highest-versioned libonnxruntime.so.X.Y.Z. Fall back to bare .so
    # only as a last resort (most pip wheels don't ship the unversioned one).
    matches = sorted(capi.glob("libonnxruntime.so.*"))
    matches = [m for m in matches if not m.is_symlink()]  # prefer real files
    if matches:
        return str(matches[-1])
    bare = capi / "libonnxruntime.so"
    return str(bare) if bare.is_file() else None


def _configure_ort_dylib_path() -> None:
    """Populate ``ORT_DYLIB_PATH`` if unset. Idempotent. Silent on failure."""
    if os.environ.get("ORT_DYLIB_PATH"):
        return  # respect user override
    discovered = _discover_ort_dylib()
    if discovered is not None:
        os.environ["ORT_DYLIB_PATH"] = discovered


_configure_ort_dylib_path()


from sparrow_engine._sparrow_engine_core import (
    AudioClass,
    AudioEvent,
    AudioEventResult,
    AudioResult,
    AudioSegment,
    BBox,
    EmbedPartialFailureError,
    EmbedAllFailedError,
    SparrowEngineError,
    TrtUnsupportedHardware,
    Classification,
    ClassifyResult,
    EmbedResult,
    Detection,
    DetectResult,
    ModelInfo,
    PipelineCropRegion,
    PipelineDetection,
    PipelineFailure,
    PipelineProvenance,
    PipelineResult,
    PipelineStageProvenance,
    PyEngine,
)
from sparrow_engine._sparrow_engine_core import day_night as _day_night_core
from sparrow_engine._sparrow_engine_core import export_results as _export_core
from sparrow_engine._sparrow_engine_core import hash_file as _hash_file_core
from sparrow_engine._sparrow_engine_core import summarize as _summarize_core
from sparrow_engine._sparrow_engine_core import verify_model as _verify_model_core
from sparrow_engine._sparrow_engine_core import visualize as _visualize_core
from sparrow_engine._sparrow_engine_core import visualize_audio as _visualize_audio_core
from sparrow_engine.zoo import (
    ZooError,
    ZooModel,
    download_model,
    download_models,
    zoo_models,
)
from sparrow_engine.video import (
    FrameResult,
    detect_video,
    detect_webcam,
    draw_detections,
    export_video,
    iter_video,
)

__all__ = [
    # Version (single-sourced from wheel METADATA via importlib.metadata)
    "__version__",
    # Functions
    "init",
    "detect",
    "classify",
    "embed",
    "embed_with_meta",
    "embed_aligned",
    "embed_aligned_with_meta",
    "detect_audio",
    "detect_audio_events",
    "pipeline",
    "list_models",
    "list_models_extended",
    "model_info",
    "active_device",
    # Phase 3 standalone functions
    "hash_file",
    "day_night",
    "verify_model",
    "summarize",
    # Phase 3 viz/export
    "visualize",
    "visualize_audio",
    "export",
    # Model zoo download (pure Python, stdlib only)
    "zoo_models",
    "download_models",
    "download_model",
    "ZooModel",
    "ZooError",
    # Video and camera inference (needs the [video] extra)
    "FrameResult",
    "detect_video",
    "iter_video",
    "detect_webcam",
    "draw_detections",
    "export_video",
    # Types (re-exported for isinstance checks and type annotations)
    "BBox",
    "Detection",
    "DetectResult",
    "Classification",
    "ClassifyResult",
    "EmbedResult",
    "AudioClass",
    "AudioEvent",
    "AudioEventResult",
    "AudioSegment",
    "AudioResult",
    "PipelineCropRegion",
    "PipelineDetection",
    "PipelineFailure",
    "PipelineProvenance",
    "PipelineResult",
    "PipelineStageProvenance",
    "ModelInfo",
    "SparrowEngineError",
    "EmbedPartialFailureError",
    "EmbedAllFailedError",
    "TrtUnsupportedHardware",
    # Callback alias
    "ProgressCallback",
]

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
_AUDIO_EXTS = {".wav"}  # sparrow-engine-core uses hound (WAV only); expand when more codecs are added
_LOG = logging.getLogger(__name__)

_engine: Optional[PyEngine] = None
_engine_lock = threading.Lock()


def _default_model_dir() -> str:
    """Default model directory: ``SPARROW_ENGINE_MODEL_DIR`` or ``~/.sparrow-engine/models``."""
    return os.environ.get(
        "SPARROW_ENGINE_MODEL_DIR", str(Path.home() / ".sparrow-engine" / "models")
    )


def _get_engine() -> PyEngine:
    """Return the global engine, creating it lazily with env-var defaults."""
    global _engine
    if _engine is not None:
        return _engine
    with _engine_lock:
        if _engine is not None:
            return _engine
        device = os.environ.get("SPARROW_ENGINE_DEVICE", "auto")
        model_dir = _default_model_dir()
        _engine = PyEngine(device=device, model_dir=model_dir)
        return _engine


def _path_to_str(path: Union[str, Path]) -> str:
    return os.fsdecode(os.fspath(path))


def _resolve_inputs(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    extensions: set[str],
    recursive: bool = False,
    preserve_order: bool = True,
) -> list[str]:
    """Normalize input to a list of file paths.

    Accepts a single path (str or Path), a directory (expands to matching
    files), or a list of paths. When ``recursive`` is True, directories
    are traversed recursively.

    By default the caller's list order is kept and only the files discovered
    *within* each directory/glob expansion are sorted for determinism, so
    results line up with the requested inputs. ``preserve_order=False`` sorts
    the full list (the behavior before 0.1.31).
    """
    if isinstance(input, (str, Path)):
        input = [input]
    files: list[str] = []
    for item in input:
        p = Path(item)
        if p.is_dir():
            if recursive:
                matched = [
                    str(f) for f in p.rglob("*") if f.suffix.lower() in extensions
                ]
            else:
                matched = [
                    str(f) for f in p.iterdir() if f.suffix.lower() in extensions
                ]
            files.extend(sorted(matched) if preserve_order else matched)
        elif any(ch in str(item) for ch in "*?["):
            matched = []
            for match in glob.glob(str(item), recursive=recursive):
                f = Path(match)
                if f.is_file() and f.suffix.lower() in extensions:
                    matched.append(str(f))
            files.extend(sorted(matched) if preserve_order else matched)
        else:
            files.append(str(p))
    return files if preserve_order else sorted(files)


# -------------------------------------------------------------------------
# Default model-id resolution for the ``model``-optional detection commands.
#
# ``detect`` / ``detect_audio`` accept an omitted (``None``) model, mirroring
# the ``spe detect`` / ``spe detect-audio`` CLI, which resolve a default when
# ``--model`` is not supplied. Keeping the Python facade and the CLI in step
# satisfies the Phase 2.5 functionality-consistency rule (the two front-ends
# expose the same function set with the same conventions).
#
# ``ModelInfo.default`` marks the catalog default *for its model type* (from
# the manifest ``[model].default``; see sparrow-engine-types). The resolver
# therefore accepts only a default whose ``model_type`` belongs to the task's
# family — an audio default is never substituted for an image ``detect()``,
# nor vice versa. Each family tuple is ordered by preference: a standard
# detector ahead of an overhead detector, an audio detector ahead of an audio
# classifier.
_DETECTION_MODEL_TYPES = ("detector", "overhead_detector")
_AUDIO_MODEL_TYPES = ("audio_detector", "audio_classifier")
_AUDIO_EVENT_MODEL_TYPES = ("audio_event_detector",)

# Stable per-task fallback ids — the canonical ids the CLI falls back to when
# ``--model`` is omitted and no catalog default is resolved. The detector id
# matches sparrow-engine-cli ``DEFAULT_DETECTOR_MODEL_ID`` (the tail of
# ``select_detect_model_id``); the audio id matches ``cmd_detect_audio``'s
# fallback. Both are current catalog ids. Used only as the last resort, when no
# catalog default of the right type is installed.
_DEFAULT_DETECT_MODEL = "MDV6-yolov10-e"
_DEFAULT_AUDIO_MODEL = "md-audiobirds-v1"


def _resolve_default_model(
    model: Optional[str],
    allowed_types: tuple[str, ...],
    fallback_id: str,
) -> str:
    """Resolve the model id for a detection-family command.

    Precedence:

    1. An explicit ``model`` argument — used verbatim, never second-guessed.
    2. The catalog default whose ``model_type`` is in ``allowed_types``
       (``ModelInfo.default`` marks the default for its type). A default of
       the wrong type is ignored, never substituted for this task.
    3. ``fallback_id`` — the same stable id the CLI falls back to.

    This only selects the id string; the engine call that follows still
    raises the usual typed :class:`SparrowEngineError` (or a subclass) if the
    id is unknown or the model cannot be loaded, so error behavior is
    unchanged.
    """
    if model is not None:
        return model
    default_by_type = {
        info.model_type: info.id
        for info in _get_engine().list_models()
        if info.default
    }
    for model_type in allowed_types:
        if model_type in default_by_type:
            return default_by_type[model_type]
    return fallback_id


# -------------------------------------------------------------------------
# Public inference + utility functions
# -------------------------------------------------------------------------


def init(device: str = "auto", model_dir: Optional[str] = None) -> None:
    """Explicitly initialize the engine.

    Optional — the engine auto-initializes on first inference call using
    ``SPARROW_ENGINE_DEVICE`` (default ``auto``) and ``SPARROW_ENGINE_MODEL_DIR`` (default
    ``~/.sparrow-engine/models``).
    """
    global _engine
    with _engine_lock:
        if model_dir is None:
            model_dir = _default_model_dir()
        _engine = None  # Drop old engine first → ENGINE_EXISTS = false
        _engine = PyEngine(device=device, model_dir=model_dir)


_CHANNEL_ORDERS = ("rgb", "bgr")


def _is_image_array_input(input: object) -> bool:  # noqa: A002
    """True for an ndarray or a non-empty list/tuple made only of ndarrays.

    A list mixing arrays and paths is rejected rather than guessed at. A 1-D
    array of path strings or ``os.PathLike`` objects is a path list, not an
    image (see :func:`_path_vector_to_list`).
    """
    if isinstance(input, np.ndarray):
        return True
    if isinstance(input, (list, tuple)) and input:
        kinds = {isinstance(item, np.ndarray) for item in input}
        if kinds == {True}:
            return True
        if len(kinds) > 1:
            raise TypeError(
                "detect() input must be all image paths or all NumPy arrays, not a mix"
            )
    return False


def _path_vector_to_list(arr: np.ndarray) -> Optional[list]:
    """Return a 1-D array of paths as a list, or ``None`` if it is not one.

    Unicode (``<U``) arrays and ``object`` arrays whose items are all ``str``
    or ``os.PathLike`` qualify. Numeric arrays never do, so they still reach
    image validation and its dtype/shape errors.
    """
    if arr.ndim != 1:
        return None
    if arr.dtype.kind == "U":
        return arr.tolist()
    if arr.dtype.kind == "O":
        items = arr.tolist()
        if all(isinstance(item, (str, os.PathLike)) for item in items):
            return items
    return None


def _validate_image_array(arr: np.ndarray, index: int) -> np.ndarray:
    """Check one in-memory image: ``uint8`` with shape ``H x W x 3``."""
    if arr.dtype != np.uint8:
        raise TypeError(
            f"image array {index}: expected dtype uint8, got {arr.dtype}; "
            "convert with arr.astype(np.uint8) after scaling to 0-255"
        )
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"image array {index}: expected shape H x W x 3 (3 color channels), "
            f"got {arr.shape}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"image array {index}: shape H x W x 3 needs non-zero height and width, "
            f"got {arr.shape}"
        )
    return arr


def detect(
    input: Union[  # noqa: A002
        str, Path, list[Union[str, Path]], np.ndarray, list[np.ndarray]
    ],
    model: Optional[str] = None,
    threshold: Optional[float] = None,
    max_detections: Optional[int] = None,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
    channel_order: Optional[str] = None,
) -> list[DetectResult]:
    """Run object detection on one or more images.

    ``input`` can be a file path, directory, or list of paths.
    When ``recursive`` is True, directories are traversed recursively.
    Always returns ``list[DetectResult]``, even for a single image.

    ``input`` can also be an already-decoded image: a ``uint8`` NumPy array of
    shape ``H x W x 3``, or a list of such arrays. Arrays are passed to the
    engine as raw pixels in memory (no temporary files, no re-encoding), and
    any strides are accepted (for example ``frame[:, :, ::-1]``). The result
    list has exactly one entry per array, in input order; ``path`` is
    ``"<array:N>"`` and ``image_size`` is ``(width, height)``. An array that
    fails inference raises :class:`SparrowEngineError` instead of being
    skipped. Pixels are read as RGB by default; pass ``channel_order="bgr"``
    for OpenCV frames. ``channel_order`` applies only to array input.

    ``model`` is optional. When omitted (or ``None``) the engine's catalog
    default detector is used, falling back to ``"MDV6-yolov10-e"``
    when no detector is flagged default — the same model the ``spe detect``
    CLI resolves when ``--model`` is omitted. Pass an explicit id to force a
    specific detector.

    ``threshold`` defaults to ``None``, which defers to the manifest's
    ``[postprocessing] confidence_threshold`` (typically 0.2 for YOLO-family
    models). Pass an explicit float to override.

    If ``progress_callback`` is provided, it is called once per file after
    its inference attempt resolves, with ``(index, total, filename)``.
    ``index`` is 0-based. Raising from the callback aborts the batch.
    """
    if isinstance(input, np.ndarray):
        paths = _path_vector_to_list(input)
        if paths is not None:
            input = paths
    if _is_image_array_input(input):
        arrays = [input] if isinstance(input, np.ndarray) else list(input)
        for index, arr in enumerate(arrays):
            _validate_image_array(arr, index)
        order = "rgb" if channel_order is None else channel_order
        if not isinstance(order, str) or order.lower() not in _CHANNEL_ORDERS:
            raise ValueError(
                f"channel_order must be 'rgb' or 'bgr', got {channel_order!r}"
            )
        model_id = _resolve_default_model(
            model, _DETECTION_MODEL_TYPES, _DEFAULT_DETECT_MODEL
        )
        return _get_engine().detect_arrays(
            arrays,
            model_id,
            threshold,
            max_detections,
            order.lower(),
            progress_callback,
        )
    if channel_order is not None:
        # An empty batch carries no evidence of being path input, so a valid
        # channel_order is accepted for it and yields the same [] as without.
        if isinstance(input, (list, tuple)) and not input:
            if (
                not isinstance(channel_order, str)
                or channel_order.lower() not in _CHANNEL_ORDERS
            ):
                raise ValueError(
                    f"channel_order must be 'rgb' or 'bgr', got {channel_order!r}"
                )
        else:
            raise ValueError(
                "channel_order applies only to NumPy array input; "
                "image files are always decoded as RGB"
            )
    paths = _resolve_inputs(input, _IMAGE_EXTS, recursive=recursive)
    model_id = _resolve_default_model(
        model, _DETECTION_MODEL_TYPES, _DEFAULT_DETECT_MODEL
    )
    return _get_engine().detect(
        paths, model_id, threshold, max_detections, progress_callback
    )


def classify(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: str,
    top_k: int = 5,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[ClassifyResult]:
    """Run image classification on one or more images.

    ``input`` can be a file path, directory, or list of paths.
    When ``recursive`` is True, directories are traversed recursively.
    Always returns ``list[ClassifyResult]``, even for a single image.

    If ``progress_callback`` is provided, it is called once per file after
    its inference attempt resolves, with ``(index, total, filename)``.
    ``index`` is 0-based. Raising from the callback aborts the batch.
    """
    paths = _resolve_inputs(input, _IMAGE_EXTS, recursive=recursive)
    return _get_engine().classify(paths, model, top_k, progress_callback)


def embed(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: str,
    *,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> np.ndarray:
    """Compute image embeddings as a NumPy array.

    ``input`` can be a file path, directory, glob pattern, or list of paths.
    A single file path returns shape ``[dim]``; directories, glob patterns,
    and lists return shape ``[N, dim]``. The dtype is ``float32`` and the returned array is
    owned and writable.

    This bare array intentionally drops identity fields such as
    ``embedding_version`` and ``model_hash``. Pin identity with
    ``model_info(model)`` or use ``embed_with_meta()`` before sending vectors
    to sparrow-data or any persistent embedding index.

    Preserves caller order and **fails closed**: any failed file raises
    (``EmbedPartialFailureError`` on partial failure, ``EmbedAllFailedError``
    when all fail). Use ``embed_aligned()`` for a per-input list that keeps a
    ``None`` slot for each failed file instead of raising.
    """
    single_file_input = isinstance(input, (str, Path)) and Path(input).is_file()
    results = embed_with_meta(
        input, model, recursive=recursive, progress_callback=progress_callback
    )
    result_list = results if isinstance(results, list) else [results]
    if not result_list:
        return np.empty((0, 0), dtype="<f4")
    if single_file_input:
        return np.array(result_list[0].vector, dtype="<f4", copy=True)
    return np.stack([np.asarray(r.vector, dtype="<f4") for r in result_list]).astype(
        "<f4", copy=True
    )


def embed_with_meta(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: str,
    *,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> Union[EmbedResult, list[EmbedResult]]:
    """Compute image embeddings and keep the full identity metadata.

    Preserves caller order and **fails closed**: if any requested file fails,
    this raises rather than silently dropping it — ``EmbedPartialFailureError``
    when only some inputs fail, ``EmbedAllFailedError`` when every input fails.
    Use ``embed_aligned_with_meta()`` to keep a ``None`` slot per failed input
    instead of raising.

    A single file path returns one :class:`EmbedResult`; directories, glob
    patterns, and lists return ``list[EmbedResult]`` in the requested order.
    """
    single_path_input = isinstance(input, (str, Path))
    single_file_input = single_path_input and Path(input).is_file()
    if single_path_input and not Path(input).exists() and not any(ch in str(input) for ch in "*?["):
        raise SparrowEngineError("No image files found.")
    paths = _resolve_inputs(input, _IMAGE_EXTS, recursive=recursive, preserve_order=True)
    if single_path_input and not paths and not Path(input).is_dir():
        raise SparrowEngineError("No image files found.")
    # No-op on a genuinely empty resolution (empty list, empty directory,
    # no-match glob in a list). Return without touching the engine so an empty
    # request neither loads the model nor raises when it is unavailable — the
    # native ``embed_aligned_native`` loads the model before its (empty) chunk
    # loop. The single-string missing/no-match-glob and single-missing-path
    # cases already raised above (fail-closed) and never reach here.
    if not paths:
        return []
    # Delegate to the native fail-closed strict path, which preserves input
    # order, raises EmbedPartialFailureError / EmbedAllFailedError on failure,
    # and fires ``progress_callback`` once per file in caller order.
    results = _get_engine().embed(paths, model, progress_callback)
    if single_file_input:
        if not results:
            raise SparrowEngineError("No image files found.")
        return results[0]
    return results


def embed_aligned(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: str,
    *,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[Optional[np.ndarray]]:
    """Compute image embeddings with one slot per requested input.

    Returns a list the same length and order as the resolved inputs: a
    ``float32`` owned/writable :class:`numpy.ndarray` for each success and
    ``None`` for each failed file, so positional matching against the inputs
    stays safe. Raises :class:`EmbedAllFailedError` only when *every* input
    fails. This is the bare-vector counterpart to :func:`embed`; because
    ``None`` slots cannot be stacked it returns a per-input list, not a stacked
    matrix.
    """
    results = embed_aligned_with_meta(
        input, model, recursive=recursive, progress_callback=progress_callback
    )
    return [
        None if r is None else np.array(r.vector, dtype="<f4", copy=True)
        for r in results
    ]


def embed_aligned_with_meta(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: str,
    *,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[Optional[EmbedResult]]:
    """Compute image embeddings with full identity metadata, one slot per input.

    Returns ``list[Optional[EmbedResult]]`` the same length and order as the
    resolved inputs, with ``None`` for each failed file so positional matching
    stays safe. Raises :class:`EmbedAllFailedError` only when *every* input
    fails. This is the identity-preserving counterpart to
    :func:`embed_with_meta`; unlike it, a single-file input still returns a
    one-element list (never an unwrapped scalar) so the positional contract is
    uniform.
    """
    single_path_input = isinstance(input, (str, Path))
    if single_path_input and not Path(input).exists() and not any(ch in str(input) for ch in "*?["):
        raise SparrowEngineError("No image files found.")
    paths = _resolve_inputs(input, _IMAGE_EXTS, recursive=recursive, preserve_order=True)
    if single_path_input and not paths and not Path(input).is_dir():
        raise SparrowEngineError("No image files found.")
    # No-op on a genuinely empty resolution (see ``embed_with_meta``): return an
    # empty positional list without invoking the engine, so no model load
    # occurs. Single-string missing/no-match-glob inputs already raised above.
    if not paths:
        return []
    return _get_engine().embed_aligned(paths, model, progress_callback)


def detect_audio(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: Optional[str] = None,
    threshold: Optional[float] = None,
    recursive: bool = False,
    stride_s: Optional[float] = None,
    segment_duration_s: Optional[float] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[AudioResult]:
    """Run audio detection on one or more audio files.

    ``input`` can be a file path, directory, or list of paths.
    When ``recursive`` is True, directories are traversed recursively.
    Always returns ``list[AudioResult]``, even for a single file.

    ``model`` is optional. When omitted (or ``None``) the catalog default
    audio model is used, falling back to ``"md-audiobirds-v1"`` when none is
    flagged default — the same model the ``spe detect-audio`` CLI resolves
    when ``--model`` is omitted. Pass an explicit id to force a specific audio
    model.

    ``stride_s`` and ``segment_duration_s`` override the manifest defaults.
    Stride is always engine-controlled. Segment duration is honored by
    mel-spectrogram audio models with a dynamic ONNX time-axis (e.g.
    ``md-audiobirds-v1``); silently ignored by raw-audio classifiers whose
    ONNX input is fixed-size (e.g. ``perch-v2``'s ``[batch, 160000]``) —
    the window is an upstream architecture constraint for those models.

    If ``progress_callback`` is provided, it is called once per file after
    its inference attempt resolves, with ``(index, total, filename)``.
    ``index`` is 0-based. Raising from the callback aborts the batch.
    """
    paths = _resolve_inputs(input, _AUDIO_EXTS, recursive=recursive)
    model_id = _resolve_default_model(
        model, _AUDIO_MODEL_TYPES, _DEFAULT_AUDIO_MODEL
    )
    return _get_engine().detect_audio(
        paths,
        model_id,
        threshold,
        stride_s,
        segment_duration_s,
        progress_callback,
    )


def detect_audio_events(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    model: Optional[str] = None,
    detection_threshold: Optional[float] = None,
    classification_threshold: Optional[float] = None,
    max_events: Optional[int] = None,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> list[AudioEventResult]:
    """Detect localized time-frequency events in one or more WAV files.

    ``model`` may be omitted when the catalog has a default
    ``audio_event_detector``. Unlike ordinary audio detection, there is no
    hard-coded fallback event model because event taxonomies and geographic
    scopes are model-specific.
    """
    paths = _resolve_inputs(input, _AUDIO_EXTS, recursive=recursive)
    model_id = model
    if model_id is None:
        model_id = next(
            (
                info.id
                for info in _get_engine().list_models()
                if info.default
                and info.model_type in _AUDIO_EVENT_MODEL_TYPES
            ),
            None,
        )
    if model_id is None:
        raise SparrowEngineError(
            "No default audio event model is available; pass model='<id>'."
        )
    return _get_engine().detect_audio_events(
        paths,
        model_id,
        detection_threshold,
        classification_threshold,
        max_events,
        progress_callback,
    )


def pipeline(
    input: Union[str, Path, list[Union[str, Path]]],  # noqa: A002
    detector: Optional[str] = None,
    classifier: Optional[str] = None,
    threshold: Optional[float] = None,
    top_k: int = 5,
    recursive: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
    *,
    pipeline_id: Optional[str] = None,
) -> list[PipelineResult]:
    """Run detect-then-classify pipeline on one or more images.

    Supply either ``pipeline_id`` for a named pipeline or both ``detector`` and
    ``classifier`` for an ad-hoc pipeline.
    When ``recursive`` is True, directories are traversed recursively.
    Always returns ``list[PipelineResult]``, even for a single image.

    If ``progress_callback`` is provided, it is called once per file after
    its inference attempt resolves, with ``(index, total, filename)``.
    ``index`` is 0-based. Raising from the callback aborts the batch.
    """
    paths = _resolve_inputs(input, _IMAGE_EXTS, recursive=recursive)
    return _get_engine().pipeline(
        paths,
        detector,
        classifier,
        threshold,
        top_k,
        progress_callback,
        pipeline_id,
    )


def list_models() -> list[ModelInfo]:
    """List all available models in the model directory."""
    return _get_engine().list_models()


def list_models_extended() -> list[ModelInfo]:
    """List models with optional encoder metadata when present."""
    return list_models()


def model_info(model_id: str) -> ModelInfo:
    """Get info for a specific model by ID.

    Raises ``SparrowEngineError`` if the model is not found.
    """
    return _get_engine().model_info(model_id)


def active_device() -> str:
    """Return the active compute device (``"cpu"``, ``"cuda:0"``, etc.)."""
    return _get_engine().active_device()


# -------------------------------------------------------------------------
# Phase 3 standalone functions (no engine initialization)
# -------------------------------------------------------------------------


def hash_file(path: Union[str, Path]) -> str:
    """Compute SHA-256 hash of a file. No engine initialization required."""
    return _hash_file_core(str(path))


def day_night(path: Union[str, Path]) -> dict:
    """Classify an image as day or night. No engine initialization required.

    Returns ``{"classification": "day"|"night", "mean_brightness": float}``.
    """
    return _day_night_core(str(path))


def verify_model(
    model_id: str, model_dir: Optional[Union[str, Path]] = None
) -> dict:
    """Verify a model's integrity against manifest checksums.

    No engine initialization required. Resolves ``model_dir`` from
    ``SPARROW_ENGINE_MODEL_DIR`` env var or ``~/.sparrow-engine/models`` if not provided.

    Returns a dict with ``"status"`` key (``"ok"``, ``"no_checksum"``,
    ``"size_mismatch"``, ``"checksum_mismatch"``).
    """
    if model_dir is None:
        model_dir = _default_model_dir()
    return _verify_model_core(str(model_dir), model_id)


def summarize(results: list[DetectResult]) -> dict:
    """Summarize detection results. No engine initialization required.

    Returns a dict with total_images, images_with_detections, empty_images,
    total_detections, confidence stats (confidence_min / confidence_max /
    confidence_mean), and a per-category breakdown where each entry carries
    count plus confidence_min / confidence_max / confidence_mean.
    """
    return _summarize_core(results)


# -------------------------------------------------------------------------
# Phase 3 viz/export
# -------------------------------------------------------------------------


def _pairs(items: list) -> list[tuple[str, object]]:
    """Accept ``(path, result)`` pairs (tuple or 2-item list) or results that carry ``.path``."""
    out = []
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            p, r = item
        else:
            p, r = item.path, item
        out.append((_path_to_str(p), r))
    return out


def visualize(
    items: list[
        Union[
            DetectResult,
            ClassifyResult,
            PipelineResult,
            tuple[Union[str, Path], Union[DetectResult, ClassifyResult, PipelineResult]],
        ]
    ],
    output_dir: Optional[Union[str, Path]] = None,
    show_labels: bool = False,
) -> list[bytes]:
    """Render bounding box visualizations for a batch of results.

    Each item is a result (its ``.path`` names the image) or a
    ``(path, result)`` pair.

    No engine initialization required. Returns ``list[bytes]`` with encoded
    image bytes — JPEG for ``.jpg``/``.jpeg`` inputs, PNG for all other
    inputs (including PNG and unknown extensions; PNG is lossless).
    If ``output_dir`` is set, also saves to disk with directory mirroring.

    ``show_labels=True`` renders ``"{label} {conf:.2}"`` text above each
    bbox using the bundled DejaVu Sans font. Default off (clean overlays).
    """
    converted = _pairs(items)
    out = _path_to_str(output_dir) if output_dir is not None else None
    return _visualize_core(converted, out, show_labels)


def visualize_audio(
    items: list[Union[AudioResult, tuple[Union[str, Path], AudioResult]]],
    output_dir: Optional[Union[str, Path]] = None,
    smooth: bool = False,
    show_windows: bool = False,
    show_ranges: bool = True,
) -> list[list[bytes]]:
    """Render audio detection visualization layers for a batch.

    Mirrors :func:`visualize` but for :class:`AudioResult`. Non-empty calls
    automatically initialize the engine on first use via ``_get_engine()``;
    explicit :func:`init` is optional and lets callers choose device/model_dir.
    The engine supplies audio preprocess config via each result's ``model_id``;
    each :class:`AudioResult` carries the effective window/stride used during
    detection, including runtime overrides.

    Returns ``list[list[bytes]]`` — outer list one entry per input item;
    inner list holds encoded PNG bytes for every layer rendered in render
    order (3-5 layers depending on options/ranges):

    * ``01_spec`` — raw spectrogram, no overlays
    * ``02_segments`` — per-slot confidence (no blur)
    * ``02_segments_windows`` — only when ``show_windows=True``
    * ``03_heatmap`` — smoothed heatmap when ``smooth=True``, else identical to 02
    * ``04_full`` — heatmap + cyan range bars (only when ``show_ranges=True``)

    If ``output_dir`` is set, also writes files using directory mirroring
    with filenames ``{stem}_{layer_name}.png``.
    """
    if not items:
        return []
    converted = _pairs(items)
    out = _path_to_str(output_dir) if output_dir is not None else None
    engine = _get_engine()
    return _visualize_audio_core(engine, converted, out, smooth, show_windows, show_ranges)


def export(
    items: list[
        Union[
            DetectResult,
            PipelineResult,
            tuple[Union[str, Path], Union[DetectResult, PipelineResult]],
        ]
    ],
    format: str,  # noqa: A002
    output: Optional[Union[str, Path]] = None,
    model_id: Optional[str] = None,
) -> str:
    """Export detection/pipeline results to megadet, coco, or csv format.

    Each item is a result (its ``.path`` names the image) or a
    ``(path, result)`` pair.

    No engine initialization required. Always returns ``str`` (formatted
    content). If ``output`` is set, also writes to file. ``model_id`` is
    required for megadet format.
    """
    converted = _pairs(items)
    out = str(output) if output is not None else None
    return _export_core(converted, format, out, model_id)
