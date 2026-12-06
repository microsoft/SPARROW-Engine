"""In-memory NumPy image input for ``sparrow_engine.detect``.

Test strategy
-------------
Callers that already hold decoded frames (OpenCV, PIL, video readers,
AddaxAI-style pipelines) must be able to call ``detect`` on a ``uint8``
``H x W x 3`` array, or a list of them, without encoding to disk first.

What these tests prove, with a real model and real inference:

* Default channel order is RGB: ``detect(rgb_array)`` returns exactly the
  detections of the same pixels written losslessly to PNG and passed by path.
  A lossless PNG reference is used (not the source JPEG) so decoder
  differences cannot hide or fake a mismatch.
* ``channel_order="bgr"`` makes a BGR array (OpenCV convention) equivalent to
  the RGB array; omitting it on a BGR array is NOT equivalent (the model is
  sensitive to channel order, checked in the test itself).
* A list of arrays returns one result per array, in input order.
* ``image_size`` reports ``(width, height)``, catching an HWC/WHC transpose.
* Non-contiguous views (``arr[:, :, ::-1]``) are accepted.
* No disk intermediates: Python temp-file APIs and ``PIL.Image.save`` are
  disabled during the call, and the temp dir and cwd stay empty.
* Wrong dtype / channel count is rejected with ``TypeError``/``ValueError``.
* A 1-D NumPy array of *paths* (``object`` dtype holding ``Path`` objects, or a
  unicode ``<U`` array) is a path list, not an image: it returns the same
  results, in the same order, as the equivalent ``list[str]`` of paths.
* ``detect([], channel_order="bgr")`` returns ``[]`` like ``detect([])``; an
  empty batch carries no evidence of being path input, so ``channel_order``
  must not be rejected for it.

Real-inference tests need an installed detector and a camera-trap image with
at least one detection:

    SPARROW_ENGINE_TEST_IMAGE=/path/to/camera_trap.jpg
    SPARROW_ENGINE_TEST_DETECTOR=MDV6-yolov10-e   (default)
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

import sparrow_engine

PIL_Image = pytest.importorskip("PIL.Image")

DETECTOR = os.environ.get("SPARROW_ENGINE_TEST_DETECTOR", "MDV6-yolov10-e")
TEST_IMAGE = os.environ.get("SPARROW_ENGINE_TEST_IMAGE")

needs_real_inference = pytest.mark.skipif(
    not TEST_IMAGE or not Path(TEST_IMAGE).is_file(),
    reason="set SPARROW_ENGINE_TEST_IMAGE to a camera-trap image for real inference",
)


def _signature(result) -> list[tuple]:
    """Comparable view of a DetectResult's detections."""
    return [
        (
            d.label,
            round(d.confidence, 5),
            tuple(round(v, 5) for v in (d.bbox.x_min, d.bbox.y_min, d.bbox.x_max, d.bbox.y_max)),
        )
        for d in result.detections
    ]


@pytest.fixture(scope="module")
def rgb_image() -> np.ndarray:
    arr = np.asarray(PIL_Image.open(TEST_IMAGE).convert("RGB"), dtype=np.uint8)
    assert arr.ndim == 3 and arr.shape[2] == 3
    return np.ascontiguousarray(arr)


def _reference_by_path(arr_rgb: np.ndarray, tmp_dir: Path, name: str):
    """Detect the exact same pixels via a lossless PNG on disk."""
    path = tmp_dir / name
    PIL_Image.fromarray(arr_rgb, "RGB").save(path)
    (result,) = sparrow_engine.detect(str(path), model=DETECTOR)
    assert result.detections, "test image must produce at least one detection"
    return result


@needs_real_inference
@pytest.mark.parametrize("kwargs", [{}, {"channel_order": "rgb"}], ids=["default", "explicit-rgb"])
def test_single_rgb_array_matches_lossless_path_reference(rgb_image, tmp_path, kwargs):
    reference = _reference_by_path(rgb_image, tmp_path, "ref.png")

    results = sparrow_engine.detect(rgb_image, model=DETECTOR, **kwargs)

    assert isinstance(results, list) and len(results) == 1
    h, w, _ = rgb_image.shape
    assert tuple(results[0].image_size) == (w, h)
    assert _signature(results[0]) == _signature(reference)


@needs_real_inference
def test_numpy_detect_does_not_stage_on_disk(rgb_image, tmp_path):
    # Reference first: it legitimately writes a PNG, which the gate forbids.
    reference = _reference_by_path(rgb_image, tmp_path, "ref.png")

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    mp = pytest.MonkeyPatch()
    try:
        mp.setenv("TMPDIR", str(scratch))
        mp.setattr(tempfile, "tempdir", None)
        mp.chdir(workdir)

        def _forbidden(*_a, **_k):
            raise AssertionError("numpy input must not be staged through a file")

        for name in ("mkstemp", "mkdtemp", "NamedTemporaryFile", "TemporaryFile",
                     "SpooledTemporaryFile", "TemporaryDirectory"):
            mp.setattr(tempfile, name, _forbidden)
        mp.setattr(PIL_Image.Image, "save", _forbidden)

        (result,) = sparrow_engine.detect(rgb_image, model=DETECTOR)

        assert list(scratch.iterdir()) == [], "temp dir received files"
        assert list(workdir.iterdir()) == [], "cwd received files"
    finally:
        mp.undo()
    assert _signature(result) == _signature(reference)


@needs_real_inference
def test_bgr_array_with_explicit_channel_order_matches_rgb(rgb_image, tmp_path):
    reference = _reference_by_path(rgb_image, tmp_path, "ref.png")
    bgr = np.ascontiguousarray(rgb_image[:, :, ::-1])
    swapped_reference = _reference_by_path(bgr, tmp_path, "swapped.png")
    # Guard: the model must be channel-order sensitive on this image, otherwise
    # the BGR assertions below cannot distinguish a correct swap from a no-op.
    assert _signature(swapped_reference) != _signature(reference)

    (as_bgr,) = sparrow_engine.detect(bgr, model=DETECTOR, channel_order="bgr")
    (as_default,) = sparrow_engine.detect(bgr, model=DETECTOR)

    assert _signature(as_bgr) == _signature(reference)
    assert _signature(as_default) == _signature(swapped_reference)


@needs_real_inference
def test_list_of_arrays_returns_one_result_per_array_in_order(rgb_image, tmp_path):
    flipped = np.ascontiguousarray(rgb_image[:, ::-1, :])
    ref_a = _reference_by_path(rgb_image, tmp_path, "a.png")
    ref_b = _reference_by_path(flipped, tmp_path, "b.png")
    assert _signature(ref_a) != _signature(ref_b)

    results = sparrow_engine.detect([rgb_image, flipped], model=DETECTOR)

    assert [_signature(r) for r in results] == [_signature(ref_a), _signature(ref_b)]


@needs_real_inference
def test_non_contiguous_rgb_view_is_accepted(rgb_image, tmp_path):
    reference = _reference_by_path(rgb_image, tmp_path, "ref.png")
    view = np.ascontiguousarray(rgb_image[:, :, ::-1])[:, :, ::-1]
    assert not view.flags["C_CONTIGUOUS"]

    (result,) = sparrow_engine.detect(view, model=DETECTOR)

    assert _signature(result) == _signature(reference)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((8, 8, 3), dtype=np.float32),
        np.zeros((8, 8, 4), dtype=np.uint8),
        np.zeros((8, 8), dtype=np.uint8),
    ],
    ids=["float32", "four-channel", "two-dim"],
)
def test_invalid_arrays_are_rejected_with_clear_error(bad):
    with pytest.raises((TypeError, ValueError), match=r"(?i)uint8|channel|shape|H.?x.?W"):
        sparrow_engine.detect(bad, model=DETECTOR)


@needs_real_inference
@pytest.mark.parametrize(
    "to_vector",
    [
        lambda paths: np.array([Path(p) for p in paths], dtype=object),
        lambda paths: np.array([str(p) for p in paths]),
    ],
    ids=["object-Path", "unicode"],
)
def test_ndarray_of_paths_matches_list_of_paths(rgb_image, tmp_path, to_vector):
    flipped = np.ascontiguousarray(rgb_image[:, ::-1, :])
    ref_a = _reference_by_path(rgb_image, tmp_path, "a.png")
    ref_b = _reference_by_path(flipped, tmp_path, "b.png")
    assert _signature(ref_a) != _signature(ref_b)
    paths = [str(tmp_path / "a.png"), str(tmp_path / "b.png")]
    by_list = sparrow_engine.detect(paths, model=DETECTOR)
    vector = to_vector(paths)
    assert vector.ndim == 1 and vector.dtype.kind in "OU"

    by_vector = sparrow_engine.detect(vector, model=DETECTOR)

    assert [(str(r.path), _signature(r)) for r in by_vector] == [
        (str(r.path), _signature(r)) for r in by_list
    ]
    assert [_signature(r) for r in by_vector] == [_signature(ref_a), _signature(ref_b)]


def test_empty_batch_with_bgr_channel_order_returns_empty_list():
    assert sparrow_engine.detect([], model=DETECTOR) == []

    assert sparrow_engine.detect([], model=DETECTOR, channel_order="bgr") == []
