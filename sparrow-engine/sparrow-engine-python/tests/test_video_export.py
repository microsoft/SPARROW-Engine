"""MegaDetector-format video export for Timelapse (SPARROW-Engine issue #29).

Strategy: run a real detector on a synthetic clip whose frames alternate between a
camera-trap image and a uniform grey frame, export with ``sparrow_engine.export_video``
and check the result against the published format
(https://lila.science/megadetector-output-format): every video entry carries
``frame_rate`` (> 0) and ``frames_processed`` (list of ints, every sampled frame,
including frames with no detections); every detection carries ``frame_number``
(original 0-based frame index, one of ``frames_processed``), a normalized
``[x_min, y_min, width, height]`` bbox and a category listed in
``detection_categories``. The per-frame detections returned by ``detect_video`` are
the oracle: all of them are exported. Still-image ``export`` must not gain video
fields.

Interface specified here:

    sparrow_engine.export_video(videos, output=None, model_id=None) -> str
        videos: list of (video_path, list[FrameResult]) pairs from detect_video /
        iter_video. ``frame_rate`` is the source video's frame rate. ``output``
        also writes the JSON to that file.

Real inference needs an installed detector and a camera-trap image with an animal:

    SPARROW_ENGINE_TEST_IMAGE=/path/to/camera_trap.jpg
    SPARROW_ENGINE_TEST_DETECTOR=MDV6-yolov10-e          (default)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import sparrow_engine as spe  # noqa: E402
from sparrow_engine import video  # noqa: E402

DETECTOR = os.environ.get("SPARROW_ENGINE_TEST_DETECTOR", "MDV6-yolov10-e")
TEST_IMAGE = os.environ.get("SPARROW_ENGINE_TEST_IMAGE", "")
FPS = 6.0
N_FRAMES = 12
SIZE = (640, 480)
# Frames 0-2 and 6-8 show the animal; 3-5 and 9-11 are uniform grey.
ANIMAL_FRAMES = {0, 1, 2, 6, 7, 8}
# MegaDetector category names for engine labels (published names: animal/person/vehicle).
_MD_NAME = {"human": "person", "car": "vehicle"}


def _detector_installed() -> bool:
    return (Path(spe._default_model_dir()) / DETECTOR / "manifest.toml").is_file()


needs_real_inference = pytest.mark.skipif(
    not Path(TEST_IMAGE).is_file() or not _detector_installed(),
    reason="needs SPARROW_ENGINE_TEST_IMAGE and the SPARROW_ENGINE_TEST_DETECTOR model",
)


def _write_clip(path: Path, animal_frames: set[int]) -> Path:
    animal = cv2.resize(cv2.imread(TEST_IMAGE), SIZE)
    grey = np.full((SIZE[1], SIZE[0], 3), 128, dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    assert writer.isOpened()
    for i in range(N_FRAMES):
        writer.write(animal if i in animal_frames else grey)
    writer.release()
    return path


@pytest.fixture()
def animal_clip(tmp_path: Path) -> Path:
    return _write_clip(tmp_path / "animal.avi", ANIMAL_FRAMES)


@pytest.fixture()
def empty_clip(tmp_path: Path) -> Path:
    return _write_clip(tmp_path / "empty.avi", set())


def _assert_published_video_entry(doc: dict, entry: dict) -> None:
    """Rules the MegaDetector format states for video entries."""
    assert isinstance(doc["info"]["format_version"], str)
    float(doc["info"]["format_version"])
    assert isinstance(entry["frame_rate"], (int, float)) and entry["frame_rate"] > 0
    assert isinstance(entry["frames_processed"], list)
    assert all(type(i) is int and i >= 0 for i in entry["frames_processed"])
    assert isinstance(entry["detections"], list)
    for det in entry["detections"]:
        assert type(det["frame_number"]) is int
        assert det["frame_number"] in entry["frames_processed"]
        assert det["category"] in doc["detection_categories"]
        assert 0.0 < det["conf"] <= 1.0
        x, y, w, h = det["bbox"]
        assert 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and w > 0 and h > 0
        assert x + w <= 1.0 + 1e-6 and y + h <= 1.0 + 1e-6


def test_export_video_is_public():
    assert "export_video" in spe.__all__
    assert "export_video" in video.__all__
    assert spe.export_video is video.export_video


@needs_real_inference
def test_video_entry_matches_published_format_and_frame_results(animal_clip):
    frames = spe.detect_video(animal_clip, DETECTOR, every_n=3)
    assert [f.index for f in frames] == [0, 3, 6, 9]

    doc = json.loads(spe.export_video([(animal_clip, frames)], model_id=DETECTOR))

    (entry,) = doc["images"]
    _assert_published_video_entry(doc, entry)
    assert entry["file"] == str(animal_clip)
    cap = cv2.VideoCapture(str(animal_clip))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert entry["frame_rate"] == pytest.approx(source_fps)
    # Sampled frames without detections are still listed as processed.
    assert entry["frames_processed"] == [0, 3, 6, 9]
    assert {d["frame_number"] for d in entry["detections"]} == {0, 6}

    # Every per-frame detection is exported at its original frame index.
    for fr in frames:
        exported = sorted(
            (d for d in entry["detections"] if d["frame_number"] == fr.index),
            key=lambda d: -d["conf"],
        )
        expected = sorted(fr.result.detections, key=lambda d: -d.confidence)
        assert len(exported) == len(expected), fr.index
        for got, want in zip(exported, expected):
            assert got["conf"] == pytest.approx(want.confidence, abs=1e-6)
            b = want.bbox
            assert got["bbox"] == pytest.approx(
                [b.x_min, b.y_min, b.x_max - b.x_min, b.y_max - b.y_min], abs=1e-6
            )
            name = want.label.lower()
            assert doc["detection_categories"][got["category"]] == _MD_NAME.get(name, name)


@needs_real_inference
def test_empty_video_and_multiple_videos_in_one_file(animal_clip, empty_clip, tmp_path):
    animal = spe.detect_video(animal_clip, DETECTOR, every_n=6)
    empty = spe.detect_video(empty_clip, DETECTOR, every_n=4)
    out = tmp_path / "timelapse.json"

    text = spe.export_video([(animal_clip, animal), (empty_clip, empty)], output=out,
                            model_id=DETECTOR)

    assert out.read_text() == text
    doc = json.loads(text)
    assert [e["file"] for e in doc["images"]] == [str(animal_clip), str(empty_clip)]
    for entry in doc["images"]:
        _assert_published_video_entry(doc, entry)
    assert doc["images"][0]["frames_processed"] == [0, 6]
    assert {d["frame_number"] for d in doc["images"][0]["detections"]} == {0, 6}
    # A processed video with no detections has an empty list, not a missing field.
    assert doc["images"][1]["frames_processed"] == [0, 4, 8]
    assert doc["images"][1]["detections"] == []


@needs_real_inference
def test_image_megadet_export_has_no_video_fields():
    results = spe.detect(TEST_IMAGE, model=DETECTOR)

    doc = json.loads(spe.export(results, "megadet", model_id=DETECTOR))

    (entry,) = doc["images"]
    assert entry["file"] == TEST_IMAGE
    assert entry["detections"], "test image must produce at least one detection"
    assert "frame_rate" not in entry and "frames_processed" not in entry
    assert all("frame_number" not in d for d in entry["detections"])
