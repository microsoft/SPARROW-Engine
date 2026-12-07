//! `spe detect-video` MegaDetector/Timelapse export CLI integration tests
//! (SPARROW-Engine issue #29).
//!
//! Strategy: build a 12-frame, 6 fps MJPEG clip with ffmpeg whose frames
//! alternate (in runs of three) between a camera-trap image and a uniform
//! grey frame, run the real `spe detect-video` binary, and check the export
//! against the published format (https://lila.science/megadetector-output-format):
//! the video entry names the source file, carries `frame_rate` (> 0) and
//! `frames_processed` (every sampled frame, including frames without
//! detections); each detection carries `frame_number` (the original frame
//! index), a normalized `[x_min, y_min, width, height]` bbox and a category
//! listed in `detection_categories`. Image exports from `spe detect` must not
//! gain video fields.
//!
//! Interface specified here:
//!
//! ```text
//! spe detect-video VIDEO... [--model ID] [--threshold T] [--every-n N]
//!     --export-format megadet --export-output OUT.json
//! ```
//!
//! Requirements (the tests skip with a message when absent; set
//! `SPARROW_ENGINE_E2E_FORCE_FIXTURE=1` to make a missing fixture fatal):
//! `ffmpeg` on PATH, detector `MDV6-yolov10-e` (override
//! `SPARROW_ENGINE_TEST_DETECTOR`) under `SPARROW_ENGINE_MODEL_DIR` (default
//! `$HOME/.sparrow-engine/models`), an animal image at
//! `SPARROW_ENGINE_TEST_IMAGE`, and the
//! ORT runtime environment from `scripts/ort-env.sh`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const N_FRAMES: usize = 12;
const FPS: f64 = 6.0;
/// Frames 0-2 and 6-8 show the animal; 3-5 and 9-11 are uniform grey.
const ANIMAL_FRAMES: [u64; 6] = [0, 1, 2, 6, 7, 8];

struct Fixture {
    model_dir: PathBuf,
    model: String,
    animal: PathBuf,
}

fn force_fixture() -> bool {
    std::env::var("SPARROW_ENGINE_E2E_FORCE_FIXTURE")
        .map(|v| v == "1")
        .unwrap_or(false)
}

fn skip(what: &str) -> Option<Fixture> {
    if force_fixture() {
        panic!("missing {what} (SPARROW_ENGINE_E2E_FORCE_FIXTURE=1)");
    }
    eprintln!("skipping: missing {what}");
    None
}

fn fixture() -> Option<Fixture> {
    let model_dir = std::env::var_os("SPARROW_ENGINE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME")).join(".sparrow-engine/models")
        });
    let model =
        std::env::var("SPARROW_ENGINE_TEST_DETECTOR").unwrap_or_else(|_| "MDV6-yolov10-e".into());
    let animal = std::env::var_os("SPARROW_ENGINE_TEST_IMAGE")
        .map(PathBuf::from)
        .unwrap_or_default();
    let manifest = model_dir.join(&model).join("manifest.toml");
    if !manifest.exists() {
        return skip(&format!("detector manifest {}", manifest.display()));
    }
    if !animal.is_file() {
        return skip(&format!("animal image {}", animal.display()));
    }
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return skip("ffmpeg on PATH");
    }
    Some(Fixture {
        model_dir,
        model,
        animal,
    })
}

fn spe(fx: &Fixture, subcommand: &str, args: &[&std::ffi::OsStr]) -> Output {
    #[cfg(feature = "cpu")]
    let bin = env!("CARGO_BIN_EXE_spe");
    #[cfg(feature = "gpu")]
    let bin = env!("CARGO_BIN_EXE_spe-gpu");
    let mut cmd = Command::new(bin);
    cmd.arg("--quiet")
        .arg("--model-dir")
        .arg(&fx.model_dir)
        .arg(subcommand)
        .arg("--model")
        .arg(&fx.model)
        .args(args);
    eprintln!("running: {cmd:?}");
    let out = cmd.output().expect("failed to spawn spe binary");
    eprintln!("stderr:\n{}", String::from_utf8_lossy(&out.stderr));
    out
}

/// The animal image resized to 640x480 (the clip's frame size).
fn animal_frame(fx: &Fixture, path: &Path) {
    image::open(&fx.animal)
        .expect("decode animal image")
        .resize_exact(640, 480, image::imageops::FilterType::Triangle)
        .to_rgb8()
        .save(path)
        .expect("write animal frame");
}

fn write_clip(fx: &Fixture, dir: &Path) -> PathBuf {
    let frames = dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    let animal = frames.join("animal.png");
    animal_frame(fx, &animal);
    let grey = image::RgbImage::from_pixel(640, 480, image::Rgb([128, 128, 128]));
    for i in 0..N_FRAMES as u64 {
        let p = frames.join(format!("{i:03}.png"));
        if ANIMAL_FRAMES.contains(&i) {
            std::fs::copy(&animal, &p).unwrap();
        } else {
            grey.save(&p).unwrap();
        }
    }
    let clip = dir.join("clip.avi");
    let status = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-y", "-framerate", "6", "-i"])
        .arg(frames.join("%03d.png"))
        .args(["-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", "yuvj420p"])
        .arg(&clip)
        .status()
        .expect("spawn ffmpeg");
    assert!(status.success(), "ffmpeg failed to build the clip");
    clip
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).expect("export file")).expect("valid JSON")
}

fn as_ints(v: &Value) -> Vec<u64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("non-negative int"))
        .collect()
}

/// Rules the MegaDetector format states for a video entry.
fn assert_published_video_entry(doc: &Value, entry: &Value) {
    let version = doc["info"]["format_version"]
        .as_str()
        .expect("format_version string");
    version.parse::<f64>().expect("string-formatted float");
    assert!(entry["frame_rate"].as_f64().expect("numeric frame_rate") > 0.0);
    let processed = as_ints(&entry["frames_processed"]);
    for det in entry["detections"].as_array().expect("detections list") {
        let frame = det["frame_number"].as_u64().expect("int frame_number >= 0");
        assert!(
            processed.contains(&frame),
            "frame_number {frame} not processed"
        );
        let cat = det["category"].as_str().expect("category string");
        assert!(
            doc["detection_categories"].get(cat).is_some(),
            "unlisted category {cat}"
        );
        let conf = det["conf"].as_f64().unwrap();
        assert!(conf > 0.0 && conf <= 1.0);
        let b: Vec<f64> = det["bbox"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!(b.len(), 4);
        assert!(
            b[0] >= 0.0 && b[1] >= 0.0 && b[2] > 0.0 && b[3] > 0.0,
            "{b:?}"
        );
        assert!(
            b[0] + b[2] <= 1.0 + 1e-6 && b[1] + b[3] <= 1.0 + 1e-6,
            "{b:?}"
        );
    }
}

/// Highest-confidence detection of `spe detect` on one still image.
fn image_top_detection(fx: &Fixture, image: &Path, dir: &Path) -> Value {
    let out_path = dir.join("image.json");
    let out = spe(
        fx,
        "detect",
        &[
            image.as_os_str(),
            "--export-format".as_ref(),
            "megadet".as_ref(),
            "--export-output".as_ref(),
            out_path.as_os_str(),
        ],
    );
    assert!(out.status.success(), "spe detect exit {}", out.status);
    let doc = read_json(&out_path);
    let dets = doc["images"][0]["detections"].as_array().unwrap().clone();
    dets.into_iter()
        .max_by(|a, b| a["conf"].as_f64().partial_cmp(&b["conf"].as_f64()).unwrap())
        .expect("animal frame must produce a detection")
}

#[test]
fn detect_video_megadet_export_matches_published_video_format() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let clip = write_clip(&fx, tmp.path());
    let export = tmp.path().join("timelapse.json");

    let out = spe(
        &fx,
        "detect-video",
        &[
            clip.as_os_str(),
            "--every-n".as_ref(),
            "3".as_ref(),
            "--export-format".as_ref(),
            "megadet".as_ref(),
            "--export-output".as_ref(),
            export.as_os_str(),
        ],
    );

    assert!(out.status.success(), "spe detect-video exit {}", out.status);
    let doc = read_json(&export);
    let images = doc["images"].as_array().expect("images");
    assert_eq!(images.len(), 1);
    let entry = &images[0];
    assert_published_video_entry(&doc, entry);
    assert_eq!(entry["file"].as_str(), Some(clip.to_str().unwrap()));
    assert!((entry["frame_rate"].as_f64().unwrap() - FPS).abs() < 1e-3);
    // Grey frames 3 and 9 have no detections but were processed.
    assert_eq!(as_ints(&entry["frames_processed"]), vec![0, 3, 6, 9]);
    let mut frames: Vec<u64> = entry["detections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["frame_number"].as_u64().unwrap())
        .collect();
    frames.sort();
    frames.dedup();
    assert_eq!(frames, vec![0, 6], "detections only on the animal frames");

    // The animal frames agree with still-image detection of the same picture.
    let still = image_top_detection(&fx, &tmp.path().join("frames/animal.png"), tmp.path());
    for frame in [0u64, 6] {
        let top = entry["detections"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["frame_number"].as_u64() == Some(frame))
            .max_by(|a, b| a["conf"].as_f64().partial_cmp(&b["conf"].as_f64()).unwrap())
            .unwrap();
        let cat = top["category"].as_str().unwrap();
        assert_eq!(doc["detection_categories"][cat].as_str(), Some("animal"));
        assert_eq!(top["category"], still["category"]);
        for k in 0..4 {
            let (v, s) = (
                top["bbox"][k].as_f64().unwrap(),
                still["bbox"][k].as_f64().unwrap(),
            );
            assert!(
                (v - s).abs() < 0.05,
                "frame {frame} bbox {k}: {v} vs still {s}"
            );
        }
    }
}

#[test]
fn detect_video_without_sampling_processes_every_frame() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let clip = write_clip(&fx, tmp.path());
    let export = tmp.path().join("timelapse.json");

    let out = spe(
        &fx,
        "detect-video",
        &[
            clip.as_os_str(),
            "--export-format".as_ref(),
            "megadet".as_ref(),
            "--export-output".as_ref(),
            export.as_os_str(),
        ],
    );

    assert!(out.status.success(), "spe detect-video exit {}", out.status);
    let doc = read_json(&export);
    let entry = &doc["images"][0];
    assert_published_video_entry(&doc, entry);
    assert_eq!(
        as_ints(&entry["frames_processed"]),
        (0..N_FRAMES as u64).collect::<Vec<_>>()
    );
    let mut frames: Vec<u64> = entry["detections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d["frame_number"].as_u64().unwrap())
        .collect();
    frames.sort();
    frames.dedup();
    assert_eq!(frames, ANIMAL_FRAMES.to_vec());
}

#[test]
fn image_megadet_export_has_no_video_fields() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let export = tmp.path().join("images.json");

    let out = spe(
        &fx,
        "detect",
        &[
            fx.animal.as_os_str(),
            "--export-format".as_ref(),
            "megadet".as_ref(),
            "--export-output".as_ref(),
            export.as_os_str(),
        ],
    );

    assert!(out.status.success(), "spe detect exit {}", out.status);
    let doc = read_json(&export);
    let entry = &doc["images"][0];
    assert_eq!(entry["file"].as_str(), Some(fx.animal.to_str().unwrap()));
    assert!(!entry["detections"].as_array().unwrap().is_empty());
    assert!(entry.get("frame_rate").is_none() && entry.get("frames_processed").is_none());
    for det in entry["detections"].as_array().unwrap() {
        assert!(det.get("frame_number").is_none());
    }
}
