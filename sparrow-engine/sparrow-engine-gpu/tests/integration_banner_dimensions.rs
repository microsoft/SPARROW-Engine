//! `banner_crop` removes camera-banner rows before resize, but classify and
//! embed results must still report the caller's original frame dimensions,
//! on the single-image and batched paths alike. A 2048x1440 frame with a
//! 93-row bottom banner was reported as 2048x1347.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use cudarc::driver::CudaContext;
use serial_test::serial;
use sparrow_engine::{
    classify, embed, ClassifyOpts, Device, Engine, EngineConfig, ImageInput, PixelFormat,
};

const FRAME: (u32, u32) = (2048, 1440);
const SMALL: (u32, u32) = (640, 480);
const BANNER: &str = "banner_crop = { top = 0.0, bottom = 0.0646 }";

fn cuda_available() -> bool {
    match CudaContext::new(0) {
        Ok(context) => {
            drop(context);
            true
        }
        Err(error) => {
            eprintln!("SKIP: CUDA unavailable for banner dimension test: {error}");
            false
        }
    }
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../sparrow-engine-core/tests/fixtures/image")
        .join(name)
}

/// Copy a synthetic fixture under the cargo test tmpdir, adding `BANNER` to `[preprocessing]`.
fn banner_fixture(name: &str, files: &[&str]) -> PathBuf {
    let src = fixture(name);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("banner-dimensions-{name}"));
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    for file in files {
        std::fs::copy(src.join(file), dir.join(file)).expect("copy fixture file");
    }
    let manifest = std::fs::read_to_string(src.join("manifest.toml")).expect("read manifest");
    let manifest = manifest.replacen("[preprocessing]", &format!("[preprocessing]\n{BANNER}"), 1);
    std::fs::write(dir.join("manifest.toml"), manifest).expect("write manifest");
    dir
}

fn raw((width, height): (u32, u32)) -> ImageInput {
    ImageInput::Raw {
        data: vec![90; (width * height * 3) as usize],
        width,
        height,
        stride: width * 3,
        format: PixelFormat::Rgb,
    }
}

fn png((width, height): (u32, u32)) -> ImageInput {
    let image = image::RgbImage::from_pixel(width, height, image::Rgb([30, 60, 90]));
    let mut bytes = Cursor::new(Vec::new());
    image
        .write_to(&mut bytes, image::ImageFormat::Png)
        .expect("encode png");
    ImageInput::Encoded(bytes.into_inner())
}

fn load(dir: &Path) -> Option<(Engine, sparrow_engine::ModelHandle)> {
    if !cuda_available() {
        return None;
    }
    let engine = Engine::new(EngineConfig::new(Device::Cuda(0), dir.to_path_buf()))
        .expect("create GPU engine");
    let handle = engine
        .load_model(dir.join("manifest.toml"))
        .expect("load banner-crop fixture");
    Some((engine, handle))
}

#[test]
#[serial]
fn banner_classify_reports_original_dimensions_single_and_batched() {
    let dir = banner_fixture(
        "synthetic-classifier-dynamic",
        &["model.onnx", "labels.txt"],
    );
    let Some((_engine, model)) = load(&dir) else {
        return;
    };
    let opts = ClassifyOpts::default();

    for (label, image) in [("raw", raw(FRAME)), ("encoded png", png(FRAME))] {
        let result = classify::classify(&model, &image, &opts).expect("classify");
        assert_eq!(
            (result.image_width, result.image_height),
            FRAME,
            "single classify ({label}) must report the pre-banner frame"
        );
    }

    let images = vec![raw(FRAME), png(SMALL), raw(SMALL)];
    let results =
        classify::classify_batch(&model, &images, &opts, images.len()).expect("classify_batch");
    let dims: Vec<_> = results
        .into_iter()
        .map(|result| {
            let result = result.expect("batch item");
            (result.image_width, result.image_height)
        })
        .collect();
    assert_eq!(
        dims,
        vec![FRAME, SMALL, SMALL],
        "batched classify must report each pre-banner frame"
    );
}

#[test]
#[serial]
fn banner_embed_reports_original_dimensions_single_and_batched() {
    let dir = banner_fixture("synthetic-image-encoder", &["model.onnx"]);
    let Some((_engine, model)) = load(&dir) else {
        return;
    };

    for (label, image) in [("raw", raw(FRAME)), ("encoded png", png(FRAME))] {
        let result = embed::embed(&model, &image).expect("embed");
        assert_eq!(
            (result.image_width, result.image_height),
            FRAME,
            "single embed ({label}) must report the pre-banner frame"
        );
    }

    let images = vec![raw(FRAME), png(SMALL), raw(SMALL), png(FRAME)];
    let dims: Vec<_> = embed::embed_batch(&model, &images)
        .expect("embed_batch")
        .into_iter()
        .map(|result| (result.image_width, result.image_height))
        .collect();
    assert_eq!(
        dims,
        vec![FRAME, SMALL, SMALL, FRAME],
        "batched embed must report each pre-banner frame"
    );

    let single = embed::embed_batch(&model, &[png(FRAME)]).expect("embed_batch of one");
    assert_eq!(
        (single[0].image_width, single[0].image_height),
        FRAME,
        "one-image batched embed must report the pre-banner frame"
    );
}
