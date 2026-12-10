// Preprocessing behaviours of three onboarding candidates that the manifest
// schema cannot express yet. Each test pins the reference Python behaviour at
// the public boundary (manifest TOML -> engine), so the pins survive internal
// refactors of `preprocess.rs` / `crop.rs`.
//
//   1. Banner crop (small-animal-topdown, SAC-DMO-v1). Reference:
//      `_crop_banner(image, top_frac, bot_frac)` in the model's upstream
//      `inference.py` (copied from agentmorris/small-animal-classifier
//      `transforms.crop_banner`); fractions come from the checkpoint fields
//      `banner_crop["top"]` / `banner_crop["bottom"]`.
//        t = int(round(h * top_frac)); b = int(round(h * bot_frac))
//        if t + b >= h: image unchanged, else keep rows [t, h - b)
//      Python `round` is round-half-to-even (round(2.5) == 2), unlike Rust
//      `f64::round` (2.5 -> 3). The crop runs before the squash resize.
//   2. Per-channel mean/std normalization (small-animal-topdown). Reference:
//      `TF.normalize(TF.to_tensor(img), norm_mean, norm_std)`, i.e. the
//      checkpoint `norm_mean` / `norm_std` applied to x/255 pixels.
//   3. Square-expanded classifier crops (deepfaune-europe-v1-4 and v1-5).
//      Reference: `get_crop` in each model's upstream `inference.py`
//      (v1-4 L240-271, v1-5 L266-297; identical arithmetic), with the
//      normalized bbox as (x, y, w, h):
//        xmin = round(x*W); xmax = round(w*W) + xmin   (same for y with H)
//        if xsize > ysize: expand = int((xsize - ysize) / 2); ymin -= expand; ymax += expand
//        elif ysize > xsize: same on x
//        clip each edge to [0, W] / [0, H]   (clip, NOT shift)
//      An odd size difference leaves the window one pixel short of square,
//      and a window that crosses the border is clipped, not moved inside.
//
// Expected values were produced by running the upstream functions themselves
// (`get_crop` from both DeepFaune scripts, `_crop_banner` from the
// small-animal-topdown script) on the exact boxes / sizes used below.
//
// Today the engine silently ignores the `banner_crop` key and rejects the
// `mean_std` normalization and the `square_expand` crop window.
//
// Tests 1-2 run real ORT inference through `embed()` on an echo model, so the
// observed tensor is exactly what the engine feeds a network. Fixture
// `tests/fixtures/echo_flatten_nchw.onnx` (161 bytes, sha256 below): one ONNX
// `Flatten(axis=1)` node, input `input` `[N,3,H,W]` f32 -> output `embedding`
// `[N,D]`, opset 13, ir_version 8. Byte-identical regeneration:
//   uv run --no-project --with onnx python -c 'from onnx import helper as h, TensorProto as T
//   g = h.make_graph([h.make_node("Flatten", ["input"], ["embedding"], axis=1)], "echo_flatten_nchw",
//       [h.make_tensor_value_info("input", T.FLOAT, ["N", 3, "H", "W"])],
//       [h.make_tensor_value_info("embedding", T.FLOAT, ["N", "D"])])
//   open("echo_flatten_nchw.onnx", "wb").write(h.make_model(g, opset_imports=[h.make_opsetid("", 13)],
//       ir_version=8, producer_name="sparrow-engine-tests").SerializeToString())'
//
// Assumptions (UNVERIFIED against a ratified design): the manifest key names
// `[preprocessing] banner_crop = { top, bottom }` (mirroring the checkpoint
// field names), `normalization = "mean_std"` with `mean` / `std`, and
// `[crop] window = "square_expand"`. The semantics pinned are the upstream
// reference ones above, not a design choice.
//
// ORT is required for tests 1-2; they skip like the other ORT tests when the
// runtime env is not configured (run through ./scripts/test.sh, or source
// scripts/ort-env.sh before `cargo test`).

use std::path::{Path, PathBuf};

use serial_test::serial;
use sparrow_engine::manifest::load_manifest;
use sparrow_engine::{Device, Engine, EngineConfig, ImageInput, PixelFormat};

const ECHO_SHA256: &str = "f039b5be51b49bc6a807c42342a773a2e063937fa3b7e583aa33c212c347929f";

fn ort_runtime_configured() -> bool {
    std::env::var_os("ORT_LIB_LOCATION").is_some()
        || std::env::var_os("ORT_DYLIB_PATH").is_some()
        || std::env::var_os("ORT_CAPI").is_some()
}

fn echo_fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/echo_flatten_nchw.onnx")
}

/// Write an echo-encoder manifest (plus the ONNX file) into a temp dir.
fn echo_encoder_dir(id: &str, preprocessing: &str, dim: usize) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(echo_fixture(), dir.path().join("model.onnx")).expect("copy echo fixture");
    let toml = format!(
        r#"
[model]
id = "{id}"
format = "onnx"
file = "model.onnx"
onnx_sha256 = "{ECHO_SHA256}"

[preprocessing]
{preprocessing}

[inference]
strategy = "single"

[postprocessing]
method = "embedding"
normalize = false

[embedding]
version = "v1"
dim = {dim}
"#
    );
    std::fs::write(dir.path().join("manifest.toml"), toml).expect("write manifest");
    dir
}

/// Load the manifest and run the echo model; returns the NCHW tensor values.
/// `Err` carries the engine's refusal so the caller can report the missing opt-in.
fn echo_tensor(dir: &Path, image: &ImageInput) -> Result<Vec<f32>, String> {
    let engine =
        Engine::new(EngineConfig::new(Device::Cpu, dir.to_path_buf())).expect("create CPU engine");
    let handle = engine
        .load_model(dir.join("manifest.toml"))
        .map_err(|e| format!("load_model refused the manifest: {e}"))?;
    let out =
        sparrow_engine::embed::embed(&handle, image).map_err(|e| format!("embed failed: {e}"))?;
    Ok(out.embedding)
}

/// `None` when `got` matches `expected` element-wise within 1e-5.
fn mismatch(label: &str, got: &[f32], expected: &[f32]) -> Option<String> {
    if got.len() != expected.len() {
        return Some(format!(
            "{label}: length {} expected {}",
            got.len(),
            expected.len()
        ));
    }
    let bad: Vec<String> = got
        .iter()
        .zip(expected)
        .enumerate()
        .filter(|(_, (g, e))| (**g - **e).abs() > 1e-5)
        .map(|(i, (g, e))| format!("[{i}] got {g} expected {e}"))
        .collect();
    (!bad.is_empty()).then(|| {
        format!(
            "{label}: {} of {} values differ:\n{}",
            bad.len(),
            expected.len(),
            bad.iter().take(12).cloned().collect::<Vec<_>>().join("\n")
        )
    })
}

fn assert_close(label: &str, got: &[f32], expected: &[f32]) {
    if let Some(msg) = mismatch(label, got, expected) {
        panic!("{msg}");
    }
}

// --- 1. small-animal-topdown banner crop before resize ---------------------------

#[test]
#[serial]
fn banner_crop_matches_small_animal_topdown_crop_banner_reference() {
    if !ort_runtime_configured() {
        eprintln!("SKIP: ORT runtime env not configured; run through ./scripts/test.sh");
        return;
    }
    // 4 wide x 10 tall; every (x, y, c) has a distinct value, so the tensor
    // shows exactly which source rows survived.
    let (w, h) = (4u32, 10u32);
    let px = |x: u32, y: u32, c: u32| -> u8 { (10 * y + 3 * x + c) as u8 };
    let mut data = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                data.push(px(x, y, c));
            }
        }
    }
    let image = ImageInput::Raw {
        data,
        width: w,
        height: h,
        stride: w * 3,
        format: PixelFormat::Rgb,
    };

    // (label, top, bottom, kept rows [start, end)) from upstream `_crop_banner`
    // on a 4x10 image.
    let cases: [(&str, &str, &str, u32, u32); 3] = [
        ("top 0.1 / bottom 0.2: t=1, b=2", "0.1", "0.2", 1, 8),
        // h*frac = 2.5 on both sides: Python rounds half to even -> 2, not 3.
        (
            "top 0.25 / bottom 0.25: half-to-even t=2, b=2",
            "0.25",
            "0.25",
            2,
            8,
        ),
        // t + b = 10 >= h: upstream guard leaves the image untouched.
        (
            "top 0.5 / bottom 0.5: t+b >= h, unchanged",
            "0.5",
            "0.5",
            0,
            10,
        ),
    ];

    let mut failures = Vec::new();
    for (label, top, bottom, start, end) in cases {
        let rows = end - start;
        // Resize to the kept size: identity under nearest, isolating the crop.
        let dir = echo_encoder_dir(
            "banner-crop-echo",
            &format!(
                r#"method = "resize"
input_size = [{w}, {rows}]
layout = "nchw"
normalization = "unit"
interpolation = "nearest"
banner_crop = {{ top = {top}, bottom = {bottom} }}"#
            ),
            (3 * w * rows) as usize,
        );
        let mut expected = Vec::new();
        for c in 0..3 {
            for y in start..end {
                for x in 0..w {
                    expected.push(px(x, y, c) as f32 / 255.0);
                }
            }
        }
        match echo_tensor(dir.path(), &image) {
            Ok(got) => failures.extend(mismatch(label, &got, &expected)),
            Err(e) => failures.push(format!("{label}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "banner_crop diverges from upstream _crop_banner:\n{}",
        failures.join("\n")
    );
}

// --- 2. small-animal-topdown per-channel mean / std --------------------------------

// Reference: `TF.normalize(TF.to_tensor(img), norm_mean, norm_std)` -> (x/255 - mean) / std.
#[test]
#[serial]
fn mean_std_normalization_uses_manifest_channel_statistics() {
    if !ort_runtime_configured() {
        eprintln!("SKIP: ORT runtime env not configured; run through ./scripts/test.sh");
        return;
    }
    let rgb = [255u8, 128, 0];
    let image = ImageInput::Raw {
        data: rgb.iter().copied().cycle().take(2 * 2 * 3).collect(),
        width: 2,
        height: 2,
        stride: 6,
        format: PixelFormat::Rgb,
    };
    let (mean, std) = ([0.5f32, 0.25, 0.125], [0.5f32, 0.5, 0.25]);
    let dir = echo_encoder_dir(
        "mean-std-echo",
        r#"method = "resize"
input_size = [2, 2]
layout = "nchw"
normalization = "mean_std"
mean = [0.5, 0.25, 0.125]
std = [0.5, 0.5, 0.25]
interpolation = "nearest""#,
        12,
    );
    let got = match echo_tensor(dir.path(), &image) {
        Ok(v) => v,
        Err(e) => panic!("custom mean/std normalization is not supported: {e}"),
    };
    let expected: Vec<f32> = (0..3)
        .flat_map(|c| std::iter::repeat_n((rgb[c] as f32 / 255.0 - mean[c]) / std[c], 4))
        .collect();
    assert_close("mean_std", &got, &expected);
}

// --- 3. deepfaune-europe-v1-4 / v1-5 square-expanded classifier crops -------------

fn classifier_with_crop(crop: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let toml = format!(
        r#"
[model]
id = "square-crop-classifier"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "imagenet"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"

{crop}
"#
    );
    std::fs::write(dir.path().join("manifest.toml"), toml).expect("write manifest");
    dir
}

fn square_expand_config() -> sparrow_engine::manifest::CropConfig {
    let dir = classifier_with_crop("[crop]\nwindow = \"square_expand\"");
    let manifest = load_manifest(&dir.path().join("manifest.toml"));
    match manifest {
        Ok(m) => m.crop.expect("[crop] table present"),
        Err(e) => panic!("[crop] window = \"square_expand\" is not supported: {e}"),
    }
}

fn detection(x_min: f32, y_min: f32, x_max: f32, y_max: f32) -> sparrow_engine::Detection {
    sparrow_engine::Detection::new(
        sparrow_engine::BBox {
            x_min,
            y_min,
            x_max,
            y_max,
        },
        "animal".to_string(),
        0,
        0.9,
    )
}

/// Compare `crop_window` against upstream `get_crop` boxes on a 200x100 image.
/// Each case: (label, normalized x_min, y_min, x_max, y_max, expected (x, y, w, h)).
type CropCase<'a> = (&'a str, [f32; 4], (u32, u32, u32, u32));

fn assert_square_expand_cases(cases: &[CropCase<'_>]) {
    let cfg = square_expand_config();
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(label, [x0, y0, x1, y1], want)| {
            match sparrow_engine::crop::crop_window(&detection(*x0, *y0, *x1, *y1), 200, 100, cfg) {
                Ok(win) => {
                    let got = (win.x, win.y, win.width, win.height);
                    (got != *want)
                        .then(|| format!("{label}: got (x,y,w,h) {got:?}, upstream {want:?}"))
                }
                Err(e) => Some(format!("{label}: crop_window failed: {e:?}")),
            }
        })
        .collect();
    assert!(
        failures.is_empty(),
        "square_expand diverges from DeepFaune get_crop:\n{}",
        failures.join("\n")
    );
}

#[test]
fn square_expand_matches_deepfaune_get_crop_inside_image() {
    assert_square_expand_cases(&[
        // 40x20 box: expand = 10 on y -> 40x40 around the box centre.
        (
            "even difference: 40x20 box",
            [0.2, 0.3, 0.4, 0.5],
            (40, 20, 40, 40),
        ),
        // 20x91 box: expand = int(71 / 2) = 35 on x -> 90 wide, NOT square.
        (
            "odd difference on x: 20x91 box",
            [0.3, 0.0, 0.4, 0.91],
            (25, 0, 90, 91),
        ),
        // 41x20 box: expand = int(21 / 2) = 10 on y -> 40 tall, NOT square.
        (
            "odd difference on y: 41x20 box",
            [0.2, 0.3, 0.405, 0.5],
            (40, 20, 41, 40),
        ),
    ]);
}

#[test]
fn square_expand_clips_at_image_border_like_deepfaune_get_crop() {
    assert_square_expand_cases(&[
        // 20x90 box at the left edge: x -35..55 clipped to 0..55 (not shifted to 0..90).
        ("left edge: 20x90 box", [0.0, 0.0, 0.1, 0.9], (0, 0, 55, 90)),
        // 200x20 box: y 40..60 expands by 90 to -50..150, clipped on both sides.
        (
            "both edges: 200x20 box",
            [0.0, 0.4, 1.0, 0.6],
            (0, 0, 200, 100),
        ),
    ]);
}
