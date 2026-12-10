//! TOML manifest parsing and validation for model and pipeline manifests.
//!
//! Model manifests drive preprocessing, inference, and postprocessing.
//! Pipeline manifests define multi-model workflows (detect → classify).
//!
//! All file paths in manifests are relative to the manifest directory.

use std::collections::BTreeMap;
use std::path::{Component, Path};

use serde::{Deserialize, Serialize};

use crate::drift_metrics::DriftReference;
use crate::error::{Result, SparrowEngineError};
use crate::types::{EmbeddingMetric, ModelSubtype, ModelType};

/// Maximum number of classifier crops accepted in one pipeline inference
/// batch. Bounds the manifest-controlled working set.
pub const MAX_CROP_BATCH_SIZE: u32 = 64;

// ---------------------------------------------------------------------------
// Public enums
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioResampler {
    ScipyPoly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioTailPolicy {
    Drop,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PcenSpectrogramConfig {
    pub sample_rate: u32,
    pub resampler: AudioResampler,
    pub n_fft: usize,
    pub hop_length: usize,
    pub center: bool,
    pub fmin: f32,
    pub fmax: f32,
    /// Model-input frequency rows after bilinear resizing.
    pub spec_height: usize,
    /// Scale factor applied independently to the cropped frequency and time axes.
    pub resize_factor: f32,
    pub frame_rate_hz: f32,
    pub model_time_frames: usize,
    pub pcen_smoothing_constant: f64,
    pub pcen_gain: f64,
    pub pcen_bias: f64,
    pub pcen_power: f64,
    pub pcen_eps: f64,
    pub pcen_input_scale: f64,
    pub spectral_mean_subtraction: bool,
    pub tail_policy: AudioTailPolicy,
    pub max_input_duration_s: f32,
}

/// Preprocessing method: how input is transformed before inference.
#[derive(Debug, Clone, PartialEq)]
pub enum PreprocessMethod {
    /// Resize preserving aspect ratio, pad to target size with `pad_value`.
    Letterbox,
    /// Direct resize to target size (distorts aspect ratio).
    Resize,
    /// Resize preserving aspect ratio with torchvision-style minimum and
    /// maximum side bounds. `input_size = [min_side, max_side]`.
    ResizeMinMax,
    /// Resize + center-crop pipeline (ONB-1 center-crop classifiers). Parameters
    /// carried in the manifest `[preprocessing]` fields, resolved to a
    /// `ResizeCropConfig` on the runtime `PreprocessConfig`.
    ResizeCrop,
    /// Mel spectrogram for audio models.
    MelSpectrogram {
        sample_rate: u32,
        n_fft: u32,
        hop_length: u32,
        n_mels: u32,
        fmin: f32,
        fmax: f32,
        top_db: f32,
        window: String,
        mel_scale: String,
        filter_norm: String,
        /// Opt-in high-frequency mel-band fill for upsampled inputs.
        ///
        /// When `true` AND the engine resampled the input upward (orig_sr <
        /// `sample_rate`), the engine replaces mel bins whose center
        /// frequency lies above `orig_sr/2 - 2500 Hz` with the 10th-percentile
        /// dB value of the valid (below-boundary) bins, then clamps the whole
        /// spectrogram to `[-top_db, +20.0]`. Mirrors PytorchWildlife
        /// `compute_mel_spectrograms_gpu(fill_highfreq=True, ...)` (RP-27,
        /// 2026-06-01). Default `false` preserves md-audiobirds-v1 behavior.
        fill_highfreq: bool,
    },
    /// Raw audio windowing for audio models whose mel front-end is in-graph
    /// (e.g., Perch 2). Decode + resample to `sample_rate`, then slice into
    /// fixed-size `window_samples`-long windows (no STFT, no filterbank).
    RawAudio {
        sample_rate: u32,
        window_samples: u32,
        /// Opt-in: when true, engine passes a second ONNX input
        /// `orig_sample_rate [1] int64` carrying the original (pre-resample)
        /// sample rate. Used by in-graph fill_highfreq passes that need to
        /// know whether the audio was upsampled and where the original
        /// Nyquist sat. Default false preserves Perch 2 / single-input
        /// RawAudio behavior (RP-27 Part 2, 2026-06-05).
        pass_orig_sample_rate: bool,
    },
    /// Fixed-window PCEN spectrogram for time-frequency audio event models.
    PcenSpectrogram(PcenSpectrogramConfig),
}

/// Tensor layout expected by the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Batch × Channels × Height × Width.
    Nchw,
    /// Batch × Height × Width × Channels.
    Nhwc,
}

/// Normalization applied to pixel values after resize.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Normalization {
    /// Scale to [0, 1] (divide by 255).
    Unit,
    /// ImageNet mean/std normalization.
    Imagenet,
    /// No normalization (raw 0–255).
    None,
    /// Per-channel RGB statistics on `x / 255`: `(x / 255 - mean[c]) / std[c]`
    /// (torchvision `Normalize(mean, std)` after `ToTensor`). Manifest:
    /// `normalization = "mean_std"` with `mean = [r, g, b]`, `std = [r, g, b]`.
    MeanStd { mean: [f32; 3], std: [f32; 3] },
}

// Manifest validation rejects non-finite `mean` / `std`, so equality is reflexive.
impl Eq for Normalization {}

impl Normalization {
    /// Per-channel `(mean, std)` applied to `x / 255`; `None` for raw passthrough.
    pub fn channel_stats(&self) -> Option<([f32; 3], [f32; 3])> {
        match self {
            Self::Unit => Some(([0.0; 3], [1.0; 3])),
            Self::Imagenet => Some(([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])),
            Self::None => None,
            Self::MeanStd { mean, std } => Some((*mean, *std)),
        }
    }
}

/// Camera-banner row crop applied to the whole input image before resize.
///
/// Matches the upstream `_crop_banner(image, top, bottom)`: with `h` rows,
/// `t = round(h * top)` and `b = round(h * bottom)` using round-half-to-even
/// (Python `round`); when `t + b >= h` the image is left unchanged, otherwise
/// rows `[t, h - b)` are kept. Manifest: `banner_crop = { top, bottom }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BannerCrop {
    pub top: f64,
    pub bottom: f64,
}

impl BannerCrop {
    /// Rows `[start, end)` kept from an image `height` rows tall.
    pub fn kept_rows(&self, height: u32) -> (u32, u32) {
        let h = f64::from(height);
        let t = (h * self.top).round_ties_even() as u32;
        let b = (h * self.bottom).round_ties_even() as u32;
        if t.saturating_add(b) >= height {
            (0, height)
        } else {
            (t, height - b)
        }
    }
}

/// Channel order expected by the model on the input tensor.
///
/// Models trained via Ultralytics (YOLOv5/v8/v10 family — MDv6, DeepFaune)
/// expect **BGR** because OpenCV's default is BGR. Models trained via
/// torchvision / classic CNN pipelines expect **RGB**. Bongo decodes images
/// to RGB internally; when `Bgr` is specified, the channels are swapped
/// before tensor construction.
///
/// Default: `Rgb` (preserves pre-3.8 sparrow-engine behaviour for manifests without
/// the field). YOLO-family manifests should explicitly set `channel_order = "bgr"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChannelOrder {
    /// R, G, B — torchvision / classic CNN convention.
    #[default]
    Rgb,
    /// B, G, R — OpenCV / Ultralytics convention.
    Bgr,
}

/// Resize interpolation filter applied before inference.
///
/// PIL / torchvision `Resize` defaults to **bilinear**; some models (e.g.
/// DeepForestVision / DINOv2) train + deploy with **bicubic**. The engine's
/// `image`-crate resize maps `Bilinear -> Triangle` and `Bicubic -> CatmullRom`,
/// both empirically matching PIL to ~0.1/255 (ENG-RESIZE). Default `Bilinear`
/// preserves behaviour for manifests without the field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Nearest-neighbor resize. Required by models trained on replicated
    /// low-resolution crop pixels (for example DeepForest CropModel).
    Nearest,
    /// Bilinear (PIL/torchvision default) -> `image` crate `Triangle`.
    #[default]
    Bilinear,
    /// Bicubic (PIL BICUBIC, a=-0.5 Catmull-Rom) -> `image` crate `CatmullRom`.
    Bicubic,
    /// Lanczos (high-quality windowed sinc) -> `image` crate `Lanczos3`. Used by
    /// models whose upstream runner downsamples with cv2 `INTER_LANCZOS4` (e.g.
    /// NZ-Species / alita's 600px crop stage).
    Lanczos,
    /// cv2 INTER_LINEAR: non-antialiased 2x2 bilinear; matches OpenCV/YOLO
    /// upstream preprocessing.
    Cv2Bilinear,
    /// torchvision `F.resize(float_tensor, antialias=False)`: the same 2x2
    /// half-pixel bilinear as `Cv2Bilinear`, but the f32 result is not rounded
    /// back to u8. Allowed only with `method = "resize"`. Some detectors
    /// (DroneMegaDetector, RF-DETR) shift scores by ~0.1 when the u8 rounding
    /// pattern changes.
    TorchBilinear,
}

/// Resize strategy for the `resize_crop` preprocessing method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResizeMode {
    /// Resize to an exact `[w, h]` (may distort aspect ratio).
    #[default]
    Exact,
    /// Resize so the shorter side equals `resize_size[0]`, preserving aspect ratio
    /// (torchvision `Resize(int)` idiom). Pairs with `center_crop`.
    ShorterSide,
}

/// Parameters for the `resize_crop` preprocessing method (ONB-1 center-crop models).
///
/// Pipeline: optional center-square crop -> resize (per `resize_mode` + the
/// manifest `interpolation`) -> optional center-crop to the model `input_size`.
/// Covers the Ultralytics YOLOv8-cls idiom (`pre_crop_square` + exact resize),
/// the torchvision `Resize(S)+CenterCrop(C)` idiom (`ShorterSide` + `center_crop`),
/// and alita (square crop + LANCZOS resize + center-crop).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResizeCropConfig {
    /// Crop the center `min(h,w)` square before resizing (Ultralytics / alita).
    pub pre_crop_square: bool,
    /// Resize target: `[w, h]` for `Exact`, or `[shorter_side, _]` for `ShorterSide`.
    pub resize_size: [u32; 2],
    /// How `resize_size` is interpreted.
    pub resize_mode: ResizeMode,
    /// Center-crop the resized image down to the model `input_size` as the final step.
    pub center_crop: bool,
}

/// Inference precision: tensor data type used inside the ONNX graph.
///
/// FP32 is the default (preserves pre-3.8 behaviour). FP16 requires:
/// - A FP16-converted ONNX model file specified via `[model] file_fp16`
/// - Tensor Cores on the GPU (sm_80+ for fast FP16; sm_75 RTX 20-series works
///   but slower; pre-Volta has no Tensor Cores and FP16 may be slower than FP32)
///
/// ORT's `transformers.float16` converter with `keep_io_types=True` keeps the
/// model's input/output as FP32, so sparrow-engine's preprocess + postprocess code is
/// unchanged when switching precision — only the model file differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Precision {
    /// 32-bit float — sparrow-engine's default.
    #[default]
    Fp32,
    /// 16-bit float — ~1.7x faster on Tensor Cores, ≤0.5% IoU drop.
    Fp16,
    /// 8-bit integer (quantized). TFLite/LiteRT (mobile) only — precision is
    /// baked into the single `.tflite` file, so the mobile loader uses `file`
    /// directly. Rejected for `format = "onnx"` (cpu/gpu) at manifest parse.
    Int8,
}

/// TensorRT inference precision for the GPU flavor's per-model TRT opt-in.
///
/// This is independent from `[inference] precision`: the existing precision
/// selects the model artifact (`file` vs `file_fp16`), while this value configures
/// TensorRT engine building for manifests that opt into `[inference.trt]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrtPrecision {
    /// Build a 32-bit float TensorRT engine.
    Fp32,
    /// Build a 16-bit float TensorRT engine.
    #[default]
    Fp16,
    /// Build an 8-bit integer TensorRT engine.
    Int8,
}

/// TensorRT execution mode for a model manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrtMode {
    /// Do not permit TensorRT warm-up for this model.
    Off,
    /// Serve on CUDA by default; build TensorRT only on explicit warm-up.
    OnDemand,
    /// Serve on CUDA by default; include this model in boot-time TRT warm-up.
    Always,
}

/// Inference strategy: single-shot, tiled, or sliding window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InferenceStrategy {
    /// One `session.run()` on the full preprocessed image.
    Single,
    /// Split image into tiles, run each, aggregate outputs.
    Tiled {
        tile_size: [u32; 2],
        tile_overlap: u32,
    },
    /// Sliding window over audio segments.
    SlidingWindow {
        segment_duration_s: f32,
        segment_stride_s: f32,
    },
}

/// Optional `[inference.trt]` TensorRT settings for the GPU flavor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrtConfig {
    /// Legacy TensorRT eligibility flag. Missing in a present table defaults to true.
    #[serde(default = "default_trt_enabled")]
    pub enabled: bool,
    /// TensorRT execution mode. When present, this supersedes `enabled`.
    #[serde(default)]
    pub mode: Option<TrtMode>,
    /// TensorRT builder precision. Missing field defaults to FP16.
    #[serde(default)]
    pub precision: TrtPrecision,
    /// TensorRT builder optimization level. Valid range is 1..=5.
    #[serde(default = "default_trt_builder_optimization_level")]
    pub builder_optimization_level: u8,
    /// False = SM-specific engine; true = SM-portable hardware-compatible mode.
    #[serde(default)]
    pub engine_hw_compatible: bool,
    /// Allow TensorFloat-32 convolution math in the CUDA execution provider.
    /// Defaults to true to preserve existing GPU behavior. Models whose
    /// validated FP32 parity requires full mantissa precision can opt out.
    #[serde(default = "default_cuda_tf32")]
    pub cuda_tf32: bool,
    /// Minimum dynamic-shape profile dimensions, keyed by ONNX input tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_min: Option<BTreeMap<String, Vec<i64>>>,
    /// Optimal dynamic-shape profile dimensions, keyed by ONNX input tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_opt: Option<BTreeMap<String, Vec<i64>>>,
    /// Maximum dynamic-shape profile dimensions, keyed by ONNX input tensor name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_max: Option<BTreeMap<String, Vec<i64>>>,
}

impl TrtConfig {
    /// Resolve the new `mode` key and legacy `enabled` key into one contract.
    pub fn effective_mode(&self) -> TrtMode {
        if let Some(mode) = self.mode {
            return mode;
        }

        if self.enabled {
            TrtMode::OnDemand
        } else {
            TrtMode::Off
        }
    }

    /// A default on-demand `TrtConfig` for a section-less ONNX manifest:
    /// CUDA-served, TensorRT built only on explicit warm-up, FP16 builder,
    /// default optimization level. Used by [`warmup_trt_config`] so the GPU
    /// warm-up path lowers a section-less ONNX model to TensorRT, matching the
    /// `/v1/catalog` projection.
    pub fn on_demand_default() -> Self {
        Self {
            enabled: true,
            mode: Some(TrtMode::OnDemand),
            precision: TrtPrecision::default(),
            builder_optimization_level: default_trt_builder_optimization_level(),
            engine_hw_compatible: false,
            cuda_tf32: true,
            profile_min: None,
            profile_opt: None,
            profile_max: None,
        }
    }
}

/// Resolve the effective TensorRT mode for a model, applying the section-less
/// default in ONE place so every consumer agrees.
///
/// - An explicit `[inference.trt]` section is honoured via
///   [`TrtConfig::effective_mode`].
/// - A manifest with NO section is TRT-compatible by default for ONNX models
///   ([`TrtMode::OnDemand`]: served on CUDA, TensorRT built only on explicit
///   warm-up) and [`TrtMode::Off`] for non-ONNX artifacts (tflite / cascade
///   cannot lower to TensorRT).
///
/// Single-sourced so the `/v1/catalog` projection (`discover.rs`) and the GPU
/// warm-up path (`engine.rs`) can never disagree (OQ-2026-07-07-1).
pub fn resolve_trt_mode(trt: Option<&TrtConfig>, format: &str) -> TrtMode {
    match trt {
        Some(config) => config.effective_mode(),
        None if format == "onnx" => TrtMode::OnDemand,
        None => TrtMode::Off,
    }
}

/// The `TrtConfig` to force during an explicit warm-up build, applying the
/// section-less default. Returns `None` when the model is not TRT-eligible
/// (explicit `off`, or a non-ONNX artifact); a section-less ONNX manifest
/// yields [`TrtConfig::on_demand_default`] so the warm-up path lowers it to
/// TensorRT.
pub fn warmup_trt_config(trt: Option<&TrtConfig>, format: &str) -> Option<TrtConfig> {
    match resolve_trt_mode(trt, format) {
        TrtMode::Off => None,
        _ => Some(trt.cloned().unwrap_or_else(TrtConfig::on_demand_default)),
    }
}

fn explicit_trt_mode_enabled_contradiction(table: &toml::Table) -> Option<(TrtMode, bool)> {
    let trt = table.get("inference")?.as_table()?.get("trt")?.as_table()?;
    let mode = match trt.get("mode")?.as_str()? {
        "off" => TrtMode::Off,
        "on_demand" => TrtMode::OnDemand,
        "always" => TrtMode::Always,
        _ => return None,
    };
    let enabled = trt.get("enabled")?.as_bool()?;
    matches!(
        (mode, enabled),
        (TrtMode::Off, true) | (TrtMode::OnDemand | TrtMode::Always, false)
    )
    .then_some((mode, enabled))
}

fn warn_trt_mode_enabled_contradiction(mode: TrtMode, enabled: bool) {
    tracing::warn!(
        target: "sparrow_engine_types::manifest",
        ?mode,
        enabled,
        "inference.trt.mode contradicts legacy inference.trt.enabled; using mode"
    );
}

/// Activation policy for independent multi-label class outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiLabelActivation {
    /// Apply an independent sigmoid to every class logit.
    Sigmoid,
    /// The model already emits independent probabilities in `[0, 1]`.
    None,
}

impl MultiLabelActivation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sigmoid => "sigmoid",
            Self::None => "none",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioEventAnchor {
    BottomLeft,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TfEventPeaksConfig {
    pub nms_kernel_time: usize,
    pub nms_kernel_freq: usize,
    pub detection_threshold: f32,
    pub classification_threshold: f32,
    pub top_k_per_second: usize,
    pub size_time_scale: f64,
    pub size_frequency_hz_per_unit: f64,
    pub anchor: AudioEventAnchor,
    pub max_classes: usize,
    pub batch_size: usize,
}

/// Postprocessing method: how raw model output becomes detections/classifications.
#[derive(Debug, Clone, PartialEq)]
pub enum PostprocessMethod {
    /// YOLO end-to-end (NMS in ONNX graph). Confidence filter + bbox normalization.
    YoloE2e,
    /// MegaDetector v5a. Confidence filter + class scoring + bbox normalization.
    MegadetV5a {
        /// IoU threshold for non-max suppression (NMS not in graph for v5).
        iou_threshold: f32,
    },
    /// Heatmap peak finding (HerdNet). Point-to-box conversion.
    HeatmapPeaks {
        peak_threshold: f32,
        adaptive: bool,
        point_to_box_half_size: u32,
    },
    /// HerdNet/animaloc LMDS on a mean-stitched single-channel heatmap
    /// (MegaDetector-Overhead OWL-D). Tiled-only. Tiles follow the upstream
    /// `ImageToPatches` grid (single pass when the image fits one tile,
    /// otherwise unfold + one residual tile), padding is zero in normalized
    /// space, overlapping heatmaps are mean-fused, and local maxima (3x3
    /// max-pool equality, ties kept) are selected once on the global map.
    HeatmapLmds {
        /// Final per-point score threshold (`score_threshold` upstream).
        peak_threshold: f32,
        /// Keep maxima `>= adapt_threshold * global_max` (`adapt_ts`).
        adapt_threshold: f32,
        /// Emit nothing when `global_max < negative_threshold` (`neg_ts`).
        negative_threshold: f32,
        point_to_box_half_size: u32,
    },
    /// RT-DETR packed TopK detector output: [cx, cy, w, h, score, class_id].
    RtDetrTopk {
        /// Optional manifest cap for fixed-query outputs after score sorting.
        topk: Option<usize>,
    },
    /// RetinaNet packed candidates followed by class-aware Gaussian Soft-NMS,
    /// original-score restoration, and class-agnostic hard suppression.
    RetinaNetSoftNms {
        candidate_threshold: f32,
        sigma: f32,
        soft_score_threshold: f32,
        hard_iou_threshold: f32,
        max_detections: usize,
    },
    /// Softmax → argmax → label lookup (classifiers).
    Softmax,
    /// Sigmoid activation for binary audio detection.
    Sigmoid { confidence_threshold: f32 },
    /// Thresholded independent class probabilities for raw-audio classifiers.
    MultiLabel {
        confidence_threshold: f32,
        activation: MultiLabelActivation,
        max_classes: usize,
        frames_per_window: usize,
    },
    /// Localized time-frequency event peaks from dense model output maps.
    TfEventPeaks(TfEventPeaksConfig),
    /// Embedding vector output for image encoders.
    Embedding { normalize: bool },
}

/// Label file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LabelFormat {
    /// One label name per line. Line number (0-based) = label ID.
    OnePerLine,
    /// Each line: `name,index` (e.g., `animal,0`).
    NameIndexCsv,
    /// Each line: `index,name` (e.g., `0,animal`).
    IndexNameCsv,
}

impl PreprocessMethod {
    /// Return a static string name for error messages and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            PreprocessMethod::Letterbox => "letterbox",
            PreprocessMethod::Resize => "resize",
            PreprocessMethod::ResizeMinMax => "resize_min_max",
            PreprocessMethod::ResizeCrop => "resize_crop",
            PreprocessMethod::MelSpectrogram { .. } => "mel_spectrogram",
            PreprocessMethod::RawAudio { .. } => "raw_audio",
            PreprocessMethod::PcenSpectrogram(_) => "pcen_spectrogram",
        }
    }

    /// True for any audio preprocessing method. Used to gate manifest field
    /// requirements (image fields like `input_size`/`layout`/`normalization`
    /// are not required for audio models).
    pub fn is_audio(&self) -> bool {
        matches!(
            self,
            PreprocessMethod::MelSpectrogram { .. }
                | PreprocessMethod::RawAudio { .. }
                | PreprocessMethod::PcenSpectrogram(_)
        )
    }
}

impl PostprocessMethod {
    /// Return a static string name for error messages and diagnostics.
    pub fn as_str(&self) -> &'static str {
        match self {
            PostprocessMethod::YoloE2e => "yolo_e2e",
            PostprocessMethod::MegadetV5a { .. } => "megadet_v5a",
            PostprocessMethod::HeatmapPeaks { .. } => "heatmap_peaks",
            PostprocessMethod::HeatmapLmds { .. } => "heatmap_lmds",
            PostprocessMethod::RtDetrTopk { .. } => "rtdetr_topk",
            PostprocessMethod::RetinaNetSoftNms { .. } => "retinanet_soft_nms",
            PostprocessMethod::Softmax => "softmax",
            PostprocessMethod::Sigmoid { .. } => "sigmoid",
            PostprocessMethod::MultiLabel { .. } => "multi_label",
            PostprocessMethod::TfEventPeaks(_) => "tf_event_peaks",
            PostprocessMethod::Embedding { .. } => "embedding",
        }
    }
}

/// How a pipeline converts a detector box into an integer crop window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CropWindow {
    /// Existing behavior: round all normalized edges independently, clamp to
    /// the image, and require at least two pixels on each axis.
    #[default]
    RoundClamp,
    /// DeepForest/rasterio behavior: truncate the source-pixel origin and
    /// truncate `max(1, extent)`.
    TruncateExtent,
    /// DeepFaune `get_crop` behavior: round origin and size (half-to-even),
    /// grow the shorter side by `int(diff / 2)` on each end, then clip each
    /// edge to the image (clip, not shift).
    SquareExpand,
}

impl CropWindow {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RoundClamp => "round_clamp",
            Self::TruncateExtent => "truncate_extent",
            Self::SquareExpand => "square_expand",
        }
    }
}

/// Classifier-owned crop contract used only by detector-to-classifier
/// pipelines. Standalone classification ignores this section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CropConfig {
    pub window: CropWindow,
    pub expand_pixels: u32,
    pub batch_size: u32,
}

impl Default for CropConfig {
    fn default() -> Self {
        Self {
            window: CropWindow::RoundClamp,
            expand_pixels: 0,
            batch_size: 1,
        }
    }
}

// ---------------------------------------------------------------------------
// Public structs — parsed and validated manifest data
// ---------------------------------------------------------------------------

/// A fully validated model manifest.
#[derive(Debug, Clone)]
pub struct ModelManifest {
    pub id: String,
    pub format: String,
    pub model_file: String,

    pub preprocess_method: PreprocessMethod,
    /// Image-only: target [width, height]. None for audio models.
    pub input_size: Option<[u32; 2]>,
    /// Image-only: tensor layout. None for audio models.
    pub layout: Option<Layout>,
    /// Image-only: pixel normalization. None for audio models.
    pub normalization: Option<Normalization>,
    /// Image-only: letterbox pad value. None for audio models.
    pub pad_value: Option<f32>,
    /// Image-only: channel order expected by the model. None for audio models.
    /// Defaults to `Rgb` (preserves pre-3.8 behaviour) when manifest field absent.
    pub channel_order: Option<ChannelOrder>,

    /// Image-only: resize interpolation filter. None for audio models / when the
    /// manifest omits the field (defaults to `Bilinear` at use). `Bicubic` maps
    /// to the `image`-crate `CatmullRom` filter (matches PIL/torchvision bicubic).
    pub interpolation: Option<Interpolation>,

    /// Image-only: resize+center-crop parameters. `Some` only when
    /// `preprocess_method == ResizeCrop`; `None` for all other methods.
    pub resize_crop: Option<ResizeCropConfig>,

    /// Image classifier/encoder only: banner row crop applied to the whole
    /// image before resize. `None` leaves the image untouched.
    pub banner_crop: Option<BannerCrop>,

    /// Optional classifier-owned crop contract. `None` preserves the legacy
    /// `round_clamp`, zero-expansion, one-crop-per-call pipeline behavior.
    pub crop: Option<CropConfig>,

    /// Inference precision: FP32 (default) or FP16. When `Fp16`, the engine
    /// loads `model_file_fp16` instead of `model_file`. Phase 3.8 fix.
    pub precision: Precision,
    /// Optional path to FP16-converted ONNX file (relative to manifest dir).
    /// Required when `precision = Fp16`. Created via `tools/convert_fp16.py`.
    pub model_file_fp16: Option<String>,

    pub inference_strategy: InferenceStrategy,
    /// Optional per-model TensorRT settings from `[inference.trt]`.
    /// `None` preserves backward compatibility for manifests without the section.
    pub trt: Option<TrtConfig>,

    pub postprocess_method: PostprocessMethod,
    pub confidence_threshold: Option<f32>,
    pub embedding_version: Option<String>,
    pub embedding_dim: Option<usize>,
    pub embedding_metric: Option<EmbeddingMetric>,

    /// Label file path (relative to manifest dir). None for binary detectors.
    pub label_file: Option<String>,
    /// Label file format. None when label_file is None.
    pub label_format: Option<LabelFormat>,

    /// Whether this model is the default for its type.
    pub default: bool,

    /// Rendering / behaviour hint from `[model].subtype`.
    ///
    /// `Standard` (default, bbox rendering) when absent; `Overhead` triggers
    /// centroid-dot rendering in `viz::render` (MT-9 fix, Phase 3.5 S3).
    /// Backward-compatible: missing field → `Standard`.
    pub subtype: ModelSubtype,

    pub onnx_sha256: Option<String>,
    pub onnx_size_bytes: Option<u64>,
    pub version: Option<String>,
    pub description: Option<String>,

    /// Optional `[provenance]` section. None when the manifest omits it.
    /// Phase 4 — sparrow-engine round-trips these values for sibling-repo joins
    /// without interpreting them.
    pub provenance: Option<ProvenanceRecord>,

    /// Optional `[drift_reference]` section (Phase 4 W4). Reference class
    /// distribution against which per-request `DriftMetrics::class_distribution_psi`
    /// is computed. `None` ⇒ PSI is `None` in every request's drift snapshot.
    pub drift_reference: Option<DriftReference>,

    /// Backward-compatible catalog metadata parsed from flat keys inside
    /// `[model]` (model-zoo metadata update, additive 2026-07). Defaults to an
    /// all-empty `CatalogMetadata` for manifests that carry none of the keys.
    pub catalog_metadata: CatalogMetadata,
}

/// A single step in a pipeline.
#[derive(Debug, Clone)]
pub struct PipelineStep {
    pub role: PipelineRole,
    pub model: String,
}

/// Role of a pipeline step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineRole {
    Detector,
    Classifier,
}

/// A fully validated pipeline manifest.
#[derive(Debug, Clone)]
pub struct PipelineManifest {
    pub id: String,
    pub steps: Vec<PipelineStep>,

    /// Backward-compatible catalog metadata parsed from flat keys inside
    /// `[pipeline]` (model-zoo metadata update, additive 2026-07). Defaults to
    /// an all-empty `CatalogMetadata` for pipelines that carry none of the keys.
    pub catalog_metadata: CatalogMetadata,

    /// Optional `[provenance]` section on a pipeline manifest (additive
    /// 2026-07). Mirrors the model-manifest provenance surface; `None` when the
    /// pipeline omits the section.
    pub provenance: Option<ProvenanceRecord>,
}

/// Optional `[provenance]` section on a model manifest — three pointer fields
/// that link a deployed sparrow-engine model back to its training artefacts in the
/// (eventual) sibling repos `bongo-fine-tuning` and `sparrow-data`.
///
/// Phase 4 (Phase 3.7 Track A folded the v4-era "Phase 5a" pointer fields here,
/// 2026-04-30 user directive). Bongo only round-trips these fields; the values
/// are opaque to the engine. They surface in `InferenceLogRecord` (W2) so
/// downstream `sparrow-data` can join inference rows to training artefacts
/// without sparrow-engine gaining any sibling-repo coupling.
///
/// All fields are optional. Manifests without `[provenance]` load unchanged.
/// `Serialize` is derived because `InferenceLogRecord` embeds the same struct
/// on the wire — keeps a single canonical type, no parallel definitions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_dataset_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_experiment_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_repo_commit: Option<String>,

    /// Model-zoo attribution (additive, 2026-07). Organization that trained /
    /// developed the model. Optional; catalog validation (not this generic
    /// parser) owns any controlled-vocabulary rule on the value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub developer: Option<String>,
    /// Model-zoo attribution (additive, 2026-07). Organization that owns /
    /// stewards the model. Optional; catalog validation owns vocabulary rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// Model-zoo attribution (additive, 2026-07). Relationship of the model to
    /// the AI for Good (AI4G) program. Optional; unknown strings fail the
    /// manifest/pipeline parse with a contextual error rather than panicking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai4g_relationship: Option<Ai4gRelationship>,
}

/// Geographic applicability scope of a model (model-zoo catalog metadata,
/// additive 2026-07). Serialized as snake_case (`global` | `regional` |
/// `foundational`) on both the TOML manifest surface and the JSON catalog API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeoScope {
    /// Applies worldwide; `geo_regions` must be empty.
    Global,
    /// Applies to specific regions; `geo_regions` must be non-empty.
    Regional,
    /// A foundational / backbone model with no geographic specialization;
    /// `geo_regions` must be empty.
    Foundational,
}

impl GeoScope {
    /// Parse a manifest string value into a `GeoScope`. Returns `None` for
    /// unknown strings so the caller can raise a contextual
    /// manifest/pipeline error instead of a raw serde/TOML error.
    fn parse_manifest_value(s: &str) -> Option<Self> {
        match s {
            "global" => Some(Self::Global),
            "regional" => Some(Self::Regional),
            "foundational" => Some(Self::Foundational),
            _ => None,
        }
    }
}

/// Relationship of a model to the AI for Good (AI4G) program (model-zoo catalog
/// metadata, additive 2026-07). Serialized as snake_case (`first_party` |
/// `third_party` | `unverified`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ai4gRelationship {
    /// Developed inside the AI4G program.
    FirstParty,
    /// Developed by a third party, integrated into the catalog.
    ThirdParty,
    /// Relationship not yet verified.
    Unverified,
}

impl Ai4gRelationship {
    /// Parse a manifest string value into an `Ai4gRelationship`. Returns `None`
    /// for unknown strings so the caller can raise a contextual
    /// manifest/pipeline error instead of a raw serde/TOML error.
    fn parse_manifest_value(s: &str) -> Option<Self> {
        match s {
            "first_party" => Some(Self::FirstParty),
            "third_party" => Some(Self::ThirdParty),
            "unverified" => Some(Self::Unverified),
            _ => None,
        }
    }
}

/// Backward-compatible catalog metadata shared by model and pipeline manifests
/// (model-zoo metadata update, additive 2026-07). Every field is optional /
/// defaultable; a descriptor carrying none of these keys loads unchanged.
///
/// Parsed from FLAT keys inside `[model]` (model manifests) or `[pipeline]`
/// (pipeline manifests). The engine round-trips these values; controlled-
/// vocabulary content rules (e.g. which organizations are allowed) live in the
/// catalog-integrity layer, not this generic parser.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogMetadata {
    /// Human-facing display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    /// Family tags (e.g. detector family). Missing key => empty vec. Values
    /// must be non-empty and unique.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub family: Vec<String>,
    /// Whether the model predicts species directly (`true`) or requires a
    /// detector gate class (`false`). `None` when unspecified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub species_direct: Option<bool>,
    /// Detector gate class this model gates on. Required iff
    /// `species_direct == Some(false)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_gate_class: Option<String>,
    /// Geographic scope. Governs the `geo_regions` / `geo_locality` rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_scope: Option<GeoScope>,
    /// Region IDs (lowercase snake_case ASCII slugs). Missing key => empty vec.
    /// Non-empty only for `geo_scope = regional`; values must be unique.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geo_regions: Vec<String>,
    /// Free-form locality label, valid only for `geo_scope = regional`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geo_locality: Option<String>,
}

// ---------------------------------------------------------------------------
// Raw TOML deserialization types (private)
// ---------------------------------------------------------------------------

/// Top-level raw TOML for model manifests.
#[derive(Deserialize)]
struct RawModelToml {
    model: RawModel,
    preprocessing: RawPreprocessing,
    inference: RawInference,
    postprocessing: RawPostprocessing,
    /// Optional: binary detectors (e.g., audio bird detector) have no labels.
    labels: Option<RawLabels>,
    /// Optional `[provenance]` pointer fields (Phase 4).
    #[serde(default)]
    provenance: Option<RawProvenance>,
    /// Optional `[drift_reference]` section (Phase 4 W4).
    #[serde(default)]
    drift_reference: Option<RawDriftReference>,
    /// Optional `[embedding]` section for image encoders.
    #[serde(default)]
    embedding: Option<RawEmbedding>,
    /// Optional classifier-owned `[crop]` section.
    #[serde(default)]
    crop: Option<RawCrop>,
}

#[derive(Deserialize, Default)]
struct RawCrop {
    #[serde(default)]
    window: Option<String>,
    #[serde(default)]
    expand_pixels: Option<u32>,
    #[serde(default)]
    batch_size: Option<u32>,
}

/// Raw TOML mirror of `DriftReference`. Inline `class_distribution` map
/// stays as `BTreeMap<String, f32>` so the parser preserves operator-supplied
/// frequency values exactly (no rescaling).
#[derive(Deserialize, Default)]
struct RawDriftReference {
    #[serde(default)]
    class_distribution: std::collections::BTreeMap<String, f32>,
}

/// Raw TOML mirror of `ProvenanceRecord`. Each field is `#[serde(default)]`
/// so missing entries become `None` instead of failing the parse.
///
/// `ai4g_relationship` is parsed as a raw `String` (not the enum) so an unknown
/// value yields a contextual `InvalidManifest`/`InvalidPipeline` error at
/// conversion time rather than an opaque `TomlParse` error.
#[derive(Deserialize, Default)]
struct RawProvenance {
    #[serde(default)]
    training_dataset_id: Option<String>,
    #[serde(default)]
    training_experiment_id: Option<String>,
    #[serde(default)]
    training_repo_commit: Option<String>,
    #[serde(default)]
    developer: Option<String>,
    #[serde(default)]
    owner: Option<String>,
    #[serde(default)]
    ai4g_relationship: Option<String>,
}

/// Owned bundle of the raw flat catalog-metadata keys pulled from `[model]` or
/// `[pipeline]`. Not a `Deserialize` target itself — the keys are parsed as
/// flat fields on `RawModel` / `RawPipeline` (the manifest surface is flat, not
/// nested), then moved into this bundle for the shared `build_catalog_metadata`
/// validation path. `geo_scope` stays a raw `String` for the same contextual-
/// error reason as `RawProvenance::ai4g_relationship`.
#[derive(Default)]
struct RawCatalogMetadata {
    display_name: Option<String>,
    family: Vec<String>,
    species_direct: Option<bool>,
    detector_gate_class: Option<String>,
    geo_scope: Option<String>,
    geo_regions: Vec<String>,
    geo_locality: Option<String>,
}

#[derive(Deserialize)]
struct RawModel {
    id: String,
    format: String,
    file: String,
    /// Optional FP16-converted ONNX file (Phase 3.8). Used when
    /// `[inference] precision = "fp16"`.
    #[serde(default)]
    file_fp16: Option<String>,
    #[serde(default)]
    default: bool,
    /// Rendering / behaviour hint. Accepts "standard" | "overhead". Missing
    /// field defaults to "standard" for backward compatibility with pre-3.5
    /// manifests. Added in Phase 3.5 S3 (item #3, MT-9 fix).
    #[serde(default)]
    subtype: Option<String>,
    #[serde(default)]
    onnx_sha256: Option<String>,
    #[serde(default)]
    onnx_size_bytes: Option<u64>,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    description: Option<String>,

    // -- Flat catalog-metadata keys inside [model] (additive 2026-07) --
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    family: Vec<String>,
    #[serde(default)]
    species_direct: Option<bool>,
    #[serde(default)]
    detector_gate_class: Option<String>,
    #[serde(default)]
    geo_scope: Option<String>,
    #[serde(default)]
    geo_regions: Vec<String>,
    #[serde(default)]
    geo_locality: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBannerCrop {
    top: f64,
    bottom: f64,
}

#[derive(Deserialize)]
struct RawPreprocessing {
    method: String,
    /// Per-channel mean/std on `x / 255`, required by `normalization = "mean_std"`.
    #[serde(default)]
    mean: Option<[f32; 3]>,
    #[serde(default)]
    std: Option<[f32; 3]>,
    /// Banner row crop fractions applied before resize.
    #[serde(default)]
    banner_crop: Option<RawBannerCrop>,
    // Image-specific fields (required for vision, absent for audio).
    input_size: Option<[u32; 2]>,
    layout: Option<String>,
    normalization: Option<String>,
    #[serde(default)]
    pad_value: Option<f32>,
    /// Channel order: "rgb" (default) | "bgr". Phase 3.8 fix for YOLO-family
    /// models trained via Ultralytics (which use BGR per cv2 default).
    #[serde(default)]
    channel_order: Option<String>,
    /// Resize interpolation: "bilinear" (default) | "bicubic" | "lanczos" |
    /// "cv2_bilinear".
    #[serde(default)]
    interpolation: Option<String>,
    // resize_crop-specific fields (used only when method = "resize_crop").
    #[serde(default)]
    pre_crop_square: Option<bool>,
    #[serde(default)]
    resize_size: Option<[u32; 2]>,
    #[serde(default)]
    resize_mode: Option<String>,
    #[serde(default)]
    center_crop: Option<bool>,
    // Audio-specific fields (required for mel_spectrogram, absent for vision).
    sample_rate: Option<u32>,
    n_fft: Option<u32>,
    hop_length: Option<u32>,
    n_mels: Option<u32>,
    fmin: Option<f32>,
    fmax: Option<f32>,
    top_db: Option<f32>,
    window: Option<String>,
    mel_scale: Option<String>,
    filter_norm: Option<String>,
    // Raw-audio-specific fields (required for raw_audio).
    /// Number of samples per inference window (= segment_duration_s × sample_rate).
    /// Required for `raw_audio`. For Perch 2: 160000 = 5 s × 32 kHz.
    window_samples: Option<u32>,
    /// RawAudio-only opt-in (RP-27 Part 2, 2026-06-05): when true, the
    /// engine passes a second ONNX input `orig_sample_rate [1] int64`
    /// alongside the audio tensor so the model can apply in-graph
    /// fill_highfreq.
    #[serde(default)]
    pass_orig_sample_rate: Option<bool>,
    /// Opt-in high-frequency fill for mel_spectrogram preprocess (RP-27).
    /// Defaults to `false` (md-audiobirds-v1 behavior). When `true` and the
    /// engine resamples upward, mel bins above `orig_sr/2 - 2500 Hz` are
    /// replaced with the 10th-percentile dB of valid bins. Ignored for
    /// non-mel preprocess methods.
    #[serde(default)]
    fill_highfreq: Option<bool>,
    // PCEN spectrogram fields for time-frequency audio event models.
    #[serde(default)]
    resampler: Option<String>,
    #[serde(default)]
    center: Option<bool>,
    #[serde(default)]
    power: Option<u32>,
    #[serde(default)]
    spec_height: Option<usize>,
    #[serde(default)]
    resize_factor: Option<f32>,
    #[serde(default)]
    resize_interpolation: Option<String>,
    #[serde(default)]
    frame_rate_hz: Option<f32>,
    #[serde(default)]
    model_time_frames: Option<usize>,
    #[serde(default)]
    pcen_smoothing_constant: Option<f64>,
    #[serde(default)]
    pcen_gain: Option<f64>,
    #[serde(default)]
    pcen_bias: Option<f64>,
    #[serde(default)]
    pcen_power: Option<f64>,
    #[serde(default)]
    pcen_eps: Option<f64>,
    #[serde(default)]
    pcen_input_scale: Option<f64>,
    #[serde(default)]
    spectral_mean_subtraction: Option<bool>,
    #[serde(default)]
    tail_policy: Option<String>,
    #[serde(default)]
    max_input_duration_s: Option<f32>,
}

#[derive(Deserialize)]
struct RawInference {
    strategy: String,
    /// Inference precision: "fp32" (default) | "fp16". Phase 3.8.
    #[serde(default)]
    precision: Option<String>,
    // Tiled fields.
    tile_size: Option<[u32; 2]>,
    tile_overlap: Option<u32>,
    // Sliding window fields.
    segment_duration_s: Option<f32>,
    segment_stride_s: Option<f32>,
    #[serde(default)]
    batch_size: Option<usize>,
    /// Optional `[inference.trt]` nested table.
    #[serde(default)]
    trt: Option<TrtConfig>,
}

#[derive(Deserialize)]
struct RawPostprocessing {
    method: String,
    confidence_threshold: Option<f32>,
    activation: Option<String>,
    max_classes: Option<usize>,
    frames_per_window: Option<usize>,
    iou_threshold: Option<f32>,
    candidate_threshold: Option<f32>,
    sigma: Option<f32>,
    soft_score_threshold: Option<f32>,
    hard_iou_threshold: Option<f32>,
    max_detections: Option<usize>,
    peak_threshold: Option<f32>,
    adaptive: Option<bool>,
    point_to_box_half_size: Option<u32>,
    adapt_threshold: Option<f32>,
    negative_threshold: Option<f32>,
    topk: Option<usize>,
    nms_kernel_time: Option<usize>,
    nms_kernel_freq: Option<usize>,
    detection_threshold: Option<f32>,
    classification_threshold: Option<f32>,
    top_k_per_second: Option<usize>,
    size_time_scale: Option<f64>,
    size_frequency_hz_per_unit: Option<f64>,
    anchor: Option<String>,
    #[serde(default)]
    normalize: Option<bool>,
}

#[derive(Deserialize, Default)]
struct RawEmbedding {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    dim: Option<usize>,
    #[serde(default)]
    metric: Option<String>,
}

#[derive(Deserialize)]
struct RawLabels {
    file: String,
    format: String,
}

/// Top-level raw TOML for pipeline manifests.
#[derive(Deserialize)]
struct RawPipelineToml {
    pipeline: RawPipeline,
    /// Present if this is actually a model manifest (used for discrimination).
    model: Option<toml::Value>,
    /// Optional `[provenance]` section (additive 2026-07) — pipelines gained a
    /// provenance surface mirroring model manifests.
    #[serde(default)]
    provenance: Option<RawProvenance>,
}

#[derive(Deserialize)]
struct RawPipeline {
    id: String,
    steps: Vec<RawPipelineStep>,

    // -- Flat catalog-metadata keys inside [pipeline] (additive 2026-07) --
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    family: Vec<String>,
    #[serde(default)]
    species_direct: Option<bool>,
    #[serde(default)]
    detector_gate_class: Option<String>,
    #[serde(default)]
    geo_scope: Option<String>,
    #[serde(default)]
    geo_regions: Vec<String>,
    #[serde(default)]
    geo_locality: Option<String>,
}

#[derive(Deserialize)]
struct RawPipelineStep {
    role: String,
    model: String,
    #[serde(default)]
    crop_from: Option<String>,
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Parse and validate a model manifest from a TOML file.
///
/// # Errors
/// - `ManifestNotFound` if the file doesn't exist
/// - `TomlParse` if the TOML is malformed
/// - `WrongManifestType` if the file contains a `[pipeline]` section
/// - `UnsupportedFormat` if `format` is not "onnx" or "tflite"
/// - `MissingTiledFields` if `strategy = "tiled"` but `tile_size`/`tile_overlap` missing
/// - `PathTraversal` if any file path contains `..` components or is absolute
/// - `InvalidManifest` for other validation failures
pub fn load_manifest(path: &Path) -> Result<ModelManifest> {
    if !path.exists() {
        return Err(SparrowEngineError::ManifestNotFound(path.to_path_buf()));
    }

    let content = std::fs::read_to_string(path)?;

    // Discrimination: check for [pipeline] section before strict model parse.
    // A pipeline manifest won't parse as RawModelToml (missing [model]), so
    // check via loose Table parse first.
    let loose_table = content.parse::<toml::Table>().ok();
    if let Some(table) = &loose_table {
        if table.contains_key("pipeline") {
            return Err(SparrowEngineError::WrongManifestType);
        }
    }

    let raw: RawModelToml = toml::from_str(&content)?;
    if let Some((mode, enabled)) = loose_table
        .as_ref()
        .and_then(explicit_trt_mode_enabled_contradiction)
    {
        warn_trt_mode_enabled_contradiction(mode, enabled);
    }

    // -- Validate format. Both ONNX (cpu/gpu ORT flavors) and TFLite (mobile
    // LiteRT flavor) are accepted at this shared layer; each flavor's engine
    // rejects formats its own backend cannot load (flavor-strict — mirrors the
    // Device::Auto coercion contract). This keeps one manifest schema across all
    // flavors while preventing, e.g., an ORT engine from trying to load a .tflite.
    if raw.model.format != "onnx" && raw.model.format != "tflite" {
        return Err(SparrowEngineError::UnsupportedFormat {
            format: raw.model.format,
        });
    }

    // -- Validate id and file are non-empty --
    if raw.model.id.is_empty() {
        return Err(SparrowEngineError::InvalidManifest(
            "model id must not be empty".to_string(),
        ));
    }
    if raw.model.file.is_empty() {
        return Err(SparrowEngineError::InvalidManifest(
            "model file must not be empty".to_string(),
        ));
    }

    // -- Parse preprocessing --
    let is_audio = matches!(
        raw.preprocessing.method.as_str(),
        "mel_spectrogram" | "raw_audio" | "pcen_spectrogram"
    );

    let preprocess_method = match raw.preprocessing.method.as_str() {
        "letterbox" => PreprocessMethod::Letterbox,
        "resize" => PreprocessMethod::Resize,
        "resize_min_max" => PreprocessMethod::ResizeMinMax,
        "resize_crop" => PreprocessMethod::ResizeCrop,
        "raw_audio" => {
            let raw_err = |name: &str| {
                SparrowEngineError::InvalidManifest(format!("raw_audio requires '{name}' field"))
            };
            PreprocessMethod::RawAudio {
                sample_rate: raw
                    .preprocessing
                    .sample_rate
                    .ok_or_else(|| raw_err("sample_rate"))?,
                window_samples: raw
                    .preprocessing
                    .window_samples
                    .ok_or_else(|| raw_err("window_samples"))?,
                pass_orig_sample_rate: raw.preprocessing.pass_orig_sample_rate.unwrap_or(false),
            }
        }
        "mel_spectrogram" => {
            let mel_err = |name: &str| {
                SparrowEngineError::InvalidManifest(format!(
                    "mel_spectrogram requires '{name}' field"
                ))
            };
            PreprocessMethod::MelSpectrogram {
                sample_rate: raw
                    .preprocessing
                    .sample_rate
                    .ok_or_else(|| mel_err("sample_rate"))?,
                n_fft: raw.preprocessing.n_fft.ok_or_else(|| mel_err("n_fft"))?,
                hop_length: raw
                    .preprocessing
                    .hop_length
                    .ok_or_else(|| mel_err("hop_length"))?,
                n_mels: raw.preprocessing.n_mels.ok_or_else(|| mel_err("n_mels"))?,
                fmin: raw.preprocessing.fmin.ok_or_else(|| mel_err("fmin"))?,
                fmax: raw.preprocessing.fmax.ok_or_else(|| mel_err("fmax"))?,
                top_db: raw.preprocessing.top_db.ok_or_else(|| mel_err("top_db"))?,
                window: raw.preprocessing.window.ok_or_else(|| mel_err("window"))?,
                mel_scale: raw
                    .preprocessing
                    .mel_scale
                    .ok_or_else(|| mel_err("mel_scale"))?,
                filter_norm: raw
                    .preprocessing
                    .filter_norm
                    .ok_or_else(|| mel_err("filter_norm"))?,
                fill_highfreq: raw.preprocessing.fill_highfreq.unwrap_or(false),
            }
        }
        "pcen_spectrogram" => {
            let required = |name: &str| {
                SparrowEngineError::InvalidManifest(format!(
                    "pcen_spectrogram requires '{name}' field"
                ))
            };
            let resampler = match raw
                .preprocessing
                .resampler
                .as_deref()
                .ok_or_else(|| required("resampler"))?
            {
                "scipy_poly" => AudioResampler::ScipyPoly,
                other => {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "unsupported pcen_spectrogram resampler '{other}'; only 'scipy_poly' is implemented"
                    )))
                }
            };
            if raw.preprocessing.window.as_deref() != Some("hann_periodic") {
                return Err(SparrowEngineError::InvalidManifest(
                    "pcen_spectrogram requires window = 'hann_periodic'".to_string(),
                ));
            }
            if raw.preprocessing.resize_interpolation.as_deref() != Some("torch_bilinear") {
                return Err(SparrowEngineError::InvalidManifest(
                    "pcen_spectrogram requires resize_interpolation = 'torch_bilinear'".to_string(),
                ));
            }
            if raw.preprocessing.power != Some(1) {
                return Err(SparrowEngineError::InvalidManifest(
                    "pcen_spectrogram requires power = 1".to_string(),
                ));
            }
            let tail_policy = match raw
                .preprocessing
                .tail_policy
                .as_deref()
                .ok_or_else(|| required("tail_policy"))?
            {
                "drop" => AudioTailPolicy::Drop,
                other => {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "unsupported pcen_spectrogram tail_policy '{other}'; only 'drop' is implemented"
                    )))
                }
            };
            PreprocessMethod::PcenSpectrogram(PcenSpectrogramConfig {
                sample_rate: raw
                    .preprocessing
                    .sample_rate
                    .ok_or_else(|| required("sample_rate"))?,
                resampler,
                n_fft: raw.preprocessing.n_fft.ok_or_else(|| required("n_fft"))? as usize,
                hop_length: raw
                    .preprocessing
                    .hop_length
                    .ok_or_else(|| required("hop_length"))? as usize,
                center: raw.preprocessing.center.ok_or_else(|| required("center"))?,
                fmin: raw.preprocessing.fmin.ok_or_else(|| required("fmin"))?,
                fmax: raw.preprocessing.fmax.ok_or_else(|| required("fmax"))?,
                spec_height: raw
                    .preprocessing
                    .spec_height
                    .ok_or_else(|| required("spec_height"))?,
                resize_factor: raw
                    .preprocessing
                    .resize_factor
                    .ok_or_else(|| required("resize_factor"))?,
                frame_rate_hz: raw
                    .preprocessing
                    .frame_rate_hz
                    .ok_or_else(|| required("frame_rate_hz"))?,
                model_time_frames: raw
                    .preprocessing
                    .model_time_frames
                    .ok_or_else(|| required("model_time_frames"))?,
                pcen_smoothing_constant: raw
                    .preprocessing
                    .pcen_smoothing_constant
                    .ok_or_else(|| required("pcen_smoothing_constant"))?,
                pcen_gain: raw
                    .preprocessing
                    .pcen_gain
                    .ok_or_else(|| required("pcen_gain"))?,
                pcen_bias: raw
                    .preprocessing
                    .pcen_bias
                    .ok_or_else(|| required("pcen_bias"))?,
                pcen_power: raw
                    .preprocessing
                    .pcen_power
                    .ok_or_else(|| required("pcen_power"))?,
                pcen_eps: raw
                    .preprocessing
                    .pcen_eps
                    .ok_or_else(|| required("pcen_eps"))?,
                pcen_input_scale: raw
                    .preprocessing
                    .pcen_input_scale
                    .ok_or_else(|| required("pcen_input_scale"))?,
                spectral_mean_subtraction: raw
                    .preprocessing
                    .spectral_mean_subtraction
                    .ok_or_else(|| required("spectral_mean_subtraction"))?,
                tail_policy,
                max_input_duration_s: raw
                    .preprocessing
                    .max_input_duration_s
                    .ok_or_else(|| required("max_input_duration_s"))?,
            })
        }
        other => {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "Unknown preprocessing method: '{other}'"
            )))
        }
    };

    // -- Validate audio numeric fields (prevent division by zero in DSP pipeline) --
    if let PreprocessMethod::MelSpectrogram {
        sample_rate,
        n_fft,
        hop_length,
        n_mels,
        fmin,
        fmax,
        window,
        mel_scale,
        filter_norm,
        ..
    } = &preprocess_method
    {
        if *sample_rate == 0 {
            return Err(SparrowEngineError::InvalidManifest(
                "sample_rate must be > 0".to_string(),
            ));
        }
        if *n_fft < 2 {
            return Err(SparrowEngineError::InvalidManifest(
                "n_fft must be >= 2".to_string(),
            ));
        }
        if !n_fft.is_power_of_two() {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "n_fft must be a power of 2 (got {n_fft}); realfft requires power-of-2 input"
            )));
        }
        if *hop_length == 0 {
            return Err(SparrowEngineError::InvalidManifest(
                "hop_length must be > 0".to_string(),
            ));
        }
        if *n_mels == 0 {
            return Err(SparrowEngineError::InvalidManifest(
                "n_mels must be > 0".to_string(),
            ));
        }
        if fmax <= fmin {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "fmax ({fmax}) must be > fmin ({fmin})"
            )));
        }
        let nyquist = *sample_rate as f32 / 2.0;
        if *fmax > nyquist {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "fmax ({fmax}) exceeds Nyquist frequency ({nyquist}) for sample_rate {sample_rate}"
            )));
        }
        // Validate DSP algorithm fields: only supported values are accepted.
        // The preprocessing hardcodes symmetric Hann window, Slaney mel scale,
        // and Slaney filter normalization. Reject anything else to prevent
        // silent correctness bugs where the manifest specifies an algorithm
        // but preprocessing ignores it.
        //
        // Phase 3.8 Step 2 Wave 0a (F0.8 corrective fix, 2026-05-04): switched
        // accepted values from "htk" + "area" to "slaney" + "slaney" to match
        // `MD_AudioBirds_V1` training (PW Bioacoustics). Loading an old
        // manifest with the pre-fix values fails parsing — a deliberate
        // tripwire so any out-of-tree manifest copies are caught at load time.
        if window != "hann_symmetric" {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "unsupported window '{}'; only 'hann_symmetric' is implemented",
                window
            )));
        }
        if mel_scale != "slaney" {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "unsupported mel_scale '{}'; only 'slaney' is implemented \
                 (phase 3.8 step 2 wave 0a switched from 'htk' to 'slaney' \
                 to match MD_AudioBirds_V1 training; update the manifest)",
                mel_scale
            )));
        }
        if filter_norm != "slaney" {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "unsupported filter_norm '{}'; only 'slaney' is implemented \
                 (phase 3.8 step 2 wave 0a switched from 'area' to 'slaney' \
                 to match MD_AudioBirds_V1 training; update the manifest)",
                filter_norm
            )));
        }
    }

    // -- Validate raw-audio numeric fields --
    if let PreprocessMethod::RawAudio {
        sample_rate,
        window_samples,
        ..
    } = &preprocess_method
    {
        if *sample_rate == 0 {
            return Err(SparrowEngineError::InvalidManifest(
                "sample_rate must be > 0".to_string(),
            ));
        }
        if *window_samples == 0 {
            return Err(SparrowEngineError::InvalidManifest(
                "window_samples must be > 0".to_string(),
            ));
        }
    }

    if let PreprocessMethod::PcenSpectrogram(config) = &preprocess_method {
        if config.sample_rate == 0
            || config.n_fft < 2
            || !config.n_fft.is_power_of_two()
            || config.hop_length == 0
            || config.spec_height == 0
            || config.model_time_frames == 0
        {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_spectrogram dimensions and sample rate must be positive, with power-of-two n_fft"
                    .to_string(),
            ));
        }
        if !config.center {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_spectrogram requires center = true".to_string(),
            ));
        }
        if !config.fmin.is_finite()
            || !config.fmax.is_finite()
            || config.fmin < 0.0
            || config.fmax <= config.fmin
            || config.fmax > config.sample_rate as f32 / 2.0
        {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_spectrogram requires finite 0 <= fmin < fmax <= Nyquist".to_string(),
            ));
        }
        for (name, value) in [
            ("resize_factor", f64::from(config.resize_factor)),
            ("frame_rate_hz", f64::from(config.frame_rate_hz)),
            ("pcen_smoothing_constant", config.pcen_smoothing_constant),
            ("pcen_gain", config.pcen_gain),
            ("pcen_bias", config.pcen_bias),
            ("pcen_power", config.pcen_power),
            ("pcen_eps", config.pcen_eps),
            ("pcen_input_scale", config.pcen_input_scale),
            (
                "max_input_duration_s",
                f64::from(config.max_input_duration_s),
            ),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "pcen_spectrogram {name} must be finite and > 0"
                )));
            }
        }
        if config.pcen_smoothing_constant >= 1.0 {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_smoothing_constant must be less than 1".to_string(),
            ));
        }
        if !config.spectral_mean_subtraction {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_spectrogram requires spectral_mean_subtraction = true".to_string(),
            ));
        }
        let crop_start = f64::from(config.fmin) * config.n_fft as f64 / config.sample_rate as f64;
        let crop_end = f64::from(config.fmax) * config.n_fft as f64 / config.sample_rate as f64;
        if (crop_start - crop_start.round()).abs() > 1e-9
            || (crop_end - crop_end.round()).abs() > 1e-9
        {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_spectrogram fmin/fmax must map to integral FFT bins".to_string(),
            ));
        }
    }

    // -- Parse image-specific fields (required for vision, absent for audio) --
    let (input_size, layout, normalization, pad_value, channel_order) = if is_audio {
        (None, None, None, None, None)
    } else {
        let input_size = raw.preprocessing.input_size.ok_or_else(|| {
            SparrowEngineError::InvalidManifest(
                "image models require 'input_size' field".to_string(),
            )
        })?;
        let layout_str = raw.preprocessing.layout.as_deref().ok_or_else(|| {
            SparrowEngineError::InvalidManifest("image models require 'layout' field".to_string())
        })?;
        let norm_str = raw.preprocessing.normalization.as_deref().ok_or_else(|| {
            SparrowEngineError::InvalidManifest(
                "image models require 'normalization' field".to_string(),
            )
        })?;

        let layout = match layout_str {
            "nchw" => Layout::Nchw,
            // NHWC is rejected for ONNX models: ORT CUDA EP has known SafeInt
            // overflow bugs in Conv with NHWC + dynamic shapes (ORT issues
            // #27912, #12288). TFLite models, by contrast, are natively NHWC
            // (the channels-last TensorFlow convention) and the mobile flavor's
            // LiteRT backend consumes NHWC directly — so NHWC is permitted for
            // `format = "tflite"`. Convert ONNX inputs with
            // `python -m tf2onnx.convert --inputs-as-nchw <input> ...` or
            // `onnx-simplifier` before onboarding.
            "nhwc" if raw.model.format == "tflite" => Layout::Nhwc,
            "nhwc" => {
                return Err(SparrowEngineError::InvalidManifest(
                    "layout 'nhwc' is not supported for ONNX models: ORT requires NCHW. \
                     Convert with `tf2onnx --inputs-as-nchw` or onnx-simplifier before \
                     onboarding. See ORT issues #27912 / #12288 for the NHWC Conv bug. \
                     (NHWC is permitted only for format = \"tflite\".)"
                        .to_string(),
                ))
            }
            other => {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "Unknown layout: '{other}' (expected 'nchw' or 'nhwc')"
                )))
            }
        };

        let normalization = match norm_str {
            "unit" => Normalization::Unit,
            "imagenet" => Normalization::Imagenet,
            "none" => Normalization::None,
            "mean_std" => {
                let (Some(mean), Some(std)) = (raw.preprocessing.mean, raw.preprocessing.std)
                else {
                    return Err(SparrowEngineError::InvalidManifest(
                        "normalization = 'mean_std' requires 'mean' and 'std' (3 values each)"
                            .to_string(),
                    ));
                };
                if !mean.iter().all(|v| v.is_finite())
                    || !std.iter().all(|v| v.is_finite() && *v > 0.0)
                {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "mean_std normalization needs finite 'mean' and finite positive 'std', got mean {mean:?}, std {std:?}"
                    )));
                }
                Normalization::MeanStd { mean, std }
            }
            other => {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "Unknown normalization: '{other}'"
                )))
            }
        };
        if !matches!(normalization, Normalization::MeanStd { .. })
            && (raw.preprocessing.mean.is_some() || raw.preprocessing.std.is_some())
        {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "'mean' / 'std' are only valid with normalization = 'mean_std', got '{norm_str}'"
            )));
        }

        // Validate input_size > 0.
        if input_size[0] == 0 || input_size[1] == 0 {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "input_size dimensions must be > 0, got {:?}",
                input_size
            )));
        }
        if matches!(preprocess_method, PreprocessMethod::ResizeMinMax)
            && input_size[0] > input_size[1]
        {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "resize_min_max requires input_size = [min_side, max_side] with min_side <= max_side, got {:?}",
                input_size
            )));
        }

        // Channel order: optional, defaults to RGB (preserves pre-3.8 behaviour
        // for manifests without the field).
        let channel_order = match raw.preprocessing.channel_order.as_deref() {
            None => ChannelOrder::Rgb,
            Some("rgb") => ChannelOrder::Rgb,
            Some("bgr") => ChannelOrder::Bgr,
            Some(other) => {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "Unknown channel_order: '{other}' (expected 'rgb' or 'bgr')"
                )))
            }
        };

        (
            Some(input_size),
            Some(layout),
            Some(normalization),
            Some(raw.preprocessing.pad_value.unwrap_or_else(|| {
                // Letterbox models are trained with the YOLO-standard 114/255 gray fill
                // (Ultralytics / MegaDetector convention). Default to GRAY when the manifest
                // omits pad_value, so a missing field never silently pads BLACK — that black
                // padding was the ONB-2-MIT-E root cause (2026-07-04): it suppressed
                // bottom-edge detections vs the gray-padded training + parity reference.
                // pad_value is in post-normalization scale; 114/255 assumes unit normalization
                // (true for every current letterbox model). An imagenet-normalized letterbox
                // model must set pad_value explicitly. Non-letterbox methods (resize /
                // resize_crop) do not pad, so the value is unused there.
                if raw.preprocessing.method == "letterbox" {
                    114.0 / 255.0
                } else {
                    0.0
                }
            })),
            Some(channel_order),
        )
    };

    // -- Parse inference strategy --
    let inference_strategy = match raw.inference.strategy.as_str() {
        "single" => InferenceStrategy::Single,
        "tiled" => {
            let tile_size = raw
                .inference
                .tile_size
                .ok_or(SparrowEngineError::MissingTiledFields)?;
            let tile_overlap = raw
                .inference
                .tile_overlap
                .ok_or(SparrowEngineError::MissingTiledFields)?;
            InferenceStrategy::Tiled {
                tile_size,
                tile_overlap,
            }
        }
        "sliding_window" => {
            let segment_duration_s = raw.inference.segment_duration_s.ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "sliding_window requires 'segment_duration_s' field".to_string(),
                )
            })?;
            let segment_stride_s = raw.inference.segment_stride_s.ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "sliding_window requires 'segment_stride_s' field".to_string(),
                )
            })?;
            if !segment_duration_s.is_finite() || segment_duration_s <= 0.0 {
                return Err(SparrowEngineError::InvalidManifest(
                    "segment_duration_s must be finite and > 0".to_string(),
                ));
            }
            if !segment_stride_s.is_finite() || segment_stride_s <= 0.0 {
                return Err(SparrowEngineError::InvalidManifest(
                    "segment_stride_s must be finite and > 0".to_string(),
                ));
            }
            InferenceStrategy::SlidingWindow {
                segment_duration_s,
                segment_stride_s,
            }
        }
        other => {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "Unknown inference strategy: '{other}'"
            )))
        }
    };

    if is_audio && !matches!(inference_strategy, InferenceStrategy::SlidingWindow { .. }) {
        return Err(SparrowEngineError::InvalidManifest(
            "audio preprocessing requires inference strategy 'sliding_window'".to_string(),
        ));
    }

    if let (
        PreprocessMethod::RawAudio {
            sample_rate,
            window_samples,
            ..
        },
        InferenceStrategy::SlidingWindow {
            segment_duration_s, ..
        },
    ) = (&preprocess_method, inference_strategy)
    {
        let expected = (segment_duration_s * (*sample_rate as f32)).round() as i64;
        let actual = *window_samples as i64;
        if (expected - actual).abs() > 1 {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "window_samples ({actual}) does not match segment_duration_s × sample_rate \
                 ({segment_duration_s} × {sample_rate} = {expected}); allowed tolerance is ±1 sample"
            )));
        }
    }

    // -- Parse precision (Phase 3.8: FP16 support; int8 is tflite/mobile-only) --
    let precision = match raw.inference.precision.as_deref() {
        None | Some("fp32") => Precision::Fp32,
        Some("fp16") => Precision::Fp16,
        Some("int8") => Precision::Int8,
        Some(other) => {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "Unknown precision: '{other}' (expected 'fp32', 'fp16', or 'int8')"
            )))
        }
    };
    // int8 is supported only by the mobile TFLite/LiteRT flavor (the .tflite bakes
    // the quantization into its single `file`). ONNX (cpu/gpu) has no int8 path
    // wired, so reject int8 + onnx at parse rather than fail obscurely at load.
    if raw.model.format == "onnx" && precision == Precision::Int8 {
        return Err(SparrowEngineError::InvalidManifest(
            "precision = 'int8' is only supported for tflite (mobile) models, not onnx".to_string(),
        ));
    }
    // ONNX fp16 uses a separate fp16-converted file (`file_fp16`), with `file`
    // holding the fp32 original (Phase 3.8). TFLite artifacts bake precision into
    // the single `file` (there is no fp32/fp16 file pair), so the mobile LiteRT
    // flavor loads `file` directly and does not require `file_fp16`.
    if raw.model.format == "onnx" && precision == Precision::Fp16 && raw.model.file_fp16.is_none() {
        return Err(SparrowEngineError::InvalidManifest(
            "precision = 'fp16' requires [model] file_fp16 to be set".to_string(),
        ));
    }
    if let Some(fp16_path) = &raw.model.file_fp16 {
        reject_unsafe_path(fp16_path, "fp16 model file")?;
    }

    let trt = raw.inference.trt;
    validate_trt_config(&trt)?;

    // -- Parse postprocessing method --
    let postprocess_method = match raw.postprocessing.method.as_str() {
        "yolo_e2e" => PostprocessMethod::YoloE2e,
        "megadet_v5a" => {
            let iou_threshold = raw.postprocessing.iou_threshold.unwrap_or(0.45);
            if !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "megadet_v5a iou_threshold must be finite and in [0.0, 1.0], got {iou_threshold}"
                )));
            }
            PostprocessMethod::MegadetV5a { iou_threshold }
        }
        "heatmap_peaks" => {
            let peak_threshold = raw.postprocessing.peak_threshold.ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "heatmap_peaks requires 'peak_threshold' field".to_string(),
                )
            })?;
            if !peak_threshold.is_finite() || !(0.0..=1.0).contains(&peak_threshold) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "heatmap_peaks peak_threshold must be finite and in [0.0, 1.0], got {peak_threshold}"
                )));
            }
            let adaptive = raw.postprocessing.adaptive.ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "heatmap_peaks requires 'adaptive' field".to_string(),
                )
            })?;
            let point_to_box_half_size =
                raw.postprocessing.point_to_box_half_size.ok_or_else(|| {
                    SparrowEngineError::InvalidManifest(
                        "heatmap_peaks requires 'point_to_box_half_size' field".to_string(),
                    )
                })?;
            PostprocessMethod::HeatmapPeaks {
                peak_threshold,
                adaptive,
                point_to_box_half_size,
            }
        }
        "heatmap_lmds" => {
            let unit_field = |name: &str, value: Option<f32>| -> Result<f32> {
                let v = value.ok_or_else(|| {
                    SparrowEngineError::InvalidManifest(format!(
                        "heatmap_lmds requires '{name}' field"
                    ))
                })?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "heatmap_lmds {name} must be finite and in [0.0, 1.0], got {v}"
                    )));
                }
                Ok(v)
            };
            let peak_threshold = unit_field("peak_threshold", raw.postprocessing.peak_threshold)?;
            let adapt_threshold =
                unit_field("adapt_threshold", raw.postprocessing.adapt_threshold)?;
            let negative_threshold =
                unit_field("negative_threshold", raw.postprocessing.negative_threshold)?;
            let point_to_box_half_size =
                raw.postprocessing.point_to_box_half_size.ok_or_else(|| {
                    SparrowEngineError::InvalidManifest(
                        "heatmap_lmds requires 'point_to_box_half_size' field".to_string(),
                    )
                })?;
            PostprocessMethod::HeatmapLmds {
                peak_threshold,
                adapt_threshold,
                negative_threshold,
                point_to_box_half_size,
            }
        }
        "rtdetr_topk" => {
            if matches!(raw.postprocessing.topk, Some(0)) {
                return Err(SparrowEngineError::InvalidManifest(
                    "rtdetr_topk topk must be >= 1 when set".to_string(),
                ));
            }
            PostprocessMethod::RtDetrTopk {
                topk: raw.postprocessing.topk,
            }
        }
        "retinanet_soft_nms" => {
            let candidate_threshold = raw.postprocessing.candidate_threshold.unwrap_or(0.5);
            let sigma = raw.postprocessing.sigma.unwrap_or(0.5);
            let soft_score_threshold = raw.postprocessing.soft_score_threshold.unwrap_or(0.6);
            let hard_iou_threshold = raw.postprocessing.hard_iou_threshold.unwrap_or(0.8);
            let max_detections = raw.postprocessing.max_detections.unwrap_or(200);
            for (name, value) in [
                ("candidate_threshold", candidate_threshold),
                ("soft_score_threshold", soft_score_threshold),
                ("hard_iou_threshold", hard_iou_threshold),
            ] {
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "retinanet_soft_nms {name} must be finite and in [0.0, 1.0], got {value}"
                    )));
                }
            }
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "retinanet_soft_nms sigma must be finite and > 0, got {sigma}"
                )));
            }
            if max_detections == 0 {
                return Err(SparrowEngineError::InvalidManifest(
                    "retinanet_soft_nms max_detections must be >= 1".to_string(),
                ));
            }
            PostprocessMethod::RetinaNetSoftNms {
                candidate_threshold,
                sigma,
                soft_score_threshold,
                hard_iou_threshold,
                max_detections,
            }
        }
        "softmax" => PostprocessMethod::Softmax,
        "sigmoid" => {
            let confidence_threshold =
                raw.postprocessing.confidence_threshold.ok_or_else(|| {
                    SparrowEngineError::InvalidManifest(
                        "sigmoid requires 'confidence_threshold' field".to_string(),
                    )
                })?;
            if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "sigmoid confidence_threshold must be finite and in [0.0, 1.0], got {confidence_threshold}"
                )));
            }
            PostprocessMethod::Sigmoid {
                confidence_threshold,
            }
        }
        "multi_label" => {
            let confidence_threshold =
                raw.postprocessing.confidence_threshold.ok_or_else(|| {
                    SparrowEngineError::InvalidManifest(
                        "multi_label requires 'confidence_threshold' field".to_string(),
                    )
                })?;
            if !confidence_threshold.is_finite() || !(0.0..=1.0).contains(&confidence_threshold) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "multi_label confidence_threshold must be finite and in [0.0, 1.0], got {confidence_threshold}"
                )));
            }
            let activation = match raw.postprocessing.activation.as_deref() {
                Some("sigmoid") => MultiLabelActivation::Sigmoid,
                Some("none") => MultiLabelActivation::None,
                Some(other) => {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "multi_label activation must be 'sigmoid' or 'none', got '{other}'"
                    )));
                }
                None => {
                    return Err(SparrowEngineError::InvalidManifest(
                        "multi_label requires 'activation' field ('sigmoid' or 'none')".to_string(),
                    ));
                }
            };
            let max_classes = raw.postprocessing.max_classes.ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "multi_label requires 'max_classes' field".to_string(),
                )
            })?;
            if max_classes == 0 {
                return Err(SparrowEngineError::InvalidManifest(
                    "multi_label max_classes must be >= 1".to_string(),
                ));
            }
            let frames_per_window = raw.postprocessing.frames_per_window.unwrap_or(1);
            if frames_per_window == 0 {
                return Err(SparrowEngineError::InvalidManifest(
                    "multi_label frames_per_window must be >= 1".to_string(),
                ));
            }
            PostprocessMethod::MultiLabel {
                confidence_threshold,
                activation,
                max_classes,
                frames_per_window,
            }
        }
        "tf_event_peaks" => {
            let required = |name: &str| {
                SparrowEngineError::InvalidManifest(format!(
                    "tf_event_peaks requires '{name}' field"
                ))
            };
            let anchor = match raw
                .postprocessing
                .anchor
                .as_deref()
                .ok_or_else(|| required("anchor"))?
            {
                "bottom_left" => AudioEventAnchor::BottomLeft,
                other => {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "unsupported tf_event_peaks anchor '{other}'; only 'bottom_left' is implemented"
                    )))
                }
            };
            PostprocessMethod::TfEventPeaks(TfEventPeaksConfig {
                nms_kernel_time: raw
                    .postprocessing
                    .nms_kernel_time
                    .ok_or_else(|| required("nms_kernel_time"))?,
                nms_kernel_freq: raw
                    .postprocessing
                    .nms_kernel_freq
                    .ok_or_else(|| required("nms_kernel_freq"))?,
                detection_threshold: raw
                    .postprocessing
                    .detection_threshold
                    .ok_or_else(|| required("detection_threshold"))?,
                classification_threshold: raw
                    .postprocessing
                    .classification_threshold
                    .ok_or_else(|| required("classification_threshold"))?,
                top_k_per_second: raw
                    .postprocessing
                    .top_k_per_second
                    .ok_or_else(|| required("top_k_per_second"))?,
                size_time_scale: raw
                    .postprocessing
                    .size_time_scale
                    .ok_or_else(|| required("size_time_scale"))?,
                size_frequency_hz_per_unit: raw
                    .postprocessing
                    .size_frequency_hz_per_unit
                    .ok_or_else(|| required("size_frequency_hz_per_unit"))?,
                anchor,
                max_classes: raw
                    .postprocessing
                    .max_classes
                    .ok_or_else(|| required("max_classes"))?,
                batch_size: raw.inference.batch_size.unwrap_or(1),
            })
        }
        "embedding" => PostprocessMethod::Embedding {
            normalize: raw.postprocessing.normalize.unwrap_or(true),
        },
        other => {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "Unknown postprocessing method: '{other}'"
            )))
        }
    };

    if is_audio {
        match (&preprocess_method, &postprocess_method) {
            (PreprocessMethod::MelSpectrogram { .. }, PostprocessMethod::Sigmoid { .. })
            | (PreprocessMethod::MelSpectrogram { .. }, PostprocessMethod::Softmax)
            | (PreprocessMethod::RawAudio { .. }, PostprocessMethod::Softmax)
            | (PreprocessMethod::RawAudio { .. }, PostprocessMethod::MultiLabel { .. })
            | (PreprocessMethod::PcenSpectrogram(_), PostprocessMethod::TfEventPeaks(_)) => {}
            (_, PostprocessMethod::Embedding { .. }) => {
                return Err(SparrowEngineError::InvalidManifest(
                    "audio encoders are not yet supported".to_string(),
                ));
            }
            _ => {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "unsupported audio preprocess/postprocess combination: preprocessing method '{}' with postprocessing method '{}'",
                    raw.preprocessing.method,
                    raw.postprocessing.method
                )));
            }
        }
    }

    if let (
        PreprocessMethod::PcenSpectrogram(preprocess),
        PostprocessMethod::TfEventPeaks(postprocess),
        InferenceStrategy::SlidingWindow {
            segment_duration_s,
            segment_stride_s,
        },
    ) = (&preprocess_method, &postprocess_method, inference_strategy)
    {
        for (name, value) in [
            ("detection_threshold", postprocess.detection_threshold),
            (
                "classification_threshold",
                postprocess.classification_threshold,
            ),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "tf_event_peaks {name} must be finite and in [0,1]"
                )));
            }
        }
        if postprocess.nms_kernel_time == 0
            || postprocess.nms_kernel_time.is_multiple_of(2)
            || postprocess.nms_kernel_freq == 0
            || postprocess.nms_kernel_freq.is_multiple_of(2)
            || postprocess.top_k_per_second == 0
            || postprocess.max_classes == 0
            || postprocess.batch_size == 0
        {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks kernels must be positive odd values and top_k_per_second, max_classes, and batch_size must be positive"
                    .to_string(),
            ));
        }
        if !postprocess.size_time_scale.is_finite()
            || postprocess.size_time_scale <= 0.0
            || !postprocess.size_frequency_hz_per_unit.is_finite()
            || postprocess.size_frequency_hz_per_unit <= 0.0
        {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks size scales must be finite and > 0".to_string(),
            ));
        }
        if (segment_duration_s - segment_stride_s).abs() > 1e-6 {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks requires non-overlapping clips: segment_stride_s must equal segment_duration_s"
                    .to_string(),
            ));
        }
        let clip_samples = f64::from(segment_duration_s) * preprocess.sample_rate as f64;
        if (clip_samples - clip_samples.round()).abs() > 1e-6 {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks segment_duration_s × sample_rate must be an integer".to_string(),
            ));
        }
        let source_frames = 1 + clip_samples.round() as usize / preprocess.hop_length;
        let resized_frames = (preprocess.resize_factor as f64 * source_frames as f64) as usize;
        if resized_frames != preprocess.model_time_frames {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "pcen_spectrogram produces {resized_frames} frames, expected model_time_frames {}",
                preprocess.model_time_frames
            )));
        }
        let expected_frame_rate = preprocess.sample_rate as f64 * preprocess.resize_factor as f64
            / preprocess.hop_length as f64;
        if (expected_frame_rate - f64::from(preprocess.frame_rate_hz)).abs()
            > expected_frame_rate * 1e-6
        {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "pcen_spectrogram frame_rate_hz {} does not match derived {expected_frame_rate}",
                preprocess.frame_rate_hz
            )));
        }
        let expected_model_frames =
            f64::from(segment_duration_s) * f64::from(preprocess.frame_rate_hz);
        if (expected_model_frames - preprocess.model_time_frames as f64).abs() > 1e-4 {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks clip duration and frame rate do not match model_time_frames"
                    .to_string(),
            ));
        }
        if preprocess.max_input_duration_s <= segment_duration_s {
            return Err(SparrowEngineError::InvalidManifest(
                "pcen_spectrogram max_input_duration_s must exceed one clip duration".to_string(),
            ));
        }
        if precision != Precision::Fp32 {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks supports precision = 'fp32' only".to_string(),
            ));
        }
        let Some(trt_config) = &trt else {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks requires [inference.trt] with mode = 'off' and cuda_tf32 = false"
                    .to_string(),
            ));
        };
        if trt_config.effective_mode() != TrtMode::Off || trt_config.cuda_tf32 {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks requires TensorRT mode = 'off' and cuda_tf32 = false".to_string(),
            ));
        }
        if raw.labels.is_none() {
            return Err(SparrowEngineError::InvalidManifest(
                "tf_event_peaks requires a labels section".to_string(),
            ));
        }
    }

    if matches!(postprocess_method, PostprocessMethod::MultiLabel { .. })
        && !matches!(preprocess_method, PreprocessMethod::RawAudio { .. })
    {
        return Err(SparrowEngineError::InvalidManifest(
            "multi_label postprocessing currently requires raw_audio preprocessing".to_string(),
        ));
    }

    if let (
        PreprocessMethod::RawAudio { window_samples, .. },
        PostprocessMethod::MultiLabel {
            frames_per_window, ..
        },
    ) = (&preprocess_method, &postprocess_method)
    {
        if *frames_per_window > *window_samples as usize {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "multi_label frames_per_window ({frames_per_window}) must not exceed raw_audio window_samples ({window_samples})"
            )));
        }
        if *frames_per_window > 1 {
            let InferenceStrategy::SlidingWindow {
                segment_duration_s,
                segment_stride_s,
            } = inference_strategy
            else {
                return Err(SparrowEngineError::InvalidManifest(
                    "multi_label frame outputs require sliding_window inference".to_string(),
                ));
            };
            if (segment_duration_s - segment_stride_s).abs() > 1e-6 {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "multi_label frames_per_window > 1 requires non-overlapping windows: segment_stride_s ({segment_stride_s}) must equal segment_duration_s ({segment_duration_s})"
                )));
            }
        }
    }

    // -- Parse labels (optional for binary detectors and audio models) --
    let (label_file, label_format) = if let Some(ref labels) = raw.labels {
        let fmt = parse_label_format(&labels.format)?;
        (Some(labels.file.clone()), Some(fmt))
    } else {
        (None, None)
    };

    if !is_audio
        && matches!(
            postprocess_method,
            PostprocessMethod::Softmax | PostprocessMethod::Sigmoid { .. }
        )
        && label_file.is_none()
    {
        return Err(SparrowEngineError::InvalidManifest(format!(
            "{} image classifier requires [labels]",
            postprocess_method.as_str()
        )));
    }

    if matches!(postprocess_method, PostprocessMethod::MultiLabel { .. }) && label_file.is_none() {
        return Err(SparrowEngineError::InvalidManifest(
            "multi_label audio classifiers require [labels]".to_string(),
        ));
    }

    // -- Validate tile dimensions when tiled --
    if let InferenceStrategy::Tiled {
        tile_size,
        tile_overlap,
    } = inference_strategy
    {
        if tile_size[0] == 0 || tile_size[1] == 0 {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "tile_size dimensions must be > 0, got {:?}",
                tile_size
            )));
        }
        let min_tile_dim = tile_size[0].min(tile_size[1]);
        if tile_overlap >= min_tile_dim {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "tile_overlap ({tile_overlap}) must be < min(tile_size) ({min_tile_dim})"
            )));
        }
    }

    // -- H1: tiled + heatmap_peaks requires tile_size == input_size --
    if let InferenceStrategy::Tiled { tile_size, .. } = inference_strategy {
        if matches!(
            postprocess_method,
            PostprocessMethod::HeatmapPeaks { .. } | PostprocessMethod::HeatmapLmds { .. }
        ) && Some(tile_size) != input_size
        {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "tiled + {} requires tile_size == input_size, got tile_size={:?} input_size={:?}",
                postprocess_method.as_str(),
                tile_size,
                input_size
            )));
        }
    }

    // -- heatmap_lmds is a whole-image stitching method: tiled only, and the
    //    tile grid must map onto the heatmap grid without fractional offsets.
    if matches!(postprocess_method, PostprocessMethod::HeatmapLmds { .. }) {
        match inference_strategy {
            InferenceStrategy::Tiled {
                tile_size,
                tile_overlap,
            } => {
                if tile_size[0] % 2 != 0 || tile_size[1] % 2 != 0 || tile_overlap % 2 != 0 {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "heatmap_lmds requires even tile_size and tile_overlap, got \
                         tile_size={tile_size:?} tile_overlap={tile_overlap}"
                    )));
                }
            }
            _ => {
                return Err(SparrowEngineError::InvalidManifest(
                    "heatmap_lmds requires inference.strategy = \"tiled\"".to_string(),
                ));
            }
        }
    }

    // -- H2: yolo_e2e and megadet_v5a require letterbox --
    if matches!(
        postprocess_method,
        PostprocessMethod::YoloE2e | PostprocessMethod::MegadetV5a { .. }
    ) && preprocess_method != PreprocessMethod::Letterbox
    {
        return Err(SparrowEngineError::InvalidManifest(format!(
            "postprocessing method '{}' requires preprocessing method 'letterbox'",
            raw.postprocessing.method
        )));
    }

    if matches!(
        postprocess_method,
        PostprocessMethod::RetinaNetSoftNms { .. }
    ) && preprocess_method != PreprocessMethod::ResizeMinMax
    {
        return Err(SparrowEngineError::InvalidManifest(
            "postprocessing method 'retinanet_soft_nms' requires preprocessing method 'resize_min_max'"
                .to_string(),
        ));
    }
    if preprocess_method == PreprocessMethod::ResizeMinMax
        && !matches!(
            postprocess_method,
            PostprocessMethod::RetinaNetSoftNms { .. }
        )
    {
        return Err(SparrowEngineError::InvalidManifest(
            "preprocessing method 'resize_min_max' is currently supported only with postprocessing method 'retinanet_soft_nms'"
                .to_string(),
        ));
    }

    // -- RT-DETR TopK emits normalized direct-resize coordinates --
    if matches!(postprocess_method, PostprocessMethod::RtDetrTopk { .. })
        && preprocess_method != PreprocessMethod::Resize
    {
        return Err(SparrowEngineError::InvalidManifest(format!(
            "postprocessing method '{}' requires preprocessing method 'resize'",
            raw.postprocessing.method
        )));
    }

    let is_image_encoder = matches!(postprocess_method, PostprocessMethod::Embedding { .. })
        && matches!(
            preprocess_method,
            PreprocessMethod::Letterbox | PreprocessMethod::Resize | PreprocessMethod::ResizeCrop
        );

    let (embedding_version, embedding_dim, embedding_metric) = if is_image_encoder {
        if matches!(normalization, Some(Normalization::None)) {
            return Err(SparrowEngineError::InvalidManifest(
                "image encoders require preprocessing normalization 'unit' or 'imagenet'; \
                 normalization = 'none' is not supported"
                    .to_string(),
            ));
        }
        if matches!(layout, Some(Layout::Nhwc)) {
            return Err(SparrowEngineError::InvalidManifest(
                "image encoders require preprocessing layout = 'nchw'; \
                 layout = 'nhwc' is not supported"
                    .to_string(),
            ));
        }
        let raw_embedding = raw.embedding.as_ref().ok_or_else(|| {
            SparrowEngineError::InvalidManifest(
                "image encoders require an [embedding] section with version".to_string(),
            )
        })?;
        let version = raw_embedding
            .version
            .clone()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "image encoders require [embedding] version".to_string(),
                )
            })?;
        if raw.model.onnx_sha256.is_none() {
            return Err(SparrowEngineError::InvalidManifest(
                "image encoders require [model] onnx_sha256".to_string(),
            ));
        }
        if matches!(raw_embedding.dim, Some(0)) {
            return Err(SparrowEngineError::InvalidManifest(
                "[embedding] dim must be > 0 when set".to_string(),
            ));
        }
        let normalize = match postprocess_method {
            PostprocessMethod::Embedding { normalize } => normalize,
            _ => false,
        };
        let metric = match raw_embedding.metric.as_deref() {
            None if normalize => EmbeddingMetric::Cosine,
            None => EmbeddingMetric::Dot,
            Some("cosine") => EmbeddingMetric::Cosine,
            Some("l2") => EmbeddingMetric::L2,
            Some("dot") => EmbeddingMetric::Dot,
            Some(other) => {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "Unknown embedding metric: '{other}' (expected 'cosine', 'l2', or 'dot')"
                )));
            }
        };
        (Some(version), raw_embedding.dim, Some(metric))
    } else {
        (None, None, None)
    };

    // -- Validate paths: no traversal or absolute paths --
    reject_unsafe_path(&raw.model.file, "model file")?;
    if let Some(ref lf) = label_file {
        reject_unsafe_path(lf, "label file")?;
    }

    // -- Parse subtype (Phase 3.5 S3, MT-9 fix) --
    // Missing field → Standard (backward-compat with pre-3.5 manifests).
    let subtype = match raw.model.subtype.as_deref() {
        None => ModelSubtype::Standard,
        Some("standard") => ModelSubtype::Standard,
        Some("overhead") => ModelSubtype::Overhead,
        Some(other) => {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "Unknown model subtype: '{other}' (expected 'standard' or 'overhead')"
            )));
        }
    };

    // -- Build + validate optional [provenance] section. Phase 4 W1 pointer
    // fields are preserved; developer/owner/ai4g_relationship are additive
    // (model-zoo metadata, 2026-07). --
    let provenance = raw
        .provenance
        .map(build_provenance_record)
        .transpose()
        .map_err(SparrowEngineError::InvalidManifest)?;

    // -- Build + validate flat catalog-metadata keys from [model]
    // (model-zoo metadata, 2026-07). Absent keys ⇒ CatalogMetadata::default(). --
    let catalog_metadata = build_catalog_metadata(RawCatalogMetadata {
        display_name: raw.model.display_name,
        family: raw.model.family,
        species_direct: raw.model.species_direct,
        detector_gate_class: raw.model.detector_gate_class,
        geo_scope: raw.model.geo_scope,
        geo_regions: raw.model.geo_regions,
        geo_locality: raw.model.geo_locality,
    })
    .map_err(SparrowEngineError::InvalidManifest)?;

    // -- Round-trip optional [drift_reference] section (Phase 4 W4) --
    let drift_reference = raw.drift_reference.map(|d| DriftReference {
        class_distribution: d.class_distribution,
    });

    // Resize interpolation: optional, defaults to Bilinear at use (preserves
    // pre-existing behaviour for manifests without the field). Bicubic maps to
    // the image-crate CatmullRom filter in the CPU preprocessor.
    let interpolation = match raw.preprocessing.interpolation.as_deref() {
        None => None,
        Some("nearest") => Some(Interpolation::Nearest),
        Some("bilinear") => Some(Interpolation::Bilinear),
        Some("bicubic") => Some(Interpolation::Bicubic),
        Some("lanczos") => Some(Interpolation::Lanczos),
        Some("cv2_bilinear") => Some(Interpolation::Cv2Bilinear),
        Some("torch_bilinear") => Some(Interpolation::TorchBilinear),
        Some(other) => {
            return Err(SparrowEngineError::InvalidManifest(format!(
                "Unknown interpolation: '{other}' (expected 'nearest', 'bilinear', 'bicubic', 'lanczos', 'cv2_bilinear', or 'torch_bilinear')"
            )))
        }
    };
    if interpolation == Some(Interpolation::TorchBilinear)
        && preprocess_method != PreprocessMethod::Resize
    {
        return Err(SparrowEngineError::InvalidManifest(
            "interpolation = 'torch_bilinear' requires preprocessing method = 'resize'"
                .to_string(),
        ));
    }

    let crop = raw
        .crop
        .as_ref()
        .map(|raw_crop| {
            let window = match raw_crop.window.as_deref() {
                None | Some("round_clamp") => CropWindow::RoundClamp,
                Some("truncate_extent") => CropWindow::TruncateExtent,
                Some("square_expand") => CropWindow::SquareExpand,
                Some(other) => {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "Unknown crop window: '{other}' (expected 'round_clamp', 'truncate_extent' or 'square_expand')"
                    )));
                }
            };
            if window == CropWindow::SquareExpand && raw_crop.expand_pixels.unwrap_or(0) != 0 {
                return Err(SparrowEngineError::InvalidManifest(
                    "[crop] window = 'square_expand' does not take expand_pixels".to_string(),
                ));
            }
            let batch_size = raw_crop.batch_size.unwrap_or(1);
            if batch_size == 0 || batch_size > MAX_CROP_BATCH_SIZE {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "[crop] batch_size must be in 1..={MAX_CROP_BATCH_SIZE}, got {batch_size}"
                )));
            }
            Ok(CropConfig {
                window,
                expand_pixels: raw_crop.expand_pixels.unwrap_or(0),
                batch_size,
            })
        })
        .transpose()?;

    if crop.is_some()
        && crate::model_type::derive_model_type(&preprocess_method, &postprocess_method, subtype)
            != ModelType::Classifier
    {
        return Err(SparrowEngineError::InvalidManifest(format!(
            "[crop] is only valid on image classifiers; model '{}' is not an image classifier",
            raw.model.id
        )));
    }

    if is_audio
        && (raw.preprocessing.mean.is_some()
            || raw.preprocessing.std.is_some()
            || raw.preprocessing.banner_crop.is_some())
    {
        return Err(SparrowEngineError::InvalidManifest(
            "'mean', 'std' and 'banner_crop' are only valid for image models".to_string(),
        ));
    }
    let banner_crop = match raw.preprocessing.banner_crop.as_ref() {
        None => None,
        Some(raw_banner) => {
            let model_type =
                crate::model_type::derive_model_type(&preprocess_method, &postprocess_method, subtype);
            if !matches!(model_type, ModelType::Classifier | ModelType::ImageEncoder) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "banner_crop is only valid on image classifiers and encoders; model '{}' is {model_type:?}",
                    raw.model.id
                )));
            }
            let (top, bottom) = (raw_banner.top, raw_banner.bottom);
            if !(0.0..1.0).contains(&top) || !(0.0..1.0).contains(&bottom) {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "banner_crop top / bottom must be fractions in [0, 1), got top {top}, bottom {bottom}"
                )));
            }
            Some(BannerCrop { top, bottom })
        }
    };

    // Resolve resize_crop parameters when the method is `resize_crop`.
    let resize_crop = if preprocess_method == PreprocessMethod::ResizeCrop {
        let resize_mode = match raw.preprocessing.resize_mode.as_deref() {
            None | Some("exact") => ResizeMode::Exact,
            Some("shorter_side") => ResizeMode::ShorterSide,
            Some(other) => {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "Unknown resize_mode: '{other}' (expected 'exact' or 'shorter_side')"
                )))
            }
        };
        let resize_size = raw
            .preprocessing
            .resize_size
            .or(input_size)
            .ok_or_else(|| {
                SparrowEngineError::InvalidManifest(
                    "resize_crop requires 'resize_size' or 'input_size'".to_string(),
                )
            })?;
        Some(ResizeCropConfig {
            pre_crop_square: raw.preprocessing.pre_crop_square.unwrap_or(false),
            resize_size,
            resize_mode,
            center_crop: raw.preprocessing.center_crop.unwrap_or(false),
        })
    } else {
        None
    };

    Ok(ModelManifest {
        id: raw.model.id,
        format: raw.model.format,
        model_file: raw.model.file,
        model_file_fp16: raw.model.file_fp16,
        preprocess_method,
        input_size,
        layout,
        normalization,
        pad_value,
        channel_order,
        interpolation,
        resize_crop,
        banner_crop,
        crop,
        precision,
        inference_strategy,
        trt,
        postprocess_method,
        confidence_threshold: raw.postprocessing.confidence_threshold,
        embedding_version,
        embedding_dim,
        embedding_metric,
        label_file,
        label_format,
        default: raw.model.default,
        subtype,
        onnx_sha256: raw.model.onnx_sha256,
        onnx_size_bytes: raw.model.onnx_size_bytes,
        version: raw.model.version,
        description: raw.model.description,
        provenance,
        drift_reference,
        catalog_metadata,
    })
}

/// Parse and validate a pipeline manifest from a TOML file.
///
/// # Errors
/// - `ManifestNotFound` if the file doesn't exist
/// - `TomlParse` if the TOML is malformed
/// - `WrongPipelineType` if the file contains a `[model]` section
/// - `InvalidPipeline` if there is not exactly one detector step
pub fn load_pipeline_manifest(path: &Path) -> Result<PipelineManifest> {
    if !path.exists() {
        return Err(SparrowEngineError::ManifestNotFound(path.to_path_buf()));
    }

    let content = std::fs::read_to_string(path)?;

    // Discrimination: reject if this is a model manifest.
    if let Ok(table) = content.parse::<toml::Table>() {
        if table.contains_key("model") {
            return Err(SparrowEngineError::WrongPipelineType);
        }
    }

    let raw: RawPipelineToml = toml::from_str(&content)?;

    // Double-check discrimination via the parsed model field.
    if raw.model.is_some() {
        return Err(SparrowEngineError::WrongPipelineType);
    }

    // Parse steps.
    let mut steps = Vec::with_capacity(raw.pipeline.steps.len());
    let mut detector_count = 0u32;

    for raw_step in &raw.pipeline.steps {
        let role = match raw_step.role.as_str() {
            "detector" => {
                detector_count += 1;
                PipelineRole::Detector
            }
            "classifier" => PipelineRole::Classifier,
            other => {
                return Err(SparrowEngineError::InvalidPipeline(format!(
                    "Unknown pipeline step role: '{other}'"
                )))
            }
        };

        match role {
            PipelineRole::Detector => {
                if raw_step.crop_from.is_some() {
                    return Err(SparrowEngineError::InvalidPipeline(
                        "detector pipeline steps cannot set crop_from".to_string(),
                    ));
                }
            }
            PipelineRole::Classifier => match raw_step.crop_from.as_deref() {
                None | Some("detector") => {}
                Some(other) => {
                    return Err(SparrowEngineError::InvalidPipeline(format!(
                        "classifier crop_from must be 'detector', got '{other}'"
                    )));
                }
            },
        }

        steps.push(PipelineStep {
            role,
            model: raw_step.model.clone(),
        });
    }

    // Validate: exactly one detector step.
    if detector_count != 1 {
        return Err(SparrowEngineError::InvalidPipeline(format!(
            "Pipeline must have exactly one detector step, found {detector_count}"
        )));
    }

    // -- Build + validate flat catalog-metadata keys from [pipeline]
    // (model-zoo metadata, 2026-07). Absent keys ⇒ CatalogMetadata::default(). --
    let catalog_metadata = build_catalog_metadata(RawCatalogMetadata {
        display_name: raw.pipeline.display_name,
        family: raw.pipeline.family,
        species_direct: raw.pipeline.species_direct,
        detector_gate_class: raw.pipeline.detector_gate_class,
        geo_scope: raw.pipeline.geo_scope,
        geo_regions: raw.pipeline.geo_regions,
        geo_locality: raw.pipeline.geo_locality,
    })
    .map_err(SparrowEngineError::InvalidPipeline)?;

    // -- Build + validate optional [provenance] section (additive 2026-07). --
    let provenance = raw
        .provenance
        .map(build_provenance_record)
        .transpose()
        .map_err(SparrowEngineError::InvalidPipeline)?;

    Ok(PipelineManifest {
        id: raw.pipeline.id,
        steps,
        catalog_metadata,
        provenance,
    })
}

/// Parse a label file into a Vec<String> where index = label_id.
///
/// # Formats
/// - `OnePerLine`: each line is a label name, index = line number (0-based)
/// - `NameIndexCsv`: each line is `name,index`
/// - `IndexNameCsv`: each line is `index,name`
///
/// # Errors
/// - `LabelFileNotFound` if the file doesn't exist
/// - `InvalidLabelFormat` if any line cannot be parsed
pub fn load_labels(path: &Path, format: &LabelFormat) -> Result<Vec<String>> {
    if !path.exists() {
        return Err(SparrowEngineError::LabelFileNotFound(path.to_path_buf()));
    }

    let content = std::fs::read_to_string(path)?;

    match format {
        LabelFormat::OnePerLine => {
            let labels: Vec<String> = content
                .lines()
                .filter(|line| !line.is_empty())
                .map(|line| line.trim().to_string())
                .collect();
            Ok(labels)
        }
        LabelFormat::NameIndexCsv => parse_csv_labels(&content, false, path),
        LabelFormat::IndexNameCsv => parse_csv_labels(&content, true, path),
    }
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

fn default_trt_builder_optimization_level() -> u8 {
    3
}

fn default_trt_enabled() -> bool {
    true
}

const fn default_cuda_tf32() -> bool {
    true
}

fn validate_trt_config(trt: &Option<TrtConfig>) -> Result<()> {
    let Some(trt) = trt else {
        return Ok(());
    };

    if !(1..=5).contains(&trt.builder_optimization_level) {
        return Err(SparrowEngineError::InvalidManifest(format!(
            "inference.trt.builder_optimization_level must be in 1..=5, got {}",
            trt.builder_optimization_level
        )));
    }

    if trt.profile_min.is_some() || trt.profile_opt.is_some() || trt.profile_max.is_some() {
        let Some(profile_min) = &trt.profile_min else {
            return Err(SparrowEngineError::InvalidManifest(
                "inference.trt profiles must set profile_min, profile_opt, and profile_max together"
                    .to_string(),
            ));
        };
        let Some(profile_opt) = &trt.profile_opt else {
            return Err(SparrowEngineError::InvalidManifest(
                "inference.trt profiles must set profile_min, profile_opt, and profile_max together"
                    .to_string(),
            ));
        };
        let Some(profile_max) = &trt.profile_max else {
            return Err(SparrowEngineError::InvalidManifest(
                "inference.trt profiles must set profile_min, profile_opt, and profile_max together"
                    .to_string(),
            ));
        };

        if !profile_min.keys().eq(profile_opt.keys()) || !profile_min.keys().eq(profile_max.keys())
        {
            return Err(SparrowEngineError::InvalidManifest(
                "inference.trt profile_min/profile_opt/profile_max must have identical input keys"
                    .to_string(),
            ));
        }

        for (input_name, min_dims) in profile_min {
            let opt_dims = profile_opt.get(input_name).expect("keys validated above");
            let max_dims = profile_max.get(input_name).expect("keys validated above");
            if min_dims.is_empty() {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "inference.trt profile for input '{input_name}' must have non-empty dimensions"
                )));
            }
            if min_dims.len() != opt_dims.len() || min_dims.len() != max_dims.len() {
                return Err(SparrowEngineError::InvalidManifest(format!(
                    "inference.trt profile for input '{input_name}' must use equal ranks: min={}, opt={}, max={}",
                    min_dims.len(),
                    opt_dims.len(),
                    max_dims.len()
                )));
            }
            for (dim_idx, ((min_dim, opt_dim), max_dim)) in min_dims
                .iter()
                .zip(opt_dims.iter())
                .zip(max_dims.iter())
                .enumerate()
            {
                if *min_dim <= 0 || *opt_dim <= 0 || *max_dim <= 0 {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "inference.trt profile for input '{input_name}' dimension {dim_idx} must be positive: min={min_dim}, opt={opt_dim}, max={max_dim}"
                    )));
                }
                if min_dim > opt_dim || opt_dim > max_dim {
                    return Err(SparrowEngineError::InvalidManifest(format!(
                        "inference.trt profile for input '{input_name}' dimension {dim_idx} must satisfy min <= opt <= max: min={min_dim}, opt={opt_dim}, max={max_dim}"
                    )));
                }
            }
        }
    }

    Ok(())
}

/// Validate that an optional string, when present, is not empty or
/// whitespace-only. Returns the value unchanged on success. Used for the
/// catalog / provenance optional string fields (model-zoo metadata, 2026-07).
fn validate_opt_nonblank(
    value: Option<String>,
    field: &str,
) -> std::result::Result<Option<String>, String> {
    match value {
        Some(s) if s.trim().is_empty() => Err(format!("{field} must not be empty or whitespace")),
        other => Ok(other),
    }
}

/// True if any value appears more than once (order-preserving uniqueness check).
fn has_duplicates(items: &[String]) -> bool {
    let mut seen = std::collections::HashSet::new();
    items.iter().any(|item| !seen.insert(item.as_str()))
}

/// True if `s` is a lowercase snake_case ASCII slug: starts with `[a-z]`, then
/// any of `[a-z0-9_]`. Used for geography region IDs.
fn is_geo_region_slug(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() => {}
        _ => return false,
    }
    s.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Build and validate a `CatalogMetadata` from the raw flat manifest keys.
///
/// Returns an error *message* (not a typed error) so the caller can wrap it in
/// the descriptor-appropriate variant — `InvalidManifest` for model manifests,
/// `InvalidPipeline` for pipeline manifests. Enforces the model-zoo metadata
/// content rules (non-blank / uniqueness / slug / geography-scope coherence /
/// species-gate coherence). Descriptors carrying none of the keys validate to
/// `CatalogMetadata::default()`.
fn build_catalog_metadata(raw: RawCatalogMetadata) -> std::result::Result<CatalogMetadata, String> {
    let display_name = validate_opt_nonblank(raw.display_name, "display_name")?;

    // -- family: non-blank + unique --
    for value in &raw.family {
        if value.trim().is_empty() {
            return Err("family values must not be empty or whitespace".to_string());
        }
    }
    if has_duplicates(&raw.family) {
        return Err("family values must be unique".to_string());
    }
    let family = raw.family;

    let species_direct = raw.species_direct;
    let detector_gate_class =
        validate_opt_nonblank(raw.detector_gate_class, "detector_gate_class")?;

    // -- geo_scope: unknown strings fail with a contextual error, not a panic --
    let geo_scope = match raw.geo_scope {
        None => None,
        Some(s) => Some(GeoScope::parse_manifest_value(&s).ok_or_else(|| {
            format!("Unknown geo_scope: '{s}' (expected 'global', 'regional', or 'foundational')")
        })?),
    };

    // -- geo_regions: non-blank + slug + unique --
    for value in &raw.geo_regions {
        if value.trim().is_empty() {
            return Err("geo_regions values must not be empty or whitespace".to_string());
        }
        if !is_geo_region_slug(value) {
            return Err(format!(
                "geo_regions value '{value}' must be a lowercase snake_case ASCII slug"
            ));
        }
    }
    if has_duplicates(&raw.geo_regions) {
        return Err("geo_regions values must be unique".to_string());
    }
    let geo_regions = raw.geo_regions;

    let geo_locality = validate_opt_nonblank(raw.geo_locality, "geo_locality")?;

    // -- Cross-field geography coherence --
    match geo_scope {
        None => {
            if !geo_regions.is_empty() {
                return Err("geo_regions requires a geo_scope".to_string());
            }
            if geo_locality.is_some() {
                return Err("geo_locality requires a geo_scope".to_string());
            }
        }
        Some(GeoScope::Regional) => {
            if geo_regions.is_empty() {
                return Err(
                    "geo_scope = 'regional' requires at least one geo_regions value".to_string(),
                );
            }
        }
        Some(GeoScope::Global) | Some(GeoScope::Foundational) => {
            if !geo_regions.is_empty() {
                return Err(
                    "geo_scope = 'global' or 'foundational' requires an empty geo_regions list"
                        .to_string(),
                );
            }
            if geo_locality.is_some() {
                return Err("geo_locality is only valid for geo_scope = 'regional'".to_string());
            }
        }
    }

    // -- species_direct / detector_gate_class coherence --
    match (species_direct, detector_gate_class.is_some()) {
        (Some(false), false) => {
            return Err("species_direct = false requires detector_gate_class".to_string());
        }
        (Some(true), true) => {
            return Err("species_direct = true forbids detector_gate_class".to_string());
        }
        (None, true) => {
            return Err("detector_gate_class requires species_direct = false".to_string());
        }
        _ => {}
    }

    Ok(CatalogMetadata {
        display_name,
        family,
        species_direct,
        detector_gate_class,
        geo_scope,
        geo_regions,
        geo_locality,
    })
}

/// Build and validate a `ProvenanceRecord` from a raw `[provenance]` section.
///
/// Returns an error *message* so the caller can wrap it in the descriptor-
/// appropriate variant. The three training pointer fields are round-tripped
/// verbatim (never interpreted). `developer` / `owner` must be non-blank when
/// present; the generic parser deliberately does NOT enforce any organization-
/// name vocabulary (catalog integrity owns that content rule).
/// `ai4g_relationship` unknown strings fail with a contextual error.
fn build_provenance_record(raw: RawProvenance) -> std::result::Result<ProvenanceRecord, String> {
    let developer = validate_opt_nonblank(raw.developer, "developer")?;
    let owner = validate_opt_nonblank(raw.owner, "owner")?;
    let ai4g_relationship = match raw.ai4g_relationship {
        None => None,
        Some(s) => Some(Ai4gRelationship::parse_manifest_value(&s).ok_or_else(|| {
            format!(
                "Unknown ai4g_relationship: '{s}' (expected 'first_party', 'third_party', or 'unverified')"
            )
        })?),
    };
    Ok(ProvenanceRecord {
        training_dataset_id: raw.training_dataset_id,
        training_experiment_id: raw.training_experiment_id,
        training_repo_commit: raw.training_repo_commit,
        developer,
        owner,
        ai4g_relationship,
    })
}

/// Reject paths containing parent-directory components (`..`) or absolute prefixes.
///
/// Uses `Path::components()` so filenames like `model..v2.onnx` pass cleanly.
fn reject_unsafe_path(p: &str, field: &str) -> Result<()> {
    let path = Path::new(p);
    if path.is_absolute() || p.starts_with('\\') {
        return Err(SparrowEngineError::PathTraversal(format!(
            "{field}: absolute path not allowed: '{p}'"
        )));
    }

    // Reject any `..` component (but allow `..` inside filenames).
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(SparrowEngineError::PathTraversal(format!(
                "{field}: parent directory traversal not allowed: '{p}'"
            )));
        }
    }

    Ok(())
}

/// Parse a label format string from TOML.
fn parse_label_format(s: &str) -> Result<LabelFormat> {
    match s {
        "one_per_line" => Ok(LabelFormat::OnePerLine),
        "name_index_csv" => Ok(LabelFormat::NameIndexCsv),
        "index_name_csv" => Ok(LabelFormat::IndexNameCsv),
        other => Err(SparrowEngineError::InvalidManifest(format!(
            "Unknown label format: '{other}'"
        ))),
    }
}

/// Parse CSV label files. `index_first` = true for `index,name`, false for `name,index`.
fn parse_csv_labels(content: &str, index_first: bool, path: &Path) -> Result<Vec<String>> {
    let mut entries: Vec<(usize, String)> = Vec::new();

    for (line_num, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let parts: Vec<&str> = line.splitn(2, ',').collect();
        if parts.len() != 2 {
            return Err(SparrowEngineError::InvalidLabelFormat(format!(
                "{}:{}: expected 'name,index' or 'index,name', got '{line}'",
                path.display(),
                line_num + 1
            )));
        }

        let (name_part, index_part) = if index_first {
            (parts[1].trim(), parts[0].trim())
        } else {
            (parts[0].trim(), parts[1].trim())
        };

        let index: usize = index_part.parse().map_err(|_| {
            SparrowEngineError::InvalidLabelFormat(format!(
                "{}:{}: cannot parse index '{index_part}' as integer",
                path.display(),
                line_num + 1
            ))
        })?;

        entries.push((index, name_part.to_string()));
    }

    if entries.is_empty() {
        return Ok(Vec::new());
    }

    // Build Vec<String> indexed by label ID.
    let max_index = entries.iter().map(|(i, _)| *i).max().unwrap_or(0);
    let mut labels = vec![String::new(); max_index + 1];

    for (index, name) in entries {
        labels[index] = name;
    }

    Ok(labels)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_temp_file(name: &str, content: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join(name);
        let mut f = std::fs::File::create(&file_path).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        dir
    }

    // -- Model manifest tests --

    #[test]
    fn test_load_valid_single_shot_manifest() {
        let toml = r#"
[model]
id = "megadetector-v6"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"
pad_value = 0.447

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.id, "megadetector-v6");
        assert_eq!(manifest.format, "onnx");
        assert_eq!(manifest.preprocess_method, PreprocessMethod::Letterbox);
        assert_eq!(manifest.input_size, Some([1280, 1280]));
        assert_eq!(manifest.layout, Some(Layout::Nchw));
        assert_eq!(manifest.normalization, Some(Normalization::Unit));
        assert!((manifest.pad_value.unwrap() - 0.447).abs() < 1e-6);
        assert_eq!(manifest.inference_strategy, InferenceStrategy::Single);
        assert!(matches!(
            manifest.postprocess_method,
            PostprocessMethod::YoloE2e
        ));
        assert_eq!(manifest.confidence_threshold, Some(0.2));
        assert_eq!(manifest.label_format, Some(LabelFormat::OnePerLine));
        assert_eq!(manifest.trt, None);
    }

    #[test]
    fn test_load_valid_rtdetr_topk_resize_manifest() {
        let toml = r#"
[model]
id = "mdv6-rtdetr"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "rtdetr_topk"
confidence_threshold = 0.25
topk = 300

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.preprocess_method, PreprocessMethod::Resize);
        assert!(matches!(
            manifest.postprocess_method,
            PostprocessMethod::RtDetrTopk { topk: Some(300) }
        ));
        assert_eq!(
            crate::model_type::derive_model_type(
                &manifest.preprocess_method,
                &manifest.postprocess_method,
                manifest.subtype,
            ),
            crate::types::ModelType::Detector,
        );
    }

    #[test]
    fn test_rtdetr_topk_rejects_non_resize_preprocess() {
        for method in ["letterbox", "resize_crop"] {
            let extra = if method == "resize_crop" {
                "resize_size = [1280, 1280]
"
            } else {
                ""
            };
            let toml = format!(
                r#"
[model]
id = "mdv6-rtdetr"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "{method}"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"
{extra}
[inference]
strategy = "single"

[postprocessing]
method = "rtdetr_topk"
confidence_threshold = 0.25
"#,
            );
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml"))
                .expect_err("rtdetr_topk must require resize preprocessing");
            assert!(
                matches!(err, SparrowEngineError::InvalidManifest(ref msg) if msg.contains("requires preprocessing method 'resize'")),
                "unexpected error for {method}: {err:?}"
            );
        }
    }

    #[test]
    fn test_load_valid_retinanet_soft_nms_manifest() {
        let toml = r#"
[model]
id = "ducknet"
format = "onnx"
file = "1/model.onnx"

[preprocessing]
method = "resize_min_max"
input_size = [810, 1440]
layout = "nchw"
normalization = "imagenet"

[inference]
strategy = "single"

[postprocessing]
method = "retinanet_soft_nms"
confidence_threshold = 0.6
candidate_threshold = 0.5
sigma = 0.5
soft_score_threshold = 0.6
hard_iou_threshold = 0.8
max_detections = 200

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(manifest.preprocess_method, PreprocessMethod::ResizeMinMax);
        assert!(matches!(
            manifest.postprocess_method,
            PostprocessMethod::RetinaNetSoftNms {
                candidate_threshold,
                sigma,
                soft_score_threshold,
                hard_iou_threshold,
                max_detections: 200,
            } if (candidate_threshold - 0.5).abs() < 1e-6
                && (sigma - 0.5).abs() < 1e-6
                && (soft_score_threshold - 0.6).abs() < 1e-6
                && (hard_iou_threshold - 0.8).abs() < 1e-6
        ));
    }

    #[test]
    fn test_retinanet_soft_nms_requires_resize_min_max() {
        let toml = r#"
[model]
id = "ducknet"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize"
input_size = [810, 1440]
layout = "nchw"
normalization = "imagenet"

[inference]
strategy = "single"

[postprocessing]
method = "retinanet_soft_nms"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml"))
            .expect_err("retinanet_soft_nms must require resize_min_max");
        assert!(matches!(err, SparrowEngineError::InvalidManifest(ref msg)
                if msg.contains("requires preprocessing method 'resize_min_max'")));
    }

    #[test]
    fn test_resize_min_max_rejects_other_postprocessors() {
        let toml = r#"
[model]
id = "bad-dynamic-detector"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize_min_max"
input_size = [810, 1440]
layout = "nchw"
normalization = "imagenet"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml"))
            .expect_err("resize_min_max must not silently route to another postprocessor");
        assert!(matches!(err, SparrowEngineError::InvalidManifest(ref msg)
                        if msg.contains("currently supported only")));
    }

    #[test]
    fn trt_config_round_trips() {
        let toml = r#"
enabled = true
precision = "fp16"
builder_optimization_level = 3
engine_hw_compatible = false
cuda_tf32 = false

[profile_min]
audio = [1, 1, 224, 90]

[profile_opt]
audio = [1, 1, 224, 90]

[profile_max]
audio = [1, 1, 224, 90]
"#;
        let trt: TrtConfig = toml::from_str(toml).expect("valid TRT config should parse");
        let serialized = toml::to_string(&trt).expect("TRT config should serialize");
        let reparsed: TrtConfig =
            toml::from_str(&serialized).expect("serialized TRT config should reparse");

        assert_eq!(reparsed, trt);
        assert!(trt.enabled);
        assert_eq!(trt.precision, TrtPrecision::Fp16);
        assert_eq!(trt.builder_optimization_level, 3);
        assert!(!trt.engine_hw_compatible);
        assert!(!trt.cuda_tf32);
        assert_eq!(
            trt.profile_min
                .as_ref()
                .and_then(|profiles| profiles.get("audio")),
            Some(&vec![1, 1, 224, 90])
        );
    }

    #[test]
    fn trt_effective_mode_matches_back_compat_table() {
        let mode_set: TrtConfig = toml::from_str("enabled = true\nmode = \"always\"\n").unwrap();
        assert_eq!(mode_set.effective_mode(), TrtMode::Always);
        assert!(mode_set.cuda_tf32);

        let contradiction: TrtConfig =
            toml::from_str("enabled = false\nmode = \"on_demand\"\n").unwrap();
        assert_eq!(contradiction.effective_mode(), TrtMode::OnDemand);

        let legacy_enabled: TrtConfig = toml::from_str("enabled = true\n").unwrap();
        assert_eq!(legacy_enabled.effective_mode(), TrtMode::OnDemand);

        let legacy_disabled: TrtConfig = toml::from_str("enabled = false\n").unwrap();
        assert_eq!(legacy_disabled.effective_mode(), TrtMode::Off);

        let bare_section: TrtConfig = toml::from_str("\n").unwrap();
        assert!(bare_section.enabled);
        assert_eq!(bare_section.effective_mode(), TrtMode::OnDemand);
    }

    #[test]
    fn trt_contradiction_requires_both_keys_to_be_explicit() {
        let mode_only: toml::Table = "[inference.trt]\nmode = \"off\"\n".parse().unwrap();
        assert_eq!(
            explicit_trt_mode_enabled_contradiction(&mode_only),
            None,
            "an omitted legacy key must not be treated as an explicit contradiction"
        );

        let explicit_conflict: toml::Table = "[inference.trt]\nmode = \"off\"\nenabled = true\n"
            .parse()
            .unwrap();
        assert_eq!(
            explicit_trt_mode_enabled_contradiction(&explicit_conflict),
            Some((TrtMode::Off, true))
        );

        let reverse_conflict: toml::Table = "[inference.trt]\nmode = \"always\"\nenabled = false\n"
            .parse()
            .unwrap();
        assert_eq!(
            explicit_trt_mode_enabled_contradiction(&reverse_conflict),
            Some((TrtMode::Always, false))
        );

        let consistent: toml::Table = "[inference.trt]\nmode = \"on_demand\"\nenabled = true\n"
            .parse()
            .unwrap();
        assert_eq!(explicit_trt_mode_enabled_contradiction(&consistent), None);
    }

    #[test]
    fn resolve_trt_mode_applies_section_less_default_by_format() {
        // No [inference.trt] section: ONNX defaults on-demand, non-ONNX Off.
        assert_eq!(resolve_trt_mode(None, "onnx"), TrtMode::OnDemand);
        assert_eq!(resolve_trt_mode(None, "tflite"), TrtMode::Off);
        // An explicit section is honoured regardless of format.
        let off: TrtConfig = toml::from_str("mode = \"off\"\n").unwrap();
        let always: TrtConfig = toml::from_str("mode = \"always\"\n").unwrap();
        assert_eq!(resolve_trt_mode(Some(&off), "onnx"), TrtMode::Off);
        assert_eq!(resolve_trt_mode(Some(&always), "onnx"), TrtMode::Always);
    }

    #[test]
    fn warmup_trt_config_synthesizes_for_section_less_onnx_only() {
        // Section-less ONNX -> a forced on-demand config so warm-up builds TRT.
        let synth = warmup_trt_config(None, "onnx").expect("section-less onnx is warmable");
        assert_eq!(synth.effective_mode(), TrtMode::OnDemand);
        // Non-ONNX and explicit `off` are not warmable -> None.
        assert!(warmup_trt_config(None, "tflite").is_none());
        let off: TrtConfig = toml::from_str("mode = \"off\"\n").unwrap();
        assert!(warmup_trt_config(Some(&off), "onnx").is_none());
        // Explicit on-demand is passed through.
        let on_demand: TrtConfig = toml::from_str("mode = \"on_demand\"\n").unwrap();
        assert_eq!(
            warmup_trt_config(Some(&on_demand), "onnx").map(|c| c.effective_mode()),
            Some(TrtMode::OnDemand)
        );
    }

    #[test]
    fn legacy_trt_enabled_manifest_still_parses_as_on_demand() {
        let mut toml = make_model_toml(&[]);
        toml.push_str(
            r#"
[inference.trt]
enabled = true
"#,
        );
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        let trt = manifest.trt.expect("TRT table should parse");
        assert!(trt.enabled);
        assert_eq!(trt.mode, None);
        assert_eq!(trt.effective_mode(), TrtMode::OnDemand);
    }

    #[test]
    fn trt_mode_round_trips_snake_case_tokens() {
        for (token, expected) in [
            ("off", TrtMode::Off),
            ("on_demand", TrtMode::OnDemand),
            ("always", TrtMode::Always),
        ] {
            let toml = format!("mode = \"{token}\"\n");
            let trt: TrtConfig = toml::from_str(&toml).unwrap();
            assert_eq!(trt.mode, Some(expected));
            assert_eq!(trt.effective_mode(), expected);
            assert!(toml::to_string(&trt)
                .unwrap()
                .contains(&format!("mode = \"{token}\"")));
        }
    }

    #[test]
    fn test_manifest_without_trt_section_keeps_trt_none() {
        let toml = make_model_toml(&[]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.trt, None);
    }

    #[test]
    fn test_trt_precision_values_parse_and_invalid_errors() {
        for (value, expected) in [
            ("fp16", TrtPrecision::Fp16),
            ("fp32", TrtPrecision::Fp32),
            ("int8", TrtPrecision::Int8),
        ] {
            let toml = format!("enabled = true\nprecision = \"{value}\"\n");
            let trt: TrtConfig = toml::from_str(&toml).unwrap();
            assert_eq!(trt.precision, expected);
        }

        let err = toml::from_str::<TrtConfig>("enabled = true\nprecision = \"bf16\"\n")
            .expect_err("invalid TRT precision should fail deserialization");
        assert!(err.to_string().contains("unknown variant"));
    }

    #[test]
    fn test_trt_profile_tables_must_be_all_or_none_when_enabled() {
        let mut toml = make_model_toml(&[]);
        toml.push_str(
            r#"
[inference.trt]
enabled = true

[inference.trt.profile_min]
audio = [1, 1, 224, 90]
"#,
        );
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(
            err.to_string().contains("profile_min")
                && err.to_string().contains("profile_opt")
                && err.to_string().contains("profile_max"),
            "error should name the required profile tables: {err}"
        );
    }

    #[test]
    fn test_trt_profile_tables_must_be_all_or_none_even_when_disabled() {
        let mut toml = make_model_toml(&[]);
        toml.push_str(
            r#"
[inference.trt]
enabled = false

[inference.trt.profile_min]
audio = [1, 1, 224, 90]
"#,
        );
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("profile_opt"));
    }

    #[test]
    fn test_trt_profile_tables_must_have_identical_keys() {
        let mut toml = make_model_toml(&[]);
        toml.push_str(
            r#"
[inference.trt]
enabled = true

[inference.trt.profile_min]
audio = [1, 1, 224, 90]

[inference.trt.profile_opt]
image = [1, 3, 640, 640]

[inference.trt.profile_max]
audio = [32, 1, 224, 90]
"#,
        );
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("identical input keys"));
    }

    #[test]
    fn test_trt_builder_optimization_level_must_be_one_through_five() {
        let mut toml = make_model_toml(&[]);
        toml.push_str(
            r#"
[inference.trt]
enabled = true
builder_optimization_level = 6
"#,
        );
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("builder_optimization_level"));
    }

    #[test]
    fn test_trt_builder_optimization_level_rejects_zero() {
        let mut toml = make_model_toml(&[]);
        toml.push_str(
            r#"
[inference.trt]
enabled = true
builder_optimization_level = 0
"#,
        );
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("builder_optimization_level"));
    }

    #[test]
    fn test_trt_profiles_reject_invalid_dimensions() {
        let cases = [
            (
                "empty rank",
                r#"
[inference.trt]
[inference.trt.profile_min]
image = []
[inference.trt.profile_opt]
image = []
[inference.trt.profile_max]
image = []
"#,
                "non-empty",
            ),
            (
                "rank mismatch",
                r#"
[inference.trt]
[inference.trt.profile_min]
image = [1, 3, 224, 224]
[inference.trt.profile_opt]
image = [1, 3, 224]
[inference.trt.profile_max]
image = [1, 3, 224, 224]
"#,
                "equal ranks",
            ),
            (
                "non-positive",
                r#"
[inference.trt]
[inference.trt.profile_min]
image = [1, 3, 0, 224]
[inference.trt.profile_opt]
image = [1, 3, 224, 224]
[inference.trt.profile_max]
image = [1, 3, 224, 224]
"#,
                "positive",
            ),
            (
                "bad ordering",
                r#"
[inference.trt]
[inference.trt.profile_min]
image = [1, 3, 640, 640]
[inference.trt.profile_opt]
image = [1, 3, 320, 320]
[inference.trt.profile_max]
image = [1, 3, 640, 640]
"#,
                "min <= opt <= max",
            ),
        ];

        for (name, trt_section, expected) in cases {
            let mut toml = make_model_toml(&[]);
            toml.push_str(trt_section);
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml"))
                .expect_err(&format!("{name} should fail"));
            assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
            assert!(
                err.to_string().contains(expected),
                "{name} error should contain {expected:?}, got {err}"
            );
        }
    }

    #[test]
    fn test_real_shipped_manifest_still_parses_without_trt() {
        let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("types crate should live under the workspace root")
            .join("models/audiobirds.toml");
        let manifest =
            load_manifest(&manifest_path).expect("real audiobirds manifest should parse");

        assert_eq!(manifest.id, "md-audiobirds-v1");
        assert_eq!(manifest.trt, None);
    }

    #[test]
    fn test_load_tiled_manifest() {
        let toml = r#"
[model]
id = "herdnet-v1"
format = "onnx"
file = "herdnet.onnx"

[preprocessing]
method = "resize"
input_size = [512, 512]
layout = "nchw"
normalization = "imagenet"

[inference]
strategy = "tiled"
tile_size = [512, 512]
tile_overlap = 0

[postprocessing]
method = "heatmap_peaks"
peak_threshold = 0.1
adaptive = true
point_to_box_half_size = 10

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert!(matches!(
            manifest.inference_strategy,
            InferenceStrategy::Tiled {
                tile_size: [512, 512],
                tile_overlap: 0
            }
        ));
        assert!(matches!(
            manifest.postprocess_method,
            PostprocessMethod::HeatmapPeaks {
                adaptive: true,
                point_to_box_half_size: 10,
                ..
            }
        ));
    }

    fn heatmap_lmds_manifest(strategy: &str, post_extra: &str) -> String {
        format!(
            r#"
[model]
id = "owl-d"
format = "onnx"
file = "owl-d.onnx"

[preprocessing]
method = "resize"
input_size = [512, 512]
layout = "nchw"
normalization = "imagenet"

[inference]
{strategy}

[postprocessing]
method = "heatmap_lmds"
peak_threshold = 0.2
point_to_box_half_size = 10
{post_extra}

[labels]
file = "labels.txt"
format = "one_per_line"
"#
        )
    }

    const LMDS_TILED: &str = "strategy = \"tiled\"\ntile_size = [512, 512]\ntile_overlap = 160";
    const LMDS_THRESHOLDS: &str = "adapt_threshold = 0.3\nnegative_threshold = 0.1";

    #[test]
    fn test_load_heatmap_lmds_manifest() {
        let dir = write_temp_file(
            "manifest.toml",
            &heatmap_lmds_manifest(LMDS_TILED, LMDS_THRESHOLDS),
        );
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(manifest.postprocess_method.as_str(), "heatmap_lmds");
        match manifest.postprocess_method {
            PostprocessMethod::HeatmapLmds {
                peak_threshold,
                adapt_threshold,
                negative_threshold,
                point_to_box_half_size,
            } => {
                assert_eq!(peak_threshold, 0.2);
                assert_eq!(adapt_threshold, 0.3);
                assert_eq!(negative_threshold, 0.1);
                assert_eq!(point_to_box_half_size, 10);
            }
            other => panic!("unexpected method {other:?}"),
        }
    }

    #[test]
    fn test_heatmap_lmds_requires_lmds_thresholds() {
        for extra in ["adapt_threshold = 0.3", "negative_threshold = 0.1", ""] {
            let dir = write_temp_file("manifest.toml", &heatmap_lmds_manifest(LMDS_TILED, extra));
            assert!(
                load_manifest(&dir.path().join("manifest.toml")).is_err(),
                "missing threshold accepted with extra={extra:?}"
            );
        }
    }

    #[test]
    fn test_heatmap_lmds_rejects_out_of_range_threshold() {
        let dir = write_temp_file(
            "manifest.toml",
            &heatmap_lmds_manifest(
                LMDS_TILED,
                "adapt_threshold = 1.5\nnegative_threshold = 0.1",
            ),
        );
        assert!(load_manifest(&dir.path().join("manifest.toml")).is_err());
    }

    #[test]
    fn test_heatmap_lmds_requires_tiled_even_geometry() {
        for strategy in [
            "strategy = \"single\"",
            "strategy = \"tiled\"\ntile_size = [512, 512]\ntile_overlap = 161",
        ] {
            let dir = write_temp_file(
                "manifest.toml",
                &heatmap_lmds_manifest(strategy, LMDS_THRESHOLDS),
            );
            assert!(
                load_manifest(&dir.path().join("manifest.toml")).is_err(),
                "invalid geometry accepted: {strategy:?}"
            );
        }
    }

    #[test]
    fn test_unsupported_format() {
        let toml = r#"
[model]
id = "test"
format = "coreml"
file = "model.mlmodel"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "none"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::UnsupportedFormat { .. }));
    }

    #[test]
    fn test_tflite_fp16_audio_cascade_manifests_load() {
        // End-to-end of the three tflite relaxations (format + fp16-without-
        // file_fp16 + mel+softmax), mirroring the real orca cascade manifests
        // (sparrow-engine-models-v0.6.0). Stage 1 detector = mel + sigmoid;
        // stage 2 ecotype = mel + softmax. Both are fp16 with a single `file`.
        let detector = r#"
[model]
id = "orca-detector-fp16-tflite"
format = "tflite"
file = "orca-detector-fp16.tflite"

[preprocessing]
method = "mel_spectrogram"
sample_rate = 24000
n_fft = 1024
hop_length = 128
n_mels = 256
fmin = 200
fmax = 12000
top_db = 80
window = "hann_symmetric"
mel_scale = "slaney"
filter_norm = "slaney"
fill_highfreq = true

[inference]
strategy = "sliding_window"
segment_duration_s = 3.0
segment_stride_s = 1.5
precision = "fp16"

[postprocessing]
method = "sigmoid"
confidence_threshold = 0.5
"#;
        let ecotype = r#"
[model]
id = "orca-ecotype-melinput-fp16-tflite"
format = "tflite"
file = "orca-ecotype-melinput-fp16.tflite"

[preprocessing]
method = "mel_spectrogram"
sample_rate = 24000
n_fft = 1024
hop_length = 128
n_mels = 256
fmin = 200
fmax = 12000
top_db = 80
window = "hann_symmetric"
mel_scale = "slaney"
filter_norm = "slaney"
fill_highfreq = true

[inference]
strategy = "sliding_window"
segment_duration_s = 3.0
segment_stride_s = 3.0
precision = "fp16"

[postprocessing]
method = "softmax"
"#;
        let d_dir = write_temp_file("manifest.toml", detector);
        let det = load_manifest(&d_dir.path().join("manifest.toml"))
            .expect("orca detector tflite manifest should load");
        assert_eq!(det.format, "tflite");
        assert_eq!(det.precision, Precision::Fp16);
        assert!(det.model_file_fp16.is_none());
        assert_eq!(
            crate::model_type::derive_model_type(
                &det.preprocess_method,
                &det.postprocess_method,
                det.subtype,
            ),
            crate::types::ModelType::AudioDetector,
        );

        let e_dir = write_temp_file("manifest.toml", ecotype);
        let eco = load_manifest(&e_dir.path().join("manifest.toml"))
            .expect("orca ecotype mel-input tflite manifest should load");
        assert_eq!(eco.format, "tflite");
        assert_eq!(eco.precision, Precision::Fp16);
        assert_eq!(
            crate::model_type::derive_model_type(
                &eco.preprocess_method,
                &eco.postprocess_method,
                eco.subtype,
            ),
            crate::types::ModelType::AudioClassifier,
        );
    }

    #[test]
    fn test_nhwc_layout_allowed_for_tflite_image_model() {
        // RP-42: the mobile (LiteRT) flavor onboards NHWC `.tflite` image
        // detectors (TensorFlow's channels-last convention). NHWC is permitted
        // for `format = "tflite"` but still rejected for ONNX (ORT CUDA EP Conv
        // bug, issues #27912 / #12288).
        let tflite_nhwc = r#"
[model]
id = "mdv6-tflite"
format = "tflite"
file = "1/model.tflite"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nhwc"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "name_index_csv"
"#;
        let dir = write_temp_file("manifest.toml", tflite_nhwc);
        let m = load_manifest(&dir.path().join("manifest.toml"))
            .expect("nhwc tflite image manifest should load");
        assert_eq!(m.format, "tflite");
        assert_eq!(m.layout, Some(Layout::Nhwc));

        // The same NHWC layout on an ONNX model must still be rejected.
        let onnx_nhwc = tflite_nhwc
            .replace("format = \"tflite\"", "format = \"onnx\"")
            .replace("file = \"1/model.tflite\"", "file = \"1/model.onnx\"");
        let dir2 = write_temp_file("manifest.toml", &onnx_nhwc);
        let err = load_manifest(&dir2.path().join("manifest.toml")).unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidManifest(ref s) if s.contains("nhwc")),
            "ONNX + nhwc must be rejected, got: {err:?}"
        );
    }

    #[test]
    fn test_tflite_format_accepted() {
        // The mobile (LiteRT) flavor onboards `.tflite` models. The shared loader
        // accepts the format; flavor-specific backends reject what they can't load.
        let toml = r#"
[model]
id = "test-tflite"
format = "tflite"
file = "model.tflite"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "none"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml"))
            .expect("tflite format must be accepted by the shared loader");
        assert_eq!(manifest.format, "tflite");
        assert_eq!(manifest.model_file, "model.tflite");
    }

    #[test]
    fn test_image_encoder_rejects_none_normalization() {
        let toml = r#"
[model]
id = "encoder-none"
format = "onnx"
file = "model.onnx"
onnx_sha256 = "abc123"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "none"

[inference]
strategy = "single"

[postprocessing]
method = "embedding"
normalize = true

[embedding]
version = "v1"
dim = 8
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidManifest(ref msg) if msg.contains("normalization = 'none'")),
            "image encoder normalization=none must be rejected, got: {err:?}"
        );
    }

    #[test]
    fn test_image_encoder_rejects_nhwc_layout_even_for_tflite() {
        let toml = r#"
[model]
id = "encoder-nhwc"
format = "tflite"
file = "model.tflite"
onnx_sha256 = "abc123"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nhwc"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "embedding"
normalize = true

[embedding]
version = "v1"
dim = 8
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidManifest(ref msg) if msg.contains("layout = 'nhwc'")),
            "image encoder layout=nhwc must be rejected, got: {err:?}"
        );
    }

    #[test]
    fn test_missing_tiled_fields() {
        let toml = r#"
[model]
id = "test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [512, 512]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "tiled"

[postprocessing]
method = "yolo_e2e"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::MissingTiledFields));
    }

    #[test]
    fn test_label_path_traversal() {
        let toml = r#"
[model]
id = "test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "none"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "../../../etc/passwd"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::PathTraversal(_)));
    }

    #[test]
    fn test_wrong_manifest_type() {
        let toml = r#"
[pipeline]
id = "test-pipeline"

[[pipeline.steps]]
role = "detector"
model = "megadet"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::WrongManifestType));
    }

    fn classifier_with_crop(crop: &str) -> tempfile::TempDir {
        let toml = format!(
            r#"
[model]
id = "crop-classifier"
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
        write_temp_file("manifest.toml", &toml)
    }

    #[test]
    fn test_crop_config_parses_for_image_classifier() {
        let dir = classifier_with_crop(
            r#"[crop]
window = "truncate_extent"
expand_pixels = 3
batch_size = 4"#,
        );
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(
            manifest.crop,
            Some(CropConfig {
                window: CropWindow::TruncateExtent,
                expand_pixels: 3,
                batch_size: 4,
            })
        );
    }

    #[test]
    fn test_crop_config_defaults_and_absence() {
        let dir = classifier_with_crop("[crop]");
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(manifest.crop, Some(CropConfig::default()));

        let dir = classifier_with_crop("");
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(manifest.crop, None);
    }

    #[test]
    fn test_crop_config_rejects_unknown_window_and_batch_bounds() {
        let dir = classifier_with_crop(
            r#"[crop]
window = "epsilon_snap""#,
        );
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("Unknown crop window"));

        for batch_size in [0, MAX_CROP_BATCH_SIZE + 1] {
            let dir = classifier_with_crop(&format!("[crop]\nbatch_size = {batch_size}"));
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(err.to_string().contains("batch_size must be"));
        }
    }

    #[test]
    fn test_crop_config_rejects_detector_manifest() {
        let toml = r#"
[model]
id = "detector"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"

[crop]
window = "truncate_extent"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("only valid on image classifiers"));
    }

    // -- Pipeline manifest tests --

    #[test]
    fn test_load_valid_pipeline() {
        let toml = r#"
[pipeline]
id = "megadet-deepfaune"

[[pipeline.steps]]
role = "detector"
model = "megadetector-v6-yolov9c"

[[pipeline.steps]]
role = "classifier"
model = "deepfaune-v1"
crop_from = "detector"
"#;
        let dir = write_temp_file("pipeline.toml", toml);
        let pipeline = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap();

        assert_eq!(pipeline.id, "megadet-deepfaune");
        assert_eq!(pipeline.steps.len(), 2);
        assert_eq!(pipeline.steps[0].role, PipelineRole::Detector);
        assert_eq!(pipeline.steps[0].model, "megadetector-v6-yolov9c");
        assert_eq!(pipeline.steps[1].role, PipelineRole::Classifier);
    }

    #[test]
    fn test_pipeline_classifier_crop_from_accepts_default_and_validates() {
        let toml = r#"
[pipeline]
id = "default-crop-source"

[[pipeline.steps]]
role = "detector"
model = "detector"

[[pipeline.steps]]
role = "classifier"
model = "classifier"
"#;
        let dir = write_temp_file("pipeline.toml", toml);
        let pipeline = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap();
        assert_eq!(pipeline.steps[1].role, PipelineRole::Classifier);

        let invalid = toml.replace(
            "model = \"classifier\"",
            "model = \"classifier\"\ncrop_from = \"other\"",
        );
        let dir = write_temp_file("pipeline.toml", &invalid);
        let err = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap_err();
        assert!(err.to_string().contains("crop_from must be 'detector'"));
    }

    #[test]
    fn test_pipeline_no_detector() {
        let toml = r#"
[pipeline]
id = "bad"

[[pipeline.steps]]
role = "classifier"
model = "deepfaune-v1"
crop_from = "detector"
"#;
        let dir = write_temp_file("pipeline.toml", toml);
        let err = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidPipeline(_)));
    }

    #[test]
    fn test_pipeline_two_detectors() {
        let toml = r#"
[pipeline]
id = "bad"

[[pipeline.steps]]
role = "detector"
model = "det1"

[[pipeline.steps]]
role = "detector"
model = "det2"
"#;
        let dir = write_temp_file("pipeline.toml", toml);
        let err = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidPipeline(_)));
    }

    #[test]
    fn test_wrong_pipeline_type() {
        let toml = r#"
[model]
id = "test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "none"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_pipeline_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::WrongPipelineType));
    }

    // -- Label loading tests --

    #[test]
    fn test_load_labels_one_per_line() {
        let content = "animal\nperson\nvehicle\n";
        let dir = write_temp_file("labels.txt", content);
        let labels = load_labels(&dir.path().join("labels.txt"), &LabelFormat::OnePerLine).unwrap();
        assert_eq!(labels, vec!["animal", "person", "vehicle"]);
    }

    #[test]
    fn test_load_labels_name_index_csv() {
        let content = "animal,0\nperson,1\ncar,2\n";
        let dir = write_temp_file("labels.txt", content);
        let labels =
            load_labels(&dir.path().join("labels.txt"), &LabelFormat::NameIndexCsv).unwrap();
        assert_eq!(labels, vec!["animal", "person", "car"]);
    }

    #[test]
    fn test_load_labels_index_name_csv() {
        let content = "0,animal\n1,person\n2,car\n";
        let dir = write_temp_file("labels.txt", content);
        let labels =
            load_labels(&dir.path().join("labels.txt"), &LabelFormat::IndexNameCsv).unwrap();
        assert_eq!(labels, vec!["animal", "person", "car"]);
    }

    #[test]
    fn test_load_labels_name_index_csv_sparse() {
        let content = "cat,0\ndog,3\n";
        let dir = write_temp_file("labels.txt", content);
        let labels =
            load_labels(&dir.path().join("labels.txt"), &LabelFormat::NameIndexCsv).unwrap();
        assert_eq!(labels.len(), 4);
        assert_eq!(labels[0], "cat");
        assert_eq!(labels[1], "");
        assert_eq!(labels[3], "dog");
    }

    #[test]
    fn test_load_real_label_files() {
        // Test against real label files from the test_files directory.
        let test_dir = Path::new("/home/miao/repos/SparrowOPS/backups/test_files/onnx");

        // MDV6 labels: name_index_csv format (animal,0 / person,1 / car,2)
        let mdv6_path = test_dir.join("models_MDV6-yolov10-e_labels.txt");
        if mdv6_path.exists() {
            let labels = load_labels(&mdv6_path, &LabelFormat::NameIndexCsv).unwrap();
            assert_eq!(labels[0], "animal");
            assert_eq!(labels[1], "person");
            assert_eq!(labels[2], "car");
        }

        // HerdNet labels: name_index_csv format
        let herdnet_path = test_dir.join("models_HerdNet_General_Dataset_2022_labels.txt");
        if herdnet_path.exists() {
            let labels = load_labels(&herdnet_path, &LabelFormat::NameIndexCsv).unwrap();
            assert_eq!(labels[0], "background");
            assert_eq!(labels[1], "topi");
            assert_eq!(labels.len(), 7);
        }
    }

    #[test]
    fn test_label_file_not_found() {
        let err = load_labels(
            Path::new("/nonexistent/labels.txt"),
            &LabelFormat::OnePerLine,
        )
        .unwrap_err();
        assert!(matches!(err, SparrowEngineError::LabelFileNotFound(_)));
    }

    #[test]
    fn test_manifest_not_found() {
        let err = load_manifest(Path::new("/nonexistent/manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::ManifestNotFound(_)));
    }

    #[test]
    fn test_softmax_classifier_manifest() {
        let toml = r#"
[model]
id = "deepfaune-v1"
format = "onnx"
file = "deepfaune_v1.onnx"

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
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.postprocess_method, PostprocessMethod::Softmax);
        assert_eq!(manifest.confidence_threshold, None);
        assert_eq!(manifest.normalization, Some(Normalization::Imagenet));
    }

    #[test]
    fn test_interpolation_parsing() {
        let make = |interp_line: &str| {
            format!(
                r#"
[model]
id = "t"
format = "onnx"
file = "m.onnx"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "imagenet"
{interp_line}

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#
            )
        };
        // Absent -> None (defaults to Bilinear at use; preserves prior behaviour).
        let dir = write_temp_file("manifest.toml", &make(""));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, None);
        // Explicit bicubic -> Some(Bicubic).
        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "bicubic""#));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, Some(Interpolation::Bicubic));
        // Nearest is required by crop classifiers trained on pixel replication.
        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "nearest""#));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, Some(Interpolation::Nearest));
        // Explicit bilinear -> Some(Bilinear).
        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "bilinear""#));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, Some(Interpolation::Bilinear));
        // Lanczos is valid (ONB-1 center-crop models).
        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "lanczos""#));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, Some(Interpolation::Lanczos));
        // OpenCV/YOLO non-antialiased bilinear is valid for detector manifests.
        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "cv2_bilinear""#));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, Some(Interpolation::Cv2Bilinear));

        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "torch_bilinear""#));
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.interpolation, Some(Interpolation::TorchBilinear));
        let letterbox = make(r#"interpolation = "torch_bilinear""#)
            .replace(r#"method = "resize""#, r#"method = "letterbox""#);
        let dir = write_temp_file("manifest.toml", &letterbox);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("requires preprocessing method = 'resize'"));
        // Invalid -> InvalidManifest error.
        let dir = write_temp_file("manifest.toml", &make(r#"interpolation = "box""#));
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("interpolation"));
    }

    #[test]
    fn test_resize_crop_parsing() {
        let toml = r#"
[model]
id = "t"
format = "onnx"
file = "m.onnx"

[preprocessing]
method = "resize_crop"
input_size = [480, 480]
layout = "nchw"
normalization = "imagenet"
interpolation = "lanczos"
pre_crop_square = true
resize_size = [600, 600]
resize_mode = "exact"
center_crop = true

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.preprocess_method, PreprocessMethod::ResizeCrop);
        assert_eq!(m.interpolation, Some(Interpolation::Lanczos));
        let rc = m.resize_crop.expect("resize_crop config present");
        assert!(rc.pre_crop_square);
        assert!(rc.center_crop);
        assert_eq!(rc.resize_size, [600, 600]);
        assert_eq!(rc.resize_mode, ResizeMode::Exact);
    }

    #[test]
    fn test_resize_crop_absent_when_method_is_resize() {
        let toml = r#"
[model]
id = "t"
format = "onnx"
file = "m.onnx"

[preprocessing]
method = "resize"
input_size = [224, 224]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "softmax"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.resize_crop, None);
    }

    #[test]
    fn test_pad_value_defaults_to_gray_for_letterbox() {
        // Letterbox models omitting pad_value must default to YOLO-standard 114/255 gray,
        // NOT black — the ONB-2-MIT-E fix (2026-07-04). Black padding suppressed bottom-edge
        // detections vs the gray-padded training + parity reference.
        let toml = r#"
[model]
id = "test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert!((manifest.pad_value.unwrap() - 114.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn test_pad_value_defaults_to_zero_for_non_letterbox() {
        // Non-letterbox methods (resize) do not pad; the default stays 0.0 (unused).
        let toml = r#"
[model]
id = "test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "resize"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "rtdetr_topk"

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(manifest.pad_value, Some(0.0));
    }

    // -- Round 1 review fix tests --

    /// Helper: build a minimal valid model TOML with overrideable fields.
    fn make_model_toml(overrides: &[(&str, &str)]) -> String {
        let mut id = r#""test""#.to_string();
        let mut format = r#""onnx""#.to_string();
        let mut file = r#""model.onnx""#.to_string();
        let mut method = r#""letterbox""#.to_string();
        let mut input_size = "[640, 640]".to_string();
        let mut strategy = r#""single""#.to_string();
        let mut tile_size = String::new();
        let mut tile_overlap = String::new();
        let mut postmethod = r#""yolo_e2e""#.to_string();
        let mut post_extra = String::new();
        let mut label_file = r#""labels.txt""#.to_string();
        let mut label_format = r#""one_per_line""#.to_string();

        for &(k, v) in overrides {
            match k {
                "id" => id = v.to_string(),
                "format" => format = v.to_string(),
                "file" => file = v.to_string(),
                "method" => method = v.to_string(),
                "input_size" => input_size = v.to_string(),
                "strategy" => strategy = v.to_string(),
                "tile_size" => tile_size = format!("tile_size = {v}"),
                "tile_overlap" => tile_overlap = format!("tile_overlap = {v}"),
                "postmethod" => postmethod = v.to_string(),
                "post_extra" => post_extra = v.to_string(),
                "label_file" => label_file = v.to_string(),
                "label_format" => label_format = v.to_string(),
                _ => panic!("unknown override key: {k}"),
            }
        }

        format!(
            r#"
[model]
id = {id}
format = {format}
file = {file}

[preprocessing]
method = {method}
input_size = {input_size}
layout = "nchw"
normalization = "unit"

[inference]
strategy = {strategy}
{tile_size}
{tile_overlap}

[postprocessing]
method = {postmethod}
{post_extra}

[labels]
file = {label_file}
format = {label_format}
"#
        )
    }

    fn remove_labels_section(toml: &str) -> String {
        let labels_start = toml.find("\n[labels]\n").expect("test TOML has labels");
        toml[..labels_start].to_string()
    }

    #[test]
    fn test_empty_model_id() {
        let toml = make_model_toml(&[("id", r#""""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("id"));
    }

    #[test]
    fn test_empty_model_file() {
        let toml = make_model_toml(&[("file", r#""""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("file"));
    }

    #[test]
    fn test_zero_input_size() {
        let toml = make_model_toml(&[("input_size", "[0, 640]")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("input_size"));
    }

    #[test]
    fn test_zero_tile_size() {
        let toml = make_model_toml(&[
            ("strategy", r#""tiled""#),
            ("tile_size", "[0, 0]"),
            ("tile_overlap", "0"),
            ("method", r#""resize""#),
            ("postmethod", r#""softmax""#),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("tile_size"));
    }

    #[test]
    fn test_tile_overlap_exceeds_tile_size() {
        let toml = make_model_toml(&[
            ("strategy", r#""tiled""#),
            ("tile_size", "[512, 512]"),
            ("tile_overlap", "512"),
            ("input_size", "[512, 512]"),
            ("method", r#""resize""#),
            ("postmethod", r#""softmax""#),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("tile_overlap"));
    }

    #[test]
    fn test_heatmap_peak_threshold_must_be_unit_range() {
        for value in ["-0.1", "1.1", "nan"] {
            let post_extra =
                format!("peak_threshold = {value}\nadaptive = true\npoint_to_box_half_size = 10");
            let toml = make_model_toml(&[
                ("strategy", r#""tiled""#),
                ("tile_size", "[512, 512]"),
                ("tile_overlap", "0"),
                ("input_size", "[512, 512]"),
                ("method", r#""resize""#),
                ("postmethod", r#""heatmap_peaks""#),
                ("post_extra", post_extra.as_str()),
            ]);
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
            assert!(err.to_string().contains("peak_threshold"));
        }
    }

    #[test]
    fn test_sigmoid_confidence_threshold_must_be_unit_range() {
        for value in ["-0.1", "1.1", "nan"] {
            let post_extra = format!("confidence_threshold = {value}");
            let toml = make_model_toml(&[
                ("method", r#""resize""#),
                ("postmethod", r#""sigmoid""#),
                ("post_extra", post_extra.as_str()),
            ]);
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
            assert!(err.to_string().contains("confidence_threshold"));
        }
    }

    #[test]
    fn test_image_classifiers_require_labels() {
        for (postmethod, post_extra) in [
            (r#""softmax""#, ""),
            (r#""sigmoid""#, "confidence_threshold = 0.5"),
        ] {
            let toml = make_model_toml(&[
                ("method", r#""resize""#),
                ("postmethod", postmethod),
                ("post_extra", post_extra),
            ]);
            let toml = remove_labels_section(&toml);
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
            assert!(err.to_string().contains("requires [labels]"));
        }
    }

    #[test]
    fn test_path_traversal_model_file() {
        let toml = make_model_toml(&[("file", r#""../../etc/model.onnx""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::PathTraversal(_)));
    }

    #[test]
    fn test_absolute_path_label() {
        let toml = make_model_toml(&[("label_file", r#""/etc/passwd""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::PathTraversal(_)));
    }

    #[test]
    fn test_legitimate_double_dot_filename() {
        let toml = make_model_toml(&[("file", r#""model..v2.onnx""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(manifest.model_file, "model..v2.onnx");
    }

    #[test]
    fn test_tiled_tile_size_must_equal_input_size() {
        let toml = make_model_toml(&[
            ("strategy", r#""tiled""#),
            ("tile_size", "[256, 256]"),
            ("tile_overlap", "0"),
            ("input_size", "[512, 512]"),
            ("method", r#""resize""#),
            ("postmethod", r#""heatmap_peaks""#),
            (
                "post_extra",
                "peak_threshold = 0.1\nadaptive = true\npoint_to_box_half_size = 10",
            ),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("tile_size == input_size"));
    }

    #[test]
    fn test_detector_requires_letterbox() {
        let toml = make_model_toml(&[("method", r#""resize""#), ("postmethod", r#""yolo_e2e""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("letterbox"));
    }

    // -- Audio manifest tests --

    /// Build a valid audio model manifest TOML with optional field overrides.
    fn make_audio_toml(overrides: &[(&str, &str)]) -> String {
        let mut sample_rate = "48000".to_string();
        let mut n_fft = "1024".to_string();
        let mut hop_length = "512".to_string();
        let mut n_mels = "224".to_string();
        let mut fmin = "0.0".to_string();
        let mut fmax = "24000.0".to_string();
        let mut top_db = "80.0".to_string();
        let mut window = r#""hann_symmetric""#.to_string();
        let mut mel_scale = r#""slaney""#.to_string();
        let mut filter_norm = r#""slaney""#.to_string();
        let mut segment_duration_s = "1.0".to_string();
        let mut segment_stride_s = "0.3".to_string();
        let mut postmethod = r#""sigmoid""#.to_string();
        let mut post_extra = "confidence_threshold = 0.5".to_string();

        for &(k, v) in overrides {
            match k {
                "sample_rate" => sample_rate = v.to_string(),
                "n_fft" => n_fft = v.to_string(),
                "hop_length" => hop_length = v.to_string(),
                "n_mels" => n_mels = v.to_string(),
                "fmin" => fmin = v.to_string(),
                "fmax" => fmax = v.to_string(),
                "top_db" => top_db = v.to_string(),
                "window" => window = v.to_string(),
                "mel_scale" => mel_scale = v.to_string(),
                "filter_norm" => filter_norm = v.to_string(),
                "segment_duration_s" => segment_duration_s = v.to_string(),
                "segment_stride_s" => segment_stride_s = v.to_string(),
                "postmethod" => postmethod = v.to_string(),
                "post_extra" => post_extra = v.to_string(),
                _ => panic!("unknown audio override key: {k}"),
            }
        }

        format!(
            r#"
[model]
id = "audio-test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "mel_spectrogram"
sample_rate = {sample_rate}
n_fft = {n_fft}
hop_length = {hop_length}
n_mels = {n_mels}
fmin = {fmin}
fmax = {fmax}
top_db = {top_db}
window = {window}
mel_scale = {mel_scale}
filter_norm = {filter_norm}

[inference]
strategy = "sliding_window"
segment_duration_s = {segment_duration_s}
segment_stride_s = {segment_stride_s}

[postprocessing]
method = {postmethod}
{post_extra}
"#
        )
    }

    /// Build a valid RawAudio model manifest TOML with optional field overrides.
    fn make_raw_audio_toml(overrides: &[(&str, &str)]) -> String {
        let mut sample_rate = "32000".to_string();
        let mut window_samples = "160000".to_string();
        let mut strategy = r#""sliding_window""#.to_string();
        let mut inference_extra = "segment_duration_s = 5.0\nsegment_stride_s = 5.0".to_string();
        let mut postmethod = r#""softmax""#.to_string();
        let mut post_extra = "".to_string();

        for &(k, v) in overrides {
            match k {
                "sample_rate" => sample_rate = v.to_string(),
                "window_samples" => window_samples = v.to_string(),
                "strategy" => strategy = v.to_string(),
                "inference_extra" => inference_extra = v.to_string(),
                "postmethod" => postmethod = v.to_string(),
                "post_extra" => post_extra = v.to_string(),
                _ => panic!("unknown raw audio override key: {k}"),
            }
        }

        format!(
            r#"
[model]
id = "perch-test"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "raw_audio"
sample_rate = {sample_rate}
window_samples = {window_samples}

[inference]
strategy = {strategy}
{inference_extra}

[postprocessing]
method = {postmethod}
{post_extra}

[labels]
file = "labels.txt"
format = "one_per_line"
"#
        )
    }

    fn make_audio_event_toml() -> String {
        r#"
[model]
id = "batdetect2-v2"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "pcen_spectrogram"
sample_rate = 256000
resampler = "scipy_poly"
n_fft = 512
hop_length = 128
window = "hann_periodic"
center = true
power = 1
fmin = 10000.0
fmax = 120000.0
spec_height = 128
resize_factor = 0.5
resize_interpolation = "torch_bilinear"
frame_rate_hz = 1000.0
model_time_frames = 500
pcen_smoothing_constant = 0.04876562255935639
pcen_gain = 0.98
pcen_bias = 2.0
pcen_power = 0.5
pcen_eps = 0.000001
pcen_input_scale = 2147483648.0
spectral_mean_subtraction = true
tail_policy = "drop"
max_input_duration_s = 3600.0

[inference]
strategy = "sliding_window"
segment_duration_s = 0.5
segment_stride_s = 0.5
precision = "fp32"
batch_size = 1

[inference.trt]
mode = "off"
cuda_tf32 = false

[postprocessing]
method = "tf_event_peaks"
nms_kernel_time = 9
nms_kernel_freq = 9
detection_threshold = 0.01
classification_threshold = 0.1
top_k_per_second = 100
size_time_scale = 1000.0
size_frequency_hz_per_unit = 859.375
anchor = "bottom_left"
max_classes = 17

[labels]
file = "labels.txt"
format = "one_per_line"
"#
        .to_string()
    }

    #[test]
    fn test_load_audio_event_manifest() {
        let dir = write_temp_file("manifest.toml", &make_audio_event_toml());
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.id, "batdetect2-v2");
        let PreprocessMethod::PcenSpectrogram(preprocess) = &manifest.preprocess_method else {
            panic!("expected pcen_spectrogram");
        };
        assert_eq!(preprocess.sample_rate, 256_000);
        assert_eq!(preprocess.n_fft, 512);
        assert_eq!(preprocess.hop_length, 128);
        assert_eq!(preprocess.spec_height, 128);
        assert_eq!(preprocess.model_time_frames, 500);
        assert_eq!(preprocess.resampler, AudioResampler::ScipyPoly);
        assert_eq!(preprocess.tail_policy, AudioTailPolicy::Drop);

        let PostprocessMethod::TfEventPeaks(postprocess) = &manifest.postprocess_method else {
            panic!("expected tf_event_peaks");
        };
        assert_eq!(postprocess.nms_kernel_time, 9);
        assert_eq!(postprocess.nms_kernel_freq, 9);
        assert_eq!(postprocess.top_k_per_second, 100);
        assert_eq!(postprocess.max_classes, 17);
        assert_eq!(postprocess.batch_size, 1);
        assert_eq!(postprocess.anchor, AudioEventAnchor::BottomLeft);
        assert_eq!(
            crate::model_type::derive_model_type(
                &manifest.preprocess_method,
                &manifest.postprocess_method,
                manifest.subtype,
            ),
            crate::types::ModelType::AudioEventDetector
        );
    }

    #[test]
    fn test_audio_event_manifest_rejects_invalid_fixed_contract() {
        for (name, manifest, expected) in [
            (
                "overlapping clips",
                make_audio_event_toml()
                    .replace("segment_stride_s = 0.5", "segment_stride_s = 0.25"),
                "non-overlapping",
            ),
            (
                "wrong static frame count",
                make_audio_event_toml()
                    .replace("model_time_frames = 500", "model_time_frames = 501"),
                "produces 500 frames",
            ),
            (
                "non-fp32",
                make_audio_event_toml().replace("precision = \"fp32\"", "precision = \"fp16\""),
                "file_fp16",
            ),
            (
                "TensorRT enabled",
                make_audio_event_toml().replace("mode = \"off\"", "mode = \"on_demand\""),
                "TensorRT mode",
            ),
            (
                "TF32 enabled",
                make_audio_event_toml().replace("cuda_tf32 = false", "cuda_tf32 = true"),
                "cuda_tf32",
            ),
            (
                "even NMS kernel",
                make_audio_event_toml().replace("nms_kernel_time = 9", "nms_kernel_time = 8"),
                "positive odd",
            ),
            (
                "zero output height",
                make_audio_event_toml().replace("spec_height = 128", "spec_height = 0"),
                "dimensions and sample rate",
            ),
        ] {
            let dir = write_temp_file("manifest.toml", &manifest);
            let err = load_manifest(&dir.path().join("manifest.toml"))
                .expect_err(&format!("{name} should fail"));
            assert!(
                err.to_string().contains(expected),
                "{name}: expected '{expected}' in '{err}'"
            );
        }
    }

    #[test]
    fn test_load_audio_manifest() {
        let toml = make_audio_toml(&[]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.id, "audio-test");
        assert!(matches!(
            manifest.preprocess_method,
            PreprocessMethod::MelSpectrogram {
                sample_rate: 48000,
                n_fft: 1024,
                hop_length: 512,
                n_mels: 224,
                ..
            }
        ));
        if let PreprocessMethod::MelSpectrogram {
            fmin,
            fmax,
            top_db,
            window,
            mel_scale,
            filter_norm,
            ..
        } = &manifest.preprocess_method
        {
            assert!((*fmin - 0.0).abs() < 1e-6);
            assert!((*fmax - 24000.0).abs() < 1e-6);
            assert!((*top_db - 80.0).abs() < 1e-6);
            assert_eq!(window, "hann_symmetric");
            assert_eq!(mel_scale, "slaney");
            assert_eq!(filter_norm, "slaney");
        } else {
            panic!("expected MelSpectrogram");
        }
        assert!(matches!(
            manifest.inference_strategy,
            InferenceStrategy::SlidingWindow { .. }
        ));
        assert!(matches!(
            manifest.postprocess_method,
            PostprocessMethod::Sigmoid { confidence_threshold } if (confidence_threshold - 0.5).abs() < 1e-6
        ));
        // Audio models have no image-specific fields
        assert_eq!(manifest.input_size, None);
        assert_eq!(manifest.layout, None);
        assert_eq!(manifest.normalization, None);
        assert_eq!(manifest.pad_value, None);
        // Binary detector: no labels
        assert_eq!(manifest.label_file, None);
    }

    #[test]
    fn test_load_raw_audio_manifest() {
        let toml = make_raw_audio_toml(&[]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(manifest.id, "perch-test");
        assert!(matches!(
            manifest.preprocess_method,
            PreprocessMethod::RawAudio {
                sample_rate: 32000,
                window_samples: 160000,
                ..
            }
        ));
        assert_eq!(
            manifest.inference_strategy,
            InferenceStrategy::SlidingWindow {
                segment_duration_s: 5.0,
                segment_stride_s: 5.0,
            }
        );
        assert_eq!(manifest.postprocess_method, PostprocessMethod::Softmax);
    }

    #[test]
    fn test_load_raw_audio_multi_label_manifest() {
        let toml = make_raw_audio_toml(&[
            ("postmethod", r#""multi_label""#),
            (
                "post_extra",
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 12\nframes_per_window = 4",
            ),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert_eq!(
            manifest.postprocess_method,
            PostprocessMethod::MultiLabel {
                confidence_threshold: 0.25,
                activation: MultiLabelActivation::None,
                max_classes: 12,
                frames_per_window: 4,
            }
        );
        assert_eq!(
            crate::model_type::derive_model_type(
                &manifest.preprocess_method,
                &manifest.postprocess_method,
                manifest.subtype,
            ),
            crate::types::ModelType::AudioClassifier,
        );
    }

    #[test]
    fn test_multi_label_defaults_to_one_frame_per_window() {
        let toml = make_raw_audio_toml(&[
            ("postmethod", r#""multi_label""#),
            (
                "post_extra",
                "confidence_threshold = 0.25\nactivation = \"sigmoid\"\nmax_classes = 5",
            ),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        assert!(matches!(
            manifest.postprocess_method,
            PostprocessMethod::MultiLabel {
                activation: MultiLabelActivation::Sigmoid,
                frames_per_window: 1,
                ..
            }
        ));
    }

    #[test]
    fn test_multi_label_rejects_missing_or_invalid_fields() {
        for (post_extra, expected) in [
            (
                "activation = \"none\"\nmax_classes = 12",
                "confidence_threshold",
            ),
            (
                "confidence_threshold = 0.25\nmax_classes = 12",
                "activation",
            ),
            (
                "confidence_threshold = 0.25\nactivation = \"softmax\"\nmax_classes = 12",
                "activation",
            ),
            (
                "confidence_threshold = 0.25\nactivation = \"none\"",
                "max_classes",
            ),
            (
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 0",
                "max_classes",
            ),
            (
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 12\nframes_per_window = 0",
                "frames_per_window",
            ),
        ] {
            let toml = make_raw_audio_toml(&[
                ("postmethod", r#""multi_label""#),
                ("post_extra", post_extra),
            ]);
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(
                err.to_string().contains(expected),
                "expected {expected:?} in {err}"
            );
        }
    }

    #[test]
    fn test_multi_label_requires_labels() {
        let toml = make_raw_audio_toml(&[
            ("postmethod", r#""multi_label""#),
            (
                "post_extra",
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 12",
            ),
        ]);
        let toml = remove_labels_section(&toml);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("require [labels]"));
    }

    #[test]
    fn test_multi_label_rejects_non_raw_audio_preprocessing() {
        let toml = make_model_toml(&[
            ("method", r#""resize""#),
            ("postmethod", r#""multi_label""#),
            (
                "post_extra",
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 12",
            ),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("requires raw_audio"));
    }

    #[test]
    fn test_multi_label_frame_outputs_require_non_overlapping_windows() {
        let toml = make_raw_audio_toml(&[
            (
                "inference_extra",
                "segment_duration_s = 5.0\nsegment_stride_s = 2.5",
            ),
            ("postmethod", r#""multi_label""#),
            (
                "post_extra",
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 12\nframes_per_window = 4",
            ),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("non-overlapping windows"));
    }

    #[test]
    fn test_multi_label_frames_must_not_exceed_window_samples() {
        let toml = make_raw_audio_toml(&[
            ("postmethod", r#""multi_label""#),
            (
                "post_extra",
                "confidence_threshold = 0.25\nactivation = \"none\"\nmax_classes = 12\nframes_per_window = 160001",
            ),
        ]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(err.to_string().contains("must not exceed"));
    }

    #[test]
    fn test_raw_audio_requires_sliding_window() {
        let toml = make_raw_audio_toml(&[("strategy", r#""single""#), ("inference_extra", "")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("sliding_window"));
    }

    #[test]
    fn test_raw_audio_window_samples_must_match_segment_duration() {
        let toml = make_raw_audio_toml(&[("window_samples", "159998")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("window_samples"));
    }

    #[test]
    fn test_raw_audio_window_samples_allows_one_sample_rounding() {
        let toml = make_raw_audio_toml(&[("window_samples", "160001")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert!(matches!(
            manifest.preprocess_method,
            PreprocessMethod::RawAudio {
                window_samples: 160001,
                ..
            }
        ));
    }

    #[test]
    fn test_audio_rejects_non_finite_sliding_window_fields() {
        for (field, value) in [("segment_duration_s", "inf"), ("segment_stride_s", "inf")] {
            let inference_extra = match field {
                "segment_duration_s" => {
                    format!("segment_duration_s = {value}\nsegment_stride_s = 5.0")
                }
                "segment_stride_s" => {
                    format!("segment_duration_s = 5.0\nsegment_stride_s = {value}")
                }
                _ => unreachable!(),
            };
            let overrides = [("inference_extra", inference_extra.as_str())];
            let toml = make_raw_audio_toml(&overrides);
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
            assert!(err.to_string().contains(field));
        }
    }

    #[test]
    fn test_audio_accepts_mel_softmax_classifier() {
        // RP-39: a mel-input multi-class audio classifier (the orca ecotype
        // mel-input re-export) must load. Previously rejected as an "unsupported
        // audio" combination. softmax needs no confidence_threshold.
        let toml = make_audio_toml(&[("postmethod", r#""softmax""#), ("post_extra", "")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml"))
            .expect("mel + softmax audio classifier should load (RP-39)");
        assert!(matches!(
            manifest.preprocess_method,
            PreprocessMethod::MelSpectrogram { .. }
        ));
        assert_eq!(manifest.postprocess_method, PostprocessMethod::Softmax);
        assert_eq!(
            crate::model_type::derive_model_type(
                &manifest.preprocess_method,
                &manifest.postprocess_method,
                manifest.subtype,
            ),
            crate::types::ModelType::AudioClassifier,
        );
    }

    #[test]
    fn test_audio_rejects_unsupported_preprocess_postprocess_pairs() {
        let cases = [
            (
                make_raw_audio_toml(&[
                    ("postmethod", r#""sigmoid""#),
                    ("post_extra", "confidence_threshold = 0.5"),
                ]),
                "unsupported audio",
            ),
            (
                make_raw_audio_toml(&[("postmethod", r#""yolo_e2e""#)]),
                "unsupported audio",
            ),
        ];
        for (toml, expected) in cases {
            let dir = write_temp_file("manifest.toml", &toml);
            let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
            assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
            assert!(
                err.to_string().contains(expected),
                "expected {expected:?} in {err}"
            );
        }
    }

    #[test]
    fn test_audio_invalid_n_fft_zero() {
        let toml = make_audio_toml(&[("n_fft", "0")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("n_fft"));
    }

    #[test]
    fn test_audio_invalid_fmax_less_than_fmin() {
        let toml = make_audio_toml(&[("fmin", "500.0"), ("fmax", "200.0")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("fmax"));
    }

    #[test]
    fn test_audio_n_fft_not_power_of_two() {
        let toml = make_audio_toml(&[("n_fft", "1000")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("power of 2"));
    }

    #[test]
    fn test_audio_invalid_stride_zero() {
        let toml = make_audio_toml(&[("segment_stride_s", "0.0")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("segment_stride_s"));
    }

    #[test]
    fn test_audio_unsupported_window() {
        let toml = make_audio_toml(&[("window", r#""blackman""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("window"));
    }

    #[test]
    fn test_audio_unsupported_mel_scale() {
        // Phase 3.8 Step 2 Wave 0a (2026-05-04): "slaney" is now the only
        // supported value (was "htk"); the rejected fixture is the legacy
        // "htk" string so a stale manifest copy fails loudly.
        let toml = make_audio_toml(&[("mel_scale", r#""htk""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("mel_scale"));
    }

    #[test]
    fn test_audio_unsupported_filter_norm() {
        // Phase 3.8 Step 2 Wave 0a (2026-05-04): "slaney" is now the only
        // supported value (was "area"); the rejected fixture is the legacy
        // "area" string so a stale manifest copy fails loudly.
        let toml = make_audio_toml(&[("filter_norm", r#""area""#)]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
        assert!(err.to_string().contains("filter_norm"));
    }

    #[test]
    fn test_audio_invalid_sample_rate_zero() {
        let toml = make_audio_toml(&[("sample_rate", "0")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
    }

    #[test]
    fn test_audio_invalid_hop_length_zero() {
        let toml = make_audio_toml(&[("hop_length", "0")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
    }

    #[test]
    fn test_audio_invalid_n_mels_zero() {
        let toml = make_audio_toml(&[("n_mels", "0")]);
        let dir = write_temp_file("manifest.toml", &toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(matches!(err, SparrowEngineError::InvalidManifest(_)));
    }

    // Regression (MN1): manifest parser must reject `layout = "nhwc"` with a
    // clear error pointing to the NCHW requirement + tf2onnx escape hatch.
    // ORT CUDA EP has SafeInt overflow bugs with NHWC Conv (issues #27912 /
    // #12288). See design/v4/consensus_design_revised.md.
    #[test]
    fn test_layout_nhwc_rejected_with_escape_hatch() {
        let toml = r#"
[model]
id = "nhwc-model"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nhwc"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        match err {
            SparrowEngineError::InvalidManifest(msg) => {
                assert!(msg.contains("NCHW"), "error must name NCHW: {msg}");
                assert!(
                    msg.contains("tf2onnx"),
                    "error must mention tf2onnx escape hatch: {msg}"
                );
            }
            other => panic!("expected InvalidManifest, got {other:?}"),
        }
    }

    #[test]
    fn test_layout_unknown_value_still_rejected() {
        let toml = r#"
[model]
id = "unknown-model"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "bogus"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        match err {
            SparrowEngineError::InvalidManifest(msg) => {
                assert!(msg.contains("Unknown layout"), "got: {msg}");
                assert!(
                    msg.contains("bogus"),
                    "error must echo the bad value: {msg}"
                );
            }
            other => panic!("expected InvalidManifest, got {other:?}"),
        }
    }

    // Regression (T1): Phase 3 added `version`, `description`, `onnx_sha256`,
    // `onnx_size_bytes` to `[model]` with `#[serde(default)]`. Verify
    // (1) roundtrip — fields populate when present,
    // (2) backward-compat — manifests without the fields still load (default None),
    // (3) partial — a subset of the new fields is accepted (not all-or-nothing).
    #[test]
    fn test_phase3_optional_fields_roundtrip() {
        let toml = r#"
[model]
id = "phase3-full"
format = "onnx"
file = "model.onnx"
version = "6.1.2"
description = "MegaDetector v6.1 (YOLO-V9)"
onnx_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
onnx_size_bytes = 104857600

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.version.as_deref(), Some("6.1.2"));
        assert_eq!(
            m.description.as_deref(),
            Some("MegaDetector v6.1 (YOLO-V9)")
        );
        assert_eq!(
            m.onnx_sha256.as_deref(),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert_eq!(m.onnx_size_bytes, Some(104857600));
    }

    #[test]
    fn test_phase3_optional_fields_backward_compat() {
        // No Phase 3 fields — must default to None, not error.
        let toml = r#"
[model]
id = "legacy-model"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert!(m.version.is_none());
        assert!(m.description.is_none());
        assert!(m.onnx_sha256.is_none());
        assert!(m.onnx_size_bytes.is_none());
    }

    #[test]
    fn test_phase3_optional_fields_partial() {
        // Only some of the new fields — must accept partial population.
        let toml = r#"
[model]
id = "partial-model"
format = "onnx"
file = "model.onnx"
version = "1.0.0"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.version.as_deref(), Some("1.0.0"));
        assert!(m.description.is_none());
        assert!(m.onnx_sha256.is_none());
        assert!(m.onnx_size_bytes.is_none());
    }

    // -- Phase 3.5 S3 (MT-9): subtype field tests --

    // Roundtrip: `subtype = "overhead"` parses to `ModelSubtype::Overhead`.
    #[test]
    fn test_subtype_overhead_roundtrip() {
        let toml = r#"
[model]
id = "herdnet"
format = "onnx"
file = "model.onnx"
subtype = "overhead"

[preprocessing]
method = "resize"
input_size = [512, 512]
layout = "nchw"
normalization = "imagenet"

[inference]
strategy = "tiled"
tile_size = [512, 512]
tile_overlap = 0

[postprocessing]
method = "heatmap_peaks"
peak_threshold = 0.2
adaptive = false
point_to_box_half_size = 10
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.subtype, ModelSubtype::Overhead);
    }

    // Explicit `subtype = "standard"` parses to Standard.
    #[test]
    fn test_subtype_standard_explicit() {
        let toml = r#"
[model]
id = "mdv6"
format = "onnx"
file = "model.onnx"
subtype = "standard"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.subtype, ModelSubtype::Standard);
    }

    // Backward compat: missing `subtype` field → Standard (no error).
    #[test]
    fn test_subtype_missing_defaults_to_standard() {
        let toml = r#"
[model]
id = "legacy"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(m.subtype, ModelSubtype::Standard);
    }

    // Unknown subtype value must be rejected with a helpful error.
    #[test]
    fn test_subtype_unknown_value_rejected() {
        let toml = r#"
[model]
id = "bogus"
format = "onnx"
file = "model.onnx"
subtype = "segmentation"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        match err {
            SparrowEngineError::InvalidManifest(msg) => {
                assert!(msg.contains("subtype"), "error must name subtype: {msg}");
                assert!(
                    msg.contains("segmentation"),
                    "error must echo the bad value: {msg}"
                );
                assert!(
                    msg.contains("overhead") || msg.contains("standard"),
                    "error must list accepted values: {msg}"
                );
            }
            other => panic!("expected InvalidManifest, got {other:?}"),
        }
    }

    // Canonical overhead manifests (sparrow-engine/models/herdnet.toml, owlt.toml) must
    // parse cleanly and carry `subtype = Overhead`. Guards against typo drift
    // between the canonical templates and the parser.
    #[test]
    fn test_canonical_overhead_manifests_load() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("models");
        for (file, id) in [
            ("herdnet.toml", "herdnet-general-2022"),
            ("owlt.toml", "owl-t"),
        ] {
            let path = manifest_dir.join(file);
            if !path.exists() {
                // Soft-skip when the repo layout differs (e.g., CI subset).
                // The file is canonical, not load-bearing for inference.
                continue;
            }
            let m = load_manifest(&path)
                .unwrap_or_else(|e| panic!("canonical manifest {file} failed to parse: {e:?}"));
            assert_eq!(
                m.subtype,
                ModelSubtype::Overhead,
                "{file} must declare subtype = overhead"
            );
            assert_eq!(m.id, id, "{file} id drift");
        }
    }

    // ----- Phase 3.8 precision (FP16) tests -----
    fn write_temp_manifest(toml: &str) -> tempfile::NamedTempFile {
        use std::io::Write;
        let mut f = tempfile::Builder::new().suffix(".toml").tempfile().unwrap();
        f.write_all(toml.as_bytes()).unwrap();
        f
    }

    #[test]
    fn test_precision_default_is_fp32() {
        let toml = r#"
[model]
id = "x"
format = "onnx"
file = "x.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.0

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let f = write_temp_manifest(toml);
        let m = load_manifest(f.path()).unwrap();
        assert_eq!(m.precision, Precision::Fp32);
        assert_eq!(m.model_file_fp16, None);
    }

    #[test]
    fn test_precision_fp16_with_file_fp16() {
        let toml = r#"
[model]
id = "x"
format = "onnx"
file = "x.onnx"
file_fp16 = "x_fp16.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.0

[inference]
strategy = "single"
precision = "fp16"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let f = write_temp_manifest(toml);
        let m = load_manifest(f.path()).unwrap();
        assert_eq!(m.precision, Precision::Fp16);
        assert_eq!(m.model_file_fp16.as_deref(), Some("x_fp16.onnx"));
    }

    #[test]
    fn test_precision_fp16_without_file_fp16_rejected() {
        let toml = r#"
[model]
id = "x"
format = "onnx"
file = "x.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.0

[inference]
strategy = "single"
precision = "fp16"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let f = write_temp_manifest(toml);
        let err = load_manifest(f.path()).unwrap_err();
        assert!(
            format!("{err}").contains("file_fp16"),
            "expected file_fp16-required error, got: {err:?}"
        );
    }

    #[test]
    fn test_precision_unknown_value_rejected() {
        let toml = r#"
[model]
id = "x"
format = "onnx"
file = "x.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.0

[inference]
strategy = "single"
precision = "bf16"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2
"#;
        let f = write_temp_manifest(toml);
        let err = load_manifest(f.path()).unwrap_err();
        assert!(
            format!("{err}").contains("Unknown precision"),
            "expected Unknown precision error, got: {err:?}"
        );
    }

    // -- Phase 4 W1: [provenance] round-trip ---------------------------------

    #[test]
    fn test_manifest_with_provenance_round_trips_all_fields() {
        let toml = r#"
[model]
id = "mdv6-r3"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"
pad_value = 0.447

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[provenance]
training_dataset_id    = "ds-2026-04-camera-trap-r1"
training_experiment_id = "exp-mdv6-fp16-r3"
training_repo_commit   = "9c4b6a3"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        let p = manifest
            .provenance
            .expect("manifest should preserve [provenance] section");
        assert_eq!(
            p.training_dataset_id.as_deref(),
            Some("ds-2026-04-camera-trap-r1")
        );
        assert_eq!(
            p.training_experiment_id.as_deref(),
            Some("exp-mdv6-fp16-r3")
        );
        assert_eq!(p.training_repo_commit.as_deref(), Some("9c4b6a3"));
    }

    // -- Phase 4 W4: [drift_reference] round-trip ---------------------------

    #[test]
    fn test_manifest_with_drift_reference_round_trips() {
        let toml = r#"
[model]
id = "mdv6"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[drift_reference.class_distribution]
animal  = 0.7
person  = 0.2
vehicle = 0.1
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        let r = manifest
            .drift_reference
            .expect("manifest should preserve [drift_reference] section");
        assert_eq!(r.class_distribution.get("animal"), Some(&0.7));
        assert_eq!(r.class_distribution.get("person"), Some(&0.2));
        assert_eq!(r.class_distribution.get("vehicle"), Some(&0.1));
        assert_eq!(r.class_distribution.len(), 3);
    }

    #[test]
    fn test_manifest_without_drift_reference_loads_with_none() {
        let toml = r#"
[model]
id = "mdv6"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(
            manifest.drift_reference, None,
            "missing [drift_reference] must produce None"
        );
    }

    #[test]
    fn test_manifest_without_provenance_loads_with_none() {
        // Manifests authored before Phase 4 (no [provenance] section) must
        // continue to load without error and surface `provenance = None`.
        let toml = r#"
[model]
id = "mdv6"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        assert_eq!(
            manifest.provenance, None,
            "missing [provenance] section must produce None, not a default-filled struct"
        );
    }

    // -- Phase 4 audit-fix R1 regression tests (T-5, T-6) -------------------

    /// T-5 — Empty `[provenance]` section (header present, no fields) must
    /// distinguish from a missing section: present-with-no-values surfaces
    /// `Some(ProvenanceRecord::default())` (all fields `None`), while a
    /// missing section surfaces `None`. Pins the round-trip semantics so a
    /// future serde refactor doesn't collapse the two cases.
    #[test]
    fn test_manifest_with_empty_provenance_section_loads_as_some_default() {
        let toml = r#"
[model]
id = "mdv6"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[provenance]
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        let p = manifest
            .provenance
            .expect("[provenance] header present must yield Some, not None");
        assert_eq!(p.training_dataset_id, None);
        assert_eq!(p.training_experiment_id, None);
        assert_eq!(p.training_repo_commit, None);
        // And the type's Default impl produces the same all-None struct.
        assert_eq!(p, ProvenanceRecord::default());
    }

    /// T-6 — Empty `[drift_reference.class_distribution]` table (parent
    /// section present, no entries) must yield `Some(DriftReference {
    /// empty BTreeMap })`, not `None`. Locks the same present-vs-absent
    /// semantics for the W4 wire format.
    #[test]
    fn test_manifest_with_empty_drift_reference_class_distribution_loads_as_some_empty() {
        // TOML: section header present but no key/value entries.
        let toml = r#"
[model]
id = "mdv6"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[drift_reference.class_distribution]
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let manifest = load_manifest(&dir.path().join("manifest.toml")).unwrap();
        let r = manifest
            .drift_reference
            .expect("[drift_reference.class_distribution] header present must yield Some");
        assert!(
            r.class_distribution.is_empty(),
            "empty inline table must yield empty BTreeMap, got {} entries",
            r.class_distribution.len()
        );
    }

    // -- Catalog metadata + extended provenance (model-zoo update, 2026-07) --

    /// Load a model manifest whose `[model]` section is augmented with the
    /// given extra lines (flat catalog-metadata keys). Returns the raw result
    /// so both success and error paths can be asserted.
    fn load_model_with_meta(extra_model_lines: &str) -> Result<ModelManifest> {
        let toml = format!(
            r#"
[model]
id = "m"
format = "onnx"
file = "model.onnx"
{extra_model_lines}

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.5

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"
"#
        );
        let dir = write_temp_file("manifest.toml", &toml);
        load_manifest(&dir.path().join("manifest.toml"))
    }

    /// Load a pipeline manifest whose `[pipeline]` section is augmented with the
    /// given extra lines (flat catalog-metadata keys).
    fn load_pipeline_with_meta(extra_pipeline_lines: &str) -> Result<PipelineManifest> {
        let toml = format!(
            r#"
[pipeline]
id = "p"
{extra_pipeline_lines}

[[pipeline.steps]]
role = "detector"
model = "d"
"#
        );
        let dir = write_temp_file("pipeline.toml", &toml);
        load_pipeline_manifest(&dir.path().join("pipeline.toml"))
    }

    #[test]
    fn catalog_metadata_full_model_round_trip() {
        let toml = r#"
[model]
id = "megadetector-v6"
format = "onnx"
file = "model.onnx"
display_name = "MegaDetector v6"
family = ["megadetector", "yolo"]
species_direct = false
detector_gate_class = "animal"
geo_scope = "regional"
geo_regions = ["north_america", "south_america"]
geo_locality = "Pacific Northwest"

[preprocessing]
method = "letterbox"
input_size = [1280, 1280]
layout = "nchw"
normalization = "unit"
pad_value = 0.447

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[provenance]
training_dataset_id = "ds-1"
training_experiment_id = "exp-1"
training_repo_commit = "abc123"
developer = "AI4G"
owner = "Conservation Org"
ai4g_relationship = "first_party"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let m = load_manifest(&dir.path().join("manifest.toml")).unwrap();

        let cm = &m.catalog_metadata;
        assert_eq!(cm.display_name.as_deref(), Some("MegaDetector v6"));
        assert_eq!(cm.family, vec!["megadetector", "yolo"]);
        assert_eq!(cm.species_direct, Some(false));
        assert_eq!(cm.detector_gate_class.as_deref(), Some("animal"));
        assert_eq!(cm.geo_scope, Some(GeoScope::Regional));
        assert_eq!(cm.geo_regions, vec!["north_america", "south_america"]);
        assert_eq!(cm.geo_locality.as_deref(), Some("Pacific Northwest"));

        let p = m.provenance.expect("provenance present");
        assert_eq!(p.training_dataset_id.as_deref(), Some("ds-1"));
        assert_eq!(p.training_experiment_id.as_deref(), Some("exp-1"));
        assert_eq!(p.training_repo_commit.as_deref(), Some("abc123"));
        assert_eq!(p.developer.as_deref(), Some("AI4G"));
        assert_eq!(p.owner.as_deref(), Some("Conservation Org"));
        assert_eq!(p.ai4g_relationship, Some(Ai4gRelationship::FirstParty));
    }

    #[test]
    fn catalog_metadata_full_pipeline_round_trip() {
        let toml = r#"
[pipeline]
id = "megadet-deepfaune"
display_name = "MegaDetector + DeepFaune"
family = ["wildlife"]
species_direct = true
geo_scope = "global"

[[pipeline.steps]]
role = "detector"
model = "megadetector-v6-yolov9c"

[[pipeline.steps]]
role = "classifier"
model = "deepfaune-v1"

[provenance]
developer = "AI4G"
owner = "AI4G"
ai4g_relationship = "third_party"
"#;
        let dir = write_temp_file("pipeline.toml", toml);
        let pl = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap();

        let cm = &pl.catalog_metadata;
        assert_eq!(cm.display_name.as_deref(), Some("MegaDetector + DeepFaune"));
        assert_eq!(cm.family, vec!["wildlife"]);
        assert_eq!(cm.species_direct, Some(true));
        assert_eq!(cm.detector_gate_class, None);
        assert_eq!(cm.geo_scope, Some(GeoScope::Global));
        assert!(cm.geo_regions.is_empty());
        assert_eq!(cm.geo_locality, None);

        let p = pl.provenance.expect("provenance present");
        assert_eq!(p.developer.as_deref(), Some("AI4G"));
        assert_eq!(p.owner.as_deref(), Some("AI4G"));
        assert_eq!(p.ai4g_relationship, Some(Ai4gRelationship::ThirdParty));
        // Training pointer fields absent ⇒ None, no interference with the
        // additive attribution fields.
        assert_eq!(p.training_dataset_id, None);
    }

    #[test]
    fn catalog_metadata_absent_defaults_model() {
        // A manifest with none of the new keys loads with an all-empty
        // CatalogMetadata and no provenance (backward compatibility).
        let m = load_model_with_meta("").unwrap();
        assert_eq!(m.catalog_metadata, CatalogMetadata::default());
        assert_eq!(m.provenance, None);
    }

    #[test]
    fn catalog_metadata_absent_defaults_pipeline() {
        let pl = load_pipeline_with_meta("").unwrap();
        assert_eq!(pl.catalog_metadata, CatalogMetadata::default());
        assert_eq!(pl.provenance, None);
    }

    #[test]
    fn catalog_metadata_unknown_geo_scope_errors_model() {
        let err = load_model_with_meta("geo_scope = \"continental\"").unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidManifest(ref s) if s.contains("geo_scope")),
            "expected contextual InvalidManifest, got {err:?}"
        );
    }

    #[test]
    fn catalog_metadata_unknown_ai4g_relationship_errors_model() {
        let toml = r#"
[model]
id = "m"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.5

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[provenance]
ai4g_relationship = "partner"
"#;
        let dir = write_temp_file("manifest.toml", toml);
        let err = load_manifest(&dir.path().join("manifest.toml")).unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidManifest(ref s) if s.contains("ai4g_relationship")),
            "expected contextual InvalidManifest, got {err:?}"
        );
    }

    #[test]
    fn catalog_metadata_unknown_geo_scope_errors_pipeline() {
        let err = load_pipeline_with_meta("geo_scope = \"continental\"").unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidPipeline(ref s) if s.contains("geo_scope")),
            "expected contextual InvalidPipeline, got {err:?}"
        );
    }

    #[test]
    fn catalog_metadata_unknown_ai4g_relationship_errors_pipeline() {
        let toml = r#"
[pipeline]
id = "p"

[[pipeline.steps]]
role = "detector"
model = "d"

[provenance]
ai4g_relationship = "partner"
"#;
        let dir = write_temp_file("pipeline.toml", toml);
        let err = load_pipeline_manifest(&dir.path().join("pipeline.toml")).unwrap_err();
        assert!(
            matches!(err, SparrowEngineError::InvalidPipeline(ref s) if s.contains("ai4g_relationship")),
            "expected contextual InvalidPipeline, got {err:?}"
        );
    }

    #[test]
    fn catalog_metadata_blank_and_uniqueness_rules() {
        // Blank display name.
        assert!(load_model_with_meta("display_name = \"   \"").is_err());
        // Empty family value.
        assert!(load_model_with_meta("family = [\"yolo\", \"\"]").is_err());
        // Duplicate family value.
        assert!(load_model_with_meta("family = [\"yolo\", \"yolo\"]").is_err());
        // Blank detector gate label (also missing species_direct=false, but the
        // non-blank rule fires regardless).
        assert!(
            load_model_with_meta("species_direct = false\ndetector_gate_class = \"  \"").is_err()
        );
    }

    #[test]
    fn catalog_metadata_geo_region_slug_rules() {
        let base = "geo_scope = \"regional\"\n";
        // Uppercase is rejected.
        assert!(load_model_with_meta(&format!("{base}geo_regions = [\"North_America\"]")).is_err());
        // Hyphen is rejected (snake_case only).
        assert!(load_model_with_meta(&format!("{base}geo_regions = [\"north-america\"]")).is_err());
        // Leading digit is rejected (must start with [a-z]).
        assert!(load_model_with_meta(&format!("{base}geo_regions = [\"1region\"]")).is_err());
        // Duplicate regions rejected.
        assert!(load_model_with_meta(&format!("{base}geo_regions = [\"a\", \"a\"]")).is_err());
        // Valid lowercase snake_case slug with digits accepted.
        let m =
            load_model_with_meta(&format!("{base}geo_regions = [\"region_1\", \"na\"]")).unwrap();
        assert_eq!(m.catalog_metadata.geo_regions, vec!["region_1", "na"]);
    }

    #[test]
    fn catalog_metadata_geo_scope_coherence() {
        // regional requires >= 1 region.
        assert!(load_model_with_meta("geo_scope = \"regional\"").is_err());
        // global forbids regions.
        assert!(load_model_with_meta("geo_scope = \"global\"\ngeo_regions = [\"na\"]").is_err());
        // foundational forbids regions.
        assert!(
            load_model_with_meta("geo_scope = \"foundational\"\ngeo_regions = [\"na\"]").is_err()
        );
        // regions without a scope is invalid.
        assert!(load_model_with_meta("geo_regions = [\"na\"]").is_err());
        // locality without a scope is invalid.
        assert!(load_model_with_meta("geo_locality = \"PNW\"").is_err());
        // locality with global is invalid (only regional).
        assert!(load_model_with_meta("geo_scope = \"global\"\ngeo_locality = \"PNW\"").is_err());

        // regional + regions (no locality) is valid.
        let m = load_model_with_meta("geo_scope = \"regional\"\ngeo_regions = [\"na\"]").unwrap();
        assert_eq!(m.catalog_metadata.geo_scope, Some(GeoScope::Regional));
        assert_eq!(m.catalog_metadata.geo_locality, None);
        // global (no regions) is valid.
        assert!(load_model_with_meta("geo_scope = \"global\"").is_ok());
        // foundational (no regions) is valid.
        assert!(load_model_with_meta("geo_scope = \"foundational\"").is_ok());
    }

    #[test]
    fn catalog_metadata_species_gate_coherence() {
        // species_direct = false requires a gate class.
        assert!(load_model_with_meta("species_direct = false").is_err());
        // species_direct = true forbids a gate class.
        assert!(
            load_model_with_meta("species_direct = true\ndetector_gate_class = \"animal\"")
                .is_err()
        );
        // gate class without species_direct = false is invalid.
        assert!(load_model_with_meta("detector_gate_class = \"animal\"").is_err());

        // species_direct = false + gate is valid.
        let m = load_model_with_meta(
            "species_direct = false\ndetector_gate_class = \"animal\"\n\
                geo_scope = \"foundational\"",
        )
        .unwrap();
        assert_eq!(m.catalog_metadata.species_direct, Some(false));
        assert_eq!(
            m.catalog_metadata.detector_gate_class.as_deref(),
            Some("animal")
        );
        // species_direct = true (no gate) is valid.
        assert!(load_model_with_meta("species_direct = true").is_ok());
    }

    #[test]
    fn catalog_metadata_provenance_developer_owner_nonblank() {
        // Blank developer is rejected.
        let toml_blank = r#"
[model]
id = "m"
format = "onnx"
file = "model.onnx"

[preprocessing]
method = "letterbox"
input_size = [640, 640]
layout = "nchw"
normalization = "unit"
pad_value = 0.5

[inference]
strategy = "single"

[postprocessing]
method = "yolo_e2e"
confidence_threshold = 0.2

[labels]
file = "labels.txt"
format = "one_per_line"

[provenance]
developer = "   "
"#;
        let dir = write_temp_file("manifest.toml", toml_blank);
        assert!(load_manifest(&dir.path().join("manifest.toml")).is_err());
    }
}
