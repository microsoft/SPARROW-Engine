//! PyO3 bindings for sparrow_engine (CPU or GPU pipeline) — `_sparrow_engine_core` native module.
//!
//! Phase 3.8 Phase C Wave 4a: two wheels, both importing as Python
//! `sparrow_engine`:
//!
//! - `sparrow-engine` PyPI distribution (CPU wheel): pulls in `sparrow-engine-cpu` via
//!   `--features cpu`; runtime depends on `onnxruntime` pip package.
//! - `sparrow-engine-gpu` PyPI distribution (GPU wheel): pulls in `sparrow-engine-gpu`
//!   via `--features gpu`; runtime depends on `onnxruntime-gpu`.
//!
//! Both expose the same Python API surface; the dispatch happens at
//! Cargo feature gate time (see `engine_dispatch.rs`).
//!
//! Two-layer design:
//! - This Rust module exposes `PyEngine` + frozen result types to Python
//! - `python/sparrow_engine/__init__.py` adds input normalization and global singleton

#![allow(unexpected_cfgs)]

// Phase 3.8 Phase C Wave 4a: feature mutex enforcement. Mirrors the
// `sparrow-engine-server` and `sparrow-engine-cli` consumer crates so cargo flag
// misuse fails-loud at compile time rather than producing a wheel
// with two `sparrow_engine` candidates linked.
#[cfg(all(feature = "cpu", feature = "gpu"))]
compile_error!("sparrow-engine-python: features `cpu` and `gpu` are mutually exclusive");
#[cfg(not(any(feature = "cpu", feature = "gpu")))]
compile_error!("sparrow-engine-python: one of `cpu` or `gpu` must be enabled (default = cpu)");

mod engine_dispatch;

// Phase 3.8 Phase C audit-fix R1 I-4: alias the dispatch shim as `sparrow_engine`
// so every `sparrow_engine::*` reference in this file routes through the shim
// (which `pub use ::sparrow_engine::*;` re-exports the feature-active
// engine crate's surface). Without this alias, `sparrow_engine::*` paths resolve
// via the cargo extern-crate prelude directly to `sparrow_engine` and
// the shim is decorative; with it, the shim is the single dispatch point
// (matching the `sparrow-engine-cli` Wave 3 pattern in
// `sparrow-engine-cli/src/main.rs`).
use crate::engine_dispatch as sparrow_engine;

use std::io::Cursor;
use std::path::{Path, PathBuf};

use numpy::{PyArray1, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
// PyO3 0.29 removed the crate-root `PyObject` alias (dropped from the prelude
// in 0.26, deleted outright by 0.29; part of the RUSTSEC-2026-0176/-0177 bump
// 0.25 -> 0.29). It was always exactly `Py<PyAny>`, so re-declare it locally to
// keep every existing usage unchanged. `Py` and `PyAny` come from the prelude.
type PyObject = Py<PyAny>;

// Phase 3.8 Phase C Wave 4a: route Engine + opts types through the
// per-flavor dispatch shim. The `sparrow_engine` alias is set up at line 38 above
// so `sparrow_engine::SparrowEngineError`, `sparrow_engine::detect::detect`, etc. throughout this
// file route through the shim.
use crate::engine_dispatch::{
    AudioDetectOpts, AudioEventOpts, AudioInput, ClassifyOpts, DetectOpts, Device, Engine,
    EngineConfig, ImageInput, ModelInfo as NativeModelInfo, ModelType, PixelFormat,
};

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

pyo3::create_exception!(
    _sparrow_engine_core,
    SparrowEngineError,
    pyo3::exceptions::PyException
);
pyo3::create_exception!(
    _sparrow_engine_core,
    TrtUnsupportedHardware,
    SparrowEngineError
);
pyo3::create_exception!(
    _sparrow_engine_core,
    EmbedPartialFailureError,
    SparrowEngineError
);
pyo3::create_exception!(
    _sparrow_engine_core,
    EmbedAllFailedError,
    SparrowEngineError
);

fn to_pyerr(e: sparrow_engine::SparrowEngineError) -> PyErr {
    match e {
        sparrow_engine::SparrowEngineError::TrtWarmupRejected(rejection) => {
            let msg = format!(
                "TensorRT warm-up rejected ({}): {rejection}",
                rejection.reason()
            );
            match rejection {
                sparrow_engine::TrtWarmupRejection::HardwareUnsupportedSm(_)
                | sparrow_engine::TrtWarmupRejection::TrtRuntimeMissing(_)
                | sparrow_engine::TrtWarmupRejection::CpuBuild => {
                    TrtUnsupportedHardware::new_err(msg)
                }
                sparrow_engine::TrtWarmupRejection::NotEligible(_)
                | sparrow_engine::TrtWarmupRejection::Disabled => {
                    // The request is invalid for this model/configuration rather than
                    // a Python runtime failure or missing hardware dependency.
                    pyo3::exceptions::PyValueError::new_err(msg)
                }
            }
        }
        other => SparrowEngineError::new_err(format!("{other}")),
    }
}

fn trt_state_view_to_dict(
    py: Python<'_>,
    view: sparrow_engine::TrtStateView,
) -> PyResult<PyObject> {
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("state", view.state.as_token())?;
    dict.set_item("detail", view.detail)?;
    Ok(dict.into())
}

fn require_trt_ready(view: sparrow_engine::TrtStateView) -> PyResult<()> {
    if view.state == sparrow_engine::TrtState::TrtReady {
        return Ok(());
    }
    Err(SparrowEngineError::new_err(format!(
        "TensorRT warm-up did not become ready ({}): {}",
        view.state.as_token(),
        view.detail
            .as_deref()
            .unwrap_or("warm-up returned no terminal detail")
    )))
}

fn warmup_outcome_to_dict(
    py: Python<'_>,
    outcome: sparrow_engine::WarmupOutcome,
) -> PyResult<PyObject> {
    let dict = pyo3::types::PyDict::new(py);
    let outcome = match outcome {
        sparrow_engine::WarmupOutcome::Started => "started",
        sparrow_engine::WarmupOutcome::AlreadyReady => "already_ready",
    };
    dict.set_item("outcome", outcome)?;
    Ok(dict.into())
}

fn validate_pipeline_ids(
    engine: &Engine,
    detector_id: &str,
    classifier_id: &str,
) -> Result<(), sparrow_engine::SparrowEngineError> {
    validate_pipeline_ids_from_available(
        &engine.list_available_models(),
        detector_id,
        classifier_id,
    )
}

fn validate_pipeline_ids_from_available(
    available: &[NativeModelInfo],
    detector_id: &str,
    classifier_id: &str,
) -> Result<(), sparrow_engine::SparrowEngineError> {
    let detector_type = available
        .iter()
        .find(|m| m.id == detector_id)
        .map(|m| m.model_type);
    let classifier_type = available
        .iter()
        .find(|m| m.id == classifier_id)
        .map(|m| m.model_type);

    match (detector_type, classifier_type) {
        (Some(detector), Some(classifier)) => {
            sparrow_engine::pipeline_compat::validate_pipeline_compat(
                Some(detector),
                Some(classifier),
            )
        }
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Result types — frozen (immutable) PyO3 classes
// ---------------------------------------------------------------------------

/// Axis-aligned bounding box in normalized [0,1] coordinates.
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct BBox {
    #[pyo3(get)]
    pub x_min: f32,
    #[pyo3(get)]
    pub y_min: f32,
    #[pyo3(get)]
    pub x_max: f32,
    #[pyo3(get)]
    pub y_max: f32,
}

#[pymethods]
impl BBox {
    /// Convert normalized [0,1] bbox to pixel coordinates.
    fn to_pixels(&self, width: u32, height: u32) -> (i64, i64, i64, i64) {
        (
            (self.x_min * width as f32).round() as i64,
            (self.y_min * height as f32).round() as i64,
            (self.x_max * width as f32).round() as i64,
            (self.y_max * height as f32).round() as i64,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "BBox(x_min={:.4}, y_min={:.4}, x_max={:.4}, y_max={:.4})",
            self.x_min, self.y_min, self.x_max, self.y_max
        )
    }
}

/// A single detection (bbox + label + confidence).
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct Detection {
    #[pyo3(get)]
    pub label: String,
    #[pyo3(get)]
    pub label_id: u32,
    #[pyo3(get)]
    pub confidence: f32,
    #[pyo3(get)]
    pub bbox: BBox,
}

#[pymethods]
impl Detection {
    fn __repr__(&self) -> String {
        format!(
            "Detection(label='{}', confidence={:.4}, bbox={})",
            self.label,
            self.confidence,
            self.bbox.__repr__()
        )
    }
}

/// Full detection output for a single image.
#[pyclass(frozen, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct DetectResult {
    /// Source file this result belongs to (as passed to the engine).
    #[pyo3(get)]
    pub path: String,
    model_type: ModelType,
    #[pyo3(get)]
    pub model_id: String,
    #[pyo3(get)]
    pub image_size: (u32, u32),
    #[pyo3(get)]
    pub processing_time_ms: f32,
    #[pyo3(get)]
    pub detections: Vec<Detection>,
}

#[pymethods]
impl DetectResult {
    /// Return a copy of this result with `path` replaced (e.g. a video frame label).
    fn with_path(&self, path: String) -> Self {
        Self {
            path,
            ..self.clone()
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectResult(path='{}', model_id='{}', image_size={:?}, detections={})",
            self.path,
            self.model_id,
            self.image_size,
            self.detections.len()
        )
    }

    fn __len__(&self) -> usize {
        self.detections.len()
    }
}

/// A single classification prediction.
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct Classification {
    #[pyo3(get)]
    pub label: String,
    #[pyo3(get)]
    pub label_id: u32,
    #[pyo3(get)]
    pub confidence: f32,
}

#[pymethods]
impl Classification {
    fn __repr__(&self) -> String {
        format!(
            "Classification(label='{}', confidence={:.4})",
            self.label, self.confidence
        )
    }
}

/// Full classification output for a single image.
#[pyclass(frozen, module = "sparrow_engine._sparrow_engine_core")]
pub struct ClassifyResult {
    /// Source file this result belongs to (as passed to the engine).
    #[pyo3(get)]
    pub path: String,
    #[pyo3(get)]
    pub model_id: String,
    #[pyo3(get)]
    pub image_size: (u32, u32),
    #[pyo3(get)]
    pub processing_time_ms: f32,
    #[pyo3(get)]
    pub classifications: Vec<Classification>,
}

#[pymethods]
impl ClassifyResult {
    fn __repr__(&self) -> String {
        format!(
            "ClassifyResult(path='{}', model_id='{}', image_size={:?}, classifications={})",
            self.path,
            self.model_id,
            self.image_size,
            self.classifications.len()
        )
    }

    fn __len__(&self) -> usize {
        self.classifications.len()
    }

    /// First classification (highest confidence) or None when empty.
    /// Ergonomic accessor so callers can write `c.top1.label` instead of
    /// `c.classifications[0].label`. Added per Phase D B-11.
    #[getter]
    fn top1(&self) -> Option<Classification> {
        self.classifications.first().cloned()
    }
}

/// Full image-embedding output for a single image.
#[pyclass(frozen, module = "sparrow_engine._sparrow_engine_core")]
pub struct EmbedResult {
    #[pyo3(get)]
    pub vector: Py<PyArray1<f32>>,
    #[pyo3(get)]
    pub dim: usize,
    #[pyo3(get)]
    pub normalized: bool,
    #[pyo3(get)]
    pub metric: String,
    #[pyo3(get)]
    pub model_id: String,
    #[pyo3(get)]
    pub embedding_version: String,
    #[pyo3(get)]
    pub model_hash: String,
    #[pyo3(get)]
    pub embed_schema_version: String,
    #[pyo3(get)]
    pub image_width: u32,
    #[pyo3(get)]
    pub image_height: u32,
    #[pyo3(get)]
    pub processing_time_ms: f32,
}

#[pymethods]
impl EmbedResult {
    fn __repr__(&self) -> String {
        format!(
            "EmbedResult(model_id='{}', dim={}, normalized={}, metric='{}')",
            self.model_id, self.dim, self.normalized, self.metric
        )
    }

    fn __len__(&self) -> usize {
        self.dim
    }
}

/// A detection with an optional classification (from pipeline).
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct PipelineCropRegion {
    #[pyo3(get)]
    pub bbox: BBox,
    #[pyo3(get)]
    pub width_px: u32,
    #[pyo3(get)]
    pub height_px: u32,
    #[pyo3(get)]
    pub coordinate_source: String,
}

#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct PipelineFailure {
    #[pyo3(get)]
    pub stage: String,
    #[pyo3(get)]
    pub code: String,
    #[pyo3(get)]
    pub model_id: Option<String>,
    #[pyo3(get)]
    pub message: String,
}

#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct PipelineStageProvenance {
    #[pyo3(get)]
    pub model_id: String,
    #[pyo3(get)]
    pub model_version: Option<String>,
    #[pyo3(get)]
    pub model_hash: Option<String>,
}

#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct PipelineProvenance {
    #[pyo3(get)]
    pub detector: PipelineStageProvenance,
    #[pyo3(get)]
    pub classifier: Option<PipelineStageProvenance>,
}

/// A detection with an optional classification (from pipeline).
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct PipelineDetection {
    #[pyo3(get)]
    pub detection: Detection,
    #[pyo3(get)]
    pub classification: Option<Classification>,
    #[pyo3(get)]
    pub crop: Option<PipelineCropRegion>,
    #[pyo3(get)]
    pub failure: Option<PipelineFailure>,
}

#[pymethods]
impl PipelineDetection {
    fn __repr__(&self) -> String {
        match &self.classification {
            Some(c) => format!(
                "PipelineDetection(det='{}' {:.4}, cls='{}' {:.4})",
                self.detection.label, self.detection.confidence, c.label, c.confidence
            ),
            None => format!(
                "PipelineDetection(det='{}' {:.4}, cls=None)",
                self.detection.label, self.detection.confidence
            ),
        }
    }
}

/// Full pipeline output for a single image.
#[pyclass(frozen, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct PipelineResult {
    /// Source file this result belongs to (as passed to the engine).
    #[pyo3(get)]
    pub path: String,
    #[pyo3(get)]
    pub pipeline_id: String,
    #[pyo3(get)]
    pub image_size: (u32, u32),
    #[pyo3(get)]
    pub processing_time_ms: f32,
    #[pyo3(get)]
    pub detections: Vec<PipelineDetection>,
    #[pyo3(get)]
    pub stage_provenance: PipelineProvenance,
    model_type: ModelType,
}

#[pymethods]
impl PipelineResult {
    /// Return a copy of this result with `path` replaced (e.g. a video frame label).
    fn with_path(&self, path: String) -> Self {
        Self {
            path,
            ..self.clone()
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "PipelineResult(path='{}', pipeline_id='{}', image_size={:?}, detections={})",
            self.path,
            self.pipeline_id,
            self.image_size,
            self.detections.len()
        )
    }

    fn __len__(&self) -> usize {
        self.detections.len()
    }
}

/// A single class entry within an AudioSegment's top-K classification output.
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct AudioClass {
    #[pyo3(get)]
    pub class_idx: u32,
    #[pyo3(get)]
    pub label: Option<String>,
    #[pyo3(get)]
    pub probability: f32,
}

#[pymethods]
impl AudioClass {
    fn __repr__(&self) -> String {
        match &self.label {
            Some(label) => format!(
                "AudioClass(idx={}, label='{}', p={:.4})",
                self.class_idx, label, self.probability
            ),
            None => format!(
                "AudioClass(idx={}, label=None, p={:.4})",
                self.class_idx, self.probability
            ),
        }
    }
}

/// A single detected audio segment.
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct AudioSegment {
    #[pyo3(get)]
    pub start_time_s: f32,
    #[pyo3(get)]
    pub end_time_s: f32,
    #[pyo3(get)]
    pub confidence: f32,
    #[pyo3(get)]
    pub classes: Vec<AudioClass>,
}

#[pymethods]
impl AudioSegment {
    fn __repr__(&self) -> String {
        format!(
            "AudioSegment(start={:.2}s, end={:.2}s, confidence={:.4})",
            self.start_time_s, self.end_time_s, self.confidence
        )
    }
}

/// Full audio detection output for a single audio file.
#[pyclass(frozen, module = "sparrow_engine._sparrow_engine_core")]
pub struct AudioResult {
    /// Source file this result belongs to (as passed to the engine).
    #[pyo3(get)]
    pub path: String,
    #[pyo3(get)]
    pub model_id: String,
    #[pyo3(get)]
    pub duration_s: f32,
    #[pyo3(get)]
    pub sample_rate: u32,
    #[pyo3(get)]
    pub window_s: f32,
    #[pyo3(get)]
    pub stride_s: f32,
    #[pyo3(get)]
    pub processing_time_ms: f32,
    #[pyo3(get)]
    pub segments: Vec<AudioSegment>,
}

#[pymethods]
impl AudioResult {
    fn __repr__(&self) -> String {
        format!(
            "AudioResult(model_id='{}', duration={:.2}s, stride={:.3}s, segments={})",
            self.model_id,
            self.duration_s,
            self.stride_s,
            self.segments.len()
        )
    }

    fn __len__(&self) -> usize {
        self.segments.len()
    }
}

#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct AudioEvent {
    #[pyo3(get)]
    pub start_time_s: f32,
    #[pyo3(get)]
    pub end_time_s: f32,
    #[pyo3(get)]
    pub low_freq_hz: f32,
    #[pyo3(get)]
    pub high_freq_hz: f32,
    #[pyo3(get)]
    pub peak_time_s: f32,
    #[pyo3(get)]
    pub peak_freq_hz: f32,
    #[pyo3(get)]
    pub confidence: f32,
    #[pyo3(get)]
    pub classes: Vec<AudioClass>,
}

#[pymethods]
impl AudioEvent {
    fn __repr__(&self) -> String {
        format!(
            "AudioEvent(start={:.4}s, end={:.4}s, low={:.1}Hz, high={:.1}Hz, confidence={:.4})",
            self.start_time_s,
            self.end_time_s,
            self.low_freq_hz,
            self.high_freq_hz,
            self.confidence
        )
    }
}

#[pyclass(frozen, module = "sparrow_engine._sparrow_engine_core")]
pub struct AudioEventResult {
    /// Source file this result belongs to (as passed to the engine).
    #[pyo3(get)]
    pub path: String,
    #[pyo3(get)]
    pub model_id: String,
    #[pyo3(get)]
    pub duration_s: f32,
    #[pyo3(get)]
    pub analyzed_duration_s: f32,
    #[pyo3(get)]
    pub sample_rate: u32,
    #[pyo3(get)]
    pub clip_duration_s: f32,
    #[pyo3(get)]
    pub clip_stride_s: f32,
    #[pyo3(get)]
    pub processing_time_ms: f32,
    #[pyo3(get)]
    pub events: Vec<AudioEvent>,
}

#[pymethods]
impl AudioEventResult {
    fn __repr__(&self) -> String {
        format!(
            "AudioEventResult(model_id='{}', duration={:.2}s, analyzed={:.2}s, events={})",
            self.model_id,
            self.duration_s,
            self.analyzed_duration_s,
            self.events.len()
        )
    }

    fn __len__(&self) -> usize {
        self.events.len()
    }
}

/// Model metadata (id, type, default status).
#[pyclass(frozen, from_py_object, module = "sparrow_engine._sparrow_engine_core")]
#[derive(Clone)]
pub struct ModelInfo {
    #[pyo3(get)]
    pub id: String,
    #[pyo3(get)]
    pub model_type: String,
    /// Manifest [model].subtype hint ("standard" | "overhead"). Phase D B-10:
    /// surfaces the `[model].subtype = "overhead"` distinction (HerdNet, OWL-T)
    /// that was folded into ModelType::OverheadDetector at the native layer.
    /// Derived from `model_type` since native sparrow_engine::ModelInfo does
    /// not carry subtype directly; widening the native struct is deferred to
    /// Phase E/F (see Phase D reviewer cross-scope finding 1).
    #[pyo3(get)]
    pub subtype: String,
    #[pyo3(get)]
    pub default: bool,
    #[pyo3(get)]
    pub version: Option<String>,
    #[pyo3(get)]
    pub description: Option<String>,
    #[pyo3(get)]
    pub onnx_sha256: Option<String>,
    #[pyo3(get)]
    pub onnx_size_bytes: Option<u64>,
    #[pyo3(get)]
    pub embedding_version: Option<String>,
    #[pyo3(get)]
    pub embedding_dim: Option<usize>,
    #[pyo3(get)]
    pub normalized: Option<bool>,
    #[pyo3(get)]
    pub metric: Option<String>,
}

#[pymethods]
impl ModelInfo {
    fn __repr__(&self) -> String {
        format!(
            "ModelInfo(id='{}', model_type='{}', subtype='{}', default={})",
            self.id, self.model_type, self.subtype, self.default
        )
    }
}

// ---------------------------------------------------------------------------
// Type conversions: sparrow_engine native → PyO3
// ---------------------------------------------------------------------------

fn convert_bbox(b: &sparrow_engine::BBox) -> BBox {
    BBox {
        x_min: b.x_min,
        y_min: b.y_min,
        x_max: b.x_max,
        y_max: b.y_max,
    }
}

fn convert_detection(d: &sparrow_engine::Detection) -> Detection {
    Detection {
        label: d.label.clone(),
        label_id: d.label_id,
        confidence: d.confidence,
        bbox: convert_bbox(&d.bbox),
    }
}

fn convert_classification(c: &sparrow_engine::Classification) -> Classification {
    Classification {
        label: c.label.clone(),
        label_id: c.label_id,
        confidence: c.confidence,
    }
}

fn convert_pipeline_crop(crop: &sparrow_engine::PipelineCropRegion) -> PipelineCropRegion {
    PipelineCropRegion {
        bbox: convert_bbox(&crop.bbox),
        width_px: crop.width_px,
        height_px: crop.height_px,
        coordinate_source: crop.coordinate_source.as_str().to_string(),
    }
}

fn convert_pipeline_failure(failure: &sparrow_engine::PipelineFailure) -> PipelineFailure {
    PipelineFailure {
        stage: failure.stage.as_str().to_string(),
        code: failure.kind.as_str().to_string(),
        model_id: failure.model_id.clone(),
        message: failure.message.clone(),
    }
}

fn convert_pipeline_stage(
    stage: &sparrow_engine::PipelineStageProvenance,
) -> PipelineStageProvenance {
    PipelineStageProvenance {
        model_id: stage.model_id.clone(),
        model_version: stage.model_version.clone(),
        model_hash: stage.model_hash.clone(),
    }
}

fn convert_pipeline_provenance(
    provenance: &sparrow_engine::PipelineProvenance,
) -> PipelineProvenance {
    PipelineProvenance {
        detector: convert_pipeline_stage(&provenance.detector),
        classifier: provenance.classifier.as_ref().map(convert_pipeline_stage),
    }
}

fn convert_audio_class(c: &sparrow_engine::AudioClass) -> AudioClass {
    AudioClass {
        class_idx: c.class_idx,
        label: c.label.clone(),
        probability: c.probability,
    }
}

fn convert_audio_segment(s: &sparrow_engine::AudioSegment) -> AudioSegment {
    AudioSegment {
        start_time_s: s.start_time_s,
        end_time_s: s.end_time_s,
        confidence: s.confidence,
        classes: s.classes.iter().map(convert_audio_class).collect(),
    }
}

fn convert_audio_event(event: &sparrow_engine::AudioEvent) -> AudioEvent {
    AudioEvent {
        start_time_s: event.start_time_s,
        end_time_s: event.end_time_s,
        low_freq_hz: event.low_freq_hz,
        high_freq_hz: event.high_freq_hz,
        peak_time_s: event.peak_time_s,
        peak_freq_hz: event.peak_freq_hz,
        confidence: event.confidence,
        classes: event.classes.iter().map(convert_audio_class).collect(),
    }
}

fn convert_model_type(mt: ModelType) -> &'static str {
    match mt {
        ModelType::Detector => "detector",
        ModelType::OverheadDetector => "overhead_detector",
        ModelType::Classifier => "classifier",
        ModelType::AudioDetector => "audio_detector",
        ModelType::AudioClassifier => "audio_classifier",
        ModelType::AudioEventDetector => "audio_event_detector",
        ModelType::ImageEncoder => "image_encoder",
    }
}

fn convert_model_info(m: &sparrow_engine::ModelInfo) -> ModelInfo {
    // Phase D B-10: derive subtype string from model_type. Native
    // sparrow_engine::ModelInfo does not carry the manifest subtype directly;
    // only ModelType::OverheadDetector encodes `[model].subtype = "overhead"`
    // (per `derive_model_type` in sparrow-engine-types). This mapping is
    // lossless given the current ModelSubtype = {Standard, Overhead} enum.
    // Widening the native struct is deferred (cross-scope finding 1).
    let subtype = match m.model_type {
        ModelType::OverheadDetector => "overhead",
        _ => "standard",
    }
    .to_owned();
    ModelInfo {
        id: m.id.clone(),
        model_type: convert_model_type(m.model_type).to_owned(),
        subtype,
        default: m.default,
        version: m.version.clone(),
        description: m.description.clone(),
        onnx_sha256: m.onnx_sha256.clone(),
        onnx_size_bytes: m.onnx_size_bytes,
        embedding_version: m.embedding_version.clone(),
        embedding_dim: m.embedding_dim,
        normalized: m.normalized,
        metric: m.embedding_metric.map(|metric| metric.as_str().to_string()),
    }
}

fn py_embed_result(py: Python<'_>, r: sparrow_engine::EmbedResult) -> EmbedResult {
    let vector = PyArray1::from_vec(py, r.embedding).unbind();
    EmbedResult {
        vector,
        dim: r.dim,
        normalized: r.normalized,
        metric: r.metric.as_str().to_string(),
        model_id: r.model_id,
        embedding_version: r.embedding_version,
        model_hash: r.model_hash,
        embed_schema_version: "1.0".to_string(),
        image_width: r.image_width,
        image_height: r.image_height,
        processing_time_ms: r.processing_time_ms,
    }
}

// ---------------------------------------------------------------------------
// Reverse conversions: PyO3 → sparrow_engine native (for viz/export)
// ---------------------------------------------------------------------------

fn pydetection_to_native(d: &Detection) -> sparrow_engine::Detection {
    sparrow_engine::Detection::new(
        sparrow_engine::BBox {
            x_min: d.bbox.x_min,
            y_min: d.bbox.y_min,
            x_max: d.bbox.x_max,
            y_max: d.bbox.y_max,
        },
        d.label.clone(),
        d.label_id,
        d.confidence,
    )
}

fn pyclassification_to_native(c: &Classification) -> sparrow_engine::Classification {
    sparrow_engine::Classification {
        label: c.label.clone(),
        label_id: c.label_id,
        confidence: c.confidence,
    }
}

fn pyaudio_class_to_native(c: &AudioClass) -> sparrow_engine::AudioClass {
    sparrow_engine::AudioClass {
        class_idx: c.class_idx,
        label: c.label.clone(),
        probability: c.probability,
    }
}

fn pyaudio_segment_to_native(s: &AudioSegment) -> sparrow_engine::AudioSegment {
    sparrow_engine::AudioSegment {
        start_time_s: s.start_time_s,
        end_time_s: s.end_time_s,
        confidence: s.confidence,
        classes: s.classes.iter().map(pyaudio_class_to_native).collect(),
    }
}

fn pyaudio_to_native(r: &AudioResult) -> sparrow_engine::AudioDetectResult {
    sparrow_engine::AudioDetectResult {
        segments: r.segments.iter().map(pyaudio_segment_to_native).collect(),
        duration_s: r.duration_s,
        sample_rate: r.sample_rate,
        processing_time_ms: r.processing_time_ms,
    }
}

fn pydetect_to_native(r: &DetectResult) -> sparrow_engine::DetectResult {
    sparrow_engine::DetectResult {
        detections: r.detections.iter().map(pydetection_to_native).collect(),
        image_width: r.image_size.0,
        image_height: r.image_size.1,
        processing_time_ms: r.processing_time_ms,
    }
}

fn pyclassify_to_native(r: &ClassifyResult) -> sparrow_engine::ClassifyResult {
    sparrow_engine::ClassifyResult {
        classifications: r
            .classifications
            .iter()
            .map(pyclassification_to_native)
            .collect(),
        image_width: r.image_size.0,
        image_height: r.image_size.1,
        processing_time_ms: r.processing_time_ms,
    }
}

fn pypipeline_to_native(r: &PipelineResult) -> sparrow_engine::PipelineResult {
    sparrow_engine::PipelineResult {
        pipeline_id: r.pipeline_id.clone(),
        detections: r
            .detections
            .iter()
            .map(|pd| {
                sparrow_engine::PipelineDetection::new(
                    pydetection_to_native(&pd.detection),
                    pd.classification.as_ref().map(pyclassification_to_native),
                )
            })
            .collect(),
        image_width: r.image_size.0,
        image_height: r.image_size.1,
        processing_time_ms: r.processing_time_ms,
        stage_provenance: sparrow_engine::PipelineProvenance {
            detector: sparrow_engine::PipelineStageProvenance {
                model_id: r.stage_provenance.detector.model_id.clone(),
                model_version: r.stage_provenance.detector.model_version.clone(),
                model_hash: r.stage_provenance.detector.model_hash.clone(),
            },
            classifier: r.stage_provenance.classifier.as_ref().map(|stage| {
                sparrow_engine::PipelineStageProvenance {
                    model_id: stage.model_id.clone(),
                    model_version: stage.model_version.clone(),
                    model_hash: stage.model_hash.clone(),
                }
            }),
        },
    }
}

/// Compute the longest common directory prefix of a set of paths.
fn longest_common_prefix(paths: &[PathBuf]) -> PathBuf {
    if paths.is_empty() {
        return PathBuf::new();
    }
    let first = match paths[0].parent() {
        Some(p) => p.to_path_buf(),
        None => return PathBuf::new(),
    };
    let mut prefix = first;
    for path in &paths[1..] {
        let parent = path.parent().unwrap_or(Path::new(""));
        while !parent.starts_with(&prefix) {
            if !prefix.pop() {
                return PathBuf::new();
            }
        }
    }
    prefix
}

fn visualization_relative_path(input_path: &Path, common_prefix: &Path) -> PathBuf {
    let candidate = if common_prefix.as_os_str().is_empty() {
        input_path.to_path_buf()
    } else {
        input_path
            .strip_prefix(common_prefix)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| PathBuf::from(input_path.file_name().unwrap_or_default()))
    };

    if candidate.is_absolute() {
        PathBuf::from(input_path.file_name().unwrap_or_default())
    } else {
        candidate
    }
}

// ---------------------------------------------------------------------------
// Progress callback helper (S6)
// ---------------------------------------------------------------------------
//
// The 4 batch-capable inference entry points — `detect`, `classify`,
// `detect_audio`, `pipeline` — accept an optional `progress_callback` kwarg.
//
// Contract:
//
//   Called once per input file, AFTER the file's inference attempt resolves
//   (success OR failure). Arguments: `(index, total, filename)`, where
//   `index` is 0-based. The last call of a batch of N files uses
//   `index == N - 1`, so `files[index]` is always valid.
//
// If the callback raises any exception, we propagate it to Python — the batch
// is aborted and the caller sees the original exception. This matches the
// Python stdlib convention for progress hooks (e.g. `urlretrieve`) and lets
// users surface KeyboardInterrupt to halt long batches.
//
// GIL dance: the inference loop runs inside `py.detach` so the GIL is
// released during ORT work. `invoke_progress` re-acquires it via
// `Python::attach`, calls the Python callable, and the outer `?` propagates
// any resulting PyErr back through the closure's `PyResult<Vec<_>>` return.
fn invoke_progress(
    cb: Option<&PyObject>,
    index: usize,
    total: usize,
    filename: &str,
) -> PyResult<()> {
    if let Some(cb) = cb {
        Python::attach(|py| -> PyResult<()> {
            cb.call1(py, (index, total, filename))?;
            Ok(())
        })?;
    }
    Ok(())
}

fn device_from_str(s: &str) -> PyResult<Device> {
    match s.to_lowercase().as_str() {
        "auto" => Ok(Device::Auto),
        "cpu" => Ok(Device::Cpu),
        "cuda" | "cuda:0" | "gpu" => Ok(Device::Cuda(0)),
        s if s.starts_with("cuda:") => {
            let idx: u32 = s[5..]
                .parse()
                .map_err(|_| PyRuntimeError::new_err(format!("Invalid CUDA device index: {s}")))?;
            Ok(Device::Cuda(idx))
        }
        _ => Err(PyRuntimeError::new_err(format!(
            "Unknown device '{s}'. Use: auto, cpu, cuda, cuda:N"
        ))),
    }
}

fn resolve_embed_batch<T, E, F>(
    expected: usize,
    batch: Result<Vec<T>, E>,
    mut embed_one: F,
) -> Vec<Result<T, E>>
where
    F: FnMut(usize) -> Result<T, E>,
{
    match batch {
        Ok(results) if results.len() == expected => results.into_iter().map(Ok::<T, E>).collect(),
        Ok(_) | Err(_) => (0..expected).map(&mut embed_one).collect(),
    }
}

/// Decide the legacy compact-embed outcome from an aligned optional-result vector.
///
/// Returns `Ok(dense)` when every slot succeeded (the fail-closed happy path), or
/// `Err(failed_count)` when any slot is `None`. Pure and side-effect free so the
/// fail-closed decision underpinning `PyEngine::embed` (and the Python facade that
/// now delegates to it) is unit-testable without a live ORT engine.
fn compact_or_partial<T>(results: Vec<Option<T>>) -> Result<Vec<T>, usize> {
    let failed = results.iter().filter(|slot| slot.is_none()).count();
    if failed > 0 {
        Err(failed)
    } else {
        Ok(results.into_iter().flatten().collect())
    }
}

/// True only when every requested input failed and at least one was requested.
///
/// An empty batch (`total == 0`) is never "all failed". Pure helper backing the
/// `EmbedAllFailedError` decision in `embed_aligned_native`.
fn all_inputs_failed(errors: usize, total: usize) -> bool {
    errors == total && total > 0
}

fn embed_aligned_native(
    engine: &Engine,
    py: Python<'_>,
    paths: Vec<String>,
    model: &str,
    progress_callback: Option<PyObject>,
) -> PyResult<Vec<Option<sparrow_engine::EmbedResult>>> {
    // Images handed to `embed_batch` per call.
    //
    // Deliberately a MULTIPLE of the engine crates' own MAX_INFERENCE_BATCH (8), not equal
    // to it. `embed_batch` pipelines the decode of chunk i+1 against the inference of chunk
    // i, which requires it to receive more than one chunk; passing exactly 8 gave it a
    // single chunk and silently disabled that overlap. Measured on GPU fp16: 313.5 img/s
    // at a window of 8 against 386.5 at 256, with the internal chunk held at 8.
    //
    // 256 on measurement: 313.5 img/s at a window of 8, 363.7 at 32, 375.9 at 64, 386.5 at
    // 256, flat beyond. It is nearly free in memory -- `embed_batch` decodes per internal
    // chunk and holds at most two chunks of tensors, so the window only sizes the path list
    // and the result vector (256 x 768 floats is under 1 MB).
    //
    // Override with `SPARROW_ENGINE_EMBED_WINDOW`.
    let window: usize = std::env::var("SPARROW_ENGINE_EMBED_WINDOW")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|n| *n > 0)
        .unwrap_or(256);

    let model_id = model.to_owned();
    let total = paths.len();

    py.detach(move || {
        let handle = engine.get_or_load_model(&model_id).map_err(to_pyerr)?;
        let mut results = Vec::with_capacity(paths.len());
        let mut errors = 0usize;
        let mut done = 0usize;

        for chunk in paths.chunks(window) {
            let inputs: Vec<ImageInput> = chunk
                .iter()
                .map(|path| ImageInput::FilePath(PathBuf::from(path)))
                .collect();
            let batch = sparrow_engine::embed::embed_batch(&handle, &inputs);
            if let Ok(batch_results) = &batch {
                if batch_results.len() != inputs.len() {
                    tracing::warn!(
                        target: "sparrow_engine::python",
                        expected = inputs.len(),
                        returned = batch_results.len(),
                        "embed_batch returned an unaligned result count; retrying per input"
                    );
                }
            }

            let resolved = resolve_embed_batch(inputs.len(), batch, |index| {
                sparrow_engine::embed::embed(&handle, &inputs[index])
            });
            for (path, result) in chunk.iter().zip(resolved) {
                match result {
                    Ok(result) => results.push(Some(result)),
                    Err(error) => {
                        tracing::warn!(
                            target: "sparrow_engine::python",
                            "skipping {path}: {error}"
                        );
                        results.push(None);
                        errors += 1;
                    }
                }
            }

            // Progress is reported per file so the callback contract is unchanged.
            for path in chunk {
                invoke_progress(progress_callback.as_ref(), done, total, path)?;
                done += 1;
            }
        }

        if errors > 0 {
            tracing::warn!(
                target: "sparrow_engine::python",
                "{errors} file(s) skipped due to errors"
            );
        }
        if all_inputs_failed(errors, total) {
            return Err(EmbedAllFailedError::new_err("All files failed processing."));
        }
        Ok(results)
    })
}

fn pixel_format_from_channel_order(channel_order: &str) -> PyResult<PixelFormat> {
    match channel_order.to_ascii_lowercase().as_str() {
        "rgb" => Ok(PixelFormat::Rgb),
        "bgr" => Ok(PixelFormat::Bgr),
        _ => Err(PyValueError::new_err(format!(
            "channel_order must be 'rgb' or 'bgr', got {channel_order:?}"
        ))),
    }
}

/// Label used as `DetectResult.path` and progress filename for in-memory input.
fn array_label(index: usize) -> String {
    format!("<array:{index}>")
}

/// Validate an `H x W x 3` buffer shape and return `(width, height, stride)` as `u32`.
///
/// The total byte count must also fit in `u32`: the raw-pixel decoder indexes
/// rows with `u32` arithmetic.
fn raw_image_dims(
    index: usize,
    height: usize,
    width: usize,
    channels: usize,
) -> PyResult<(u32, u32, u32)> {
    if channels != 3 {
        return Err(PyValueError::new_err(format!(
            "image array {index}: expected shape H x W x 3 (3 color channels), \
             got ({height}, {width}, {channels})"
        )));
    }
    if height == 0 || width == 0 {
        return Err(PyValueError::new_err(format!(
            "image array {index}: shape H x W x 3 needs non-zero height and width, \
             got ({height}, {width}, {channels})"
        )));
    }
    let too_large = || {
        PyValueError::new_err(format!(
            "image array {index}: shape ({height}, {width}, {channels}) exceeds {} bytes",
            u32::MAX
        ))
    };
    let stride = width.checked_mul(3).ok_or_else(too_large)?;
    let total = stride.checked_mul(height).ok_or_else(too_large)?;
    if u32::try_from(total).is_err() {
        return Err(too_large());
    }
    // `total` fits in u32, so every factor does too.
    Ok((width as u32, height as u32, stride as u32))
}

/// Copy a uint8 `H x W x 3` array of any strides into a packed row-major raw input.
///
/// The copy is lossless and in memory; it is needed because inference runs
/// with the GIL released while the NumPy buffer stays owned by Python.
fn array_to_raw_input(
    array: &PyReadonlyArray3<'_, u8>,
    index: usize,
    format: PixelFormat,
) -> PyResult<ImageInput> {
    let view = array.as_array();
    let (height, width, channels) = view.dim();
    let (width, height, stride) = raw_image_dims(index, height, width, channels)?;
    let data: Vec<u8> = match view.as_slice() {
        Some(contiguous) => contiguous.to_vec(),
        None => view.iter().copied().collect(),
    };
    Ok(ImageInput::Raw {
        data,
        width,
        height,
        stride,
        format,
    })
}

// ---------------------------------------------------------------------------
// PyEngine — wraps sparrow_engine::Engine
// ---------------------------------------------------------------------------

/// ORT inference engine. Thread-safe — GIL released during inference.
#[pyclass(module = "sparrow_engine._sparrow_engine_core")]
pub struct PyEngine {
    engine: Engine,
}

#[pymethods]
impl PyEngine {
    /// Create a new engine.
    ///
    /// Args:
    ///     device: ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"cuda:N"``
    ///     model_dir: Base directory containing model subdirectories
    #[new]
    fn new(device: &str, model_dir: &str) -> PyResult<Self> {
        let dev = device_from_str(device)?;
        let config = EngineConfig::new(dev, PathBuf::from(model_dir));
        let engine = Engine::new(config).map_err(to_pyerr)?;
        Ok(Self { engine })
    }

    /// Load a model by ID, optionally blocking until its TensorRT engine is built.
    #[pyo3(signature = (id, trt_warmup=false))]
    fn load_model(&self, py: Python<'_>, id: &str, trt_warmup: bool) -> PyResult<()> {
        py.detach(|| {
            let handle = self.engine.get_or_load_audio_model(id).map_err(to_pyerr)?;
            if trt_warmup {
                if matches!(handle, sparrow_engine::AudioModelHandle::Ensemble(_)) {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "TensorRT warm-up is not supported for audio frame ensembles",
                    ));
                }
                require_trt_ready(self.engine.trt_warmup_blocking(id).map_err(to_pyerr)?)?;
            }
            Ok(())
        })
    }

    /// Build or start building the TensorRT engine for a loaded model.
    #[pyo3(signature = (id, wait=true))]
    fn trt_warmup(&self, py: Python<'_>, id: &str, wait: bool) -> PyResult<PyObject> {
        if wait {
            let view = py.detach(|| self.engine.trt_warmup_blocking(id).map_err(to_pyerr))?;
            trt_state_view_to_dict(py, view)
        } else {
            let outcome = py.detach(|| self.engine.trt_warmup(id).map_err(to_pyerr))?;
            warmup_outcome_to_dict(py, outcome)
        }
    }

    /// Return the current TensorRT warm-up state for a model.
    fn trt_state(&self, py: Python<'_>, id: &str) -> PyResult<PyObject> {
        trt_state_view_to_dict(py, self.engine.trt_state(id))
    }

    /// Run object detection on a list of image paths.
    ///
    /// Models are auto-loaded on first use.
    #[pyo3(signature = (paths, model, threshold=None, max_detections=None, progress_callback=None))]
    fn detect(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        model: &str,
        threshold: Option<f32>,
        max_detections: Option<u32>,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<DetectResult>> {
        let engine = &self.engine;
        let model_id = model.to_owned();
        let opts = DetectOpts {
            confidence_threshold: threshold,
            max_detections,
        };
        let total = paths.len();

        py.detach(move || {
            let handle = engine.get_or_load_model(&model_id).map_err(to_pyerr)?;
            let model_type = handle.model_type();
            let mut results = Vec::with_capacity(paths.len());
            let mut errors = 0usize;
            for (i, path) in paths.iter().enumerate() {
                let input = ImageInput::FilePath(PathBuf::from(path));
                match sparrow_engine::detect::detect(&handle, &input, &opts) {
                    Ok(r) => {
                        results.push(DetectResult {
                            path: path.clone(),
                            model_type,
                            model_id: model_id.clone(),
                            image_size: (r.image_width, r.image_height),
                            processing_time_ms: r.processing_time_ms,
                            detections: r.detections.iter().map(convert_detection).collect(),
                        });
                    }
                    Err(e) => {
                        tracing::warn!(target: "sparrow_engine::python", "skipping {path}: {e}");
                        errors += 1;
                    }
                }
                invoke_progress(progress_callback.as_ref(), i, total, path)?;
            }
            if errors > 0 {
                tracing::warn!(target: "sparrow_engine::python", "{errors} file(s) skipped due to errors");
            }
            if errors == total && total > 0 {
                return Err(SparrowEngineError::new_err("All files failed processing."));
            }
            Ok(results)
        })
    }

    /// Run object detection on in-memory uint8 `H x W x 3` NumPy arrays.
    ///
    /// Returns exactly one result per array, in input order. An array that
    /// fails inference raises, so results never shift out of alignment.
    /// `channel_order` is `"rgb"` (default) or `"bgr"`.
    #[pyo3(signature = (arrays, model, threshold=None, max_detections=None, channel_order="rgb", progress_callback=None))]
    #[allow(clippy::too_many_arguments)]
    fn detect_arrays<'py>(
        &self,
        py: Python<'py>,
        arrays: Vec<PyReadonlyArray3<'py, u8>>,
        model: &str,
        threshold: Option<f32>,
        max_detections: Option<u32>,
        channel_order: &str,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<DetectResult>> {
        let format = pixel_format_from_channel_order(channel_order)?;
        let total = arrays.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let engine = &self.engine;
        let model_id = model.to_owned();
        let opts = DetectOpts {
            confidence_threshold: threshold,
            max_detections,
        };

        let handle = py.detach(|| engine.get_or_load_model(&model_id).map_err(to_pyerr))?;
        let model_type = handle.model_type();
        let mut results = Vec::with_capacity(total);
        // One packed copy at a time bounds peak memory for long frame lists.
        for (index, array) in arrays.iter().enumerate() {
            let input = array_to_raw_input(array, index, format)?;
            let label = array_label(index);
            let r = py
                .detach(|| sparrow_engine::detect::detect(&handle, &input, &opts))
                .map_err(|e| SparrowEngineError::new_err(format!("image array {index}: {e}")))?;
            results.push(DetectResult {
                path: label.clone(),
                model_type,
                model_id: model_id.clone(),
                image_size: (r.image_width, r.image_height),
                processing_time_ms: r.processing_time_ms,
                detections: r.detections.iter().map(convert_detection).collect(),
            });
            invoke_progress(progress_callback.as_ref(), index, total, &label)?;
        }
        Ok(results)
    }

    /// Run image classification on a list of image paths.
    #[pyo3(signature = (paths, model, top_k=None, progress_callback=None))]
    fn classify(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        model: &str,
        top_k: Option<u32>,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<ClassifyResult>> {
        let engine = &self.engine;
        let model_id = model.to_owned();
        let opts = ClassifyOpts { top_k };
        let total = paths.len();

        py.detach(move || {
            let handle = engine.get_or_load_model(&model_id).map_err(to_pyerr)?;
            let mut results = Vec::with_capacity(paths.len());
            let mut errors = 0usize;
            for (i, path) in paths.iter().enumerate() {
                let input = ImageInput::FilePath(PathBuf::from(path));
                match sparrow_engine::classify::classify(&handle, &input, &opts) {
                    Ok(r) => {
                        results.push(ClassifyResult {
                            path: path.clone(),
                            model_id: model_id.clone(),
                            image_size: (r.image_width, r.image_height),
                            processing_time_ms: r.processing_time_ms,
                            classifications: r
                                .classifications
                                .iter()
                                .map(convert_classification)
                                .collect(),
                        });
                    }
                    Err(e) => {
                        tracing::warn!(target: "sparrow_engine::python", "skipping {path}: {e}");
                        errors += 1;
                    }
                }
                invoke_progress(progress_callback.as_ref(), i, total, path)?;
            }
            if errors > 0 {
                tracing::warn!(target: "sparrow_engine::python", "{errors} file(s) skipped due to errors");
            }
            if errors == total && total > 0 {
                return Err(SparrowEngineError::new_err("All files failed processing."));
            }
            Ok(results)
        })
    }

    /// Run image embedding on a list of image paths.
    ///
    /// On success returns one :class:`EmbedResult` per input path, in input order.
    ///
    /// Partial failures are surfaced rather than silently dropped, so a shorter,
    /// position-shifted result can never be mistaken for a complete one:
    ///
    /// * some — but not all — paths fail: raises :class:`EmbedPartialFailureError`.
    ///   Call :meth:`embed_aligned` instead to keep one output slot per input
    ///   (``None`` for a failed path) without raising.
    /// * every path fails: raises :class:`EmbedAllFailedError`.
    ///
    /// Both exceptions subclass :class:`SparrowEngineError`, so existing
    /// ``except SparrowEngineError`` handlers keep working.
    #[pyo3(signature = (paths, model, progress_callback=None))]
    fn embed(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        model: &str,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<EmbedResult>> {
        let total = paths.len();
        let native_results =
            embed_aligned_native(&self.engine, py, paths, model, progress_callback)?;
        match compact_or_partial(native_results) {
            Ok(results) => Ok(results
                .into_iter()
                .map(|result| py_embed_result(py, result))
                .collect()),
            Err(failed) => Err(EmbedPartialFailureError::new_err(format!(
                "{failed} of {total} files failed; use PyEngine.embed_aligned() to preserve input positions"
            ))),
        }
    }

    /// Run image embedding while preserving one output slot per input path.
    ///
    /// A failed file produces ``None`` at its original index. If every file fails, the method
    /// raises :class:`EmbedAllFailedError` so a systemic model/device failure cannot be mistaken
    /// for a collection of ordinary corrupt files.
    #[pyo3(signature = (paths, model, progress_callback=None))]
    fn embed_aligned(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        model: &str,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<Option<EmbedResult>>> {
        Ok(
            embed_aligned_native(&self.engine, py, paths, model, progress_callback)?
                .into_iter()
                .map(|result| result.map(|result| py_embed_result(py, result)))
                .collect(),
        )
    }

    /// Run audio detection on a list of audio file paths.
    ///
    /// `stride_s` and `segment_duration_s` are runtime overrides for the
    /// manifest defaults. Stride is always engine-controlled. Segment
    /// duration is honored by mel-spectrogram audio models with dynamic
    /// ONNX time-axis (e.g. md-audiobirds-v1); silently ignored by
    /// raw-audio classifiers whose ONNX input is fixed-size (e.g.
    /// perch-v2's `[batch, 160000]`) — the window is an upstream
    /// architecture constraint for those models. Recording-level audio frame
    /// ensembles reject both overrides because their temporal phases are fixed.
    #[pyo3(signature = (paths, model, threshold=None, stride_s=None, segment_duration_s=None, progress_callback=None))]
    #[allow(clippy::too_many_arguments)]
    fn detect_audio(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        model: &str,
        threshold: Option<f32>,
        stride_s: Option<f32>,
        segment_duration_s: Option<f32>,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<AudioResult>> {
        // Validate user overrides up-front, matching sparrow-engine-server
        // (`handlers/audio.rs`) and the CLI (`detect-audio --stride/--segment-duration`).
        if let Some(s) = stride_s {
            if !s.is_finite() || s <= 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "stride_s must be a finite positive number",
                ));
            }
        }
        if let Some(d) = segment_duration_s {
            if !d.is_finite() || d <= 0.0 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "segment_duration_s must be a finite positive number",
                ));
            }
        }
        let engine = &self.engine;
        let model_id = model.to_owned();
        let opts = AudioDetectOpts {
            confidence_threshold: threshold,
            segment_duration_s,
            stride_s,
        };
        let total = paths.len();

        py.detach(move || {
            let handle = engine
                .get_or_load_audio_model(&model_id)
                .map_err(to_pyerr)?;
            let (window_s, effective_stride_s) = resolve_audio_window_stride(
                handle.audio_window_stride(),
                stride_s,
                segment_duration_s,
            );
            let mut results = Vec::with_capacity(paths.len());
            let mut errors = 0usize;
            for (i, path) in paths.iter().enumerate() {
                let input = AudioInput::FilePath(PathBuf::from(path));
                match sparrow_engine::audio_ensemble::detect_audio_model(&handle, &input, &opts) {
                    Ok(r) => {
                        results.push(AudioResult {
                            path: path.clone(),
                            model_id: model_id.clone(),
                            duration_s: r.duration_s,
                            sample_rate: r.sample_rate,
                            window_s,
                            stride_s: effective_stride_s,
                            processing_time_ms: r.processing_time_ms,
                            segments: r.segments.iter().map(convert_audio_segment).collect(),
                        });
                    }
                    Err(e) => {
                        tracing::warn!(target: "sparrow_engine::python", "skipping {path}: {e}");
                        errors += 1;
                    }
                }
                invoke_progress(progress_callback.as_ref(), i, total, path)?;
            }
            if errors > 0 {
                tracing::warn!(target: "sparrow_engine::python", "{errors} file(s) skipped due to errors");
            }
            if errors == total && total > 0 {
                return Err(SparrowEngineError::new_err("All files failed processing."));
            }
            Ok(results)
        })
    }

    /// Detect localized time-frequency events in audio recordings.
    #[pyo3(signature = (paths, model, detection_threshold=None, classification_threshold=None, max_events=None, progress_callback=None))]
    #[allow(clippy::too_many_arguments)]
    fn detect_audio_events(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        model: &str,
        detection_threshold: Option<f32>,
        classification_threshold: Option<f32>,
        max_events: Option<u32>,
        progress_callback: Option<PyObject>,
    ) -> PyResult<Vec<AudioEventResult>> {
        for (name, value) in [
            ("detection_threshold", detection_threshold),
            ("classification_threshold", classification_threshold),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(PyValueError::new_err(format!(
                        "{name} must be finite and in [0,1]"
                    )));
                }
            }
        }
        let engine = &self.engine;
        let model_id = model.to_owned();
        let opts = AudioEventOpts {
            detection_threshold,
            classification_threshold,
            max_events,
        };
        let total = paths.len();
        py.detach(move || {
            let handle = engine.get_or_load_model(&model_id).map_err(to_pyerr)?;
            let mut results = Vec::with_capacity(total);
            let mut errors = 0usize;
            for (index, path) in paths.iter().enumerate() {
                let input = AudioInput::FilePath(PathBuf::from(path));
                match sparrow_engine::detect_audio_events::detect_audio_events(
                    &handle, &input, &opts,
                ) {
                    Ok(result) => results.push(AudioEventResult {
                        path: path.clone(),
                        model_id: model_id.clone(),
                        duration_s: result.duration_s,
                        analyzed_duration_s: result.analyzed_duration_s,
                        sample_rate: result.sample_rate,
                        clip_duration_s: result.clip_duration_s,
                        clip_stride_s: result.clip_stride_s,
                        processing_time_ms: result.processing_time_ms,
                        events: result.events.iter().map(convert_audio_event).collect(),
                    }),
                    Err(error) => {
                        tracing::warn!(
                            target: "sparrow_engine::python",
                            "skipping {path}: {error}"
                        );
                        errors += 1;
                    }
                }
                invoke_progress(progress_callback.as_ref(), index, total, path)?;
            }
            if errors > 0 {
                tracing::warn!(
                    target: "sparrow_engine::python",
                    "{errors} file(s) skipped due to errors"
                );
            }
            if errors == total && total > 0 {
                return Err(SparrowEngineError::new_err("All files failed processing."));
            }
            Ok(results)
        })
    }

    /// Run a named or ad-hoc detect+classify pipeline on a list of image paths.
    // Clippy's `too_many_arguments` default is 7; the `#[pyo3(signature = ...)]`
    // on this method intentionally exposes each Python kwarg as a separate
    // Rust argument so the Python-visible signature stays
    // `pipeline(paths, detector=None, classifier=None, threshold=None,
    // top_k=None, progress_callback=None, pipeline_id=None)`. Packing the trailing kwargs into a struct
    // would break the Python contract; the lint is silenced at this boundary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (paths, detector=None, classifier=None, threshold=None, top_k=None, progress_callback=None, pipeline_id=None))]
    fn pipeline(
        &self,
        py: Python<'_>,
        paths: Vec<String>,
        detector: Option<&str>,
        classifier: Option<&str>,
        threshold: Option<f32>,
        top_k: Option<u32>,
        progress_callback: Option<PyObject>,
        pipeline_id: Option<&str>,
    ) -> PyResult<Vec<PipelineResult>> {
        let engine = &self.engine;
        let (named_pipeline, det_id, cls_id): (Option<String>, String, Option<String>) =
            match (pipeline_id, detector, classifier) {
                (Some(pipeline_id), None, None) => {
                    engine.load_pipeline_by_id(pipeline_id).map_err(to_pyerr)?;
                    let manifest = engine.get_pipeline(pipeline_id).map_err(to_pyerr)?;
                    let detector_id = manifest
                        .steps
                        .iter()
                        .find(|step| step.role == sparrow_engine::manifest::PipelineRole::Detector)
                        .map(|step| step.model.clone())
                        .ok_or_else(|| {
                            PyValueError::new_err("named pipeline has no detector step")
                        })?;
                    let classifier_id = manifest
                        .steps
                        .iter()
                        .find(|step| {
                            step.role == sparrow_engine::manifest::PipelineRole::Classifier
                        })
                        .map(|step| step.model.clone());
                    for step in &manifest.steps {
                        let handle = engine.get_or_load_model(&step.model).map_err(to_pyerr)?;
                        drop(handle);
                    }
                    (Some(pipeline_id.to_string()), detector_id, classifier_id)
                }
                (None, Some(detector), Some(classifier)) => {
                    validate_pipeline_ids(engine, detector, classifier).map_err(to_pyerr)?;
                    let classifier_handle =
                        engine.get_or_load_model(classifier).map_err(to_pyerr)?;
                    drop(classifier_handle);
                    (None, detector.to_string(), Some(classifier.to_string()))
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "specify either pipeline_id or both detector and classifier",
                    ));
                }
            };
        let d_opts = DetectOpts {
            confidence_threshold: threshold,
            max_detections: None,
        };

        let c_opts = ClassifyOpts { top_k };
        let total = paths.len();

        py.detach(move || {
            let detector_handle = engine.get_or_load_model(&det_id).map_err(to_pyerr)?;
            let detector_model_type = detector_handle.model_type();
            let mut results = Vec::with_capacity(paths.len());
            let mut errors = 0usize;
            for (i, path) in paths.iter().enumerate() {
                let input = ImageInput::FilePath(PathBuf::from(path));
                let pipeline_result = match &named_pipeline {
                    Some(pipeline_id) => sparrow_engine::pipeline::run_pipeline(
                        engine,
                        pipeline_id,
                        &input,
                        &d_opts,
                        &c_opts,
                    ),
                    None => sparrow_engine::pipeline::run_pipeline_adhoc(
                        engine,
                        &input,
                        &det_id,
                        cls_id
                            .as_deref()
                            .ok_or_else(|| PyValueError::new_err("classifier missing"))?,
                        &d_opts,
                        &c_opts,
                    ),
                };
                match pipeline_result {
                    Ok(r) => {
                        results.push(PipelineResult {
                            path: path.clone(),
                            pipeline_id: r.pipeline_id.clone(),
                            image_size: (r.image_width, r.image_height),
                            processing_time_ms: r.processing_time_ms,
                            detections: r
                                .detections
                                .iter()
                                .map(|pd| PipelineDetection {
                                    detection: convert_detection(&pd.detection),
                                    classification: pd
                                        .classification
                                        .as_ref()
                                        .map(convert_classification),
                                    crop: pd.crop.as_ref().map(convert_pipeline_crop),
                                    failure: pd
                                        .failure
                                        .as_ref()
                                        .map(convert_pipeline_failure),
                                })
                                .collect(),
                            stage_provenance: convert_pipeline_provenance(
                                &r.stage_provenance,
                            ),
                            model_type: detector_model_type,
                        });
                    }
                    Err(e) => {
                        tracing::warn!(target: "sparrow_engine::python", "skipping {path}: {e}");
                        errors += 1;
                    }
                }
                invoke_progress(progress_callback.as_ref(), i, total, path)?;
            }
            if errors > 0 {
                tracing::warn!(target: "sparrow_engine::python", "{errors} file(s) skipped due to errors");
            }
            if errors == total && total > 0 {
                return Err(SparrowEngineError::new_err("All files failed processing."));
            }
            Ok(results)
        })
    }

    /// List all available models in the model directory.
    fn list_models(&self) -> Vec<ModelInfo> {
        self.engine
            .list_available_models()
            .iter()
            .map(convert_model_info)
            .collect()
    }

    /// Get info for a specific model by ID.
    fn model_info(&self, model_id: &str) -> PyResult<ModelInfo> {
        let models = self.engine.list_available_models();
        models
            .iter()
            .find(|m| m.id == model_id)
            .map(convert_model_info)
            .ok_or_else(|| SparrowEngineError::new_err(format!("Model not found: {model_id}")))
    }

    /// Return the active compute device as a string.
    fn active_device(&self) -> String {
        self.engine.active_device().to_string()
    }

    /// Compute SHA-256 hash of a file.
    fn hash_file(&self, path: &str) -> PyResult<String> {
        hash_file(path)
    }

    /// Classify an image as day or night.
    fn day_night(&self, py: Python<'_>, path: &str) -> PyResult<PyObject> {
        day_night(py, path)
    }

    /// Verify a model's integrity against manifest checksums.
    ///
    /// Convenience wrapper that uses the engine's configured `model_dir`. Callers
    /// who already have a `PyEngine` in hand can use this; otherwise prefer the
    /// top-level `sparrow_engine.verify_model(model_id, model_dir=None)` which does not
    /// require engine initialization (see `sparrow_engine/__init__.py`).
    fn verify_model(&self, py: Python<'_>, model_id: &str) -> PyResult<PyObject> {
        let dir = &self.engine.config().model_dir;
        let result = sparrow_engine::catalog::verify_model(dir, model_id).map_err(to_pyerr)?;
        verify_result_to_dict(py, result)
    }

    fn __repr__(&self) -> String {
        format!(
            "PyEngine(device='{}', model_dir='{}')",
            self.engine.active_device(),
            self.engine.config().model_dir.display()
        )
    }
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

/// Compute SHA-256 hash of a file. No engine initialization required.
#[pyfunction]
fn hash_file(path: &str) -> PyResult<String> {
    sparrow_engine::hash::hash_file(Path::new(path)).map_err(to_pyerr)
}

/// Classify an image as day or night. No engine initialization required.
#[pyfunction]
fn day_night(py: Python<'_>, path: &str) -> PyResult<PyObject> {
    let data = std::fs::read(path)
        .map_err(|e| SparrowEngineError::new_err(format!("failed to read '{path}': {e}")))?;
    let result = sparrow_engine::daynight::day_night(&data).map_err(to_pyerr)?;
    let dict = pyo3::types::PyDict::new(py);
    let class_str = match result.classification {
        sparrow_engine::daynight::DayNight::Day => "day",
        sparrow_engine::daynight::DayNight::Night => "night",
    };
    dict.set_item("classification", class_str)?;
    dict.set_item("mean_brightness", result.mean_brightness)?;
    Ok(dict.into())
}

/// Convert a VerifyResult to a Python dict.
fn verify_result_to_dict(
    py: Python<'_>,
    result: sparrow_engine::catalog::VerifyResult,
) -> PyResult<PyObject> {
    let dict = pyo3::types::PyDict::new(py);
    match result {
        sparrow_engine::catalog::VerifyResult::Ok => {
            dict.set_item("status", "ok")?;
        }
        sparrow_engine::catalog::VerifyResult::NoChecksum => {
            dict.set_item("status", "no_checksum")?;
        }
        sparrow_engine::catalog::VerifyResult::SizeMismatch { expected, actual } => {
            dict.set_item("status", "size_mismatch")?;
            dict.set_item("expected_size", expected)?;
            dict.set_item("actual_size", actual)?;
        }
        sparrow_engine::catalog::VerifyResult::ChecksumMismatch { expected, actual } => {
            dict.set_item("status", "checksum_mismatch")?;
            dict.set_item("expected_hash", expected)?;
            dict.set_item("actual_hash", actual)?;
        }
    }
    Ok(dict.into())
}

/// Verify model integrity against manifest checksums. No engine initialization required.
#[pyfunction]
fn verify_model(py: Python<'_>, model_dir: &str, model_id: &str) -> PyResult<PyObject> {
    let dir = Path::new(model_dir);
    let result = sparrow_engine::catalog::verify_model(dir, model_id).map_err(to_pyerr)?;
    verify_result_to_dict(py, result)
}

/// Summarize detection results. No engine initialization required.
#[pyfunction]
fn summarize(py: Python<'_>, results: Vec<Py<DetectResult>>) -> PyResult<PyObject> {
    let native_results: Vec<sparrow_engine::DetectResult> = results
        .iter()
        .map(|r_py| pydetect_to_native(r_py.get()))
        .collect();

    let summary = sparrow_engine::stats::summarize_detections(&native_results);
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("total_images", summary.total_images)?;
    dict.set_item("images_with_detections", summary.images_with_detections)?;
    dict.set_item("empty_images", summary.empty_images)?;
    dict.set_item("total_detections", summary.total_detections)?;
    dict.set_item("confidence_min", summary.confidence_min)?;
    dict.set_item("confidence_max", summary.confidence_max)?;
    dict.set_item("confidence_mean", summary.confidence_mean)?;
    let per_cat = pyo3::types::PyDict::new(py);
    for (label, stats) in &summary.per_category {
        let cat_dict = pyo3::types::PyDict::new(py);
        cat_dict.set_item("count", stats.count)?;
        cat_dict.set_item("confidence_mean", stats.confidence_mean)?;
        cat_dict.set_item("confidence_min", stats.confidence_min)?;
        cat_dict.set_item("confidence_max", stats.confidence_max)?;
        per_cat.set_item(label, cat_dict)?;
    }
    dict.set_item("per_category", per_cat)?;
    Ok(dict.into())
}

/// Filename extension to use when saving a viz image encoded as `fmt`.
///
/// PS3 invariant (see reviewer commit `e473207`): `visualize()`'s format
/// selector emits only `Jpeg` or `Png`. The catch-all arm returns `"png"` as
/// a safe lossless fallback rather than `unreachable!()` — the PyO3 zero-panic
/// rule (see rust.md) forbids panicking in functions reachable from exposed
/// Python APIs, and `image::ImageFormat` is `#[non_exhaustive]` so the arm is
/// structurally required.
///
/// If PS3 is ever extended to emit a new format, update both:
///   1. The format-selection match inside `visualize()` (JPG/JPEG → Jpeg, `_` → Png).
///   2. This mapping, so the saved file's extension matches its bytes.
///
/// The companion tests in `mod tests` pin the PS3 emission set (Jpeg, Png)
/// and will need to be extended alongside the production change.
fn viz_output_extension(fmt: image::ImageFormat) -> &'static str {
    match fmt {
        image::ImageFormat::Jpeg => "jpg",
        image::ImageFormat::Png => "png",
        _ => "png",
    }
}

fn detect_visualization_model_type(result: &DetectResult) -> ModelType {
    result.model_type
}

fn pipeline_visualization_model_type(result: &PipelineResult) -> ModelType {
    result.model_type
}

fn bbox_visualization_model_type() -> ModelType {
    ModelType::Detector
}

const VISUALIZE_AUDIO_UNSUPPORTED_MESSAGE: &str =
    "visualize() does not support AudioResult — use visualize_audio() for audio";
const DEFAULT_AUDIO_WINDOW_S: f32 = 1.0;
const DEFAULT_AUDIO_STRIDE_S: f32 = 0.3;
// Keep this in sync with sparrow-engine-cli/src/main.rs VIZ_MERGE_THRESHOLD.
const VIZ_MERGE_THRESHOLD: f32 = 0.9;

fn visualize_render_opts(
    model_type: ModelType,
    show_labels: bool,
) -> sparrow_engine::viz::RenderOpts {
    sparrow_engine::viz::RenderOpts {
        model_type,
        show_labels,
        ..Default::default()
    }
}

/// Render bounding box visualizations. No engine initialization required.
///
/// # Error semantics (batch accumulation)
///
/// `visualize()` processes every `(path, result)` entry in `items` before
/// raising. Per-item failures (image decode errors, disk write failures,
/// directory creation failures) are counted but do NOT stop the batch. After
/// every item is attempted, if any failures occurred the function raises a
/// single `SparrowEngineError` summarizing the total count — the partially-rendered
/// `list[bytes]` is discarded.
///
/// # Partial disk state on failure
///
/// When `output_dir` is set and an error is eventually raised, files for
/// entries that succeeded BEFORE the failure have already been written to
/// disk. The caller sees a `SparrowEngineError` but the filesystem retains the
/// partial output. Callers that need all-or-nothing semantics must either:
/// 1. Call `visualize()` without `output_dir`, then write the returned bytes
///    atomically themselves, or
/// 2. Clean up the target directory after a raise.
///
/// This is intentional — the batch-accumulate design matches the CLI's
/// per-file error continuation (see sparrow-engine-cli `--visualize --output-dir`).
#[pyfunction]
#[pyo3(signature = (items, output_dir=None, show_labels=false))]
fn visualize(
    py: Python<'_>,
    items: Vec<(String, PyObject)>,
    output_dir: Option<String>,
    show_labels: bool,
) -> PyResult<Vec<Py<PyBytes>>> {
    // Validate output_dir upfront (spec: hard error before processing).
    if let Some(ref out_dir) = output_dir {
        let dir = Path::new(out_dir);
        std::fs::create_dir_all(dir).map_err(|e| {
            SparrowEngineError::new_err(format!(
                "cannot create output directory '{}': {e}",
                dir.display()
            ))
        })?;
    }

    let mut png_list: Vec<Py<PyBytes>> = Vec::with_capacity(items.len());
    let mut errors = 0u32;

    // Collect all input paths to compute common prefix for directory mirroring.
    let input_paths: Vec<PathBuf> = items.iter().map(|(p, _)| PathBuf::from(p)).collect();
    let common_prefix = if output_dir.is_some() {
        longest_common_prefix(&input_paths)
    } else {
        PathBuf::new()
    };

    for (path_str, result_obj) in &items {
        // Determine result type and convert to annotations.
        let (annotations, model_type) = if result_obj.bind(py).is_instance_of::<DetectResult>() {
            let r: Py<DetectResult> = result_obj.extract(py)?;
            let r = r.get();
            let native = pydetect_to_native(r);
            (
                sparrow_engine::viz::detections_to_annotations(&native),
                detect_visualization_model_type(r),
            )
        } else if result_obj.bind(py).is_instance_of::<ClassifyResult>() {
            let r: Py<ClassifyResult> = result_obj.extract(py)?;
            let r = r.get();
            let native = pyclassify_to_native(r);
            (
                sparrow_engine::viz::classifications_to_annotations(&native),
                bbox_visualization_model_type(),
            )
        } else if result_obj.bind(py).is_instance_of::<PipelineResult>() {
            let r: Py<PipelineResult> = result_obj.extract(py)?;
            let r = r.get();
            let native = pypipeline_to_native(r);
            (
                sparrow_engine::viz::pipeline_to_annotations(&native),
                pipeline_visualization_model_type(r),
            )
        } else if result_obj.bind(py).is_instance_of::<AudioResult>() {
            return Err(SparrowEngineError::new_err(
                VISUALIZE_AUDIO_UNSUPPORTED_MESSAGE,
            ));
        } else {
            return Err(SparrowEngineError::new_err(
                "visualize() expects DetectResult, ClassifyResult, or PipelineResult",
            ));
        };

        // Load image and render (release GIL for I/O + render).
        // Output format: JPEG in → JPEG out, PNG in → PNG out, unknown → PNG (lossless fallback).
        let path = path_str.clone();
        let render_result = py.detach(
            move || -> std::result::Result<(Vec<u8>, image::ImageFormat), String> {
                let img = image::ImageReader::open(&path)
                    .and_then(|r| r.with_guessed_format())
                    .map_err(|e| format!("{e}"))?
                    .decode()
                    .map_err(|e| format!("{e}"))?;
                let opts = visualize_render_opts(model_type, show_labels);
                let rendered = sparrow_engine::viz::render(&img, &annotations, &opts);
                let fmt = match Path::new(&path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_lowercase())
                    .as_deref()
                {
                    Some("jpg") | Some("jpeg") => image::ImageFormat::Jpeg,
                    _ => image::ImageFormat::Png,
                };
                let mut buf = Vec::new();
                rendered
                    .write_to(&mut Cursor::new(&mut buf), fmt)
                    .map_err(|e| format!("{e}"))?;
                Ok((buf, fmt))
            },
        );

        match render_result {
            Ok((buf, fmt)) => {
                // Save to disk if output_dir is set.
                if let Some(ref out_dir) = output_dir {
                    let input_path = Path::new(path_str);
                    let rel = visualization_relative_path(input_path, &common_prefix);
                    let stem = rel.file_stem().unwrap_or_default().to_string_lossy();
                    // Derive output extension from the actual encoded format, not the input
                    // path extension. Post-PS3, BMP/TIFF/WEBP/unknown inputs produce PNG
                    // bytes; reusing the raw input extension would yield a MIME mismatch
                    // (e.g. `.BMP` holding PNG bytes) and mixed case with the lowercased
                    // `fmt` detection.
                    let output_ext = viz_output_extension(fmt);
                    let parent = rel.parent().unwrap_or(Path::new(""));
                    let out_path = Path::new(out_dir)
                        .join(parent)
                        .join(format!("{stem}_viz.{output_ext}"));
                    if let Some(p) = out_path.parent() {
                        if let Err(e) = std::fs::create_dir_all(p) {
                            tracing::warn!(
                                target: "sparrow_engine::python",
                                "failed to create dir {}: {e}",
                                p.display()
                            );
                        }
                    }
                    if let Err(e) = std::fs::write(&out_path, &buf) {
                        tracing::warn!(
                            target: "sparrow_engine::python",
                            "failed to save visualization for {path_str}: {e}"
                        );
                        errors += 1;
                    }
                }
                png_list.push(PyBytes::new(py, &buf).unbind());
            }
            Err(e) => {
                tracing::warn!(
                    target: "sparrow_engine::python",
                    "visualization failed for {path_str}: {e}"
                );
                errors += 1;
            }
        }
    }

    if errors > 0 {
        return Err(SparrowEngineError::new_err(format!(
            "{errors} of {} visualization(s) failed",
            items.len()
        )));
    }
    Ok(png_list)
}

fn resolve_audio_window_stride(
    manifest_window_stride: Option<(f32, f32)>,
    stride_s: Option<f32>,
    segment_duration_s: Option<f32>,
) -> (f32, f32) {
    let (manifest_window_s, manifest_stride_s) =
        manifest_window_stride.unwrap_or((DEFAULT_AUDIO_WINDOW_S, DEFAULT_AUDIO_STRIDE_S));
    (
        segment_duration_s.unwrap_or(manifest_window_s),
        stride_s.unwrap_or(manifest_stride_s),
    )
}

fn audio_result_visualization_timing(result: &AudioResult) -> (f32, f32) {
    (result.window_s, result.stride_s)
}

fn derive_audio_visualization_ranges(
    segments: &[sparrow_engine::AudioSegment],
    duration_s: f32,
    stride_s: f32,
) -> Vec<sparrow_engine::AudioRange> {
    let slots = sparrow_engine::viz::segments_to_overlap_mean_slots(segments, duration_s, stride_s);
    let high_conf_slots: Vec<sparrow_engine::AudioSegment> = slots
        .into_iter()
        .filter(|s| s.confidence >= VIZ_MERGE_THRESHOLD)
        .collect();
    sparrow_engine::detect_audio::merge_segments(&high_conf_slots, stride_s + 1e-3)
}

/// Render audio detection visualization layers for a batch.
///
/// Like `visualize()` but for `AudioResult`. Requires an initialized engine
/// so the binding can recover each result's audio preprocessing config from
/// `model_id`; each `AudioResult` carries the effective window/stride used
/// during detection.
#[pyfunction]
#[pyo3(signature = (engine, items, output_dir=None, smooth=false, show_windows=false, show_ranges=true))]
fn visualize_audio(
    py: Python<'_>,
    engine: &PyEngine,
    items: Vec<(String, PyObject)>,
    output_dir: Option<String>,
    smooth: bool,
    show_windows: bool,
    show_ranges: bool,
) -> PyResult<Vec<Vec<Py<PyBytes>>>> {
    if let Some(ref out_dir) = output_dir {
        let dir = Path::new(out_dir);
        std::fs::create_dir_all(dir).map_err(|e| {
            SparrowEngineError::new_err(format!(
                "cannot create output directory '{}': {e}",
                dir.display()
            ))
        })?;
    }

    let input_paths: Vec<PathBuf> = items.iter().map(|(p, _)| PathBuf::from(p)).collect();
    let common_prefix = if output_dir.is_some() {
        longest_common_prefix(&input_paths)
    } else {
        PathBuf::new()
    };

    let engine_ref = &engine.engine;
    let mut batch_layers: Vec<Vec<Py<PyBytes>>> = Vec::with_capacity(items.len());
    let mut errors = 0u32;

    for (path_str, result_obj) in &items {
        if !result_obj.bind(py).is_instance_of::<AudioResult>() {
            tracing::warn!(
                target: "sparrow_engine::python",
                "audio visualization failed for {path_str}: expected AudioResult"
            );
            errors += 1;
            continue;
        }

        let result_py: Py<AudioResult> = match result_obj.extract(py) {
            Ok(result) => result,
            Err(e) => {
                tracing::warn!(
                    target: "sparrow_engine::python",
                    "audio visualization failed for {path_str}: {e}"
                );
                errors += 1;
                continue;
            }
        };
        let result = result_py.get();
        let model_id = result.model_id.clone();
        let duration_s = result.duration_s;
        let (window_s, stride_s) = audio_result_visualization_timing(result);
        let native = pyaudio_to_native(result);
        let audio_path = PathBuf::from(path_str);

        let render_result = py.detach(
            move || -> std::result::Result<Vec<(&'static str, Vec<u8>)>, String> {
                let handle = engine_ref
                    .get_or_load_model(&model_id)
                    .map_err(|e| format!("failed to load model '{model_id}': {e}"))?;
                let cfg = handle.audio_preprocess_config().ok_or_else(|| {
                    format!("model '{model_id}' does not expose audio preprocessing config")
                })?;
                let spec = sparrow_engine::viz::render_mel_spectrogram(&audio_path, &cfg)
                    .map_err(|e| format!("failed to render mel spectrogram: {e}"))?;
                let ranges = if show_ranges {
                    Some(derive_audio_visualization_ranges(
                        &native.segments,
                        duration_s,
                        stride_s,
                    ))
                } else {
                    None
                };
                let opts = sparrow_engine::viz::AudioLayersOpts {
                    smooth,
                    show_windows,
                    window_s,
                    stride_s,
                };
                let rendered = sparrow_engine::viz::render_audio_layers(
                    &spec,
                    &native.segments,
                    ranges.as_deref(),
                    duration_s,
                    &opts,
                );

                let mut encoded_layers = Vec::with_capacity(rendered.len());
                for (layer_name, img) in rendered {
                    let mut buf = Vec::new();
                    img.write_to(&mut Cursor::new(&mut buf), image::ImageFormat::Png)
                        .map_err(|e| format!("failed to encode {layer_name} PNG: {e}"))?;
                    encoded_layers.push((layer_name, buf));
                }
                Ok(encoded_layers)
            },
        );

        match render_result {
            Ok(encoded_layers) => {
                let mut item_failed = false;
                if let Some(ref out_dir) = output_dir {
                    let input_path = Path::new(path_str);
                    let rel = visualization_relative_path(input_path, &common_prefix);
                    let stem = rel.file_stem().unwrap_or_default().to_string_lossy();
                    let parent = rel.parent().unwrap_or(Path::new(""));
                    for (layer_name, buf) in &encoded_layers {
                        let out_path = Path::new(out_dir)
                            .join(parent)
                            .join(format!("{stem}_{layer_name}.png"));
                        if let Some(p) = out_path.parent() {
                            if let Err(e) = std::fs::create_dir_all(p) {
                                tracing::warn!(
                                    target: "sparrow_engine::python",
                                    "failed to create dir {}: {e}",
                                    p.display()
                                );
                                item_failed = true;
                                continue;
                            }
                        }
                        if let Err(e) = std::fs::write(&out_path, buf) {
                            tracing::warn!(
                                target: "sparrow_engine::python",
                                "failed to save audio visualization layer for {path_str}: {e}"
                            );
                            item_failed = true;
                        }
                    }
                }
                if item_failed {
                    errors += 1;
                }
                batch_layers.push(
                    encoded_layers
                        .into_iter()
                        .map(|(_, buf)| PyBytes::new(py, &buf).unbind())
                        .collect(),
                );
            }
            Err(e) => {
                tracing::warn!(
                    target: "sparrow_engine::python",
                    "audio visualization failed for {path_str}: {e}"
                );
                errors += 1;
            }
        }
    }

    if errors > 0 {
        return Err(SparrowEngineError::new_err(format!(
            "{errors} of {} audio visualization(s) failed",
            items.len()
        )));
    }

    Ok(batch_layers)
}

/// Export detection/pipeline results to megadet, coco, or csv. No engine initialization required.
#[pyfunction]
#[pyo3(signature = (items, format, output=None, model_id=None))]
fn export_results(
    py: Python<'_>,
    items: Vec<(String, PyObject)>,
    format: &str,
    output: Option<String>,
    model_id: Option<String>,
) -> PyResult<String> {
    // Validate format upfront. The per-format model_id requirement is enforced
    // at point-of-use in the match arm below (see "megadet" arm's ok_or_else).
    if !matches!(format, "megadet" | "coco" | "csv") {
        return Err(SparrowEngineError::new_err(format!(
            "unsupported export format '{}' — expected 'megadet', 'coco', or 'csv'",
            format
        )));
    }

    // Convert all items to native DetectResult.
    let mut native_entries: Vec<(PathBuf, sparrow_engine::DetectResult)> =
        Vec::with_capacity(items.len());

    for (path_str, result_obj) in &items {
        let path = PathBuf::from(path_str);
        if result_obj.bind(py).is_instance_of::<DetectResult>() {
            let r: Py<DetectResult> = result_obj.extract(py)?;
            let r = r.get();
            native_entries.push((path, pydetect_to_native(r)));
        } else if result_obj.bind(py).is_instance_of::<PipelineResult>() {
            let r: Py<PipelineResult> = result_obj.extract(py)?;
            let r = r.get();
            let native_pr = pypipeline_to_native(r);
            let path_ref: &Path = &path;
            let converted = sparrow_engine::export::pipeline_results_to_detect_entries(&[(
                path_ref, &native_pr,
            )]);
            for (p, dr) in converted {
                native_entries.push((p, dr));
            }
        } else {
            return Err(SparrowEngineError::new_err(
                "export() supports DetectResult and PipelineResult only — AudioResult and ClassifyResult are not exportable",
            ));
        }
    }

    let entries: Vec<(&Path, &sparrow_engine::DetectResult)> = native_entries
        .iter()
        .map(|(p, r)| (p.as_path(), r))
        .collect();

    let mut buf = Vec::new();
    match format {
        "megadet" => {
            let mid = model_id.as_deref().ok_or_else(|| {
                SparrowEngineError::new_err("model_id is required for megadet format")
            })?;
            sparrow_engine::export::to_megadet(&entries, mid, &mut buf).map_err(to_pyerr)?;
        }
        "coco" => {
            sparrow_engine::export::to_coco(&entries, &mut buf).map_err(to_pyerr)?;
        }
        "csv" => {
            sparrow_engine::export::to_csv(&entries, &mut buf).map_err(to_pyerr)?;
        }
        _ => unreachable!(),
    }

    let result_str = String::from_utf8(buf)
        .map_err(|e| SparrowEngineError::new_err(format!("export produced invalid UTF-8: {e}")))?;

    if let Some(ref output_path) = output {
        std::fs::write(output_path, &result_str).map_err(|e| {
            SparrowEngineError::new_err(format!("failed to write export to '{output_path}': {e}"))
        })?;
    }

    Ok(result_str)
}

// ---------------------------------------------------------------------------
// Test-only helpers (S6)
// ---------------------------------------------------------------------------
//
// Exposed on the `_sparrow_engine_core` module with a leading underscore — conventional
// Python marker for "private, not part of the public API". `sparrow_engine/__init__.py`
// does NOT re-export these. They exist so the bridge wiring (pyo3-log target
// mapping, progress-callback GIL dance) can be verified in CI without a
// loaded ONNX model.

/// Emit a `tracing::warn!` on target `"sparrow_engine::python"`. Used by the Python
/// test suite to verify `pyo3-log` routes the event into the Python
/// `logging.getLogger("sparrow_engine.python")` logger (a child of `"sparrow_engine"`).
#[pyfunction]
fn _emit_test_warn(msg: &str) {
    tracing::warn!(target: "sparrow_engine::python", "{msg}");
}

/// Invoke the progress-callback helper `n` times with synthetic
/// `(index, total, filename)` arguments. Exercises the same
/// `Python::attach` path as the real inference loops, without needing
/// ORT. If `cb` raises on any index, the exception propagates — matching
/// real-batch behavior.
#[pyfunction]
fn _invoke_test_progress_callback(cb: PyObject, n: usize) -> PyResult<()> {
    for i in 0..n {
        let filename = format!("test_{i}.jpg");
        invoke_progress(Some(&cb), i, n, &filename)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

#[pymodule]
fn _sparrow_engine_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // S6: Bridge Rust `tracing` / `log` events into Python's `logging` module.
    //
    // Rust-side stdio writes are invisible inside Jupyter kernels (PyO3 #2247),
    // so diagnostics must route through Python's logging instead.
    // `tracing::warn!(target: "sparrow_engine::python", …)` emits a `log` record via
    // the `tracing/log` feature; `pyo3_log` converts `::` in the target to `.`
    // and delivers it to `logging.getLogger("sparrow_engine.python")` — a child of
    // `logging.getLogger("sparrow_engine")`.
    //
    // `try_init` is used (not `init`) so loading `sparrow_engine` after another Rust
    // extension that already installed a `log::Log` implementation doesn't
    // panic. Losing the race is a no-op; the first extension wins.
    let _ = pyo3_log::try_init();

    // Exception type
    m.add(
        "SparrowEngineError",
        m.py().get_type::<SparrowEngineError>(),
    )?;
    m.add(
        "TrtUnsupportedHardware",
        m.py().get_type::<TrtUnsupportedHardware>(),
    )?;
    m.add(
        "EmbedPartialFailureError",
        m.py().get_type::<EmbedPartialFailureError>(),
    )?;
    m.add(
        "EmbedAllFailedError",
        m.py().get_type::<EmbedAllFailedError>(),
    )?;

    // Engine
    m.add_class::<PyEngine>()?;

    // Module-level functions
    m.add_function(wrap_pyfunction!(hash_file, m)?)?;
    m.add_function(wrap_pyfunction!(day_night, m)?)?;
    m.add_function(wrap_pyfunction!(verify_model, m)?)?;
    m.add_function(wrap_pyfunction!(summarize, m)?)?;
    m.add_function(wrap_pyfunction!(visualize, m)?)?;
    m.add_function(wrap_pyfunction!(visualize_audio, m)?)?;
    m.add_function(wrap_pyfunction!(export_results, m)?)?;

    // Test-only helpers (S6) — not re-exported by sparrow_engine/__init__.py
    m.add_function(wrap_pyfunction!(_emit_test_warn, m)?)?;
    m.add_function(wrap_pyfunction!(_invoke_test_progress_callback, m)?)?;

    // Result types
    m.add_class::<BBox>()?;
    m.add_class::<Detection>()?;
    m.add_class::<DetectResult>()?;
    m.add_class::<Classification>()?;
    m.add_class::<ClassifyResult>()?;
    m.add_class::<EmbedResult>()?;
    m.add_class::<PipelineCropRegion>()?;
    m.add_class::<PipelineFailure>()?;
    m.add_class::<PipelineStageProvenance>()?;
    m.add_class::<PipelineProvenance>()?;
    m.add_class::<PipelineDetection>()?;
    m.add_class::<PipelineResult>()?;
    m.add_class::<AudioClass>()?;
    m.add_class::<AudioSegment>()?;
    m.add_class::<AudioResult>()?;
    m.add_class::<AudioEvent>()?;
    m.add_class::<AudioEventResult>()?;
    m.add_class::<ModelInfo>()?;

    Ok(())
}

// ---------------------------------------------------------------------------
// Unit tests — pure Rust logic, no Python interpreter needed
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn trt_wait_state_dict_retains_timeout_instead_of_raising() {
        Python::initialize();
        Python::attach(|py| {
            let detail = "TensorRT warm-up exceeded 300 seconds without completing";
            let value = trt_state_view_to_dict(
                py,
                sparrow_engine::TrtStateView {
                    state: sparrow_engine::TrtState::TrtError,
                    detail: Some(detail.to_string()),
                },
            )
            .unwrap();
            assert_eq!(
                value
                    .bind(py)
                    .get_item("state")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "trt_error",
            );
            assert_eq!(
                value
                    .bind(py)
                    .get_item("detail")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                detail,
            );
        });
    }

    #[test]
    fn trt_load_requires_ready_and_raises_catchable_retained_detail() {
        Python::initialize();
        Python::attach(|py| {
            let detail = "TensorRT warm-up exceeded 300 seconds without completing";
            for state in [
                sparrow_engine::TrtState::TrtError,
                sparrow_engine::TrtState::TrtWarming,
                sparrow_engine::TrtState::CudaReady,
                sparrow_engine::TrtState::NotLoaded,
                sparrow_engine::TrtState::Unsupported,
            ] {
                let error = require_trt_ready(sparrow_engine::TrtStateView {
                    state,
                    detail: Some(detail.to_string()),
                })
                .unwrap_err();
                assert!(error.is_instance_of::<SparrowEngineError>(py));
                assert!(error.is_instance_of::<pyo3::exceptions::PyException>(py));
                assert!(error.to_string().contains(detail));
            }
            require_trt_ready(sparrow_engine::TrtStateView {
                state: sparrow_engine::TrtState::TrtReady,
                detail: None,
            })
            .unwrap();
        });
    }

    #[test]
    fn trt_async_outcome_dicts_preserve_started_and_ready() {
        Python::initialize();
        Python::attach(|py| {
            for (outcome, token) in [
                (sparrow_engine::WarmupOutcome::Started, "started"),
                (sparrow_engine::WarmupOutcome::AlreadyReady, "already_ready"),
            ] {
                let value = warmup_outcome_to_dict(py, outcome).unwrap();
                assert_eq!(
                    value
                        .bind(py)
                        .get_item("outcome")
                        .unwrap()
                        .extract::<String>()
                        .unwrap(),
                    token,
                );
            }
        });
    }

    #[test]
    fn trt_cpu_rejection_remains_catchable_unsupported_hardware() {
        Python::initialize();
        Python::attach(|py| {
            let error = to_pyerr(sparrow_engine::SparrowEngineError::TrtWarmupRejected(
                sparrow_engine::TrtWarmupRejection::CpuBuild,
            ));
            assert!(error.is_instance_of::<TrtUnsupportedHardware>(py));
            assert!(error.is_instance_of::<pyo3::exceptions::PyException>(py));
            assert!(error.to_string().contains("cpu_build"));
        });
    }

    fn native_model_info(id: &str, model_type: ModelType) -> NativeModelInfo {
        NativeModelInfo {
            id: id.to_string(),
            path: PathBuf::from(format!("/models/{id}/manifest.toml")),
            model_type,
            default: false,
            version: None,
            description: None,
            onnx_sha256: None,
            onnx_size_bytes: None,
            embedding_version: None,
            embedding_dim: None,
            normalized: None,
            embedding_metric: None,
        }
    }

    fn audio_layer_bytes(
        layers: &[(&'static str, image::DynamicImage)],
        layer_name: &str,
    ) -> Vec<u8> {
        let (_, img) = layers
            .iter()
            .find(|(name, _)| *name == layer_name)
            .unwrap_or_else(|| panic!("missing audio layer {layer_name}"));
        img.to_rgba8().into_raw()
    }

    #[test]
    fn resolve_embed_batch_preserves_successful_batch_order() {
        let resolved = resolve_embed_batch(3, Ok::<_, &str>(vec![10, 20, 30]), |_| {
            panic!("fallback must not run")
        });
        assert_eq!(resolved, vec![Ok(10), Ok(20), Ok(30)]);
    }

    #[test]
    fn resolve_embed_batch_retries_each_input_after_batch_failure() {
        let resolved = resolve_embed_batch(4, Err::<Vec<i32>, _>("batch failed"), |index| {
            if index == 1 {
                Err("corrupt")
            } else {
                Ok(index as i32)
            }
        });
        assert_eq!(resolved, vec![Ok(0), Err("corrupt"), Ok(2), Ok(3)]);
    }

    #[test]
    fn resolve_embed_batch_retries_unaligned_success() {
        let resolved = resolve_embed_batch(3, Ok::<_, &str>(vec![10, 20]), |index| {
            Ok(100 + index as i32)
        });
        assert_eq!(resolved, vec![Ok(100), Ok(101), Ok(102)]);
    }

    #[test]
    fn compact_or_partial_returns_dense_when_no_gaps() {
        let out = compact_or_partial(vec![Some(1), Some(2), Some(3)]);
        assert_eq!(out, Ok(vec![1, 2, 3]));
    }

    #[test]
    fn compact_or_partial_reports_single_gap() {
        let out = compact_or_partial(vec![Some(1), None, Some(3)]);
        assert_eq!(out, Err(1));
    }

    #[test]
    fn compact_or_partial_counts_multiple_gaps() {
        let out: Result<Vec<i32>, usize> = compact_or_partial(vec![None, Some(2), None]);
        assert_eq!(out, Err(2));
    }

    #[test]
    fn compact_or_partial_empty_is_ok_empty() {
        let out: Result<Vec<i32>, usize> = compact_or_partial(vec![]);
        assert_eq!(out, Ok(vec![]));
    }

    #[test]
    fn all_inputs_failed_truth_table() {
        assert!(all_inputs_failed(2, 2));
        assert!(!all_inputs_failed(1, 2));
        assert!(!all_inputs_failed(0, 3));
        // An empty batch is not "all failed".
        assert!(!all_inputs_failed(0, 0));
    }

    #[test]
    fn validate_pipeline_ids_rejects_known_incompatible_pair() {
        let available = vec![
            native_model_info("owl-t", ModelType::OverheadDetector),
            native_model_info("speciesnet-crop", ModelType::Classifier),
        ];
        let err = validate_pipeline_ids_from_available(&available, "owl-t", "speciesnet-crop")
            .unwrap_err();
        match err {
            sparrow_engine::SparrowEngineError::IncompatiblePipeline { reason, .. } => {
                assert!(
                    reason.contains("point detection"),
                    "unexpected reason: {reason}"
                );
            }
            other => panic!("expected IncompatiblePipeline, got {other:?}"),
        }
    }

    #[test]
    fn validate_pipeline_ids_defers_unknown_ids_to_load_path() {
        let available = vec![native_model_info("speciesnet-crop", ModelType::Classifier)];
        validate_pipeline_ids_from_available(&available, "missing", "speciesnet-crop").unwrap();
    }

    #[test]
    fn visualization_relative_path_avoids_absolute_output_escape() {
        let rel = visualization_relative_path(Path::new("/mnt/a/bird.wav"), Path::new(""));
        assert_eq!(rel, PathBuf::from("bird.wav"));
        assert!(!rel.is_absolute());
    }

    #[test]
    fn visualization_relative_path_preserves_relative_mirroring_without_prefix() {
        let rel = visualization_relative_path(Path::new("site-a/bird.wav"), Path::new(""));
        assert_eq!(rel, PathBuf::from("site-a/bird.wav"));
    }

    // --- device_from_str ---

    #[test]
    fn device_from_str_auto() {
        let d = device_from_str("auto").unwrap();
        assert!(matches!(d, Device::Auto));
    }

    #[test]
    fn device_from_str_cpu() {
        let d = device_from_str("cpu").unwrap();
        assert!(matches!(d, Device::Cpu));
    }

    #[test]
    fn device_from_str_gpu() {
        let d = device_from_str("gpu").unwrap();
        assert!(matches!(d, Device::Cuda(0)));
    }

    #[test]
    fn device_from_str_cuda() {
        let d = device_from_str("cuda").unwrap();
        assert!(matches!(d, Device::Cuda(0)));
    }

    #[test]
    fn device_from_str_cuda_0() {
        let d = device_from_str("cuda:0").unwrap();
        assert!(matches!(d, Device::Cuda(0)));
    }

    #[test]
    fn device_from_str_cuda_2() {
        let d = device_from_str("cuda:2").unwrap();
        assert!(matches!(d, Device::Cuda(2)));
    }

    #[test]
    fn device_from_str_case_insensitive() {
        assert!(matches!(device_from_str("AUTO").unwrap(), Device::Auto));
        assert!(matches!(device_from_str("CPU").unwrap(), Device::Cpu));
        assert!(matches!(device_from_str("CUDA").unwrap(), Device::Cuda(0)));
        assert!(matches!(
            device_from_str("Cuda:1").unwrap(),
            Device::Cuda(1)
        ));
    }

    #[test]
    fn device_from_str_invalid() {
        assert!(device_from_str("invalid").is_err());
        assert!(device_from_str("tpu").is_err());
        assert!(device_from_str("").is_err());
    }

    #[test]
    fn device_from_str_cuda_bad_index() {
        assert!(device_from_str("cuda:abc").is_err());
        assert!(device_from_str("cuda:").is_err());
        assert!(device_from_str("cuda:-1").is_err());
    }

    // --- Device::Display (canonical impl in sparrow-engine-types) ---

    #[test]
    fn device_to_string_auto() {
        assert_eq!(Device::Auto.to_string(), "auto");
    }

    #[test]
    fn device_to_string_cpu() {
        assert_eq!(Device::Cpu.to_string(), "cpu");
    }

    #[test]
    fn device_to_string_cuda_0() {
        assert_eq!(Device::Cuda(0).to_string(), "cuda:0");
    }

    #[test]
    fn device_to_string_cuda_3() {
        assert_eq!(Device::Cuda(3).to_string(), "cuda:3");
    }

    // --- convert_bbox ---

    #[test]
    fn convert_bbox_preserves_values() {
        let src = sparrow_engine::BBox {
            x_min: 0.1,
            y_min: 0.2,
            x_max: 0.8,
            y_max: 0.9,
        };
        let dst = convert_bbox(&src);
        assert_eq!(dst.x_min, 0.1);
        assert_eq!(dst.y_min, 0.2);
        assert_eq!(dst.x_max, 0.8);
        assert_eq!(dst.y_max, 0.9);
    }

    // --- convert_detection ---

    #[test]
    fn convert_detection_maps_all_fields() {
        let src = sparrow_engine::Detection::new(
            sparrow_engine::BBox {
                x_min: 0.0,
                y_min: 0.1,
                x_max: 0.5,
                y_max: 0.6,
            },
            "animal".to_owned(),
            1,
            0.95,
        );
        let dst = convert_detection(&src);
        assert_eq!(dst.label, "animal");
        assert_eq!(dst.label_id, 1);
        assert_eq!(dst.confidence, 0.95);
        assert_eq!(dst.bbox.x_min, 0.0);
        assert_eq!(dst.bbox.y_max, 0.6);
    }

    // --- convert_classification ---

    #[test]
    fn convert_classification_maps_all_fields() {
        let src = sparrow_engine::Classification {
            label: "deer".to_owned(),
            label_id: 42,
            confidence: 0.87,
        };
        let dst = convert_classification(&src);
        assert_eq!(dst.label, "deer");
        assert_eq!(dst.label_id, 42);
        assert_eq!(dst.confidence, 0.87);
    }

    // --- convert_audio_segment ---

    #[test]
    fn convert_audio_segment_maps_classes() {
        let src = sparrow_engine::AudioSegment {
            start_time_s: 1.0,
            end_time_s: 2.5,
            confidence: 0.91,
            classes: vec![sparrow_engine::AudioClass {
                class_idx: 7,
                label: Some("sparrow".to_owned()),
                probability: 0.91,
            }],
        };
        let dst = convert_audio_segment(&src);
        assert_eq!(dst.start_time_s, 1.0);
        assert_eq!(dst.end_time_s, 2.5);
        assert_eq!(dst.confidence, 0.91);
        assert_eq!(dst.classes.len(), 1);
        assert_eq!(dst.classes[0].class_idx, 7);
        assert_eq!(dst.classes[0].label.as_deref(), Some("sparrow"));
        assert_eq!(dst.classes[0].probability, 0.91);
    }

    #[test]
    fn convert_audio_segment_preserves_top_k_order_and_none_labels() {
        let src = sparrow_engine::AudioSegment {
            start_time_s: 0.0,
            end_time_s: 5.0,
            confidence: 0.7,
            classes: vec![
                sparrow_engine::AudioClass {
                    class_idx: 10,
                    label: Some("sparrow".to_owned()),
                    probability: 0.7,
                },
                sparrow_engine::AudioClass {
                    class_idx: 11,
                    label: None,
                    probability: 0.2,
                },
                sparrow_engine::AudioClass {
                    class_idx: 12,
                    label: Some("warbler".to_owned()),
                    probability: 0.1,
                },
            ],
        };

        let dst = convert_audio_segment(&src);

        assert_eq!(dst.classes.len(), 3);
        assert_eq!(dst.confidence, dst.classes[0].probability);
        assert_eq!(dst.classes[0].class_idx, 10);
        assert_eq!(dst.classes[0].label.as_deref(), Some("sparrow"));
        assert_eq!(dst.classes[1].class_idx, 11);
        assert_eq!(dst.classes[1].label, None);
        assert_eq!(dst.classes[1].probability, 0.2);
        assert_eq!(dst.classes[2].class_idx, 12);
        assert_eq!(dst.classes[2].label.as_deref(), Some("warbler"));
    }

    #[test]
    fn convert_audio_segment_preserves_empty_classes() {
        let src = sparrow_engine::AudioSegment {
            start_time_s: 0.0,
            end_time_s: 1.0,
            confidence: 0.0,
            classes: Vec::new(),
        };

        let dst = convert_audio_segment(&src);

        assert_eq!(dst.start_time_s, 0.0);
        assert_eq!(dst.end_time_s, 1.0);
        assert_eq!(dst.confidence, 0.0);
        assert!(dst.classes.is_empty());
    }

    #[test]
    fn pyaudio_to_native_preserves_audio_result_fields() {
        let src = AudioResult {
            path: String::new(),
            model_id: "md-audiobirds-v1".to_owned(),
            duration_s: 3.2,
            sample_rate: 48_000,
            window_s: 1.0,
            stride_s: 0.3,
            processing_time_ms: 12.5,
            segments: vec![AudioSegment {
                start_time_s: 0.3,
                end_time_s: 1.3,
                confidence: 0.82,
                classes: vec![AudioClass {
                    class_idx: 4,
                    label: Some("sparrow".to_owned()),
                    probability: 0.82,
                }],
            }],
        };

        let dst = pyaudio_to_native(&src);

        assert_eq!(dst.duration_s, 3.2);
        assert_eq!(dst.sample_rate, 48_000);
        assert_eq!(dst.processing_time_ms, 12.5);
        assert_eq!(audio_result_visualization_timing(&src), (1.0, 0.3));
        assert_eq!(dst.segments.len(), 1);
        assert_eq!(dst.segments[0].start_time_s, 0.3);
        assert_eq!(dst.segments[0].classes[0].label.as_deref(), Some("sparrow"));
    }

    #[test]
    fn visualize_audio_unsupported_message_names_new_function() {
        assert!(VISUALIZE_AUDIO_UNSUPPORTED_MESSAGE.contains("visualize_audio()"));
    }

    #[test]
    fn resolve_audio_window_stride_applies_runtime_overrides() {
        assert_eq!(
            resolve_audio_window_stride(Some((1.0, 0.3)), None, None),
            (1.0, 0.3)
        );
        assert_eq!(
            resolve_audio_window_stride(Some((1.0, 0.3)), Some(0.1), Some(0.7)),
            (0.7, 0.1)
        );
        assert_eq!(
            resolve_audio_window_stride(None, Some(0.2), None),
            (DEFAULT_AUDIO_WINDOW_S, 0.2)
        );
    }

    #[test]
    fn audio_visualization_uses_result_timing_metadata() {
        let result = AudioResult {
            path: String::new(),
            model_id: "md-audiobirds-v1".to_owned(),
            duration_s: 2.0,
            sample_rate: 48_000,
            window_s: 0.7,
            stride_s: 0.1,
            processing_time_ms: 0.0,
            segments: vec![
                AudioSegment {
                    start_time_s: 0.0,
                    end_time_s: 1.0,
                    confidence: 1.0,
                    classes: Vec::new(),
                },
                AudioSegment {
                    start_time_s: 0.5,
                    end_time_s: 1.5,
                    confidence: 0.0,
                    classes: Vec::new(),
                },
                AudioSegment {
                    start_time_s: 1.0,
                    end_time_s: 2.0,
                    confidence: 0.0,
                    classes: Vec::new(),
                },
            ],
        };
        let (window_s, stride_s) = audio_result_visualization_timing(&result);
        assert_eq!((window_s, stride_s), (0.7, 0.1));

        let native = pyaudio_to_native(&result);
        let override_ranges =
            derive_audio_visualization_ranges(&native.segments, result.duration_s, stride_s);
        let manifest_default_ranges = derive_audio_visualization_ranges(
            &native.segments,
            result.duration_s,
            DEFAULT_AUDIO_STRIDE_S,
        );
        assert_ne!(override_ranges, manifest_default_ranges);
        assert_eq!(override_ranges[0].end_time_s, stride_s * 5.0);

        let spec = image::DynamicImage::new_rgb8(80, 16);
        let override_opts = sparrow_engine::viz::AudioLayersOpts {
            smooth: false,
            show_windows: true,
            window_s,
            stride_s,
        };
        let manifest_opts = sparrow_engine::viz::AudioLayersOpts {
            smooth: false,
            show_windows: true,
            window_s: DEFAULT_AUDIO_WINDOW_S,
            stride_s: DEFAULT_AUDIO_STRIDE_S,
        };
        let override_layers = sparrow_engine::viz::render_audio_layers(
            &spec,
            &native.segments,
            Some(&override_ranges),
            result.duration_s,
            &override_opts,
        );
        let manifest_layers = sparrow_engine::viz::render_audio_layers(
            &spec,
            &native.segments,
            Some(&manifest_default_ranges),
            result.duration_s,
            &manifest_opts,
        );

        assert_ne!(
            audio_layer_bytes(&override_layers, "04_full"),
            audio_layer_bytes(&manifest_layers, "04_full"),
            "range overlay must use AudioResult.stride_s, not the manifest default"
        );
        let override_windows = override_layers
            .iter()
            .find(|(name, _)| *name == "02_segments_windows")
            .expect("missing override windows layer")
            .1
            .height();
        let manifest_windows = manifest_layers
            .iter()
            .find(|(name, _)| *name == "02_segments_windows")
            .expect("missing manifest windows layer")
            .1
            .height();
        assert_ne!(
            override_windows, manifest_windows,
            "window lanes must use AudioResult.window_s/stride_s, not manifest defaults"
        );
    }

    #[test]
    fn audio_visualization_ranges_match_cli_slot_pipeline() {
        let spec = image::DynamicImage::new_rgb8(100, 20);
        let duration_s = 2.0;
        let stride_s = 0.5;
        let segments = vec![
            sparrow_engine::AudioSegment {
                start_time_s: 0.0,
                end_time_s: 1.0,
                confidence: 1.0,
                classes: Vec::new(),
            },
            sparrow_engine::AudioSegment {
                start_time_s: 0.5,
                end_time_s: 1.5,
                confidence: 0.0,
                classes: Vec::new(),
            },
            sparrow_engine::AudioSegment {
                start_time_s: 1.0,
                end_time_s: 2.0,
                confidence: 0.0,
                classes: Vec::new(),
            },
        ];

        let cli_slots =
            sparrow_engine::viz::segments_to_overlap_mean_slots(&segments, duration_s, stride_s);
        let cli_high_conf_slots: Vec<sparrow_engine::AudioSegment> = cli_slots
            .into_iter()
            .filter(|s| s.confidence >= VIZ_MERGE_THRESHOLD)
            .collect();
        let cli_ranges =
            sparrow_engine::detect_audio::merge_segments(&cli_high_conf_slots, stride_s + 1e-3);
        let binding_ranges = derive_audio_visualization_ranges(&segments, duration_s, stride_s);
        let raw_merge_ranges =
            sparrow_engine::detect_audio::merge_segments(&segments, stride_s + 1e-3);

        assert_eq!(binding_ranges, cli_ranges);
        assert_eq!(binding_ranges.len(), 1);
        assert_eq!(binding_ranges[0].start_time_s, 0.0);
        assert_eq!(binding_ranges[0].end_time_s, stride_s);
        assert_ne!(raw_merge_ranges, cli_ranges);

        let opts = sparrow_engine::viz::AudioLayersOpts {
            smooth: false,
            show_windows: false,
            window_s: 1.0,
            stride_s,
        };
        let cli_layers = sparrow_engine::viz::render_audio_layers(
            &spec,
            &segments,
            Some(&cli_ranges),
            duration_s,
            &opts,
        );
        let binding_layers = sparrow_engine::viz::render_audio_layers(
            &spec,
            &segments,
            Some(&binding_ranges),
            duration_s,
            &opts,
        );
        let raw_layers = sparrow_engine::viz::render_audio_layers(
            &spec,
            &segments,
            Some(&raw_merge_ranges),
            duration_s,
            &opts,
        );

        assert_eq!(
            audio_layer_bytes(&binding_layers, "04_full"),
            audio_layer_bytes(&cli_layers, "04_full")
        );
        assert_ne!(
            audio_layer_bytes(&raw_layers, "04_full"),
            audio_layer_bytes(&cli_layers, "04_full"),
            "raw segment merging should not silently match the CLI-shaped overlay"
        );
    }

    #[test]
    fn render_audio_layers_returns_expected_layer_counts() {
        let spec = image::DynamicImage::new_rgb8(120, 64);
        let segments = vec![sparrow_engine::AudioSegment {
            start_time_s: 0.0,
            end_time_s: 1.0,
            confidence: 0.91,
            classes: Vec::new(),
        }];
        let ranges = vec![sparrow_engine::AudioRange {
            start_time_s: 0.0,
            end_time_s: 1.0,
            max_confidence: 0.91,
            class: None,
        }];

        let base_opts = sparrow_engine::viz::AudioLayersOpts {
            smooth: false,
            show_windows: false,
            window_s: 1.0,
            stride_s: 0.3,
        };
        let base =
            sparrow_engine::viz::render_audio_layers(&spec, &segments, None, 2.0, &base_opts);
        assert_eq!(base.len(), 3);
        assert_eq!(
            base.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            vec!["01_spec", "02_segments", "03_heatmap"]
        );

        let with_ranges = sparrow_engine::viz::render_audio_layers(
            &spec,
            &segments,
            Some(&ranges),
            2.0,
            &base_opts,
        );
        assert_eq!(with_ranges.len(), 4);
        assert_eq!(with_ranges.last().map(|(name, _)| *name), Some("04_full"));

        let window_opts = sparrow_engine::viz::AudioLayersOpts {
            show_windows: true,
            ..base_opts
        };
        let with_windows_and_ranges = sparrow_engine::viz::render_audio_layers(
            &spec,
            &segments,
            Some(&ranges),
            2.0,
            &window_opts,
        );
        assert_eq!(with_windows_and_ranges.len(), 5);
        assert_eq!(
            with_windows_and_ranges
                .iter()
                .map(|(name, _)| *name)
                .collect::<Vec<_>>(),
            vec![
                "01_spec",
                "02_segments",
                "02_segments_windows",
                "03_heatmap",
                "04_full",
            ]
        );
    }

    // --- convert_model_type ---

    #[test]
    fn convert_model_type_all_variants() {
        assert_eq!(convert_model_type(ModelType::Detector), "detector");
        assert_eq!(
            convert_model_type(ModelType::OverheadDetector),
            "overhead_detector"
        );
        assert_eq!(convert_model_type(ModelType::Classifier), "classifier");
        assert_eq!(
            convert_model_type(ModelType::AudioDetector),
            "audio_detector"
        );
        assert_eq!(
            convert_model_type(ModelType::AudioClassifier),
            "audio_classifier"
        );
    }

    // --- convert_model_info ---

    #[test]
    fn convert_model_info_maps_fields() {
        let src = sparrow_engine::ModelInfo {
            id: "mdv6".to_owned(),
            path: PathBuf::from("/models/mdv6"),
            model_type: ModelType::Detector,
            default: true,
            version: None,
            description: None,
            onnx_sha256: None,
            onnx_size_bytes: None,
            embedding_version: None,
            embedding_dim: None,
            normalized: None,
            embedding_metric: None,
        };
        let dst = convert_model_info(&src);
        assert_eq!(dst.id, "mdv6");
        assert_eq!(dst.model_type, "detector");
        assert!(dst.default);
    }

    #[test]
    fn convert_model_info_non_default() {
        let src = sparrow_engine::ModelInfo {
            id: "speciesnet".to_owned(),
            path: PathBuf::from("/models/speciesnet"),
            model_type: ModelType::Classifier,
            default: false,
            version: None,
            description: None,
            onnx_sha256: None,
            onnx_size_bytes: None,
            embedding_version: None,
            embedding_dim: None,
            normalized: None,
            embedding_metric: None,
        };
        let dst = convert_model_info(&src);
        assert_eq!(dst.id, "speciesnet");
        assert_eq!(dst.model_type, "classifier");
        assert!(!dst.default);
    }

    #[test]
    fn visualize_detect_result_uses_detect_model_type() {
        let result = DetectResult {
            path: String::new(),
            model_type: ModelType::OverheadDetector,
            model_id: "owl-t".to_owned(),
            image_size: (32, 32),
            processing_time_ms: 0.0,
            detections: Vec::new(),
        };
        let opts = visualize_render_opts(detect_visualization_model_type(&result), false);
        assert_eq!(opts.model_type, ModelType::OverheadDetector);
        assert!(!opts.show_labels);
    }

    #[test]
    fn visualize_pipeline_result_uses_detector_model_type() {
        let result = PipelineResult {
            path: String::new(),
            pipeline_id: "overhead-pipeline".to_owned(),
            image_size: (32, 32),
            processing_time_ms: 0.0,
            detections: Vec::new(),
            stage_provenance: PipelineProvenance {
                detector: PipelineStageProvenance {
                    model_id: "owl-t".to_string(),
                    model_version: None,
                    model_hash: None,
                },
                classifier: None,
            },
            model_type: ModelType::OverheadDetector,
        };
        let opts = visualize_render_opts(pipeline_visualization_model_type(&result), false);
        assert_eq!(opts.model_type, ModelType::OverheadDetector);
        assert!(!opts.show_labels);
    }

    #[test]
    fn visualize_bbox_result_types_keep_bbox_dispatch() {
        let opts = visualize_render_opts(bbox_visualization_model_type(), true);
        assert_eq!(opts.model_type, ModelType::Detector);
        assert!(opts.show_labels);
    }

    // --- device_from_str → Device::Display round-trip ---

    #[test]
    fn device_roundtrip() {
        for input in &["auto", "cpu", "cuda:0", "cuda:2"] {
            let dev = device_from_str(input).unwrap();
            let s = dev.to_string();
            assert_eq!(&s, *input);
        }
    }

    // --- viz_output_extension (PS4 regression — inquisitor F2) ---
    //
    // Pins the PS3 emission set (Jpeg, Png) to its on-disk extension. If PS3
    // (reviewer commit `e473207`) is ever extended to emit a new format, the
    // production match in `visualize()` AND `viz_output_extension` must both
    // be updated. The `_` arm covers `image::ImageFormat`'s `#[non_exhaustive]`
    // marker — production keeps a silent `"png"` fallback (safer than a
    // panic through the PyO3 boundary); the extension-new-format test below
    // serves as the trigger to re-examine the mapping.

    #[test]
    fn viz_output_extension_jpeg_yields_jpg() {
        assert_eq!(viz_output_extension(image::ImageFormat::Jpeg), "jpg");
    }

    #[test]
    fn viz_output_extension_png_yields_png() {
        assert_eq!(viz_output_extension(image::ImageFormat::Png), "png");
    }

    #[test]
    fn viz_output_extension_is_always_lowercase() {
        // Post-PS4 guarantee: the saved filename's extension is lowercase
        // regardless of the input path's case. `fake.JPG` → `fmt=Jpeg` →
        // extension `"jpg"` (not `"JPG"`).
        let ext_jpeg = viz_output_extension(image::ImageFormat::Jpeg);
        let ext_png = viz_output_extension(image::ImageFormat::Png);
        assert_eq!(ext_jpeg, ext_jpeg.to_lowercase());
        assert_eq!(ext_png, ext_png.to_lowercase());
    }

    #[test]
    fn viz_output_extension_unknown_format_falls_back_to_png() {
        // WARNING — documentation anchor, NOT an active drift guard.
        //
        // This test asserts the current fallback behavior (`_ => "png"`) for
        // formats that PS3 does NOT currently emit. If PS3 is later extended
        // to emit any of these variants (e.g. `Some("bmp") => Bmp`) and
        // `viz_output_extension` is NOT updated to match, this test STILL
        // PASSES — the helper hits the same `_ => "png"` arm, the assertion
        // still holds, and the silent MIME mismatch (BMP bytes in `.png`
        // file) reaches users unnoticed.
        //
        // To convert this into an active drift guard, parametrize over every
        // `image::ImageFormat` variant PS3 can actually produce and assert
        // the exact MIME correspondence — drift would then fail at compile
        // time via the `#[non_exhaustive]` match. Tracked as a Phase 3.5
        // improvement (kept light for R1 per inquisitor agreement).
        //
        // Active guards remain tests #1 (Jpeg → "jpg"), #2 (Png → "png"),
        // and #3 (always-lowercase). Those catch the common drift modes.
        assert_eq!(viz_output_extension(image::ImageFormat::Bmp), "png");
        assert_eq!(viz_output_extension(image::ImageFormat::Tiff), "png");
        assert_eq!(viz_output_extension(image::ImageFormat::WebP), "png");
    }

    #[test]
    fn python_engine_detect_audio_accepts_frame_ensemble() {
        if std::env::var_os("ORT_LIB_LOCATION").is_none()
            && std::env::var_os("ORT_DYLIB_PATH").is_none()
            && std::env::var_os("ORT_CAPI").is_none()
        {
            return;
        }
        let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("workspace")
            .to_path_buf();
        let fixture =
            workspace.join("sparrow-engine-core/tests/fixtures/audio/frame_ensemble_tiny");
        let model_root = workspace
            .join("target")
            .join(format!("python-audio-ensemble-{}", std::process::id()));
        let installed = model_root.join("frame-ensemble-tiny");
        let _ = std::fs::remove_dir_all(&model_root);
        std::fs::create_dir_all(&installed).expect("create model dir");
        for entry in std::fs::read_dir(&fixture).expect("read fixture") {
            let entry = entry.expect("fixture entry");
            std::fs::copy(entry.path(), installed.join(entry.file_name())).expect("copy fixture");
        }

        let engine =
            PyEngine::new("cpu", model_root.to_str().expect("model root")).expect("engine");
        Python::initialize();
        Python::attach(|py| {
            let results = engine
                .detect_audio(
                    py,
                    vec![fixture.join("input.wav").display().to_string()],
                    "frame-ensemble-tiny",
                    None,
                    None,
                    None,
                    None,
                )
                .expect("Python audio ensemble inference");
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].segments.len(), 7);
            assert_eq!(results[0].model_id, "frame-ensemble-tiny");
        });
        drop(engine);
        let _ = std::fs::remove_dir_all(model_root);
    }
}
