//! `spe detect --root INPUT --sort-output DEST` CLI integration tests
//! (SPARROW-Engine issue #28: separate detection / no-detection images).
//!
//! Strategy: spawn the real `spe` binary with a real detector on a small tree
//! of copies of a camera-trap image (animal) and uniform grey JPEGs (empty).
//! The sort must:
//!
//! - copy each image to `DEST/detected/<path relative to INPUT>` when the
//!   detector returned at least one detection above the threshold, otherwise
//!   to `DEST/empty/<relative path>`; copies are byte-identical;
//! - leave INPUT untouched (copy, never move);
//! - only descend into subdirectories with `--recursive`;
//! - never overwrite an existing file under DEST (the run fails instead);
//! - not re-ingest its own output when DEST lies inside INPUT;
//! - never write outside DEST, even when INPUT contains a symlink that
//!   points elsewhere.
//!
//! The pre-existing positional form `spe detect <inputs...>` stays valid and
//! does not sort anything.
//!
//! Requirements (the tests skip with a message when absent; set
//! `SPARROW_ENGINE_E2E_FORCE_FIXTURE=1` to make a missing fixture fatal):
//! - detector `MDV6-yolov10-e` (override `SPARROW_ENGINE_TEST_DETECTOR`) under
//!   `SPARROW_ENGINE_MODEL_DIR` (default `$HOME/.sparrow-engine/models`);
//! - an animal image at `SPARROW_ENGINE_TEST_IMAGE` (e.g. the tutorial `deer.jpg`);
//! - the ORT runtime environment from `scripts/ort-env.sh`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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
    for (p, label) in [
        (
            model_dir.join(&model).join("manifest.toml"),
            "detector manifest",
        ),
        (animal.clone(), "animal image"),
    ] {
        if !p.exists() {
            if force_fixture() {
                panic!(
                    "missing {label} {} (SPARROW_ENGINE_E2E_FORCE_FIXTURE=1)",
                    p.display()
                );
            }
            eprintln!("skipping: missing {label} {}", p.display());
            return None;
        }
    }
    Some(Fixture {
        model_dir,
        model,
        animal,
    })
}

fn spe_bin() -> &'static str {
    #[cfg(feature = "cpu")]
    let bin = env!("CARGO_BIN_EXE_spe");
    #[cfg(feature = "gpu")]
    let bin = env!("CARGO_BIN_EXE_spe-gpu");
    bin
}

fn run_detect(fx: &Fixture, args: &[&std::ffi::OsStr]) -> Output {
    let mut cmd = Command::new(spe_bin());
    cmd.arg("--quiet")
        .arg("--model-dir")
        .arg(&fx.model_dir)
        .arg("detect")
        .arg("--model")
        .arg(&fx.model)
        .args(args);
    eprintln!("running: {cmd:?}");
    let out = cmd.output().expect("failed to spawn spe binary");
    eprintln!("stderr:\n{}", String::from_utf8_lossy(&out.stderr));
    out
}

fn write_grey_jpeg(path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::RgbImage::from_pixel(640, 480, image::Rgb([128, 128, 128]))
        .save(path)
        .expect("write grey jpeg");
}

fn copy_animal(fx: &Fixture, path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::copy(&fx.animal, path).expect("copy animal image");
}

/// Every regular file under `dir` (symlinks are not followed), keyed by its
/// path relative to `dir`, with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let ty = entry.file_type().unwrap();
            let p = entry.path();
            if ty.is_dir() {
                walk(base, &p, out);
            } else if ty.is_file() {
                out.insert(
                    p.strip_prefix(base).unwrap().to_path_buf(),
                    std::fs::read(&p).unwrap(),
                );
            }
        }
    }
    let mut out = BTreeMap::new();
    if dir.exists() {
        walk(dir, dir, &mut out);
    }
    out
}

fn rel(p: &str) -> PathBuf {
    PathBuf::from(p)
}

/// INPUT tree: `deer.jpg`, `blank.jpg`, `sub/deer2.jpg`, `sub/blank2.jpg`.
fn make_tree(fx: &Fixture, root: &Path) {
    copy_animal(fx, &root.join("deer.jpg"));
    write_grey_jpeg(&root.join("blank.jpg"));
    copy_animal(fx, &root.join("sub/deer2.jpg"));
    write_grey_jpeg(&root.join("sub/blank2.jpg"));
}

#[test]
fn sort_output_recursive_copies_by_detection_and_keeps_originals() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let (root, dest) = (tmp.path().join("in"), tmp.path().join("out"));
    make_tree(&fx, &root);
    let before = snapshot(&root);

    let out = run_detect(
        &fx,
        &[
            "--root".as_ref(),
            root.as_os_str(),
            "--sort-output".as_ref(),
            dest.as_os_str(),
            "--recursive".as_ref(),
        ],
    );

    assert!(out.status.success(), "exit {}", out.status);
    assert_eq!(snapshot(&root), before, "INPUT must not change");
    let sorted = snapshot(&dest);
    let expected: BTreeMap<PathBuf, Vec<u8>> = [
        ("detected/deer.jpg", "deer.jpg"),
        ("detected/sub/deer2.jpg", "sub/deer2.jpg"),
        ("empty/blank.jpg", "blank.jpg"),
        ("empty/sub/blank2.jpg", "sub/blank2.jpg"),
    ]
    .into_iter()
    .map(|(d, s)| (rel(d), before[&rel(s)].clone()))
    .collect();
    assert_eq!(
        sorted.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    assert!(
        sorted == expected,
        "copies must be byte-identical to the originals"
    );
}

#[test]
fn sort_output_without_recursive_skips_subdirectories() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let (root, dest) = (tmp.path().join("in"), tmp.path().join("out"));
    make_tree(&fx, &root);

    let out = run_detect(
        &fx,
        &[
            "--root".as_ref(),
            root.as_os_str(),
            "--sort-output".as_ref(),
            dest.as_os_str(),
        ],
    );

    assert!(out.status.success(), "exit {}", out.status);
    let keys: Vec<PathBuf> = snapshot(&dest).into_keys().collect();
    assert_eq!(keys, vec![rel("detected/deer.jpg"), rel("empty/blank.jpg")]);
}

#[test]
fn sort_output_bucket_follows_threshold() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let (root, dest) = (tmp.path().join("in"), tmp.path().join("out"));
    copy_animal(&fx, &root.join("deer.jpg"));

    // The animal scores below 0.999, so nothing counts as a detection.
    let out = run_detect(
        &fx,
        &[
            "--root".as_ref(),
            root.as_os_str(),
            "--sort-output".as_ref(),
            dest.as_os_str(),
            "--threshold".as_ref(),
            "0.999".as_ref(),
        ],
    );

    assert!(out.status.success(), "exit {}", out.status);
    let keys: Vec<PathBuf> = snapshot(&dest).into_keys().collect();
    assert_eq!(keys, vec![rel("empty/deer.jpg")]);
}

#[test]
fn sort_output_never_overwrites_existing_destination_file() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let (root, dest) = (tmp.path().join("in"), tmp.path().join("out"));
    copy_animal(&fx, &root.join("deer.jpg"));
    let existing = dest.join("detected/deer.jpg");
    std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
    std::fs::write(&existing, b"user data").unwrap();
    let before = snapshot(&root);

    let out = run_detect(
        &fx,
        &[
            "--root".as_ref(),
            root.as_os_str(),
            "--sort-output".as_ref(),
            dest.as_os_str(),
        ],
    );

    assert_eq!(
        std::fs::read(&existing).unwrap(),
        b"user data",
        "existing file overwritten"
    );
    assert!(
        !out.status.success(),
        "a destination collision must fail the run"
    );
    // The failure must report the collision itself, not an unrelated error.
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains(existing.to_str().unwrap()),
        "error must name the existing destination {}",
        existing.display()
    );
    assert_eq!(snapshot(&root), before, "INPUT must not change");
}

#[test]
fn sort_output_inside_root_is_not_reingested() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("in");
    let dest = root.join("sorted");
    copy_animal(&fx, &root.join("deer.jpg"));
    write_grey_jpeg(&root.join("blank.jpg"));
    // Output of an earlier run into the same DEST.
    copy_animal(&fx, &dest.join("detected/earlier.jpg"));
    let earlier = std::fs::read(dest.join("detected/earlier.jpg")).unwrap();

    let out = run_detect(
        &fx,
        &[
            "--root".as_ref(),
            root.as_os_str(),
            "--sort-output".as_ref(),
            dest.as_os_str(),
            "--recursive".as_ref(),
        ],
    );

    assert!(out.status.success(), "exit {}", out.status);
    let sorted = snapshot(&dest);
    let keys: Vec<&PathBuf> = sorted.keys().collect();
    assert_eq!(
        keys,
        vec![
            &rel("detected/deer.jpg"),
            &rel("detected/earlier.jpg"),
            &rel("empty/blank.jpg")
        ],
        "files already under DEST must not be detected and copied again"
    );
    assert_eq!(sorted[&rel("detected/earlier.jpg")], earlier);
}

#[cfg(unix)]
#[test]
fn sort_output_never_writes_outside_dest() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let (root, dest, outside) = (
        tmp.path().join("in"),
        tmp.path().join("out"),
        tmp.path().join("outside"),
    );
    copy_animal(&fx, &root.join("deer.jpg"));
    copy_animal(&fx, &outside.join("deer.jpg"));
    std::os::unix::fs::symlink(&outside, root.join("link")).unwrap();
    std::os::unix::fs::symlink(outside.join("deer.jpg"), root.join("file_link.jpg")).unwrap();
    let outside_before = snapshot(&outside);
    let root_before = snapshot(&root);

    let out = run_detect(
        &fx,
        &[
            "--root".as_ref(),
            root.as_os_str(),
            "--sort-output".as_ref(),
            dest.as_os_str(),
            "--recursive".as_ref(),
        ],
    );

    assert!(out.status.success(), "exit {}", out.status);
    assert_eq!(snapshot(&outside), outside_before, "wrote outside DEST");
    assert_eq!(snapshot(&root), root_before, "INPUT must not change");
    let top: Vec<PathBuf> = std::fs::read_dir(tmp.path())
        .unwrap()
        .map(|e| PathBuf::from(e.unwrap().file_name()))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(
        top,
        vec![rel("in"), rel("out"), rel("outside")],
        "wrote outside DEST"
    );
    let sorted = snapshot(&dest);
    assert!(sorted.contains_key(&rel("detected/deer.jpg")));
    for key in sorted.keys() {
        assert!(
            key.starts_with("detected") || key.starts_with("empty"),
            "unexpected output {}",
            key.display()
        );
        assert!(
            key.components()
                .all(|c| matches!(c, std::path::Component::Normal(_))),
            "output path escapes its bucket: {}",
            key.display()
        );
    }
}

#[test]
fn positional_detect_still_exports_without_sorting() {
    let Some(fx) = fixture() else { return };
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("in");
    copy_animal(&fx, &root.join("deer.jpg"));
    write_grey_jpeg(&root.join("blank.jpg"));
    let export = tmp.path().join("results.json");
    let before = snapshot(tmp.path());

    let out = run_detect(
        &fx,
        &[
            root.as_os_str(),
            "--export-format".as_ref(),
            "megadet".as_ref(),
            "--export-output".as_ref(),
            export.as_os_str(),
        ],
    );

    assert!(out.status.success(), "exit {}", out.status);
    let doc: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&export).unwrap()).expect("megadet JSON");
    let images = doc["images"].as_array().unwrap();
    assert_eq!(images.len(), 2);
    let mut after = snapshot(tmp.path());
    after.remove(&rel("results.json"));
    assert_eq!(
        after, before,
        "positional detect must only write the export file"
    );
}
