//! Runs the real `kthermo-cli` program.

use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn cli(args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_kthermo-cli"));
    cmd.args(args)
        .env("KREATE_BRIDGE_FILE", "/nonexistent/kreate-bridge.json")
        .env("KTHERMO_BRIDGE_FILE", "/nonexistent/kthermo-bridge.json");
    cmd
}

fn run(args: &[&str]) -> Output {
    cli(args).output().unwrap()
}

fn json(args: &[&str]) -> Value {
    let out = run(args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{args:?}: {stderr}");
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{args:?}: {e}"))
}

/// The arguments are refused: exit code 2, nothing on stdout, and an explanation naming `about`.
fn refused(args: &[&str], about: &str) {
    let out = run(args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
    assert!(out.stdout.is_empty(), "{args:?}");
    assert!(stderr.contains(about), "{args:?}: {stderr}");
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kthermo-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn unknown_words_are_errors_instead_of_other_calculations() {
    refused(&["cycel"], "cycel");
    refused(&["cycle", "kalina"], "kalina");
    refused(&["state", "Watre", "101325", "300"], "Watre");
    refused(&["thermal3d", "out.glb"], "out.glb");
    refused(&["convergence", "Gpu"], "Gpu");
    refused(&["doe", "Cpu", "Colour"], "Colour");
    refused(&["fan-pq", "Cpu", "60mm"], "60mm");
    refused(&["thermal3d", "Cpu", "--velocty", "2"], "--velocty");
    refused(&["benchmark", "--csv", "x.csv"], "--csv");
    refused(&["update", "--aply"], "--aply");
    refused(&["cycle", "otto", "diesel"], "diesel");
}

#[test]
fn unusable_numbers_and_missing_values_are_errors() {
    refused(&["state", "Water", "8e6x", "773"], "8e6x");
    refused(&["state", "Water", "101325", "NaN"], "NaN");
    refused(&["state", "Water", "-5", "300"], "-5");
    refused(&["psychro", "30", "650"], "650");
    refused(&["psychro", "30", "50", "cold"], "cold");
    refused(&["thermal3d", "Cpu", "--velocity", "fast"], "fast");
    refused(&["thermal3d", "Cpu", "--velocity"], "--velocity");
    refused(&["thermal3d", "Cpu", "--html", "--cfd"], "--html");
    refused(&["kreate-battery", "2.5"], "2.5");
    refused(&["kreate-battery", "9", "9"], "9");
    refused(&["flow-net", "0"], "0");
    refused(&["cad-inspect"], "cad-inspect");
}

#[test]
fn a_file_that_cannot_be_written_is_found_before_the_calculation() {
    let missing = folder("missing").join("nowhere").join("out.csv");
    let missing = missing.to_str().unwrap();
    refused(&["thermal3d", "Cpu", "--csv", missing], missing);
    refused(&["doe", "Cpu", "--csv", missing], missing);
    refused(&["jedec", "Cpu", "--csv", missing], missing);
    refused(&["rc", "Cpu", "--spice", missing], missing);
    refused(&["benchmark", "--html", missing], missing);
}

#[test]
fn help_and_version_are_answered_everywhere() {
    let version = run(&["--version"]);
    assert_eq!(
        String::from_utf8(version.stdout).unwrap().trim(),
        concat!("kthermo-cli ", env!("CARGO_PKG_VERSION"))
    );
    for args in [
        &["--help"][..],
        &["help"],
        &[],
        &["benchmark", "--help"],
        &["thermal3d", "Cpu", "-h"],
    ] {
        let out = run(args);
        assert!(out.status.success(), "{args:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("kthermo-cli thermal3d"), "{args:?}");
    }
}

#[test]
fn every_documented_name_selects_its_own_model() {
    let efficiency = |kind: &str| json(&["cycle", kind])["summary_en"].clone();
    let kinds = [
        "Rankine", "Brayton", "Turbojet", "CCGT", "sCO2", "ORC", "VCC", "Otto", "Diesel",
        "Stirling",
    ];
    let mut seen: Vec<Value> = kinds.iter().map(|k| efficiency(k)).collect();
    assert_eq!(efficiency("combined-cycle"), seen[3]);
    assert_eq!(json(&["cycle"])["summary_en"], seen[0]);
    seen.dedup();
    assert_eq!(seen.len(), kinds.len());

    // `rc`, `jedec` and `fan-pq` used to answer `Pipe` with the numbers of the CPU cooler.
    let pipe = json(&["fan-pq", "Pipe", "80mm"]);
    let cpu = json(&["fan-pq", "Cpu", "80mm"]);
    assert_ne!(pipe, cpu);
    assert_eq!(cpu, json(&["fan-pq"]));
}

#[test]
fn numbers_are_read_as_given() {
    let cold = json(&["psychro", "-10", "80"]);
    assert!((cold["t_db_c"].as_f64().unwrap() + 10.0).abs() < 1e-9);
    let st = json(&["state", "Water", "8000000", "773.15"]);
    assert_eq!(st, json(&["state", "steam", "8e6", "773.15"]));
}

#[test]
fn output_files_are_written_wherever_they_are_named() {
    let dir = folder("files");
    let at = |name: &str| dir.join(name).to_str().unwrap().to_string();
    let csv = format!("--csv={}", at("r.csv"));
    json(&[
        "thermal3d",
        "Cpu",
        "--cfd",
        &at("r.glb"),
        &csv,
        "--html",
        &at("r.html"),
    ]);
    assert_eq!(&std::fs::read(dir.join("r.glb")).unwrap()[..4], b"glTF");
    for name in ["r.csv", "r.html"] {
        assert!(
            std::fs::metadata(dir.join(name)).unwrap().len() > 100,
            "{name}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_reader_that_stops_early_is_no_crash() {
    let mut child = cli(&["cycle", "ccgt"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert_ne!(out.status.code(), Some(101));
}

#[cfg(unix)]
#[test]
fn an_argument_that_is_not_text_is_refused() {
    use std::os::unix::ffi::OsStrExt;
    let out = cli(&["cad-inspect"])
        .arg(std::ffi::OsStr::from_bytes(b"part\xff.step"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
}
