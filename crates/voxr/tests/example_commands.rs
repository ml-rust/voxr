//! The `cargo run` line in each example's header names only features this
//! crate declares. cargo refuses an unknown feature, so a renamed feature
//! otherwise leaves every copied command broken.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Keys of the `[features]` table in this crate's manifest.
fn declared_features(manifest: &str) -> BTreeSet<&str> {
    manifest
        .lines()
        .skip_while(|line| line.trim() != "[features]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .filter(|line| !line.starts_with(['#', ' ', ']']))
        .filter_map(|line| line.split_once(" = "))
        .map(|(name, _)| name)
        .collect()
}

fn rust_files(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("examples directory") {
        let path = entry.expect("directory entry").path();
        if path.is_dir() {
            rust_files(&path, found);
        } else if path.extension().is_some_and(|e| e == "rs") {
            found.push(path);
        }
    }
}

#[test]
fn example_commands_name_declared_features() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = std::fs::read_to_string(root.join("Cargo.toml")).expect("Cargo.toml");
    let declared = declared_features(&manifest);
    let mut files = Vec::new();
    rust_files(&root.join("examples"), &mut files);

    let mut checked = 0;
    let mut unknown = Vec::new();
    for file in &files {
        let source = std::fs::read_to_string(file).expect("example source");
        for line in source.lines().filter(|l| l.contains("cargo run")) {
            let mut words = line.split_whitespace();
            if !words.any(|word| word == "--features") {
                continue;
            }
            for feature in words.next().unwrap_or_default().split(',') {
                checked += 1;
                if !declared.contains(feature) {
                    unknown.push(format!("{}: {feature}", file.display()));
                }
            }
        }
    }
    assert!(checked > 0, "no `cargo run --features` line found");
    assert!(
        unknown.is_empty(),
        "undeclared features:\n{}",
        unknown.join("\n")
    );
}
