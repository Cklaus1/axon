//! The crate boundary: `axon-forge-intel` stays free of Compute Fabric, and
//! this adapter contains no route to a plain child process.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn read(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// `Cargo.lock` as package name -> dependency names (workspace packages have
/// one entry each; a versioned dependency is written `name version`).
fn lock_graph() -> BTreeMap<String, Vec<String>> {
    let mut graph: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut name: Option<String> = None;
    let mut in_dependencies = false;
    for line in read("../../Cargo.lock").lines() {
        let line = line.trim();
        if line == "[[package]]" {
            name = None;
            in_dependencies = false;
        } else if let Some(n) = line.strip_prefix("name = ") {
            let n = n.trim_matches('"').to_string();
            graph.entry(n.clone()).or_default();
            name = Some(n);
        } else if line == "dependencies = [" {
            in_dependencies = true;
        } else if line == "]" {
            in_dependencies = false;
        } else if in_dependencies {
            let dependency = line.trim_matches(|c| c == '"' || c == ',');
            let dependency = dependency.split(' ').next().unwrap().to_string();
            graph
                .get_mut(name.as_ref().expect("a dependency list follows a name"))
                .unwrap()
                .push(dependency);
        }
    }
    graph
}

fn closure(graph: &BTreeMap<String, Vec<String>>, root: &str) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut todo = vec![root.to_string()];
    while let Some(package) = todo.pop() {
        for dependency in graph
            .get(&package)
            .unwrap_or_else(|| panic!("{package} is not in Cargo.lock"))
        {
            if seen.insert(dependency.clone()) {
                todo.push(dependency.clone());
            }
        }
    }
    seen
}

#[test]
fn forge_intel_does_not_depend_on_fabric_cortex_or_os() {
    let graph = lock_graph();
    assert!(graph.len() > 100, "only {} packages read", graph.len());

    // The walk sees what it must: this crate does reach all three.
    let adapter = closure(&graph, "axon-forge-fabric");
    for reached in ["axon-forge-intel", "axon-fabric", "axon-cortex", "axon-os"] {
        assert!(adapter.contains(reached), "the walk missed {reached}");
    }

    // `Cargo.lock` lists dev-dependencies too, so this is the closure of
    // everything any target of `axon-forge-intel` links.
    let forge = closure(&graph, "axon-forge-intel");
    for forbidden in [
        "axon-fabric",
        "axon-cortex",
        "axon-os",
        "axon-forge-fabric",
        "axon-loop",
        "axon-loop-contracts",
    ] {
        assert!(
            !forge.contains(forbidden),
            "axon-forge-intel depends on {forbidden}"
        );
    }
    let manifest = read("../axon-forge-intel/Cargo.toml");
    for forbidden in ["axon-fabric", "axon-cortex", "axon-os", "axon-forge-fabric"] {
        assert!(
            !manifest.contains(forbidden),
            "Cargo.toml names {forbidden}"
        );
    }
}

#[test]
fn the_adapter_has_no_route_to_a_plain_child_process() {
    let source = read("src/lib.rs");
    assert!(
        source.contains("axon_fabric::submit"),
        "the source was not read"
    );
    // Spelled in pieces so this file does not contain the text it looks for.
    for forbidden in [
        concat!("Command", "::new"),
        concat!("std::", "process"),
        concat!("Group", "Runner"),
        concat!("axon_", "jobctl"),
    ] {
        assert!(
            !source.contains(forbidden),
            "src/lib.rs contains {forbidden:?}: the adapter runs nothing itself"
        );
    }
    let manifest = read("Cargo.toml");
    assert!(!manifest.contains("axon-jobctl"), "{manifest}");
}

/// The operations Forge must not expose (vector I031; the same words the
/// `axon-forge-intel` scan uses, which reads that crate's sources only).
const AUTHORITY_WORDS: [&str; 6] = [
    "register", "promote", "approve", "activate", "release", "admit",
];

/// Whether a function name is, or has a `_`-separated segment that is, one of
/// the authority words.
fn names_authority(name: &str) -> bool {
    name.split('_')
        .any(|segment| AUTHORITY_WORDS.contains(&segment.to_ascii_lowercase().as_str()))
}

/// The name after each `fn` keyword, line comments removed.
fn function_names(source: &str) -> Vec<String> {
    let mut names = vec![];
    for line in source.lines() {
        let code = line.split("//").next().unwrap();
        let mut words = code
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|w| !w.is_empty());
        while let Some(word) = words.next() {
            if word == "fn" {
                names.extend(words.next().map(str::to_string));
            }
        }
    }
    names
}

#[test]
fn i031_the_adapter_declares_no_authority_operation() {
    // The scan sees what it must.
    assert_eq!(
        function_names("pub fn run(&self) {} // fn admit()\nfn register_check() {}\n"),
        ["run", "register_check"]
    );
    assert!(names_authority("register_check") && names_authority("Admit"));
    assert!(!names_authority("registered") && !names_authority("run_recorded"));

    let mut names = function_names(&read("src/lib.rs"));
    names.extend(function_names(&read("src/snapshot.rs")));
    assert!(
        names.len() >= 12,
        "only {} functions read: {names:?}",
        names.len()
    );
    let hits: Vec<&String> = names.iter().filter(|n| names_authority(n)).collect();
    assert!(
        hits.is_empty(),
        "I031: authority operations exposed: {hits:?}"
    );
    let mut sources: Vec<_> = std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("src"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    sources.sort();
    assert_eq!(sources, ["lib.rs", "snapshot.rs"], "a new source file is not scanned");
}
