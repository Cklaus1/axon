//! FI-1: the package-level vectors (I031, I032) and package drift.
//!
//! These read tracked files only: the crate's own sources, the PKG directory
//! and the v0.3 schema directory `INPUT_LOCK.json` names.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use common::{docs_dir, pkg_dir, read_json, read_text};

// ------------------------------------------------------------------ I031

/// The operations Forge must not expose.
const AUTHORITY_WORDS: [&str; 6] = [
    "register", "promote", "approve", "activate", "release", "admit",
];

/// Data names a PKG schema mandates. They are property names and enumeration
/// values, never operations, and so are outside the scan; the test proves each
/// one is in a schema.
const SCHEMA_DATA_NAMES: [&str; 4] = [
    "register",
    "max_register_bytes",
    "activation_read",
    "is_admission",
];

/// Measured at FI-1: 139 `fn` declarations in `src/`. A scan that finds fewer
/// is not reading the crate.
const SCANNED_FUNCTIONS_FLOOR: usize = 130;

/// Whether an identifier or CLI token names an authority operation: the whole
/// token, or a whole `_`- or `-`-separated segment, equals one of the words.
fn names_authority(token: &str) -> bool {
    token
        .split(['_', '-'])
        .any(|segment| AUTHORITY_WORDS.contains(&segment.to_ascii_lowercase().as_str()))
}

/// Rust source split into code (comments and literal contents blanked) and
/// the contents of its string literals.
fn split_source(src: &str) -> (String, Vec<String>) {
    let b: Vec<char> = src.chars().collect();
    let mut code = String::new();
    let mut literals = vec![];
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == '/' && b.get(i + 1) == Some(&'/') {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && b.get(i + 1) == Some(&'*') {
            let mut depth = 1;
            i += 2;
            while i < b.len() && depth > 0 {
                if b[i] == '/' && b.get(i + 1) == Some(&'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == '*' && b.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else if c == 'r'
            && matches!(b.get(i + 1), Some('"') | Some('#'))
            && !(i > 0 && (b[i - 1].is_alphanumeric() || b[i - 1] == '_'))
        {
            let mut j = i + 1;
            while b.get(j) == Some(&'#') {
                j += 1;
            }
            if b.get(j) != Some(&'"') {
                // `r#ident`, a raw identifier.
                code.push(c);
                i += 1;
                continue;
            }
            let hashes = j - (i + 1);
            let start = j + 1;
            let mut end = start;
            loop {
                assert!(end < b.len(), "unterminated raw string");
                if b[end] == '"' && (1..=hashes).all(|k| b.get(end + k) == Some(&'#')) {
                    break;
                }
                end += 1;
            }
            literals.push(b[start..end].iter().collect());
            code.push_str("\"\"");
            i = end + 1 + hashes;
        } else if c == '"' {
            let mut literal = String::new();
            i += 1;
            while b[i] != '"' {
                if b[i] == '\\' {
                    // The escaped character is never part of a word we test.
                    literal.push(' ');
                    i += 2;
                } else {
                    literal.push(b[i]);
                    i += 1;
                }
            }
            literals.push(literal);
            code.push_str("\"\"");
            i += 1;
        } else if c == '\'' {
            // A char literal (`'x'`, `'\n'`, `'"'`) or a lifetime (`'a`).
            if b.get(i + 1) == Some(&'\\') {
                i += 2;
                while b[i] != '\'' {
                    i += 1;
                }
                i += 1;
            } else if b.get(i + 2) == Some(&'\'') {
                i += 3;
            } else {
                code.push(c);
                i += 1;
            }
        } else {
            code.push(c);
            i += 1;
        }
    }
    (code, literals)
}

/// Every function name declared in `code`: free functions, inherent methods
/// and trait methods alike. That is a superset of "`pub fn` names and trait
/// method names", so a private helper is held to the same rule.
fn function_names(code: &str) -> Vec<String> {
    let mut names = vec![];
    let mut words = code
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty());
    while let Some(word) = words.next() {
        if word == "fn" {
            if let Some(name) = words.next() {
                names.push(name.to_string());
            }
        }
    }
    names
}

/// Lowercase words of CLI text: verbs, flags and their `-`-joined forms.
fn cli_tokens(literals: &[String]) -> Vec<String> {
    literals
        .iter()
        .flat_map(|l| l.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-')))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn i031_the_scan_itself_detects_what_it_must() {
    for hit in [
        "register",
        "promote",
        "approve",
        "activate",
        "release",
        "admit",
        "register_manifest",
        "auto_promote",
        "do_release_now",
        "Release",
        "pre-release",
        "admit-candidate",
    ] {
        assert!(names_authority(hit), "{hit} not detected");
    }
    for clean in [
        "registered",
        "registry",
        "promotion",
        "approval",
        "activation_read",
        "released",
        "admission",
        "is_admission",
        "readmit",
        "submit",
        "validate",
        "ref",
        "compile-core",
    ] {
        assert!(!names_authority(clean), "{clean} is not an operation name");
    }
    let (code, literals) = split_source(concat!(
        "// fn promote() in a comment\n",
        "/* fn approve() /* nested */ fn admit() */\n",
        "pub trait T { fn activate_binding(&self); fn run<'a>(&'a self) -> char { '\"' } }\n",
        "pub(crate) fn release() { let _ = \"fn register() \\\" verify reduce\"; }\n",
        "const R: &str = r#\"guard check \"quoted\" fn approve()\"#;\n",
    ));
    assert_eq!(
        function_names(&code),
        ["activate_binding", "run", "release"]
    );
    assert_eq!(literals.len(), 2, "{literals:?}");
    assert!(cli_tokens(&literals).contains(&"register".to_string()));
    assert!(cli_tokens(&literals).contains(&"approve".to_string()));
    assert!(cli_tokens(&literals).contains(&"guard".to_string()));
}

#[test]
fn i031_no_authority_operation_in_functions_or_cli_verbs() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = vec![];
    rust_files(&src, &mut files);
    assert!(files.len() >= 20, "only {} source files found", files.len());

    let mut scanned = 0;
    let mut hits = vec![];
    for file in &files {
        let (code, _) = split_source(&read_text(file));
        for name in function_names(&code) {
            scanned += 1;
            if names_authority(&name) {
                hits.push(format!("{}: fn {name}", file.display()));
            }
        }
    }
    assert!(
        scanned >= SCANNED_FUNCTIONS_FLOOR,
        "the scan read {scanned} functions, floor {SCANNED_FUNCTIONS_FLOOR}"
    );

    let bin = src.join("bin/forge-intel.rs");
    let (_, literals) = split_source(&read_text(&bin));
    let tokens = cli_tokens(&literals);
    assert!(
        tokens.iter().any(|t| t == "forge-intel"),
        "the CLI text was not read: {tokens:?}"
    );
    for token in &tokens {
        if names_authority(token) {
            hits.push(format!("{}: CLI token {token}", bin.display()));
        }
    }
    assert!(
        hits.is_empty(),
        "I031: authority operations exposed:\n{}",
        hits.join("\n")
    );

    // The exempt data names are what a PKG schema spells, and the scan would
    // refuse two of them as function names: that is why they are listed.
    let mut schema_text = String::new();
    for entry in std::fs::read_dir(pkg_dir().join("schemas")).unwrap() {
        schema_text.push_str(&read_text(&entry.unwrap().path()));
    }
    for name in SCHEMA_DATA_NAMES {
        assert!(
            schema_text.contains(&format!("\"{name}\"")),
            "{name} is in no PKG schema"
        );
    }
    assert!(names_authority("register") && names_authority("max_register_bytes"));
}

// ------------------------------------------------------------------ I032

fn schema_ids(dir: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for entry in
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
    {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        if name.ends_with(".schema.json") {
            let id = read_json(&path)["$id"]
                .as_str()
                .unwrap_or_else(|| panic!("{name}: no $id"))
                .to_string();
            out.insert(name, id);
        }
    }
    out
}

#[test]
fn i032_no_v0_4_schema_reuses_a_v0_3_name_or_id() {
    let lock = read_json(&pkg_dir().join("integration/INPUT_LOCK.json"));
    let v03_dir = docs_dir().join(lock["forge_v0_3"]["schemas_dir"].as_str().unwrap());
    let v03 = schema_ids(&v03_dir);
    let v04 = schema_ids(&pkg_dir().join("schemas"));
    assert_eq!(v03.len(), 17, "v0.3 schemas in {}", v03_dir.display());
    assert_eq!(v04.len(), 9, "v0.4 schemas");

    let kinds: BTreeSet<String> = axon_forge_intel::contracts::ContractKind::ALL
        .iter()
        .map(|k| format!("{k}.schema.json"))
        .collect();
    assert_eq!(
        v04.keys().cloned().collect::<BTreeSet<_>>(),
        kinds,
        "one contract kind per schema"
    );
    for (name, id) in &v04 {
        assert_eq!(
            id,
            &format!("https://axon-forge/spec/v0.4/{name}"),
            "{name}"
        );
        assert!(
            !v03.contains_key(name),
            "I032: schema name {name} reused from v0.3"
        );
    }
    let v03_ids: BTreeSet<&String> = v03.values().collect();
    assert_eq!(v03_ids.len(), v03.len(), "v0.3 ids are distinct");
    for (name, id) in &v03 {
        assert!(id.contains("v0.3"), "{name}: {id} is not a v0.3 id");
    }
    for (name, id) in &v04 {
        assert!(
            !v03_ids.contains(id),
            "I032: $id of {name} reused from v0.3"
        );
    }
}

// ------------------------------------------------------------ package drift

fn package_files(dir: &Path, root: &Path, out: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            // Python's cache directory is ignored by git and by the validator.
            if path.file_name().is_some_and(|n| n != "__pycache__") {
                package_files(&path, root, out);
            }
        } else {
            let relative = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            if relative != "SHA256SUMS.txt" {
                out.insert(relative);
            }
        }
    }
}

#[test]
fn sha256sums_matches_the_package() {
    let root = pkg_dir();
    let sums = read_text(&root.join("SHA256SUMS.txt"));
    let mut recorded = BTreeMap::new();
    for line in sums.lines() {
        let (hash, path) = line
            .split_once("  ")
            .unwrap_or_else(|| panic!("SHA256SUMS.txt: malformed line {line:?}"));
        assert!(
            hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "SHA256SUMS.txt: {line:?}"
        );
        assert!(
            recorded
                .insert(path.to_string(), hash.to_string())
                .is_none(),
            "{path} twice"
        );
    }
    assert!(
        recorded.len() >= 39,
        "only {} files recorded",
        recorded.len()
    );
    for required in [
        "conformance/fixtures.json",
        "conformance/vectors/core.json",
        "schemas/forge-primitive-manifest.schema.json",
        "integration/INPUT_LOCK.json",
        "CHANGELOG_v0_4.md",
    ] {
        assert!(
            recorded.contains_key(required),
            "{required} is not recorded"
        );
    }

    let mut present = BTreeSet::new();
    package_files(&root, &root, &mut present);
    assert_eq!(
        present,
        recorded.keys().cloned().collect::<BTreeSet<_>>(),
        "package files and SHA256SUMS.txt list different files \
         (run tools/validate_package.py --write from the package)"
    );
    let mut drifted = vec![];
    for (path, hash) in &recorded {
        let bytes = std::fs::read(root.join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let actual: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if &actual != hash {
            drifted.push(path.as_str());
        }
    }
    assert!(
        drifted.is_empty(),
        "package drift: {drifted:?} differ from SHA256SUMS.txt \
         (run tools/validate_package.py, then --write, from the package)"
    );
}
