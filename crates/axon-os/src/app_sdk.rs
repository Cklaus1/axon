//! Wave M3 (Option B — #7 Native Axon App SDK & Signed `.axapp` Bundler).
//!
//! Declarative capability-declared app manifests (`axon.os.app_manifest/1`), project
//! scaffolding (`scaffold_app`), fail-closed capability allowlisting, and content-addressed
//! HMAC-SHA256 signed `.axapp` bundles (`axon.os.axapp_bundle/1`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::ecosystem::{ct_eq, hmac_sha256_hex, sha256_hex};

pub const APP_MANIFEST_SCHEMA: &str = "axon.os.app_manifest/1";
pub const AXAPP_BUNDLE_SCHEMA: &str = "axon.os.axapp_bundle/1";

const ALLOWED_CAPABILITIES: [&str; 6] = [
    "fs.read",
    "fs.write",
    "net.tailscale",
    "ui.wayland",
    "intent.emit",
    "kv.local",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppManifest {
    pub schema: String,
    pub id: String,
    pub version: String,
    pub kind: String, // "wasm_ui" | "wayland_native" | "cli_ax"
    pub entrypoint: String,
    pub provenance_on_hover: bool,
    pub capabilities: Vec<String>,
    pub intents: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedAppBundle {
    pub schema: String,
    pub manifest: AppManifest,
    pub files: BTreeMap<String, String>, // rel_path -> sha256
    pub merkle_root: String,
    pub hmac_sha256: String,
}

fn is_safe_rel_path(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.starts_with('\\')
        && !rel.contains('\\')
        && rel.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

pub fn validate_manifest(m: &AppManifest) -> Result<(), String> {
    if m.schema != APP_MANIFEST_SCHEMA {
        return Err("AppSdkDenied: invalid manifest schema".into());
    }
    if m.id.is_empty()
        || m.id.len() > 64
        || !m
            .id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
    {
        return Err(format!("AppSdkDenied: invalid app id `{}`", m.id));
    }
    if m.version.trim().is_empty() {
        return Err("AppSdkDenied: empty version".into());
    }
    if !matches!(m.kind.as_str(), "wasm_ui" | "wayland_native" | "cli_ax") {
        return Err(format!(
            "AppSdkDenied: unsupported kind `{}` (expected wasm_ui|wayland_native|cli_ax)",
            m.kind
        ));
    }
    if !is_safe_rel_path(&m.entrypoint) {
        return Err(format!(
            "AppSdkDenied: unsafe entrypoint path `{}`",
            m.entrypoint
        ));
    }
    for cap in &m.capabilities {
        if !ALLOWED_CAPABILITIES.contains(&cap.as_str()) {
            return Err(format!(
                "AppSdkDenied: capability `{cap}` is not in the sandboxed allowlist"
            ));
        }
    }
    Ok(())
}

pub fn scaffold_app(dir: &Path, id: &str, kind: &str) -> Result<AppManifest, String> {
    let manifest = AppManifest {
        schema: APP_MANIFEST_SCHEMA.into(),
        id: id.to_string(),
        version: "0.1.0".into(),
        kind: kind.to_string(),
        entrypoint: "src/main.ax".into(),
        provenance_on_hover: true,
        capabilities: vec!["fs.read".into(), "ui.wayland".into(), "intent.emit".into()],
        intents: vec![format!("{id}.open")],
    };
    validate_manifest(&manifest)?;
    fs::create_dir_all(dir.join("src")).map_err(|e| format!("mkdir app src: {e}"))?;
    let man_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(dir.join("app.axon.json"), &man_bytes).map_err(|e| e.to_string())?;
    let starter = format!(
        "// Axon Native App: {id} ({kind})\nfn main() -> i64 {{\n    0\n}}\n"
    );
    fs::write(dir.join("src/main.ax"), starter.as_bytes()).map_err(|e| e.to_string())?;
    Ok(manifest)
}

fn collect_app_files(root: &Path, dir: &Path, out: &mut BTreeMap<String, String>) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
        let p = entry.path();
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_symlink() {
            return Err(format!("AppSdkDenied: symlink `{}` forbidden in bundle", p.display()));
        }
        if ft.is_dir() {
            collect_app_files(root, &p, out)?;
        } else if ft.is_file() {
            let rel = p
                .strip_prefix(root)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            if !is_safe_rel_path(&rel) {
                return Err(format!("AppSdkDenied: unsafe relative path `{rel}`"));
            }
            let data = fs::read(&p).map_err(|e| e.to_string())?;
            out.insert(rel, sha256_hex(&data));
        }
    }
    Ok(())
}

fn compute_bundle_merkle(files: &BTreeMap<String, String>) -> String {
    let mut h = Sha256::new();
    h.update(AXAPP_BUNDLE_SCHEMA.as_bytes());
    for (k, v) in files {
        h.update(&(k.len() as u64).to_le_bytes());
        h.update(k.as_bytes());
        h.update(v.as_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn canonical_bundle_frame(m: &AppManifest, merkle_root: &str) -> Vec<u8> {
    let m_json = serde_json::to_string(m).unwrap_or_default();
    let mut out = Vec::new();
    for s in [AXAPP_BUNDLE_SCHEMA, &m_json, merkle_root] {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

pub fn pack_signed_app(
    app_dir: &Path,
    out_bundle: &Path,
    signing_key: &[u8],
) -> Result<SignedAppBundle, String> {
    if signing_key.is_empty() {
        return Err("AppSdkDenied: signing_key cannot be empty".into());
    }
    let raw_man = fs::read(app_dir.join("app.axon.json"))
        .map_err(|e| format!("read app.axon.json: {e}"))?;
    let manifest: AppManifest =
        serde_json::from_slice(&raw_man).map_err(|e| format!("parse app.axon.json: {e}"))?;
    validate_manifest(&manifest)?;

    if !app_dir.join(&manifest.entrypoint).is_file() {
        return Err(format!(
            "AppSdkDenied: missing entrypoint `{}`",
            manifest.entrypoint
        ));
    }

    let mut files = BTreeMap::new();
    collect_app_files(app_dir, app_dir, &mut files)?;
    let merkle_root = compute_bundle_merkle(&files);
    let frame = canonical_bundle_frame(&manifest, &merkle_root);
    let hmac = hmac_sha256_hex(signing_key, &frame);

    let bundle = SignedAppBundle {
        schema: AXAPP_BUNDLE_SCHEMA.into(),
        manifest,
        files,
        merkle_root,
        hmac_sha256: hmac,
    };

    if let Some(parent) = out_bundle.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = out_bundle.with_extension("tmp");
    let encoded = serde_json::to_vec_pretty(&bundle).map_err(|e| e.to_string())?;
    fs::write(&tmp, &encoded).map_err(|e| e.to_string())?;
    fs::rename(&tmp, out_bundle).map_err(|e| e.to_string())?;
    Ok(bundle)
}

pub fn verify_signed_app(
    bundle_path: &Path,
    signing_key: &[u8],
) -> Result<SignedAppBundle, String> {
    if signing_key.is_empty() {
        return Err("AppSdkVerifyDenied: signing_key cannot be empty".into());
    }
    let raw = fs::read(bundle_path).map_err(|e| format!("read bundle: {e}"))?;
    let bundle: SignedAppBundle =
        serde_json::from_slice(&raw).map_err(|e| format!("parse bundle: {e}"))?;
    if bundle.schema != AXAPP_BUNDLE_SCHEMA {
        return Err("AppSdkVerifyDenied: schema mismatch".into());
    }
    validate_manifest(&bundle.manifest)?;
    let recomputed_merkle = compute_bundle_merkle(&bundle.files);
    if !ct_eq(recomputed_merkle.as_bytes(), bundle.merkle_root.as_bytes()) {
        return Err("AppSdkVerifyDenied: Merkle root mismatch".into());
    }
    let frame = canonical_bundle_frame(&bundle.manifest, &bundle.merkle_root);
    let expected_mac = hmac_sha256_hex(signing_key, &frame);
    if !ct_eq(expected_mac.as_bytes(), bundle.hmac_sha256.as_bytes()) {
        return Err("AppSdkVerifyDenied: HMAC signature mismatch".into());
    }
    Ok(bundle)
}

const FORBIDDEN_COUPLING: [&str; 3] = ["crates/axon-os", "axon_os::", "../crates/"];

fn audit_walk(dir: &Path) -> Result<(), String> {
    let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry_res in rd {
        let entry = entry_res.map_err(|e| e.to_string())?;
        let p = entry.path();
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_symlink() { return Err(format!("AppSdkDenied: symlink `{}` forbidden in app workspace", p.display())); }
        if ft.is_dir() { audit_walk(&p)?; }
        else if ft.is_file() {
            if let Ok(text) = fs::read_to_string(&p) {
                for needle in FORBIDDEN_COUPLING {
                    if text.contains(needle) { return Err(format!("AppSdkDenied: forbidden private OS coupling `{needle}` in `{}`", p.display())); }
                }
            }
        }
    }
    Ok(())
}

pub fn audit_apps_workspace(apps_root: &Path) -> Result<Vec<AppManifest>, String> {
    let rd = fs::read_dir(apps_root).map_err(|e| format!("read_dir {}: {e}", apps_root.display()))?;
    let mut out = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();
    for entry_res in rd {
        let entry = entry_res.map_err(|e| e.to_string())?;
        let dir = entry.path();
        let ft = entry.file_type().map_err(|e| e.to_string())?;
        if ft.is_symlink() {
            return Err(format!("AppSdkDenied: symlink `{}` forbidden in app workspace", dir.display()));
        }
        if !ft.is_dir() {
            continue;
        }
        let man_path = dir.join("app.axon.json");
        if !man_path.is_file() {
            continue;
        }
        let raw = fs::read(&man_path).map_err(|e| format!("read {}: {e}", man_path.display()))?;
        let m: AppManifest =
            serde_json::from_slice(&raw).map_err(|e| format!("parse {}: {e}", man_path.display()))?;
        validate_manifest(&m)?;
        if !m.provenance_on_hover {
            return Err(format!("AppSdkDenied: app `{}` missing provenance_on_hover", m.id));
        }
        if !dir.join(&m.entrypoint).is_file() {
            return Err(format!("AppSdkDenied: app `{}` missing entrypoint `{}`", m.id, m.entrypoint));
        }
        if !seen_ids.insert(m.id.clone()) {
            return Err(format!("AppSdkDenied: duplicate app id `{}`", m.id));
        }
        audit_walk(&dir)?;
        out.push(m);
    }
    if out.is_empty() {
        return Err("AppSdkDenied: no valid apps found in workspace".into());
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scaffold_and_validate_app() {
        let dir = std::env::temp_dir().join(format!("axon-appsdk-1-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let m = scaffold_app(&dir, "axon.notes", "wasm_ui").unwrap();
        assert!(validate_manifest(&m).is_ok());
        assert!(dir.join("app.axon.json").is_file());
        assert!(dir.join("src/main.ax").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_forbidden_capability_and_path_traversal_rejected() {
        let mut m = AppManifest {
            schema: APP_MANIFEST_SCHEMA.into(),
            id: "bad.app".into(),
            version: "0.1.0".into(),
            kind: "cli_ax".into(),
            entrypoint: "src/main.ax".into(),
            provenance_on_hover: true,
            capabilities: vec!["raw_root".into()],
            intents: vec![],
        };
        assert!(validate_manifest(&m).is_err());
        m.capabilities = vec!["fs.read".into()];
        m.entrypoint = "../etc/passwd".into();
        assert!(validate_manifest(&m).is_err());
    }

    #[test]
    fn test_pack_verify_and_tamper_rejection() {
        let dir = std::env::temp_dir().join(format!("axon-appsdk-2-{}", std::process::id()));
        let bundle_path = dir.join("out/axon.notes.axapp");
        let _ = fs::remove_dir_all(&dir);
        let app_dir = dir.join("app");
        scaffold_app(&app_dir, "axon.notes", "wayland_native").unwrap();
        let key = b"axon-app-signing-key-2026";
        let packed = pack_signed_app(&app_dir, &bundle_path, key).unwrap();
        let verified = verify_signed_app(&bundle_path, key).unwrap();
        assert_eq!(packed, verified);

        // Wrong key rejected
        assert!(verify_signed_app(&bundle_path, b"wrong-key").is_err());

        // Tampered file hash rejected
        let mut tampered = packed.clone();
        tampered.files.insert("src/main.ax".into(), "00".repeat(32));
        fs::write(&bundle_path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        assert!(verify_signed_app(&bundle_path, key).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_audit_clean_workspace_passes() {
        let root = std::env::temp_dir().join(format!("axon-appsdk-audit-clean-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        scaffold_app(&root.join("notes"), "axon.notes", "wasm_ui").unwrap();
        let apps = audit_apps_workspace(&root).unwrap();
        assert_eq!(apps.len(), 1); assert_eq!(apps[0].id, "axon.notes");
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn test_audit_rejects_forbidden_coupling() {
        let root = std::env::temp_dir().join(format!("axon-appsdk-audit-bad-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let app = root.join("notes"); scaffold_app(&app, "axon.notes", "wasm_ui").unwrap();
        fs::write(app.join("src/main.ax"), "// uses crates/axon-os directly\n").unwrap();
        assert!(audit_apps_workspace(&root).is_err());
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn test_audit_rejects_missing_provenance() {
        let root = std::env::temp_dir().join(format!("axon-appsdk-audit-prov-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let app = root.join("notes"); let mut m = scaffold_app(&app, "axon.notes", "wasm_ui").unwrap();
        m.provenance_on_hover = false;
        fs::write(app.join("app.axon.json"), serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        assert!(audit_apps_workspace(&root).is_err());
        let _ = fs::remove_dir_all(&root);
    }
}
