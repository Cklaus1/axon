//! Wave F5 (`OS-INTEROP`) — OCI/Docker-to-World Importer & 1-Click Lossless Export.
//!
//! - `OS-INTEROP-1`: Imports standard OCI image layouts (`oci-layout` + `index.json` +
//!   `blobs/sha256/*`) into content-addressed Axon World storage with fail-closed SHA-256
//!   verification on every manifest and layer blob.
//! - `OS-INTEROP-2`: Lossless 1-click export of semantic memory, provenance records, and
//!   focus state to open JSONL/JSON files with a SHA-256 manifest (zero vendor lock-in).

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::human_agency::{FocusMode, ProvenanceRecord};
use crate::memory_fabric::MemoryEntry;

pub const OCI_IMPORT_SCHEMA: &str = "axon.os.oci_import/1";
pub const EXPORT_SCHEMA: &str = "axon.os.lossless_export/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OciImportReceipt {
    pub schema: String,
    pub image_digest: String,
    pub verified_blobs: usize,
    pub layer_count: usize,
    pub dest_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportReceipt {
    pub schema: String,
    pub out_dir: String,
    pub memory_entries: usize,
    pub provenance_records: usize,
    pub memory_sha256: String,
    pub provenance_sha256: String,
    pub manifest_path: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in d {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn parse_sha256_digest(digest: &str) -> Result<&str, String> {
    let hex = digest
        .strip_prefix("sha256:")
        .ok_or_else(|| format!("unsupported OCI digest `{digest}` (expected sha256:<hex>)"))?;
    if hex.len() != 64 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("malformed sha256 digest `{digest}`"));
    }
    Ok(hex)
}

fn verify_and_copy_blob(oci_dir: &Path, dst_blobs: &Path, digest: &str) -> Result<Vec<u8>, String> {
    let hex = parse_sha256_digest(digest)?;
    let src = oci_dir.join("blobs/sha256").join(hex);
    let bytes = fs::read(&src).map_err(|e| format!("missing OCI blob `{digest}`: {e}"))?;
    let actual = sha256_hex(&bytes);
    if actual != hex.to_ascii_lowercase() {
        return Err(format!(
            "OciBlobTampered: expected sha256:{hex}, computed sha256:{actual}"
        ));
    }
    fs::create_dir_all(dst_blobs).map_err(|e| format!("create dst blobs dir: {e}"))?;
    fs::write(dst_blobs.join(hex), &bytes).map_err(|e| format!("copy OCI blob: {e}"))?;
    Ok(bytes)
}

/// Validate and import an OCI image layout directory into content-addressed `dst_dir`.
pub fn import_oci_layout(oci_dir: &Path, dst_dir: &Path) -> Result<OciImportReceipt, String> {
    let layout_path = oci_dir.join("oci-layout");
    let layout_bytes = fs::read(&layout_path)
        .map_err(|e| format!("missing oci-layout in `{}`: {e}", oci_dir.display()))?;
    let layout_json: serde_json::Value = serde_json::from_slice(&layout_bytes)
        .map_err(|e| format!("invalid oci-layout JSON: {e}"))?;
    if layout_json.get("imageLayoutVersion").and_then(|v| v.as_str()) != Some("1.0.0") {
        return Err("unsupported OCI imageLayoutVersion (expected 1.0.0)".into());
    }

    let index_bytes = fs::read(oci_dir.join("index.json"))
        .map_err(|e| format!("missing index.json: {e}"))?;
    let index_json: serde_json::Value = serde_json::from_slice(&index_bytes)
        .map_err(|e| format!("invalid index.json: {e}"))?;
    let manifests = index_json
        .get("manifests")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
        .ok_or("OCI index.json contains no manifests")?;

    let image_digest = manifests[0]
        .get("digest")
        .and_then(|v| v.as_str())
        .ok_or("OCI manifest entry missing digest")?
        .to_string();

    let dst_blobs = dst_dir.join("blobs/sha256");
    let manifest_bytes = verify_and_copy_blob(oci_dir, &dst_blobs, &image_digest)?;
    let manifest_json: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("invalid image manifest JSON: {e}"))?;

    let mut verified_blobs = 1usize;
    if let Some(cfg_digest) = manifest_json
        .get("config")
        .and_then(|c| c.get("digest"))
        .and_then(|d| d.as_str())
    {
        verify_and_copy_blob(oci_dir, &dst_blobs, cfg_digest)?;
        verified_blobs += 1;
    }

    let layers = manifest_json
        .get("layers")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    for layer in &layers {
        let ldigest = layer
            .get("digest")
            .and_then(|v| v.as_str())
            .ok_or("OCI layer missing digest")?;
        verify_and_copy_blob(oci_dir, &dst_blobs, ldigest)?;
        verified_blobs += 1;
    }

    fs::write(dst_dir.join("oci-layout"), &layout_bytes)
        .map_err(|e| format!("write dst oci-layout: {e}"))?;
    fs::write(dst_dir.join("index.json"), &index_bytes)
        .map_err(|e| format!("write dst index.json: {e}"))?;

    Ok(OciImportReceipt {
        schema: OCI_IMPORT_SCHEMA.into(),
        image_digest,
        verified_blobs,
        layer_count: layers.len(),
        dest_dir: dst_dir.to_string_lossy().into_owned(),
    })
}

/// Export all OS semantic memory, provenance records, and focus mode to open JSONL/JSON files.
pub fn export_lossless_bundle(
    out_dir: &Path,
    memory_entries: &[MemoryEntry],
    provenance: &[ProvenanceRecord],
    focus_mode: FocusMode,
) -> Result<ExportReceipt, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create export dir: {e}"))?;

    let mut mem_jsonl = String::new();
    for e in memory_entries {
        let line = serde_json::to_string(e).map_err(|err| format!("serialize memory: {err}"))?;
        mem_jsonl.push_str(&line);
        mem_jsonl.push('\n');
    }
    let mut prov_jsonl = String::new();
    for p in provenance {
        let line = serde_json::to_string(p).map_err(|err| format!("serialize provenance: {err}"))?;
        prov_jsonl.push_str(&line);
        prov_jsonl.push('\n');
    }

    let mem_path = out_dir.join("memory.jsonl");
    let prov_path = out_dir.join("provenance.jsonl");
    fs::write(&mem_path, mem_jsonl.as_bytes()).map_err(|e| format!("write memory.jsonl: {e}"))?;
    fs::write(&prov_path, prov_jsonl.as_bytes())
        .map_err(|e| format!("write provenance.jsonl: {e}"))?;

    let memory_sha256 = sha256_hex(mem_jsonl.as_bytes());
    let provenance_sha256 = sha256_hex(prov_jsonl.as_bytes());
    let manifest_path = out_dir.join("manifest.json");
    let manifest = serde_json::json!({
        "schema": EXPORT_SCHEMA,
        "focus_mode": focus_mode,
        "memory_entries": memory_entries.len(),
        "provenance_records": provenance.len(),
        "files": {
            "memory.jsonl": memory_sha256,
            "provenance.jsonl": provenance_sha256,
        }
    });
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write manifest.json: {e}"))?;

    Ok(ExportReceipt {
        schema: EXPORT_SCHEMA.into(),
        out_dir: out_dir.to_string_lossy().into_owned(),
        memory_entries: memory_entries.len(),
        provenance_records: provenance.len(),
        memory_sha256,
        provenance_sha256,
        manifest_path: manifest_path.to_string_lossy().into_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::promote::TaintClass;

    #[test]
    fn test_wave_f5_oci_import_tamper_and_lossless_export() {
        let tmp = std::env::temp_dir().join(format!("axon_interop_f5_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let oci = tmp.join("oci_src");
        let blobs = oci.join("blobs/sha256");
        fs::create_dir_all(&blobs).unwrap();

        let layer_bytes = b"fake-tar-layer-payload-axon-os";
        let layer_hex = sha256_hex(layer_bytes);
        fs::write(blobs.join(&layer_hex), layer_bytes).unwrap();

        let cfg_bytes = b"{\"architecture\":\"amd64\",\"os\":\"linux\"}";
        let cfg_hex = sha256_hex(cfg_bytes);
        fs::write(blobs.join(&cfg_hex), cfg_bytes).unwrap();

        let manifest_bytes = serde_json::to_vec(&serde_json::json!({
            "schemaVersion": 2,
            "config": { "digest": format!("sha256:{cfg_hex}") },
            "layers": [{ "digest": format!("sha256:{layer_hex}") }]
        }))
        .unwrap();
        let man_hex = sha256_hex(&manifest_bytes);
        fs::write(blobs.join(&man_hex), &manifest_bytes).unwrap();

        fs::write(oci.join("oci-layout"), b"{\"imageLayoutVersion\":\"1.0.0\"}").unwrap();
        fs::write(
            oci.join("index.json"),
            serde_json::to_vec(&serde_json::json!({
                "schemaVersion": 2,
                "manifests": [{ "digest": format!("sha256:{man_hex}") }]
            }))
            .unwrap(),
        )
        .unwrap();

        // 1. Valid OCI import succeeds with all 3 blobs verified
        let dst = tmp.join("world_oci");
        let rec = import_oci_layout(&oci, &dst).expect("valid OCI import");
        assert_eq!(rec.schema, OCI_IMPORT_SCHEMA);
        assert_eq!(rec.verified_blobs, 3);
        assert_eq!(rec.layer_count, 1);

        // 2. Tampering with layer blob MUST fail closed!
        fs::write(blobs.join(&layer_hex), b"CORRUPTED_LAYER").unwrap();
        let err = import_oci_layout(&oci, &tmp.join("world_bad")).unwrap_err();
        assert!(err.contains("OciBlobTampered"), "err={err}");

        // 3. Lossless export writes verifiable JSONL + manifest
        let export_dir = tmp.join("export_out");
        let mem = vec![MemoryEntry {
            path: "main.ax".into(),
            content_sha256: "abc".into(),
            gen_id: 1,
            world_id: "w1".into(),
            merkle_sha256: "m1".into(),
            taint: TaintClass::Clean,
            tokens: vec!["main".into()],
            snippet: "fn main()".into(),
            ts_ms: 42,
        }];
        let prov = vec![ProvenanceRecord {
            path: "main.ax".into(),
            agent_id: "agent1".into(),
            goal_id: "g1".into(),
            world_id: "w1".into(),
            merkle_sha256: "m1".into(),
            ts_ms: 42,
        }];
        let exp = export_lossless_bundle(&export_dir, &mem, &prov, FocusMode::CoPilot)
            .expect("lossless export");
        assert_eq!(exp.memory_entries, 1);
        assert_eq!(exp.provenance_records, 1);
        assert!(Path::new(&exp.manifest_path).is_file());

        let _ = fs::remove_dir_all(&tmp);
    }
}
