//! Live CX-34 Forge Primitive Registry owned by `axon-loop` (CX-11 admission gate).
//!
//! `axon-forge-intel` holds ZERO authority (`I031`): it compiles, fuzz-verifies,
//! and projects candidate Forge Primitives (including dynamically synthesized
//! WebAssembly plugins and MicroVM specs) with `is_admission: false`.
//!
//! This module is the durable CX-11 / CX-34 authority owner inside `axon-loop`:
//! - [`admit`] verifies that the named `experiment_id` holds a `SUBMIT_READY`
//!   CX-33 evaluation verdict under [`crate::forge::PreregisteredBars`] (with
//!   matching `intake_ref`), verifies the manifest carries `schema ==
//!   "forge.intel.primitive/1"` and `learned == false` on every implementation,
//!   writes the canonical manifest under `forge-primitives/<hex>.json`, and
//!   journals [`Event::PrimitiveAdmitted`] in the hash-chained ledger.
//! - [`list`] and [`show`] replay the ledger and verify each stored manifest's
//!   `cl22:` digest before returning it.

use crate::error::{refused, Result};
use crate::forge::{self, ForgeEvaluationDecision, PreregisteredBars};
use crate::ledger::{Event, Tx};
use crate::store::{strict_record, Store};
use axon_loop_contracts::{OpaqueRef, Ref};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Store directory holding admitted `ForgePrimitiveManifest` canonical bytes.
pub const PRIMITIVES: &str = "forge-primitives";

crate::record_tag!(AdmitPrimitiveSchema, "axon.loop.primitive-admit-request/1");
crate::record_tag!(PrimitiveRegistrySchema, "axon.loop.primitive-registry/1");

/// Request read by `axon-loop primitive admit --in FILE`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrimitiveAdmitRequest {
    pub schema: AdmitPrimitiveSchema,
    /// Registered experiment whose CX-33 evaluation must be `SUBMIT_READY`.
    pub experiment_id: String,
    /// Expected CX-33 `intake_ref` proving protected E3+ evaluation passed.
    pub intake_ref: Ref,
    /// Admitting operator identity (`op:...`).
    pub issuer_ref: OpaqueRef,
    /// Full `ForgePrimitiveManifest` JSON document (`schema: "forge.intel.primitive/1"`).
    pub manifest: Value,
    /// Optional path/reference to the pinned `.wasm` or microVM artifact bundle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_uri: Option<String>,
}

pub fn parse_admit_request(text: &str) -> Result<PrimitiveAdmitRequest> {
    strict_record(text)
}

/// One admitted entry in the live CX-34 Forge Primitive Registry.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct AdmittedPrimitive {
    pub ledger_seq: u64,
    pub capability: String,
    pub manifest_ref: Ref,
    pub artifact_digest: String,
    pub experiment_id: String,
    pub intake_ref: Ref,
    pub issuer_ref: OpaqueRef,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_uri: Option<String>,
}

/// Full view returned by `axon-loop primitive list`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct PrimitiveRegistryView {
    pub schema: PrimitiveRegistrySchema,
    pub count: usize,
    pub primitives: Vec<AdmittedPrimitive>,
}

/// View returned by `axon-loop primitive show --capability ID@REV`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize)]
pub struct PrimitiveRecordView {
    pub entry: AdmittedPrimitive,
    pub manifest: Value,
}

fn is_sha256_digest(s: &str) -> bool {
    let Some(hex) = s.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_manifest_shape(manifest: &Value) -> Result<(String, String)> {
    let obj = manifest
        .as_object()
        .ok_or_else(|| refused("primitive manifest must be a JSON object"))?;
    if obj.get("schema").and_then(Value::as_str) != Some("forge.intel.primitive/1") {
        return Err(refused(
            "primitive manifest schema must be \"forge.intel.primitive/1\"",
        ));
    }
    let id = obj
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| refused("primitive manifest missing non-empty id"))?;
    let rev = obj
        .get("revision")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| refused("primitive manifest missing non-empty revision"))?;
    let ref_impl_id = obj
        .get("reference_implementation_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| refused("primitive manifest missing reference_implementation_id"))?;
    let impls = obj
        .get("implementations")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| refused("primitive manifest missing implementations"))?;

    let mut ref_digest: Option<String> = None;
    for imp in impls {
        let iobj = imp
            .as_object()
            .ok_or_else(|| refused("primitive implementation must be an object"))?;
        if iobj.get("learned").and_then(Value::as_bool) != Some(false) {
            return Err(refused(
                "I002 refusal: every primitive implementation must declare learned == false",
            ));
        }
        let digest = iobj
            .get("artifact_digest")
            .and_then(Value::as_str)
            .filter(|s| is_sha256_digest(s))
            .ok_or_else(|| refused("primitive implementation has invalid sha256 artifact_digest"))?;
        if iobj.get("implementation_id").and_then(Value::as_str) == Some(ref_impl_id) {
            ref_digest = Some(digest.to_string());
        }
    }
    let artifact_digest = ref_digest
        .ok_or_else(|| refused("reference_implementation_id not found in implementations"))?;
    Ok((format!("{id}@{rev}"), artifact_digest))
}

/// Admit a verified Forge Primitive manifest into the live CX-34 registry.
///
/// Refuses unless the referenced experiment evaluates to `SUBMIT_READY` under
/// `PreregisteredBars` and its `intake_ref` matches `req.intake_ref`.
pub fn admit(store: &Store, req: &PrimitiveAdmitRequest) -> Result<(AdmittedPrimitive, bool)> {
    let (capability, artifact_digest) = validate_manifest_shape(&req.manifest)?;

    // Gate on live CX-33 protected E3+ evaluation verdict!
    let eval = forge::evaluate(store, &req.experiment_id, &PreregisteredBars::default())?;
    if eval.decision != ForgeEvaluationDecision::SubmitReady {
        return Err(refused(format!(
            "CX-11 refusal: experiment {} is {:?}, not SUBMIT_READY ({})",
            req.experiment_id,
            eval.decision,
            eval.reasons.join("; ")
        )));
    }
    if eval.intake_ref != req.intake_ref {
        return Err(refused(format!(
            "CX-11 refusal: intake_ref {} does not match live SUBMIT_READY intake {}",
            req.intake_ref, eval.intake_ref
        )));
    }

    let mut tx = Tx::begin(store)?;
    let manifest_ref = store.put_cas(PRIMITIVES, &req.manifest)?;

    // Idempotent repeat check on exact (capability, manifest_ref, intake_ref).
    for e in tx.entries() {
        if let Event::PrimitiveAdmitted {
            capability: c,
            manifest_ref: mr,
            artifact_digest: ad,
            experiment_id: exp,
            intake_ref: ir,
            issuer_ref: iss,
            artifact_uri: uri,
        } = &e.event
        {
            if c == &capability && mr == &manifest_ref && ir == &req.intake_ref {
                return Ok((
                    AdmittedPrimitive {
                        ledger_seq: e.seq,
                        capability: c.clone(),
                        manifest_ref: mr.clone(),
                        artifact_digest: ad.clone(),
                        experiment_id: exp.clone(),
                        intake_ref: ir.clone(),
                        issuer_ref: iss.clone(),
                        artifact_uri: uri.clone(),
                    },
                    false,
                ));
            }
            if c == &capability {
                return Err(refused(format!(
                    "capability {capability} is already admitted under manifest {mr}"
                )));
            }
        }
    }

    let ledger_seq = tx.append(Event::PrimitiveAdmitted {
        capability: capability.clone(),
        manifest_ref: manifest_ref.clone(),
        artifact_digest: artifact_digest.clone(),
        experiment_id: req.experiment_id.clone(),
        intake_ref: req.intake_ref.clone(),
        issuer_ref: req.issuer_ref.clone(),
        artifact_uri: req.artifact_uri.clone(),
    })?;

    Ok((
        AdmittedPrimitive {
            ledger_seq,
            capability,
            manifest_ref,
            artifact_digest,
            experiment_id: req.experiment_id.clone(),
            intake_ref: req.intake_ref.clone(),
            issuer_ref: req.issuer_ref.clone(),
            artifact_uri: req.artifact_uri.clone(),
        },
        true,
    ))
}

/// List every Forge Primitive admitted into the live CX-34 registry.
pub fn list(store: &Store) -> Result<PrimitiveRegistryView> {
    let tx = Tx::begin(store)?;
    let mut out = Vec::new();
    for e in tx.entries() {
        if let Event::PrimitiveAdmitted {
            capability,
            manifest_ref,
            artifact_digest,
            experiment_id,
            intake_ref,
            issuer_ref,
            artifact_uri,
        } = &e.event
        {
            // Verify stored manifest bytes match ledger `cl22:` digest on every read.
            let _: Value = store.get_record(PRIMITIVES, manifest_ref)?;
            out.push(AdmittedPrimitive {
                ledger_seq: e.seq,
                capability: capability.clone(),
                manifest_ref: manifest_ref.clone(),
                artifact_digest: artifact_digest.clone(),
                experiment_id: experiment_id.clone(),
                intake_ref: intake_ref.clone(),
                issuer_ref: issuer_ref.clone(),
                artifact_uri: artifact_uri.clone(),
            });
        }
    }
    Ok(PrimitiveRegistryView {
        schema: PrimitiveRegistrySchema,
        count: out.len(),
        primitives: out,
    })
}

/// Show one admitted Forge Primitive and its verified manifest by `<id>@<revision>`.
pub fn show(store: &Store, capability: &str) -> Result<PrimitiveRecordView> {
    let view = list(store)?;
    let entry = view
        .primitives
        .into_iter()
        .find(|p| p.capability == capability)
        .ok_or_else(|| refused(format!("primitive {capability} is not admitted in this store")))?;
    let manifest = store.get_record(PRIMITIVES, &entry.manifest_ref)?;
    Ok(PrimitiveRecordView { entry, manifest })
}
