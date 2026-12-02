//! `WeightSpaceBinding` (`weight-space-binding.schema.json`).
//!
//! Parsed and validated here; never produced by this build (spec row FI-94).

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::walk::{is_artifact_id, is_sha256_digest, str_enum, ArrayRule, Obj, Out};
use super::{Contract, ContractKind};
use crate::error::Result;

const K: &str = "weight-space-binding";
/// The `schema` constant of a weight-space binding.
pub const SCHEMA_TAG: &str = "forge.intel.ws-binding/1";
const CANONICAL_JSON_PROFILE: &str = "axon.cjson/1";
const IDENTITY_DOMAIN: &str = "FORGE-WSB/v1";
const SHA256_PATTERN: &str = "^sha256:[0-9a-f]{64}$";

str_enum! {
    /// How the binding reads the host.
    ReaderKind {
        TokenTable => "token_table",
        EmbeddingDirection => "embedding_direction",
        TrainedProbe => "trained_probe",
    }
}

str_enum! {
    /// How the binding writes to the host.
    WriterKind {
        None => "none",
        FinalNormDirection => "final_norm_direction",
        ConstrainedTokenSelection => "constrained_token_selection",
        LatentReplace => "latent_replace",
    }
}

str_enum! {
    /// What switches the binding on.
    TriggerKind {
        ExplicitDelimiter => "explicit_delimiter",
        Grammar => "grammar",
        LearnedGate => "learned_gate",
    }
}

str_enum! {
    /// The causal scope the binding declares.
    CausalScope {
        CausalDecode => "causal_decode",
        PrefillCompleteSpan => "prefill_complete_span",
        None => "none",
    }
}

str_enum! {
    /// The identity class of an inactive binding.
    InactiveIdentity {
        Bitwise => "bitwise",
        ToleranceQualified => "tolerance_qualified",
    }
}

str_enum! {
    /// The access a requested site asks for.
    SiteAccess {
        Read => "read",
        Write => "write",
    }
}

/// The exact host the binding is for (I016).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingHost {
    pub model_checkpoint_digest: String,
    pub tokenizer_digest: String,
    pub chat_template_digest: Option<String>,
    pub precision: String,
    pub runtime_profile_ref: String,
}

/// The reader. A `trained_probe` requires `learned_component_ref` (I019).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingReader {
    pub kind: ReaderKind,
    pub vocabulary_rows_validated: Option<bool>,
    pub learned_component_ref: Option<String>,
}

/// The writer. `final_norm_direction` requires `margin_evidence_ref` (I019);
/// `latent_replace` requires `research_only: true` on the binding (I017).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingWriter {
    pub kind: WriterKind,
    pub margin_evidence_ref: Option<String>,
}

/// The trigger. A `learned_gate` requires `learned_component_ref` (I019).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingTrigger {
    pub kind: TriggerKind,
    pub learned_component_ref: Option<String>,
}

/// Request-scoped state (I018): `scope` is the constant `request` and is not a
/// field. `max_register_bytes` is a data name the schema mandates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindingState {
    pub max_register_bytes: u64,
    pub history_window_tokens: u64,
}

/// One site the binding asks the runtime for. A request, not a grant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestedSite {
    pub site: String,
    pub access: SiteAccess,
}

/// Packaging. The canonical JSON profile and the identity domain are constants
/// and are not fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingPackaging {
    pub learned_component_refs: Vec<String>,
}

/// A host-specific reader, writer, trigger and state layout for one exact
/// model. Candidate only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSpaceBinding {
    /// `^[a-z][a-z0-9_.-]{0,127}$`
    pub id: String,
    pub revision: String,
    pub core_ref: String,
    pub host: BindingHost,
    pub reader: BindingReader,
    pub writer: BindingWriter,
    pub trigger: BindingTrigger,
    pub causal_scope: CausalScope,
    pub inactive_identity: InactiveIdentity,
    pub state: BindingState,
    /// At least one.
    pub requested_sites: Vec<RequestedSite>,
    pub native_fallback_ref: String,
    pub packaging: BindingPackaging,
    pub research_only: bool,
}

impl Contract for WeightSpaceBinding {
    const KIND: ContractKind = ContractKind::WeightSpaceBinding;

    fn from_value(value: &Value) -> Result<Self> {
        let mut o = Obj::new(K, "$", value)?;
        o.const_str("schema", SCHEMA_TAG)?;
        let id = o.pattern("id", is_artifact_id, "^[a-z][a-z0-9_.-]{0,127}$")?;
        let revision = o.string("revision", 1)?;
        let core_ref = o.string("core_ref", 1)?;
        let host = {
            let mut h = o.object("host")?;
            let out = BindingHost {
                model_checkpoint_digest: h.pattern(
                    "model_checkpoint_digest",
                    is_sha256_digest,
                    SHA256_PATTERN,
                )?,
                tokenizer_digest: h.pattern(
                    "tokenizer_digest",
                    is_sha256_digest,
                    SHA256_PATTERN,
                )?,
                chat_template_digest: h.pattern_opt(
                    "chat_template_digest",
                    is_sha256_digest,
                    SHA256_PATTERN,
                )?,
                precision: h.string("precision", 1)?,
                runtime_profile_ref: h.string("runtime_profile_ref", 1)?,
            };
            h.finish()?;
            out
        };
        let reader = {
            let mut r = o.object("reader")?;
            let out = BindingReader {
                kind: r.enumeration("kind")?,
                vocabulary_rows_validated: r.boolean_opt("vocabulary_rows_validated")?,
                learned_component_ref: r.string_opt("learned_component_ref", 0)?,
            };
            if out.kind == ReaderKind::TrainedProbe && out.learned_component_ref.is_none() {
                return Err(r.refuse(
                    "learned_component_ref",
                    "missing required property: a trained_probe reader names its learned component",
                ));
            }
            r.finish()?;
            out
        };
        let writer = {
            let mut w = o.object("writer")?;
            let out = BindingWriter {
                kind: w.enumeration("kind")?,
                margin_evidence_ref: w.string_opt("margin_evidence_ref", 0)?,
            };
            if out.kind == WriterKind::FinalNormDirection && out.margin_evidence_ref.is_none() {
                return Err(w.refuse(
                    "margin_evidence_ref",
                    "missing required property: a final_norm_direction writer cites margin evidence",
                ));
            }
            w.finish()?;
            out
        };
        let trigger = {
            let mut t = o.object("trigger")?;
            let out = BindingTrigger {
                kind: t.enumeration("kind")?,
                learned_component_ref: t.string_opt("learned_component_ref", 0)?,
            };
            if out.kind == TriggerKind::LearnedGate && out.learned_component_ref.is_none() {
                return Err(t.refuse(
                    "learned_component_ref",
                    "missing required property: a learned_gate trigger names its learned component",
                ));
            }
            t.finish()?;
            out
        };
        let causal_scope = o.enumeration("causal_scope")?;
        let inactive_identity = o.enumeration("inactive_identity")?;
        let state = {
            let mut s = o.object("state")?;
            s.const_str("scope", "request")?;
            let out = BindingState {
                max_register_bytes: s.uint("max_register_bytes", 0)?,
                history_window_tokens: s.uint("history_window_tokens", 0)?,
            };
            s.finish()?;
            out
        };
        let mut requested_sites = Vec::new();
        for (path, item) in o.array("requested_sites", 1)? {
            let mut s = Obj::new(K, path, item)?;
            requested_sites.push(RequestedSite {
                site: s.string("site", 1)?,
                access: s.enumeration("access")?,
            });
            s.finish()?;
        }
        let native_fallback_ref = o.string("native_fallback_ref", 1)?;
        let packaging = {
            let mut p = o.object("packaging")?;
            p.const_str("canonical_json_profile", CANONICAL_JSON_PROFILE)?;
            p.const_str("identity_domain", IDENTITY_DOMAIN)?;
            let out = BindingPackaging {
                learned_component_refs: p.strings("learned_component_refs", ArrayRule::ANY)?,
            };
            p.finish()?;
            out
        };
        let research_only = o.boolean("research_only")?;
        if writer.kind == WriterKind::LatentReplace && !research_only {
            return Err(o.refuse(
                "research_only",
                "must be true when writer.kind is latent_replace",
            ));
        }
        o.finish()?;
        Ok(WeightSpaceBinding {
            id,
            revision,
            core_ref,
            host,
            reader,
            writer,
            trigger,
            causal_scope,
            inactive_identity,
            state,
            requested_sites,
            native_fallback_ref,
            packaging,
            research_only,
        })
    }

    fn to_value(&self) -> Value {
        let host = Out::new()
            .put(
                "model_checkpoint_digest",
                self.host.model_checkpoint_digest.as_str(),
            )
            .put("tokenizer_digest", self.host.tokenizer_digest.as_str())
            .opt(
                "chat_template_digest",
                self.host.chat_template_digest.as_deref(),
            )
            .put("precision", self.host.precision.as_str())
            .put(
                "runtime_profile_ref",
                self.host.runtime_profile_ref.as_str(),
            )
            .done();
        let reader = Out::new()
            .put("kind", self.reader.kind)
            .opt(
                "vocabulary_rows_validated",
                self.reader.vocabulary_rows_validated,
            )
            .opt(
                "learned_component_ref",
                self.reader.learned_component_ref.as_deref(),
            )
            .done();
        let writer = Out::new()
            .put("kind", self.writer.kind)
            .opt(
                "margin_evidence_ref",
                self.writer.margin_evidence_ref.as_deref(),
            )
            .done();
        let trigger = Out::new()
            .put("kind", self.trigger.kind)
            .opt(
                "learned_component_ref",
                self.trigger.learned_component_ref.as_deref(),
            )
            .done();
        let state = Out::new()
            .put("scope", "request")
            .put("max_register_bytes", self.state.max_register_bytes)
            .put("history_window_tokens", self.state.history_window_tokens)
            .done();
        let sites: Vec<Value> = self
            .requested_sites
            .iter()
            .map(|s| {
                Out::new()
                    .put("site", s.site.as_str())
                    .put("access", s.access)
                    .done()
            })
            .collect();
        let packaging = Out::new()
            .put("canonical_json_profile", CANONICAL_JSON_PROFILE)
            .put("identity_domain", IDENTITY_DOMAIN)
            .put(
                "learned_component_refs",
                self.packaging.learned_component_refs.clone(),
            )
            .done();
        Out::new()
            .put("schema", SCHEMA_TAG)
            .put("id", self.id.as_str())
            .put("revision", self.revision.as_str())
            .put("core_ref", self.core_ref.as_str())
            .put("host", host)
            .put("reader", reader)
            .put("writer", writer)
            .put("trigger", trigger)
            .put("causal_scope", self.causal_scope)
            .put("inactive_identity", self.inactive_identity)
            .put("state", state)
            .put("requested_sites", sites)
            .put("native_fallback_ref", self.native_fallback_ref.as_str())
            .put("packaging", packaging)
            .put("research_only", self.research_only)
            .done()
    }

    /// The prose adds no rule this build can check without a host: the
    /// site grant and the qualification are FI-94.
    fn check(&self) -> Result<()> {
        Ok(())
    }

    /// The `FORGE-WSB/v1` binding identity over canonical `axon.cjson/1` bytes:
    /// `sha256:SHA256("FORGE-WSB" || 0x00 || "v1" || 0x00 || canonical_manifest)`.
    fn doc_ref(&self) -> Result<String> {
        self.binding_id()
    }
}

impl WeightSpaceBinding {
    /// Computes the normative `FORGE-WSB/v1` identity of this binding manifest
    /// (`architecture/weight-space.md`):
    /// `sha256:SHA256("FORGE-WSB" || 0x00 || "v1" || 0x00 || canonical_manifest)`.
    pub fn binding_id(&self) -> Result<String> {
        let bytes = self.canonical_bytes()?;
        let digest = Sha256::new()
            .chain_update(b"FORGE-WSB\0v1\0")
            .chain_update(&bytes)
            .finalize();
        Ok(format!("sha256:{digest:x}"))
    }
}
