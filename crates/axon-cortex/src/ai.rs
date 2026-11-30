//! A model-backed [`PatchGenerator`].
//!
//! This is the production implementation of the seam: the one place a real
//! model contributes to a Cortex episode, and the narrowest interface it could
//! have. It is handed a function body and the facts Cortex observed, and it
//! returns a string. It holds no tool, chooses no action, and never learns the
//! name of the check that will adjudicate its work.
//!
//! Behind the `ai` feature, because a controller that cannot be built without a
//! model dependency would make the model load-bearing for the parts that do not
//! need one.

use crate::action::SymbolRef;
use crate::generate::{GenerationFailure, PatchConstraints, PatchGenerator, ProposedPatch};
use crate::Observation;

/// Proposes bodies by asking a language model.
pub struct AiPatchGenerator {
    /// Recorded verbatim in the episode. Not a label chosen for readability:
    /// two runs of one loop against different models must be distinguishable
    /// afterwards, and nothing downstream can recover it if it is lost here.
    model: String,
    /// The request settings every call sends ([`call_options`]).
    options: axon_ai::CallOptions,
    /// Every request sent so far ([`PatchGenerator::model_usage`]).
    calls: std::sync::Mutex<Vec<crate::usage::ModelCall>>,
}

impl AiPatchGenerator {
    /// `model` is the identity the episode records. It is required rather than
    /// defaulted, because a default would make every episode claim to have been
    /// produced by whatever the default happened to be that week.
    ///
    /// Sends `axon-ai`'s plain request ([`axon_ai::CallOptions::default`]).
    pub fn new(model: impl Into<String>) -> Self {
        Self::with_options(model, axon_ai::CallOptions::default())
    }

    /// `new` with the request settings `options`.
    pub fn with_options(model: impl Into<String>, options: axon_ai::CallOptions) -> Self {
        Self {
            model: model.into(),
            options,
            calls: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// `new` with the settings the process environment names
    /// ([`call_options`]). `Err` is a usage refusal naming the variable.
    pub fn from_env(model: impl Into<String>) -> Result<Self, String> {
        let options = call_options(|k| std::env::var_os(k), axon_ai::provider)?;
        Ok(Self::with_options(model, options))
    }
}

/// The reply cap (`max_tokens`) of every `ai:` request: a whole number of
/// tokens above 0. Unset: [`axon_ai::MAX_TOKENS`].
pub const MAX_TOKENS_ENV: &str = "AXON_CORTEX_AI_MAX_TOKENS";
/// OpenAI `reasoning_effort` of every `ai:` request, one of
/// [`axon_ai::REASONING_EFFORTS`]; only with `AXON_AI_PROVIDER=openai`.
/// Unset: no field is sent.
pub const REASONING_EFFORT_ENV: &str = "AXON_CORTEX_AI_REASONING_EFFORT";
/// The whole-request timeout of every `ai:` call in milliseconds, above 0.
/// Unset: [`HTTP_TIMEOUT`].
pub const TIMEOUT_ENV: &str = "AXON_CORTEX_AI_TIMEOUT_MS";

/// The request settings [`MAX_TOKENS_ENV`], [`REASONING_EFFORT_ENV`] and
/// [`TIMEOUT_ENV`] name, read through `get`. Every one unset:
/// [`axon_ai::CallOptions::default`], today's request. A value that is set but
/// not valid (empty included) is `Err`, never a fallback to the default: an
/// operator who raised the cap and mistyped it would otherwise run the cap
/// that failed. `provider` is asked only when a reasoning effort is set.
pub fn call_options(
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    provider: impl FnOnce() -> axon_ai::Provider,
) -> Result<axon_ai::CallOptions, String> {
    let read = |key: &str| -> Result<Option<String>, String> {
        match get(key) {
            None => Ok(None),
            Some(v) => v
                .into_string()
                .map(Some)
                .map_err(|_| format!("{key} is not UTF-8")),
        }
    };
    let positive = |key: &str, v: String, what: &str| -> Result<u64, String> {
        match v.parse::<u64>() {
            Ok(n) if n > 0 && n <= i64::MAX as u64 => Ok(n),
            _ => Err(format!("{key}=`{v}` is not {what} above 0")),
        }
    };
    let mut options = axon_ai::CallOptions::default();
    if let Some(v) = read(MAX_TOKENS_ENV)? {
        options.max_tokens = positive(MAX_TOKENS_ENV, v, "a whole number of tokens")? as i64;
    }
    if let Some(v) = read(TIMEOUT_ENV)? {
        let ms = positive(TIMEOUT_ENV, v, "a whole number of milliseconds")?;
        options.timeout = std::time::Duration::from_millis(ms);
    }
    if let Some(v) = read(REASONING_EFFORT_ENV)? {
        if !axon_ai::REASONING_EFFORTS.contains(&v.as_str()) {
            return Err(format!(
                "{REASONING_EFFORT_ENV}=`{v}` is not one of {}",
                axon_ai::REASONING_EFFORTS.join(", ")
            ));
        }
        if provider() != axon_ai::Provider::OpenAi {
            return Err(format!(
                "{REASONING_EFFORT_ENV} is set but AXON_AI_PROVIDER is not `openai`: \
                 reasoning_effort is an OpenAI request field the Anthropic codec has no \
                 place for"
            ));
        }
        options.reasoning_effort = Some(v);
    }
    Ok(options)
}

/// Strip a fenced code block if the model wrapped its answer in one.
///
/// Models fence code by habit even when told not to. Treating the fence as part
/// of the body would produce a file that does not parse, and the episode would
/// report a MODEL that proposed nonsense rather than a HARNESS that mangled a
/// good answer — a misattribution that would send the next person to tune a
/// prompt instead of fixing three lines here.
fn unfence(s: &str) -> String {
    let t = s.trim();
    let Some(rest) = t.strip_prefix("```") else {
        return s.to_string();
    };
    // Drop the info string on the opening fence (```axon, ```rust, …).
    let body = match rest.split_once('\n') {
        Some((_lang, b)) => b,
        None => return s.to_string(),
    };
    match body.rfind("```") {
        Some(end) => body[..end].to_string(),
        // An opening fence with no closing one is truncated output, not a
        // code block. Returning the input unchanged lets `validate` and the
        // compiler judge it, rather than silently inventing a terminator.
        None => s.to_string(),
    }
}

/// How long one `ai:` call can run when [`TIMEOUT_ENV`] is unset: the
/// whole-request timeout `axon-ai` sends it with
/// ([`axon_ai::DEFAULT_HTTP_TIMEOUT`]). The call is blocking and cannot be
/// cancelled once started.
pub const HTTP_TIMEOUT: std::time::Duration = axon_ai::DEFAULT_HTTP_TIMEOUT;

impl AiPatchGenerator {
    /// The answer of the one request `call` sends, which is recorded as a
    /// model call (`salvage`: a follow-up to a reply cut at the cap) when it
    /// left this process.
    fn metered(
        &self,
        salvage: bool,
        call: impl FnOnce() -> axon_ai::Metered,
    ) -> Result<(String, i64), axon_ai::CompletionError> {
        let axon_ai::Metered { result, usage } = call();
        if let Some(u) = usage {
            let call = crate::usage::ModelCall {
                prompt_tokens: u.prompt_tokens,
                completion_tokens: u.completion_tokens,
                reasoning_tokens: u.reasoning_tokens,
                finish_reason: u.finish_reason,
                latency_ms: u.latency_ms,
                device_ms: u.device_ms,
                queue_ms: u.queue_ms,
                salvage,
            };
            self.calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(call);
        }
        result
    }

    /// The proposal, or the failure, one `axon-ai` answer amounts to.
    fn proposal_of(
        &self,
        answer: Result<(String, i64), axon_ai::CompletionError>,
    ) -> Result<ProposedPatch, GenerationFailure> {
        match answer {
            // Not `Invalid`: the cut text, or the empty `content` of a model
            // that spent the cap reasoning, is not what the model proposed.
            // Reported as an empty or unparsable body it would send the
            // operator to the prompt instead of the cap.
            Err(axon_ai::CompletionError::Truncated { message, .. }) => {
                Err(GenerationFailure::Truncated(message))
            }
            // `Unavailable`, not `Declined`. Every other error this call can
            // return — no key, no network, a gateway refusing — is a fact
            // about the infrastructure, and reporting it as the model
            // declining would send an operator to rewrite a prompt that was
            // never sent.
            Err(axon_ai::CompletionError::Failed(e)) => {
                Err(GenerationFailure::Unavailable(e.message))
            }
            Ok((raw, _tokens)) => Ok(ProposedPatch {
                body: unfence(&raw),
                generator_id: self.id(),
            }),
        }
    }
}

impl PatchGenerator for AiPatchGenerator {
    fn id(&self) -> String {
        format!("ai:{}", self.model)
    }

    /// R3: an in-flight model call cannot be cut at the walk deadline, so it
    /// is not started with less than its timeout ([`HTTP_TIMEOUT`] or
    /// [`TIMEOUT_ENV`]) left.
    fn uncancellable_for(&self) -> Option<std::time::Duration> {
        Some(self.options.timeout)
    }

    fn propose(
        &self,
        observation: &Observation,
        target: &SymbolRef,
        constraints: &PatchConstraints,
    ) -> Result<ProposedPatch, GenerationFailure> {
        let prompt = crate::generate::build_prompt(observation, target, constraints);
        let answer = self.metered(false, || {
            axon_ai::complete_with_options_metered(&prompt, &self.model, &self.options)
        });
        self.proposal_of(answer)
    }

    fn model_usage(&self) -> Option<Vec<crate::usage::ModelCall>> {
        Some(self.calls.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let pairs: Vec<(String, OsString)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), OsString::from(v)))
            .collect();
        move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone())
    }

    fn openai() -> axon_ai::Provider {
        axon_ai::Provider::OpenAi
    }

    /// Every variable unset: today's request, and the provider is not asked.
    #[test]
    fn unset_variables_send_the_plain_request() {
        let opts = call_options(env(&[]), || panic!("provider asked")).unwrap();
        assert_eq!(opts, axon_ai::CallOptions::default());
        assert_eq!(opts.max_tokens, 1024);
        assert_eq!(opts.reasoning_effort, None);
        assert_eq!(opts.timeout, HTTP_TIMEOUT);
        assert_eq!(HTTP_TIMEOUT, std::time::Duration::from_secs(30));
        assert_eq!(
            AiPatchGenerator::new("m").uncancellable_for(),
            Some(HTTP_TIMEOUT)
        );
    }

    #[test]
    fn set_variables_set_the_cap_effort_and_timeout() {
        let opts = call_options(
            env(&[
                (MAX_TOKENS_ENV, "8192"),
                (REASONING_EFFORT_ENV, "low"),
                (TIMEOUT_ENV, "180000"),
            ]),
            openai,
        )
        .unwrap();
        assert_eq!(opts.max_tokens, 8192);
        assert_eq!(opts.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(opts.timeout, std::time::Duration::from_secs(180));
        // The walk admits a call by the timeout it will actually run under.
        assert_eq!(
            AiPatchGenerator::with_options("m", opts).uncancellable_for(),
            Some(std::time::Duration::from_secs(180))
        );
    }

    #[test]
    fn an_invalid_value_is_refused_never_defaulted() {
        let refused = |pairs: &[(&str, &str)]| call_options(env(pairs), openai).unwrap_err();
        for v in ["", "0", "-1", "1k", "1e4", " 8"] {
            let why = refused(&[(MAX_TOKENS_ENV, v)]);
            assert_eq!(
                why,
                format!("AXON_CORTEX_AI_MAX_TOKENS=`{v}` is not a whole number of tokens above 0")
            );
            let why = refused(&[(TIMEOUT_ENV, v)]);
            assert!(why.starts_with("AXON_CORTEX_AI_TIMEOUT_MS=`"), "{why}");
        }
        for v in ["", "LOW", "0.5", "extreme"] {
            let why = refused(&[(REASONING_EFFORT_ENV, v)]);
            assert!(
                why.starts_with(&format!(
                    "AXON_CORTEX_AI_REASONING_EFFORT=`{v}` is not one of none,"
                )),
                "{why}"
            );
        }
        let why = call_options(env(&[(REASONING_EFFORT_ENV, "low")]), || {
            axon_ai::Provider::Anthropic
        })
        .unwrap_err();
        assert!(why.contains("AXON_AI_PROVIDER is not `openai`"), "{why}");
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let bad = OsString::from_vec(vec![0xff]);
            let why =
                call_options(|k| (k == MAX_TOKENS_ENV).then(|| bad.clone()), openai).unwrap_err();
            assert_eq!(why, "AXON_CORTEX_AI_MAX_TOKENS is not UTF-8");
        }
    }

    /// FI-90 `second-candidate`: a reply cut at the cap reached the episode as
    /// `proposal invalid: empty body proposed for `shift``. It is its own
    /// failure, naming the cap.
    #[test]
    fn a_truncated_reply_is_its_own_failure_naming_the_cap() {
        let generator = AiPatchGenerator::new("Inkling-2-Mini");
        let failure = generator
            .proposal_of(Err(axon_ai::CompletionError::Truncated {
                message: "reply truncated at max_tokens 1024 (finish_reason length)".into(),
                tokens: 1836,
            }))
            .unwrap_err();
        assert_eq!(
            failure,
            GenerationFailure::Truncated(
                "reply truncated at max_tokens 1024 (finish_reason length)".into()
            )
        );
        assert_eq!(
            failure.to_string(),
            "generator reply truncated at max_tokens 1024 (finish_reason length)"
        );
        let failure = generator
            .proposal_of(Err(axon_ai::CompletionError::Failed(
                "AXON_AI_API_KEY (or ANTHROPIC_API_KEY) is not set"
                    .to_string()
                    .into(),
            )))
            .unwrap_err();
        assert_eq!(
            failure.to_string(),
            "generator unavailable: AXON_AI_API_KEY (or ANTHROPIC_API_KEY) is not set"
        );
        let patch = generator
            .proposal_of(Ok(("```axon\n    n * 2\n```".into(), 9)))
            .unwrap();
        assert_eq!(patch.body, "    n * 2\n");
        assert_eq!(patch.generator_id, "ai:Inkling-2-Mini");
    }

    /// `--unattended` refuses every `ai:` request setting: the envelope signs
    /// the generator, not a cap, effort or timeout the shell adds.
    #[test]
    fn unattended_runs_refuse_the_request_settings() {
        for var in [MAX_TOKENS_ENV, REASONING_EFFORT_ENV, TIMEOUT_ENV] {
            assert!(crate::unattended::REFUSED_ENV.contains(&var), "{var}");
        }
    }

    #[test]
    fn a_fenced_answer_is_unwrapped_and_an_unfenced_one_is_untouched() {
        assert_eq!(unfence("    n * 2\n"), "    n * 2\n");
        assert_eq!(unfence("```axon\n    n * 2\n```"), "    n * 2\n");
        assert_eq!(unfence("```\n    n * 2\n```\n"), "    n * 2\n");
        // Truncated output keeps its fence rather than being silently closed:
        // validate and the compiler judge it, and the episode reports a bad
        // proposal instead of a mangled good one.
        assert_eq!(unfence("```axon\n    n * 2"), "```axon\n    n * 2");
    }

    /// Every request that left is one recorded call, a salvage follow-up
    /// marked; a request that never left (`usage` `None`) is none. The
    /// answer passes through untouched.
    #[test]
    fn each_sent_request_is_recorded_once_and_an_unsent_one_never() {
        let generator = AiPatchGenerator::new("Inkling-2-Mini");
        assert_eq!(generator.model_usage(), Some(vec![]));
        let cut = axon_ai::CallUsage {
            prompt_tokens: Some(812),
            completion_tokens: Some(1024),
            reasoning_tokens: Some(1000),
            finish_reason: Some("length".into()),
            latency_ms: 9000,
            device_ms: Some(8800),
            queue_ms: Some(0),
        };
        let truncated = Err(axon_ai::CompletionError::Truncated {
            message: "reply truncated at max_tokens 1024 (finish_reason length)".into(),
            tokens: 1836,
        });
        let got = generator.metered(false, || axon_ai::Metered {
            result: truncated.clone(),
            usage: Some(cut),
        });
        assert_eq!(got, truncated);
        let answered = axon_ai::CallUsage {
            finish_reason: Some("stop".into()),
            latency_ms: 300,
            ..axon_ai::CallUsage::default()
        };
        let got = generator.metered(true, || axon_ai::Metered {
            result: Ok(("    n * 2".into(), 40)),
            usage: Some(answered),
        });
        assert_eq!(got, Ok(("    n * 2".into(), 40)));
        let unsent = Err(axon_ai::CompletionError::Failed(
            "AXON_AI_API_KEY (or ANTHROPIC_API_KEY) is not set"
                .to_string()
                .into(),
        ));
        let got = generator.metered(false, || axon_ai::Metered {
            result: unsent.clone(),
            usage: None,
        });
        assert_eq!(got, unsent);
        assert_eq!(
            generator.model_usage(),
            Some(vec![
                crate::usage::ModelCall {
                    prompt_tokens: Some(812),
                    completion_tokens: Some(1024),
                    reasoning_tokens: Some(1000),
                    finish_reason: Some("length".into()),
                    latency_ms: 9000,
                    device_ms: Some(8800),
                    queue_ms: Some(0),
                    salvage: false,
                },
                crate::usage::ModelCall {
                    finish_reason: Some("stop".into()),
                    latency_ms: 300,
                    salvage: true,
                    ..crate::usage::ModelCall::default()
                },
            ])
        );
    }
}
