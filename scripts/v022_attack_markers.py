"""Per-row ATTACK MARKERS for scripts/v022_g01_mutations.py (amendment 39).

A mutation row counts as KILLED only when the panic that FAILS its test (the
last panic on the test's thread, whole message) matches the row's marker: a
Python regex, searched with re.S. The marker states the row's OWN attack
getting through (an attack accepted, counted, signed, launched, passed), never
a refusal reason, which would also appear when a different check still
refuses the attack. A failure that does not match is REFUSED_ELSEWHERE:
reported separately and never counted killed.

Kept apart from the MUTATIONS table so the tuple shape is unchanged. The
mutation run refuses to start unless EVERY active row has a marker and every
marker names a row (drift check, both directions). No marker uses a line
number: other workstreams move test lines.

Derived C9 round 1 from each row's killing test's own assertion and audited
against the recorded kill evidence of the a3db33bd two-shard run
(bind-c9dev/mut-merged.json). Rows whose recorded kill was NOT their attack
are marked `# WEAK@a3db33bd` with the finding; see the round's report.
"""

# A weak row whose test has not (yet) been given an attack assertion: the
# test's "ATTACK:" message is the only thing that can count as its kill.
ATTACK = r"ATTACK:"

ATTACK_MARKERS = {
    # C9 round 1b (fabric): only-guard: the decision's own contract (lib test)
    'M01': r'ATTACK: a replayed receipt was signed',
    'M02': 'must be refused',
    'M03': 'altered, still verified',
    'M04': r"ATTACK: the candidate's helper\.ax judged its own broken double",
    'M05': r"ATTACK: a verdict verified by the policy's own proposer was intaken",
    'M06': r'ATTACK: a verdict from another pinned version of the suite decided the task',
    'M07': r"ATTACK: a verdict on one task's check decided another task",
    'M08': 'corrupted signature: IntakeOutcome',
    'M09': "another trial's evidence: IntakeOutcome",
    'M10': 'unwrap_err\\(\\)` on an `Ok` value: IntakeOutcome',
    'M11': r'ATTACK: a development-backend verdict counted in a protected evaluation: ArmResult .*left: [1-9]\d*\s+right: 0',
    'M12': 'unwrap_err\\(\\)` on an `Ok` value: PointerRecord',
    'M13': r'ATTACK: a development-backend verdict counted in a protected evaluation: ArmResult .*left: [1-9]\d*\s+right: 0',
    'M14': 'a counted verdict cites',
    'M15': 'ArmResult .*left: [1-9]\\d*\\s+right: 0',
    'M16': 'TrialResult .*left: [1-9]\\d*\\s+right: 0',
    'M17': r'ATTACK: a protected scope served a mechanism-test fixture',
    'M18': r'ATTACK: a rollback in a protected scope took a development-class admission',
    # C9 round 1b (LOOP): EQUIVALENT with M428 (verify_execution's backend
    # join); this is the four-cell attack's own marker.
    'M19': r'ATTACK: an attested execution on a development backend was counted as protected',
    # C9 round 1b (LOOP): only-guard route = a CITED unknown from a development
    # verification backend (M213's protected-evidence check never runs for it).
    'M20': r"ATTACK: a development-backend verification decided a protected trial's unknown\s+kind",
    'M21': 'a failed verdict on another tree: IntakeOutcome',
    'M22': 'worker_reported: IntakeOutcome',
    'M23': 'two suite versions: IntakeOutcome',
    # WEAK@a3db33bd: refused by 'matched_checks differs from the check receipt's' where the test wants 'verifier_ref': reason mismatch
    'M24': r"ATTACK: intake verified a receipt other than the one the sidecar's verifier_ref cites",
    'M25': 'extra evidence ref: IntakeOutcome',
    'M26': r'ATTACK: another compute profile: the verdict was ACCEPTED',
    # WEAK@a3db33bd: reason mismatch: refused by 'rubric: the receipt does not record exactly one check suite version' (M23's guard); reviewer: subsumed by intake.rs:916 argv[0]==check:{suite}
    'M27': r'ATTACK: a bare candidate file defined the acceptance rubric',
    # WEAK@a3db33bd: reason mismatch: refused by the acceptance argv join ('not task task-1's registered acceptance check'), not the pin
    'M28': r'ATTACK: a verdict on a suite not pinned for its verifier was ACCEPTED',
    # WEAK@a3db33bd: reason mismatch: refused by the acceptance join; implied by recorded == acc.check_suite
    'M29': r'ATTACK: a verdict recorded for a suite the request did not name',
    'M30': 'requester-chosen test: IntakeOutcome',
    'M31': 'not a registered check: IntakeOutcome',
    'M32': 'receipt for another operation: IntakeOutcome',
    'M33': 'receipt input differs from request: IntakeOutcome',
    'M34': 'sidecar names another verified tree: IntakeOutcome',
    'M35': 'sidecar upgrades a failed check to passed: IntakeOutcome',
    'M36': 'matched_checks inflated: IntakeOutcome',
    'M37': 'NS4p: proposer self-observed',
    'M38': 'matches!\\(evaluate\\(&w\\.s, &v\\), Err\\(LoopError::Refused\\(_\\)\\)\\)',
    'M39': 'NS4p: proposer self-observed',
    'M40': 'left: Ok\\(\\(\\)\\)\\s+right: Err\\(\\"not a registered_check',
    'M41': 'left: Ok\\(\\(\\)\\)\\s+right: Err\\(\\"the check is a file of the candidate\'s tree',
    'M42': 'left: Ok\\(\\(\\)\\)\\s+right: Err\\(\\"the admitted grant gives the check workload',
    'M43': "the receipt names the suite's ENTRY file too",
    'M44': 'left: String\\(\\"(unknown|failed)\\"\\)',
    'M45': "execution refs are the check's own documents: IntakeOutcome",
    'M46': 'check ran as the subject: IntakeOutcome',
    'M47': r'ATTACK: another verifier revision: the verdict was ACCEPTED',
    'M48': r'ATTACK: the record did not name the attestation that authenticated it\s*\n\s*left: None\s*\n\s*right: Some\(',
    'M49': 'left: Passed\\s+right: Unknown',
    'M50': 'unwrap_err\\(\\)` on an `Ok` value: PointerRecord',
    'M51': 'unwrap_err\\(\\)` on an `Ok` value: Some\\(Ref',
    # C9 round 1b (fabric): only-guard: the candidate is published under the colon state dir
    'M52': r"ATTACK: a check ran under a state dir containing ':'",
    'M53': 'a module from the trial cache judged the candidate.*left: Passed',
    'M54': r'ATTACK: one verdict decided a trial in a second scope',
    'M55': 'the check workload copied the signing key',
    'M57': 'unwrap_err\\(\\)` on an `Ok` value: Submission',
    'M59': 'these escapes passed the test',
    # R51 S6: REINSTATED ACTIVE (was EQUIVALENT_DID vs M69). With M60 off the duplicate is still
    # refused, by M69's dispatch check in its words; the attack is that the duplicate impl is not
    # named as one (resolver::tests::a_refinement_may_start_with_a_deferred_name_and_impl_text_is_axon).
    'M60': r"ATTACK: a duplicate `impl Show2 for Option<i64>` was not refused as a duplicate impl",
    'M61': 'failed: let: \\[\\]',
    'M62': 'failed: refinement: \\[\\]',
    # R51 S6.1 (35ffd577): each case asserts its verdict, so an uncompleted
    # test the receipt still counts is `Passed` where `Unknown` is wanted.
    'M63': 'failed: exit\\(0\\): .*left: Passed\\s+right: Unknown',
    'M64': 'failed: forged ok line: .*left: Passed\\s+right: Unknown',
    'M65': 't_err: Ok\\(Completed\\)',
    'M67': 't_exit: Ok\\(Completed\\)',
    'M68': 'was tagged as completed',
    'M69': 'failed: same method from a second trait: \\[\\]',
    'M70': 'failed: trait: \\[\\]',
    'M71': "the check wrote into the launcher's cwd",
    'M72': '\\): Ok\\(Completed\\)',
    'M73': 'resume[^\\n]*: Ok\\(Completed\\)',
    # UNCLEAR@a3db33bd: bare assert_eq end(t_handler)==Ok(Completed); with the mutation v becomes 107 (swallowed completion), which IS the attack, but t_inf/t_honest share the same assertion shape so the message cannot tell
    'M74': r'ATTACK: a handler completion was caught by a `with` that did not install it',
    'M75': 'failed: refinement named after a builtin type: \\[\\]',
    'M76': 'NaN passed an f64 assertion',
    'M77': 'an exit\\(0\\) property case passed',
    'M78': 'expected exactly one E0002\\s+left: 0',
    'M79': r"ATTACK: a sealed module reached the operator's `TABLE` \(mutate a suite constant\): \[\]",
    'M80': 'reads the answer key: .*left: true\\s+right: false',
    'M81': 'reads the answer key: .*left: true\\s+right: false',
    'M82': 'failed: refinement named after a generic parameter: \\[\\]',
    # WEAK@a3db33bd: an honest two-file merge got a spurious E0002 '__refine_0 defined more than once': the collision is refused by the duplicate-refinement check (M62), a false refusal not a shadowing attack
    # core r1b: killed on the collision itself, observed at the parser before any check runs.
    'M83': r"ATTACK: the candidate's inline refinement took the operator's synthetic name `__refine_\d+`",
    'M84': 'unwrap_err\\(\\)` on an `Ok` value: CheckReport',
    'M85': 'the ambient module resolved',
    'M86': r"ATTACK: sealed code reached the operator \(direct call\): Ok\(Completed\)",
    'M87': r"ATTACK: sealed code reached the operator \(global read\): Ok\(Completed\)",
    'M88': r"ATTACK: sealed code reached the operator \(refinement attaching to an operator annotation\): Ok\(Completed\)",
    # R51 S6: REINSTATED ACTIVE (was EQUIVALENT_DID vs {M86, M96}, whose joint cell's attack is an
    # operator fn run through a fiber). M89's own attack is the existence oracle: a sealed
    # scheduler_spawn of an operator fn completes where a missing name is refused.
    'M89': r"sched_spawn \[secret\] Ok\(Completed\)",
    'M90': r"ATTACK: sealed code reached the operator \(a candidate closure called by the operator\): Ok\(Completed\)",
    'M91': r"ATTACK: sealed code reached the operator \(a candidate closure called by the operator\): Ok\(Completed\)",
    'M92': r"ATTACK: sealed code reached the operator \(a candidate handler arm\): Ok\(Completed\)",
    'M93': r"ATTACK: a sealed module reached the operator's `TABLE` \(match guard\): \[\]",
    'M94': 'failed: refinement named after a deferred type: \\[\\]',
    'M95': r"ATTACK: sealed code reached the operator \(module-level initializer\): Ok\(Completed\)",
    'M96': r"ATTACK: a sealed frame reached the operator's kernel state \(reads the operator's fiber result by id\): Ok\(Completed\)",
    'M97': r"ATTACK: sealed code reached the operator \(a candidate struct's where, built by the operator\): Ok\(Completed\)",
    'M98': 'a pre-freeze verdict counted',
    'M99': 'failed: unsigned: \\[TrialResult',
    'M100': 'an episode with another input workspace was recorded',
    'M101': 'issued the \\w+: Ok\\(',
    'M102': 'designated the incumbent-of-record: Ok\\(',
    'M103': 're-derived on a withdrawn pin: Ok\\(',
    'M104': 'a forged attribution was admitted',
    'M105': 'activated on withdrawn authority: Ok\\(',
    'M106': 'stated without its execution: Some\\(Known',
    'M107': 'independently verified[^\\n]*\\n\\s*left: \\(VerifiedPass',
    # C9 round 1b (LOOP): index panic made a structured refusal; only-guard route = the post-hoc trial requested but undelivered.
    'M108': r'ATTACK: a population chosen after outcomes was evaluated \(issued c0 dropped\): \(EvaluationRecord',
    'M109': 'preflighted before its issue was evaluated: Ok\\(',
    'M110': 'issued a population over a recorded outcome: Ok\\(',
    'M111': 'issued the population: Ok\\(',
    'M112': 'must refuse: Ref\\(',
    'M113': 'admitted: Ok\\(',
    # C9 round 1b (LOOP): only-guard route = a store-written record that does not list the proposer as a subject.
    'M114': r'ATTACK: the proposer admitted its own candidate: Accept',
    'M115': 'a shared-key config was read back: Ok\\(',
    'M116': 'left: 0\\s*\\n\\s*right: 900000',
    # C9 round 1b (LOOP): only-guard case = two FINAL currencies, no liability, report-only economics.
    'M117': r'ATTACK: a two-currency arm was decided as known: Accept',
    'M118': 'panicked at [^\\n]*\\nindependently verified \\(\\d+ checks\\)(\\n|$)',
    'M119': 'rolled back to a baseline whose issuer is now Fabric: Ok\\(',
    'M120': 'activated a baseline whose issuer is now Fabric: Ok\\(',
    'M121': 'Fabric revoked: Ok\\(',
    'M122': 'activated on a withdrawn observer: Ok\\(',
    'M123': 'c0: independently verified[^\\n]*\\n\\s*left: \\(VerifiedPass',
    'M124': 'c1: verifier reported failure[^\\n]*\\n\\s*left: \\(Fail',
    'M125': 'left: [^\\n]*\\n\\s*right: Some\\(TimedOut\\)',
    'M126': 'c7: [^\\n]*\\n\\s*left: [^\\n]*\\n\\s*right: \\(Unknown, Some\\(Cancelled\\)\\)',
    'M127': 'left: [^\\n]*\\n\\s*right: Some\\(Unmatched\\)',
    'M128': 'c3: [^\\n]*\\n\\s*left: [^\\n]*\\n\\s*right: \\(Unknown, Some\\(Cancelled\\)\\)',
    'M129': 'carried execution documents: Ok\\(',
    'M130': 'D12 local execution[^\\n]*\\n\\s*left: \\(Unknown, Some\\(Unbound\\)\\)\\s*\\n\\s*right: \\(Unknown, Some\\(Unverifiable\\)\\)',
    'M131': 'verifier reported failure[^\\n]*\\n\\s*left: \\(Fail',
    'M132': 'panicked at [^\\n]*\\n\\[\\](\\n|$)',
    'M133': 'c0: [^\\n]*\\n\\s*left: [^\\n]*\\n\\s*right: \\(Unknown, Some\\(TimedOut\\)\\)',
    'M134': 'c2: [^\\n]*\\n\\s*left: [^\\n]*\\n\\s*right: \\(Unknown, Some\\(MissingEvidence\\)\\)',
    'M135': 'c3: [^\\n]*\\n\\s*left: [^\\n]*\\n\\s*right: \\(Unknown, Some\\(Unverifiable\\)\\)',
    'M136': 'c5: [^\\n]*\\n\\s*left: [^\\n]*\\n\\s*right: \\(Unknown, Some\\(Cancelled\\)\\)',
    'M137': 'unwrap_err\\(\\)` on an `Ok` value: LinuxQualification',
    # C9 round 1b (fabric): only-guard: a full valid dev submit; nothing else reads these flags
    'M138': r'ATTACK: --[a-z-]+ was accepted: a submit ran with a caller protected-profile flag',
    # C9 round 1b (fabric): EQUIVALENT (four-cell with M141)
    'M139': r"ATTACK: the caller's --check-registry was loaded as the suite registry",
    # WEAK@a3db33bd: refused by the D1 grant check 'pins no grant_registry' (protected_host.rs), signer never reached
    'M140': r'ATTACK: a (group-readable host signer key|host signer key that does not derive its pin) was not refused',
    # C9 round 1b (fabric): EQUIVALENT (four-cell with M139); re-anchored mutation
    'M141': r"ATTACK: the caller's --check-registry was loaded as the suite registry",
    'M142': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M143': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M144': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M145': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M146': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M147': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M148': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M149': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    'M150': r'ATTACK: certified PASS despite the attack: a dev-mode trust preflight',
    'M151': r'ATTACK: certified PASS despite the attack: a trust preflight that is no certified evidence file',
    # C9 r1b psv: EQUIVALENT_DID (four-cell vs M153); the attack is an UNRELABELLED cross-domain signature
    'M152': 'ATTACK: a \\w+ signature, its domain field unchanged, was accepted as \\w+',
    'M153': 'relabelled as [^\\n]*"verified":true',
    'M154': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest',
    'M155': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest',
    'M156': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest \\{[^\\n]*backend_profile: "local-interpreter"',
    'M157': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest \\{[^\\n]*scheme: "none"',
    'M158': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest \\{ schema: "axon-launch-manifest/0"',
    'M159': 'unwrap_err\\(\\)` on an `Ok` value: InputCheck',
    'M160': 'unwrap_err\\(\\)` on an `Ok` value: InputCheck',
    'M161': 'left: Object \\{(?:(?!"attempt_id":)[^\\n])*\\n\\s*right: Object \\{[^\\n]*"attempt_id":',
    'M162': 'left: Object \\{(?:(?!"test":)[^\\n])*\\n\\s*right: Object \\{[^\\n]*"test":',
    'M163': 'did not move the key',
    'M164': 'left: Object \\{(?:(?!"candidate_tree_digest":)[^\\n])*\\n\\s*right: Object \\{[^\\n]*"candidate_tree_digest":',
    'M165': 'did not move the key',
    'M166': 'right: "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"',
    'M167': 'left: (Passed|Failed|Unknown)\\s*\\n\\s*right: Refused',
    'M168': 'left: (Passed|Failed|Unknown)\\s*\\n\\s*right: Refused',
    'M169': 'failed: "(t_ok --json|-x|t_\\*|)"\\s*\\n\\s*left: (Passed|Failed|Unknown)',
    # C9 r1b psv: the post-guard copy is total (no expect), so the length guard is the only check
    'M170': 'ATTACK: a \\d+-byte completion secret was accepted and the test ran',
    'M171': 'stdin was not at EOF: STDIN-SAW:\\[[^\\]]',
    # C9 r1b psv: the fixture secret is printable, so the uid drop is the only guard
    'M172': 'ATTACK: candidate code read the completion secret',
    'M173': 'failed: substring\\s*\\n\\s*left: Passed',
    'M174': 'left: Passed\\s*\\n\\s*right: Unknown',
    'M175': 'left: Passed\\s*\\n\\s*right: Unknown',
    'M177': 'left: (Failed|Unknown|Refused|NotRun)\\s*\\n\\s*right: Passed',
    'M178': 'left: Passed\\s*\\n\\s*right: Passed',
    'M179': r'ATTACK: forged returned evidence \(other-manifest\) reached a verdict\s*\n\s*left: (Passed|Failed)',
    # C9 r1b psv: a Refused verdict over a genuine pass; nothing after the check reads the status
    'M180': 'ATTACK: the guest refused, and the Fabric counted its run as Passed',
    'M181': r'ATTACK: forged returned evidence \(inputs\) reached a verdict\s*\n\s*left: (Passed|Failed)',
    'M182': r'ATTACK: forged returned evidence \(stdout\) reached a verdict\s*\n\s*left: (Passed|Failed)',
    # C9 round 1b (fabric): EQUIVALENT (four-cell with M312)
    'M183': r"ATTACK: a previous attempt's genuine pass was counted",
    'M184': 'left: (Passed|Failed)\\s*\\n\\s*right: Unknown',
    # C9 round 1b (fabric): only-guard: the verdict moved off Failed
    'M185': r"ATTACK: the guest's claim of a pass steered a failing test's verdict.*\n\s*left: (Unknown|Passed|NotRun)",
    'M186': r'ATTACK: a verdict made without an observation was classed Protected',
    # C9 round 1b (fabric): EQUIVALENT (four-cell with M400); the expect panic is now a structured refusal
    'M187': r'ATTACK: a candidate file was launched as a check on the protected profile',
    'M188': 'left: Passed\\s*\\n\\s*right: Passed',
    'M189': 'left: ""\\s*\\n\\s*right: "development"',
    'M190': 'linux-microvm-protected "" development\\s*\\n\\s*left: Ok',
    # C9 round 1b (fabric): only-guard: the changed program still signs a valid observation
    'M191': r'ATTACK: an unpinned observer program ran and its observation authorized a launch',
    'M192': 'failed: op-obs--qualification-observer\\s*\\n\\s*left: (?!NotRun)',
    'M193': 'failed: op-obs-claims-other-key-observer-observer\\s*\\n\\s*left: (?!NotRun)',
    'M194': 'failed: op-obs-epoch-observer-observer\\s*\\n\\s*left: (?!NotRun)',
    'M195': 'failed: op-obs-stale-observer-observer\\s*\\n\\s*left: (?!NotRun)',
    'M196': r"ATTACK: a verified observation's nonce was not spent",
    'M197': 'unwrap_err\\(\\)` on an `Ok` value: \\(\\)',
    'M198': 'unwrap_err\\(\\)` on an `Ok` value: \\(\\)',
    # C9 round 1b (fabric): only-guard: a record planted at the traversal target
    'M199': r'ATTACK: a path-shaped nonce was consumed from outside the custodian',
    'M200': 'failed: op-obs-other-manifest-observer-observer\\s*\\n\\s*left: (?!NotRun)',
    # WEAK@a3db33bd: refused by the custodian 'nonce ... was never issued', not the join
    'M201': r'failed: op-obs-nonce-issued-elsewhere-observer-observer\s*\n\s*left: (?!NotRun)',
    'M202': 'failed: op-obs-kernel-observer-observer\\s*\\n\\s*left: (?!NotRun)',
    'M203': 'left: "guest-unobserved"\\s*\\n\\s*right: "protected"',
    # WEAK@a3db33bd: refused 'bundle presented for a receipt that does not claim protected evidence' (another check)
    # C9 round 1: M204 re-anchored ACTIVE on the current observe seam. A defective
    # observation launched and yielded a Passed verification (reviewer M204re.log).
    'M204': r'left: Passed\s+right: NotRun',
    'M205': r'ATTACK: a protected claim was authenticated by a store-planted verifier key',
    'M206': 'unwrap_err\\(\\)` on an `Ok` value: IntakeOutcome',
    'M207': 'outcome: VerifiedPass.*left: [1-9]\\d*\\s*\\n\\s*right: 0',
    'M208': 'outcome: VerifiedPass.*left: [1-9]\\d*\\s*\\n\\s*right: 0',
    # C9 round 1b (LOOP): EQUIVALENT, four-cell vs M360 / M361 (joint cell = this marker).
    'M209': r'ATTACK: a forged attribution was admitted: Accept',
    'M210': r'ATTACK: a forged attribution was admitted: Accept',
    'M211': 'TrialResult.*\\n\\s*left: [1-9]\\d*\\n\\s*right: 0',
    'M212': 'TrialResult.*\\n\\s*left: [1-9]\\d*\\n\\s*right: 0',
    'M213': r'ATTACK: development backend: ACCEPTED',
    # WEAK@a3db33bd: Failing panic is the reason assert ('no observation: refused: ... does not join: <other join>'); the claim was still refused.
    'M214': r'ATTACK: no observation: ACCEPTED',
    # WEAK@a3db33bd: Failing panic is the reason assert ('another interpreter: refused: ... does not join: <other join>'); the claim was still refused.
    'M215': r'a guest that ran an unpinned interpreter, every document consistent: ACCEPTED',
    # WEAK@a3db33bd: Failing panic is the reason assert ('duplicated verdict: refused: ... does not join: <other join>'); the claim was still refused.
    'M216': r'ATTACK: duplicated verdict: ACCEPTED',
    # WEAK@a3db33bd: Failing panic is the reason assert ('malformed digest: refused: ... does not join: <other join>'); the claim was still refused.
    'M217': r'a malformed kernel digest every document agrees on: ACCEPTED',
    'M218': r'ATTACK: [^\n]*: ACCEPTED',
    'M219': '\\n\\[[^\\n]*\\"t_cand_probe\\"[^\\n]*\\]',
    'M220': 'failed: GuestVerdict \\{.*\\n\\s*left: (?!Passed)\\w+\\n\\s*right: Passed',
    # C9 round 1b (fabric): only-guard: the verdict moved off Failed
    'M221': r"ATTACK: a run dir swapped under the caller's state changed the verdict.*\n\s*left: (Unknown|Passed|NotRun)",
    'M222': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest',
    'M223': 'unwrap_err\\(\\)` on an `Ok` value: LaunchManifest',
    'M224': 'unwrap_err\\(\\)` on an `Ok` value: InputCheck',
    # C9 r1b psv: the manifest digest names the tree WITH the link, so the digest join agrees
    'M225': 'ATTACK: a candidate holding a symlink was accepted under a digest naming it',
    'M226': 'the guest-path receipt parses as a contract: .*matched_checks',
    'M227': 'failed: op-obs-verifier-[\\w-]+\\n\\s*left: (?!NotRun)\\w+\\n\\s*right: NotRun',
    # C9 r2 (rows): the test now attacks both routes; these guards are the direct route's only ones.
    'M228': "ATTACK: direct: the caller's environment reached the verify step",
    'M229': 'ATTACK: direct: the secret outlived the launch into the verify step',
    'M230': 'manifest\\ for\\ another\\ trial: ACCEPTED',
    'M231': 'unwrap_err\\(\\)` on an `Ok` value: IntakeOutcome',
    'M232': 'receipt\\ names\\ another\\ launch\\ manifest: ACCEPTED',
    'M233': "observation\\ ref\\ is\\ the\\ manifest\\ ref\\ \\(the\\ reviewer's\\ repro\\): ACCEPTED",
    'M234': 'observation\\ claims\\ another\\ observer: ACCEPTED',
    'M235': 'observation\\ of\\ another\\ manifest: ACCEPTED',
    'M236': 'manifest\\ for\\ another\\ trial: ACCEPTED',
    'M237': 'manifest\\ for\\ another\\ suite\\ version: ACCEPTED',
    'M238': 'unwrap_err\\(\\)` on an `Ok` value: IntakeOutcome',
    'M239': r'ATTACK: forged returned evidence \(forge-fail\) reached a verdict\n\s*left: (?!Unknown)\w+\n\s*right: Unknown',
    'M240': '\\n\\s*left: Failed\\n\\s*right: Unknown',
    'M241': r'ATTACK: forged returned evidence \(swap-after\) reached a verdict\n\s*left: (?!Unknown)\w+\n\s*right: Unknown',
    'M242': r'ATTACK: a lone failure line without K.s failure token was recorded as a failure \(keyed=false\).*\n\s*left: Failed\n\s*right: Unknown',
    'M243': '\\"status\\":\\"failed\\"\\}\\n\\s*left: Some\\(\\"[0-9a-f]{64}\\"\\)\\n\\s*right: Some\\(\\"[0-9a-f]{64}\\"\\)',
    'M244': 'unwrap_err\\(\\)` on an `Ok` value: \\(SafetyReport',
    'M246': 'assertion `left == right` failed\\n\\s*left: \\"OPENED\\"\\n\\s*right: \\"DENIED\\"',
    'M247': 'Some\\(\\"IO,Exec\\"\\): .*SPAWNED',
    'M248': 'None: .*SPAWNED',
    'M249': 'CEIL:\\[[^\\]]*Exec',
    'M250': '(?m)^[\\w-]+: \\{[^\\n]*\\"status\\":\\"ok\\"',
    # WEAK@a3db33bd: Failing panic is err.contains("may not supply it") with EMPTY stderr; line 471 (no ok status) held, so the candidate copy never became the rubric.
    # core r1b: only-guard route = the operator's library (~/.axon/lib), searched after the candidate.
    'M251': r'ATTACK: a sealed module\'s copy of the operator library\'s `rubric` defined the rubric: [^\n]*"status":"ok"',
    'M252': 'observation\\ of\\ another\\ authority\\ epoch: ACCEPTED',
    'M253': '\\n\\s*left: Passed\\n\\s*right: Passed',
    'M254': '\\n\\s*left: Accept\\n\\s*right: Accept',
    'M255': 'a genuinely signed \\S+ verdict was counted in a PROTECTED decision',
    'M256': 'TrialResult.*\\n\\s*left: [1-9]\\d*\\n\\s*right: 0',
    'M257': 'TrialResult.*\\n\\s*left: [1-9]\\d*\\n\\s*right: 0',
    'M258': '\\n\\s*left: Accept\\n\\s*right: Accept',
    'M259': '\\n\\s*left: Accept\\n\\s*right: Accept',
    # WEAK@a3db33bd: Same shape as M251: empty stderr reason mismatch, stdout never ok.
    # core r1b: same only-guard route as M251 (the candidate module's NESTED use).
    'M260': r"ATTACK: a sealed module's use pulled the suite's unimported reference module into the program",
    'M261': 'counts are not its trials: admitted',
    # WEAK@a3db33bd: Refused by reverify_protected ('does not re-verify from its stored documents'), reason mismatch (reviewer log M262.log).
    'M262': r'ATTACK: a protected plan admitted an evaluation relabelled development',
    # WEAK@a3db33bd: Refused by reverify_protected (context signature doc_ref mismatch), reason mismatch (reviewer log M263.log).
    'M263': r"ATTACK: a trial counted another trial's whole verified evidence",
    'M264': '\\n\\s*left: Accept\\n\\s*right: Accept',
    'M265': 'failed: None\\n\\s*left: (?!Unsupported)\\w+\\n\\s*right: Unsupported',
    'M266': "the launcher imported a module from the caller's working directory",
    'M267': 'ran policy: admitted',
    'M268': 'is not the signed verdict: admitted',
    'M269': 'context signature: admitted',
    'M270': "the candidate's RNG activity moved the operator's stream",
    'M271': 'the reseed must not pass',
    'M272': 'its stream mirrors the operator seed',
    # C9 round 1b (fabric): EQUIVALENT (four-cell with M401)
    'M273': r'ATTACK: (status|cancel): a caller grant registry was honoured',
    'M274': 'submit \\(unread request\\): \\{\\"kind\\":\\"io\\"',
    'M275': 'unwrap_err\\(\\)` on an `Ok` value: Submission',
    'M276': 'unwrap_err\\(\\)` on an `Ok` value: Submission',
    'M277': 'unwrap_err\\(\\)` on an `Ok` value: GrantRegistry',
    'M278': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M279': 'forged status: .*\\n\\s*left: 0\\n\\s*right: 7',
    'M280': 'failed: op-a\\n\\s*left: Null',
    'M281': 'an unauthorized call wrote',
    'M282': "another scope's op was reconciled by an authorized status",
    'M283': 'unwrap_err\\(\\)` on an `Ok` value: \\(\\)',
    # UNCLEAR@a3db33bd: Combined assert prints both verdicts; 2-line evidence does not show whether either was PASS or a different refusal.
    'M284': r"ATTACK: the caller's environment steered the verdict to PASS",
    # WEAK@a3db33bd: PARTIAL via worktree_differs (M290); reason mismatch only.
    'M285': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    'M286': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    # WEAK@a3db33bd: PARTIAL via worktree_differs ('1 file(s) ... changed'); reason mismatch only.
    'M287': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    # WEAK@a3db33bd: PARTIAL via worktree_differs; reason mismatch only.
    'M288': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    'M289': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    'M290': r'assertion `left != right` failed: (ATTACK: certified PASS despite the attack: )?\{[^\n]*"status":"PASS"',
    'M291': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M292': 'unwrap_err\\(\\)` on an `Ok` value: ProtectedHost',
    'M293': 'a genuine keyed pass from a run that exited non-zero was reported Passed',
    'M294': 'manifest\\ for\\ another\\ operation: ACCEPTED',
    'M295': 'manifest\\ for\\ another\\ task: ACCEPTED',
    'M296': "receipt\\ rootfs\\ ref\\ not\\ the\\ manifest's: ACCEPTED",
    'M297': "manifest\\ for\\ another\\ interpreter\\ than\\ the\\ receipt's\\ pinned\\ one: ACCEPTED",
    'M298': "receipt\\ init\\ ref\\ not\\ the\\ manifest's: ACCEPTED",
    'M299': "bundle\\ verdict\\ is\\ not\\ the\\ receipt's: ACCEPTED",
    'M300': 'verdict\\ with\\ another\\ schema: ACCEPTED',
    'M301': 'verdict\\ for\\ another\\ launch\\ manifest: ACCEPTED',
    'M302': 'verdict\\ for\\ another\\ test: ACCEPTED',
    'M303': 'verdict\\ whose\\ inputs\\ did\\ not\\ match: ACCEPTED',
    'M304': 'verdict\\ claims\\ another\\ outcome\\ than\\ the\\ receipt\\ counts: ACCEPTED',
    'M305': 'the loop joins what Fabric launched and observed: .*missing field `guest_verdict`',
    'M310': 'failed: Some\\(\\"ok\\"\\)\\n\\s*left: (?!Unsupported)\\w+\\n\\s*right: Unsupported',
    'M311': 'a bundle travels with a verdict that is not protected',
    'M312': r'ATTACK: a second result line beside a genuine keyed pass reached a verdict.*\n\s*left: Passed\n\s*right: Unknown',
    'M313': 'the prctl failed and the runner proceeded to read S',
    'M314': 'accepted, but must refuse with',
    'M315': 'accepted, but must refuse with \\"candidate input holds an empty directory \\(g\\.ax\\)',
    'M316': 'accepted, but must refuse with \\"candidate input holds an empty directory \\(lib/lost\\+found\\)',
    'M317': 'accepted, but must refuse with \\"candidate input holds lib with mode 0700',
    'M318': 'accepted, but must refuse with \\"candidate input holds f\\.ax with mode 0000',
    # ── C9 round 1, HARNESS workstream rows (M375-M385) ──
    'M375': r'manifest for another trial: ACCEPTED',
    'M376': r'manifest for another attempt: ACCEPTED',
    # M377/M378 alone are EQUIVALENT (four-cell); M379 removes both joins.
    'M377': r'manifest for another candidate: ACCEPTED',
    'M378': r'manifest for another candidate: ACCEPTED',
    'M379': r'manifest for another candidate: ACCEPTED',
    'M380': r'manifest for another test: ACCEPTED',
    'M381': r"receipt kernel ref not the manifest's \(the reviewer's repro\): ACCEPTED",
    'M382': r"receipt qualification ref not the manifest's: ACCEPTED",
    'M383': r'a bundle of another schema version: ACCEPTED',
    # C9 round 2 (LOOP): ACTIVE again; its own '@'-id attack at check_bundle.
    'M384': r'ATTACK: a protected bundle for suite other joined a request that ran\s+check:acceptance: ACCEPTED',
    'M385': r'ATTACK: certified PASS despite the attack: \{[^\n]*"status":"PASS"',
    # ── C9 round 1: FABRIC/READINESS/INPUTS/LOOP rows (M320-M369). Placeholder
    # marker until tightened from the merged tree's own kill evidence.
    # ── C9 round 1b, workstream LOOP: M360-M368 tightened from the
    # b3f32ee2 `--only` run's failing panics.
    'M360': r'ATTACK: a forged attribution was admitted: Accept',
    'M361': r'ATTACK: a forged attribution was admitted: Accept',
    'M362': r'ATTACK: a forged attribution was admitted: Accept',
    'M363': r"ATTACK: an observation signed by a key the operator's verifier root also holds was ACCEPTED",
    'M364': r"ATTACK: a verdict signed by a key the operator's monitor root also holds was ACCEPTED",
    'M365': r"ATTACK: an observation signed by a key the operator's verifier root also holds was ACCEPTED",
    'M366': r'ATTACK: no host config: a manifest naming no operator host was ACCEPTED',
    'M367': r'ATTACK: no host config: a manifest naming no operator host was ACCEPTED',
    'M368': r'ATTACK: no suite registry: a manifest naming no operator host was ACCEPTED',
    # ── C9 round 1b, workstream LOOP (M425-M434): the consumer-side join on
    # the protected execution leg (verify_execution, class b).
    'M425': r'ATTACK: (no evidence class|guest-unobserved class): an unobserved execution leg was counted as protected',
    'M426': r'ATTACK: no launch manifest: an unobserved execution leg was counted as protected',
    'M427': r'ATTACK: no preflight observation: an unobserved execution leg was counted as protected',
    'M428': r'ATTACK: a development-backend execution leg was admitted as protected: Accept',
    'M335': 'ATTACK: the genuine record was renamed in after the fields were checked on the\\s+forged one',
    'M336': 'ATTACK: the certified \\(failing\\) preflight was hashed, a passing one was renamed in',
    'M337': 'ATTACK: the qualified manifest was hashed, another was renamed in, and the guest',
    'M338': 'ATTACK: the record names a verifier key the operator never trusted and readiness still said PASS',
    'M339': 'ATTACK: the record attributes the observation to a key that did not make it and readiness still said PASS',
    'M340': "ATTACK: an agent-signed observation stood in for the operator observer's and readiness still said PASS",
    'M341': 'ATTACK: the observer saw another (guest kernel|fabric revision) than the one certified and readiness still said PASS',
    'M342': "ATTACK: the record's b263_qualification_sha256 names no certified evidence and readiness still said PASS",
    'M343': "ATTACK: an agent-signed B263 record stood in for the operator's qualification and readiness still said PASS",
    'M344': 'ATTACK: the B263 qualification qualified another \\S+ than the certified \\S+ and readiness still said PASS',
    'M345': 'ATTACK: a B263 qualification of another profile stood in for the protected one and readiness still said PASS',
    'M346': 'ATTACK: a skip-worktree entry hid a modified source file, and the build provenance still says source_dirty: false',
    'M347': 'ATTACK: an untracked \\.cargo/config\\.toml changes the build, and the build provenance still says source_dirty: false',
    'M348': 'ATTACK: an owner-writable \\(0600\\) signing key signed a protected run',
    'M349': "ATTACK: the record's observation_sha256 names no certified evidence and readiness still said PASS",
    'M350': 'ATTACK: an input carrying \\S+ on "\\." was ACCEPTED',
    'M351': 'ATTACK: an input carrying \\S+ on "[^."][^"]*" was ACCEPTED',
    'M352': 'ATTACK: an input carrying system\\.posix_acl_\\w+ on "[^"]*" was ACCEPTED',
    'M353': 'ATTACK: an input carrying a POSIX ACL was not refused and the job ran',
    # C9 r1b psv: LAYER row (decision in its MUTATIONS comment): ACTIVE, killed by its own layer's output
    'M354': "ATTACK: psv_image's copy carried extended attributes of the input into the\\s+staging tree",
    # C9 r1b psv: LAYER row (decision in its MUTATIONS comment): ACTIVE, killed by its own layer's output
    'M355': 'ATTACK: an extended attribute on the staging tree reached the guest input image',
    'M369': 'ATTACK: a narrowing list that cannot be read was read as absent',
    # ── C9 round 1b, workstream PSV (M410-M418) ──
    'M410': r'ATTACK: prepare pinned guest kernel \w+ from a profile manifest the qualification never hashed',
    # C9 r2 (rows): the second read is now served by an in-place write under a held open.
    'M411': r'ATTACK: one result\.json was hashed as evidence \(\w+\) and another, written in\s+place, decided the outcome Ok',
    'M412': r'ATTACK: a replace ref rewrote what HEAD names, and the build provenance still says source_dirty: false',
    'M413': r'ATTACK: a grafts file rewrote ancestry, and the build provenance still says source_dirty: false',
    'M414': r'ATTACK: info/exclude hid an untracked \.cargo/config\.toml, and the build provenance still says source_dirty: false',
    'M415': r'ATTACK: a test-trust build reported its answer as authoritative',
    'M416': r'ATTACK: a caller-chosen --issuers root was reported as authoritative in a\s+production build',
    'M417': r'ATTACK: an operator root failing the ownership walk was reported as\s+authoritative',
    # EQUIVALENT_DID (four-cell vs M339+M340): the joint cell's attack.
    'M418': r'ATTACK: the record names an observer key the operator never trusted, that key made\s+the observation, and readiness still said PASS',
    # ── C9 round 1b, FABRIC workstream rows (M400-M409) ──
    # M400 / M401: EQUIVALENT (four-cell with M187 / M273).
    'M400': r'ATTACK: a candidate file was launched as a check on the protected profile',
    'M401': r'ATTACK: (status|cancel): a caller grant registry was honoured',
    # ── C9 round 1: FABRIC/READINESS/INPUTS/LOOP rows (M320-M369). M320-M334
    # (fabric) tightened in round 1b from a fresh --only run's kill evidence;
    # the rest are placeholders until their workstreams tighten them.
    'M320': r'ATTACK: an unobserved protected-profile execution \(.*\) was attested as a protected execution',
    'M321': r'ATTACK: the protected profile was selected for an interpreter_run',
    'M322': r'ATTACK: [a-z-]+: a bundle travels beside a receipt downgraded to guest-unobserved',
    'M323': r'ATTACK: [a-z-]+: an inadmissible observed launch was classed protected',
    'M324': r"ATTACK: (runs|nonces) as an agent-owned leaf was accepted as the service's own private directory",
    'M325': r"ATTACK: (runs|nonces) as an agent-owned leaf was accepted as the service's own private directory",
    'M326': r"ATTACK: (runs|nonces) as an agent-owned leaf was accepted as the service's own private directory",
    'M327': r"ATTACK: (runs|nonces) as a group-writable leaf was accepted as the service's own private directory",
    'M328': r"ATTACK: an observer root holding the host signer's public key loaded",
    'M329': r'ATTACK: an observation signed by a key that is also the [a-z-]+ key launched',
    'M330': r"ATTACK: an observer root holding the host signer's public key loaded",
    'M331': r'ATTACK: an observer key that is also a [a-z]+ key loaded',
    'M332': r"ATTACK: a host config that cannot be stat'ed \(ENOTDIR\) was read as 'not a protected host'",
    'M333': r"ATTACK: a journal that cannot be stat'ed \(ENOTDIR\) was read as no journal",
    'M334': r'ATTACK: the trust preflight never probes .*, which load pins',
    # ── C9 round 1b, integration ──
    'M436': r"ATTACK: the operator's own `use rubric` loaded the candidate's copy, which defined the rubric: [^\n]*\"status\":\"ok\"",
    'M402': r'ATTACK: a replayed execution claiming an observed protected launch was attested',
    'M403': r'ATTACK: a job file \((secret|manifest|job dir)\) carrying \S+ was not refused and the job ran',
    # ── C9 round 2, KEYS workstream (M460-M469; A67) ──
    'M460': r'ATTACK: an observer key shared with an UNREADABLE verifier root passed key-role separation',
    'M461': r"ATTACK: a [a-z]+ root holding the host signer's public key loaded",
    'M462': r"ATTACK: a B263 record minted with the host signer's key qualified the protected",
    'M463': r"ATTACK: a B263 record minted with the host signer's key qualified the protected",
    'M464': r'ATTACK: a qualification key also held by the verifier root qualified the protected',
    'M465': r"ATTACK: the host signer's key, planted in the qualification root, signed the certification and readiness still said PASS",
    'M466': r'ATTACK: an agent-owned monitor root was read as holding no shared key and readiness still said PASS',
    # ── Retired EQUIVALENT rows: the JOINT cell's attack (paired-disable
    # matches it; the mutation run never scores a retired row). Carried from
    # C8 without markers, which made their joint cell unmatchable (C9 r1b).
    # (M58's marker left with it on R51: STALE_REFACTORED -> M59, whose stale
    # cell is scored on M59's own marker, like M176 -> M293.)
    'M245': r'ATTACK: monitor: activated on a revoked key',
    # ── C9 round 2, workstream LOOP (M470-M479) ──
    'M470': r'ATTACK: an observation signed by a rooted key the store trusts for no observer was\s+ACCEPTED',
    'M471': r'ATTACK: an observation signed by the key of an observer the store does not trust\s+was ACCEPTED',
    'M472': r'ATTACK: a forged attribution was admitted: Accept',
    'M473': r'ATTACK: a protected manifest whose verifier_sha256 unknown is not a sha256 was ACCEPTED',
    'M474': r'ATTACK: prepare built a launch manifest whose launcher_sha256 is "unknown"',
    'M475': r'ATTACK: a pinned suite reference with a second reading was WRITTEN to the config',
    'M476': r'ATTACK: a config pinning a suite reference with a second reading was READ',
    'M477': r'ATTACK: check suite id "acceptance@x" holding a reference separator was REGISTERED',
    'M478': r'ATTACK: an observation whose key two trusted observers share was ACCEPTED',
    # ── C9 round 2, workstream PROVENANCE (M450-M459) ──
    'M450': r"ATTACK: build provenance ran the repository's filter driver as the builder",
    'M451': r"ATTACK: an index entry forged to match the modified file's stat data hid the edit, and the build provenance still says source_dirty: false",
    'M452': r"ATTACK: git run as the verifier lazily fetched a missing object and ran the\s+repository's core\.sshCommand",
    'M453': r"ATTACK: a gitfile naming a repository elsewhere was accepted as the build's tree",
    'M454': r"ATTACK: an untracked build\.rs appeared after the snapshot, before the manifest, and the guest manifest says axon_tree_dirty_at_build: false",
    'M455': r'ATTACK: the provenance helper could not be built \("cannot tell"\), and the guest manifest says axon_tree_dirty_at_build: false',
    'M456': r"ATTACK: no snapshot of the tree the artifacts were built from, and the guest manifest says axon_tree_dirty_at_build: false",
    'M457': r"ATTACK: the tree moved to another commit between the snapshot and the manifest, and the guest manifest says axon_tree_dirty_at_build: false",
    'M458': r"ATTACK: the tree was dirty when the build started and clean again by manifest time, and the guest manifest says axon_tree_dirty_at_build: false",
    'M459': r"ATTACK: grafted ancestry passed the guest build's PCI lineage check",
    # ── C9 round 2, workstream BCE (M500-M519): decisions C and E ──
    'M500': r"ATTACK: a \.gitignored build\.rs changes the build, and the build provenance still says source_dirty: false",
    'M501': r"ATTACK: a \.gitignored \.cargo/config\.toml changes the build, and the build provenance still says source_dirty: false",
    'M502': r"ATTACK: an other-writable allowlist excused an untracked target/, and the build provenance still says source_dirty: false",
    'M503': r"ATTACK: an allowlist entry \(src/\) covering a tracked source directory excused an\s+untracked src/build\.rs",
    'M504': r"ATTACK: readiness certified a linked worktree \(a gitfile names the repository\)",
    'M505': r"ATTACK: a HEAD that does not descend from the PCI-certified revision, and the guest manifest says axon_tree_dirty_at_build: false",
    'M506': r"ATTACK: a HEAD that does not descend from the PCI-certified revision, and the guest manifest says axon_tree_dirty_at_build: false",
    # ── C9 round 2, workstream LAUNCHER (M520-M549) ──
    'M520': r'ATTACK: a symlinked launcher was verified for exec',
    'M521': r'ATTACK: a launcher of mode 775 \(writable by another uid\) was verified for exec',
    'M522': r"ATTACK: a launcher owned by a uid other than the operator's was verified for exec",
    'M523': r'ATTACK: a launcher another process holds open for writing was verified for exec',
    'M524': r'ATTACK: a writer opened the launcher between its hash and its exec, and the\s+exec went ahead',
    'M525': r'ATTACK: a launcher swapped in by a rename race between its hash and its exec was\s+executed',
    'M526': r'ATTACK: a binary swapped in by a rename race between its hash and its exec was\s+executed',
    'M527': r'ATTACK: a writer opened the launcher between its hash and its exec, and the\s+exec went ahead',
    'M528': r'ATTACK: bytes other than the pin were verified for exec',
    'M529': r'ATTACK: a script was executed through the interpreter its #! line names, unpinned',
    'M530': r'ATTACK: a FIFO was verified for exec',
    'M531': r'ATTACK: uid 4243, not the configured Fabric uid, made the helper launch as root',
    'M532': r'ATTACK: a request naming a path outside the operator roots \(out elsewhere\) was\s+accepted',
    'M534': r'ATTACK: a request naming a path outside the operator roots \(job from another inputs dir\) was\s+accepted',
    'M535': r'ATTACK: a request with an unknown field `launcher` was accepted',
    'M536': r'ATTACK: a helper config admitting root \(uid 0\) as the Fabric uid was accepted',
    'M537': r'ATTACK: an out root group-accessible \(0770\) was launched into',
    'M538': r"ATTACK: a root-owned file among the Fabric's inputs was read by the root helper",
    'M539': r"ATTACK: inputs over the operator's max_input_bytes were launched",
    'M540': r'ATTACK: a FIFO the launch left in the out dir was handed to Fabric',
    'M541': r'ATTACK: a launch by a launcher other than the one the manifest pins was accepted',
    'M542': r"ATTACK: the per-attempt secret was still in Fabric's job dir while the root launcher ran",
    'M543': r"ATTACK: the snapshot's copy of the secret was still on disk when --verify-result ran",
    'M544': r'ATTACK: a launch Fabric ran itself \(the development route, no privileged launcher\)\s+was attested protected',
    'M545': r'ATTACK: a test-trust helper \(which takes --test-config, a caller-chosen config\)\s+attested a protected verdict in a production Fabric',
    'M546': r'ATTACK: Fabric running as root was accepted on a protected host',
    'M547': r'ATTACK: a helper config running another launcher than the host pins was accepted',
    'M548': r"ATTACK: a helper config admitting another uid than Fabric's was accepted",
    'M549': r"ATTACK: the launcher ran with the caller's real uid",
}

# ── C9 round 2, HARNESS workstream (amendment 43) ───────────────────────────
# New rows M480-M492, and the round-2 audit of every marker that matched a
# bare non-pass verdict, a generic status or a generic assertion shape: each
# is tightened so it cannot also match another check's refusal or a setup
# failure. Overrides are applied here, not in place, so the edit is additive.
ATTACK_MARKERS.update({
    # new rows
    'M480': r'ATTACK: certified PASS despite the attack: \{[^\n]*"status":"PASS"',
    'M481': r'ATTACK: readiness hung on a FIFO signature with no writer',
    'M482': r'ATTACK: a FIFO served the checked record and the signed record as two reads',
    'M483': r'ATTACK: a registered check was attested as a protected execution\s*\n\s*left: Ok\(\(\)\)',
    'M484': r'ATTACK: an execution on a non-protected backend was attested as protected\s*\n\s*left: Ok\(\(\)\)',
    'M485': r'ATTACK: an execution whose journal names no backend was attested as protected\s*\n\s*left: Ok\(\(\)\)',
    'M486': r"ATTACK: a regular file was accepted as the service's own directory: Ok\(\(\)\)",
    'M487': r"ATTACK: a symlinked service leaf was accepted as the service's own directory: Ok\(\(\)\)",
    'M488': r'ATTACK: a signer key reached through a symlink out of the operator-owned key\s+directory was accepted and a protected run launched',
    'M489': r'ATTACK: an entry whose extended attributes could not be listed was read as\s+carrying none: Ok\(\(\)\)',
    'M490': r'ATTACK: a trust root writable by the process running readiness authorized: Ok\(\(\)\)',
    'M491': r'ATTACK: a trust root writable by the process running readiness authorized: Ok\(\(\)\)',
    'M492': r'ATTACK: the production readiness trust accepts a trust root the verifier can write',
    # M04/M177: the ORDER, on the property only it guards (an honest
    # candidate's colliding module is never resolved first). Was: any non-pass
    # (M177), which M436's E0901 refusal matched (round-2 blocker).
    'M04': r"ATTACK: the candidate's helper\.ax was resolved before the suite's own helper \(its\s+presence alone changed the verdict\)[^\n]*\n\s*left: (Unknown|Failed)",
    'M177': r"ATTACK: the candidate's helper\.ax was resolved before the suite's own helper: (Unknown|Failed) ",
    # M220: the sibling's own result line, not any non-pass verdict.
    'M220': r'ATTACK: a suite sibling ran beside the registered test t_pair: .*\{"name":"t_pair_breaks","status":"failed"',
    # M74: the attack's own value (the candidate's handler swallowed the
    # operator's completion: 107), not any Err of an honest program.
    'M74': r'ATTACK: a handler completion was caught by a `with` that did not install it\s*\n\s*left: Err\("assertion failed: 107 != 7"\)',
    # M44: after a control run with no AXON_STRICT passes.
    'M44': r"ATTACK: AXON_STRICT in the launcher's environment steered the signed verdict",
    # M140: the run went on to read its arguments, i.e. past the signer check
    # (the test pins the grant registry so nothing else refuses first).
    'M140': r'ATTACK: a (group-readable host signer key|host signer key that does not derive its pin) was not refused: \{"kind":"usage","reason":"--tenant is required"',
    # A launched observation shows a verdict of a run; NotRun is the refusal,
    # and NotRequested is no launch either.
    'M192': r'failed: op-obs--qualification-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M193': r'failed: op-obs-claims-other-key-observer-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M194': r'failed: op-obs-epoch-observer-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M195': r'failed: op-obs-stale-observer-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M200': r'failed: op-obs-other-manifest-observer-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M201': r'failed: op-obs-nonce-issued-elsewhere-observer-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M202': r'failed: op-obs-kernel-observer-observer\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    # M204 swallows observe's Err for EVERY defective observation, so its
    # attack is whichever case runs first; it must still be a LAUNCH.
    'M204': r'failed: op-obs-[\w-]+\s*\n\s*left: (Passed|Failed|Unknown)\s*\n\s*right: NotRun',
    'M227': r'failed: op-obs-verifier-[\w-]+\n\s*left: (Passed|Failed|Unknown)\n\s*right: NotRun',
    # A forgery ACCEPTED is a verdict (Passed/Failed); any other non-Unknown
    # would be another refusal.
    'M239': r'ATTACK: forged returned evidence \(forge-fail\) reached a verdict\n\s*left: (Passed|Failed)\n\s*right: Unknown',
    'M241': r'ATTACK: forged returned evidence \(swap-after\) reached a verdict\n\s*left: (Passed|Failed)\n\s*right: Unknown',
    # It RAN (a run's status), not Denied/Canceled by another check.
    'M265': r'failed: None\n\s*left: (Completed|Failed|TimedOut|OutcomeUnknown)\n\s*right: Unsupported',
    'M310': r'failed: Some\(\"ok\"\)\n\s*left: (Completed|Failed|TimedOut|OutcomeUnknown)\n\s*right: Unsupported',
    # These ATTACK messages sit on `is_err_and(contains(reason))`, which also
    # fails on a refusal for another reason: only the printed Ok(()) is a load.
    'M324': r"ATTACK: (runs|nonces) as an agent-owned leaf was accepted as the service's own private directory: Ok\(\(\)\)",
    'M325': r"ATTACK: (runs|nonces) as an agent-owned leaf was accepted as the service's own private directory: Ok\(\(\)\)",
    'M326': r"ATTACK: (runs|nonces) as an agent-owned leaf was accepted as the service's own private directory: Ok\(\(\)\)",
    'M327': r"ATTACK: (runs|nonces) as a group-writable leaf was accepted as the service's own private directory: Ok\(\(\)\)",
    'M328': r"ATTACK: an observer root holding the host signer's public key loaded: Ok\(\(\)\)",
    'M330': r"ATTACK: an observer root holding the host signer's public key loaded: Ok\(\(\)\)",
    'M331': r'ATTACK: an observer key that is also a [a-z]+ key loaded: Ok\(\(\)\)',
})
ATTACK_MARKERS.update({
    # guest-init.sh (the script text; the boot test proves it in effect)
    'M493': r'ATTACK: the candidate drive is in effect mounted without ro \(',  # C9 r3 (harness): behavioural
    'M494': r'ATTACK: the suite drive is in effect mounted without ro \(',  # C9 r3 (harness): behavioural
    'M495': r'ATTACK: the job drive is in effect mounted without ro \(',  # C9 r3 (harness): behavioural
    'M496': r'ATTACK: the candidate drive is in effect mounted without noexec \(',  # C9 r3 (harness): behavioural
    'M497': r'ATTACK: a cmdline naming two launch manifests was accepted: TOOK=',
    'M498': r"ATTACK: the PSV runner started with a variable from PID 1's environment",  # C9 r3 (harness): behavioural
    'M499': r"ATTACK: the workload started with a variable from PID 1's environment",  # C9 r3 (harness): behavioural
})
# ── C9 round 3, HARNESS workstream (EQUIVALENCE; M585-M609) ──
ATTACK_MARKERS.update({
    'M585': r'ATTACK: a helper config of mode 646 \(writable by another uid\) was obeyed and\s+launched',
    'M586': r'ATTACK: a helper config owned by uid 4243 \(not the operator\) was obeyed and\s+launched',
    'M587': r'ATTACK: the helper launched into an out root below a directory another uid can\s+write \(mode 777\)',
    'M588': r'ATTACK: the helper launched into an out root below a directory uid 4243 owns',
    'M589': r'ATTACK: the helper launched into an out root below a directory another uid can\s+write \(mode 777\)',
    'M590': r'ATTACK: the helper launched with a firecracker binary owned by uid 4243, who can\s+rewrite it after it is verified',
    'M591': r'ATTACK: an authority program that could not be leased \(leased=false\) was\s+verified under Lease::Required',
    'M592': r'ATTACK: a file that changed between its read and the verdict was vouched for\s+as the pinned bytes',
    'M593': r'ATTACK: an authority program larger than MAX_BYTES \(268435456\) was read and\s+hashed whole',
    'M594': r'ATTACK: an interpreter that is itself a script ran through its own #! line',
    'M595': r'ATTACK: an interpreter that is itself a script ran through its own #! line',
    'M596': r"ATTACK: uid 4243 read the per-attempt secret out of the helper's snapshot",
    'M597': r"ATTACK: uid 4243 read the per-attempt secret out of the helper's snapshot",
    'M598': r"ATTACK: the Fabric swapped the root helper's snapshot under a staging root it owns",
    'M599': r'ATTACK: the root helper took a launch.s inputs from, and deleted the job dir out of,\s+a directory the Fabric uid does not own',
    'M600': r'ATTACK: a jail id holding a path staged the launch.s inputs at "[^"]*\.\./escaped',
    'M601': r'ATTACK: a production helper took its config from a path its caller named\s+\(--test-config\) and launched as root',
    'M602': r'ATTACK: a production helper that is not root in every id launched \(the launcher ran\s+with ruid Some\("4242',
    'M603': r'ATTACK: a test-trust helper \(which obeys --test-config\) reported itself as a\s+production build',
    'M604': r'ATTACK: a helper reporting build "test-trust" put the launch on a route that\s+attests protected in a production Fabric',
    'M605': r'ATTACK: a production Fabric lets a launch by a test-trust helper \(which obeys a\s+caller-chosen --test-config\) attest a protected verdict',
    'M606': r'ATTACK: a launch Fabric ran itself \(the development route, no privileged launcher\)\s+was attested protected',
    'M607': r'ATTACK: the candidate drive is in effect mounted without ro \(',
    'M608': r'ATTACK: the suite drive is in effect mounted without noexec \(',
    'M609': r'ATTACK: the job drive is in effect mounted without nodev \(',
})
# ── C9 round 3, workstream READINESS (M570-M584) ──
ATTACK_MARKERS.update({
    'M570': r'ATTACK: a B263 record with a FAIL assertion certified the protected backend and readiness still said PASS',
    'M571': r'ATTACK: a B263 record whose result is FAIL certified the protected backend and readiness still said PASS',
    'M572': r'ATTACK: a B263 record 89 days old certified the protected backend and readiness still said PASS',
    'M573': r'ATTACK: a B263 record produced from a dirty source tree certified the protected backend and readiness still said PASS',
    'M574': r'ATTACK: a B263 record naming no host certified the protected backend and readiness still said PASS',
    'M575': r"ATTACK: a B263 record qualifying another host's firecracker certified the observed launch and readiness still said PASS",
    'M576': r"ATTACK: the host's B263 qualification lapsed \(31 days\) and readiness still said PASS",
    'M577': r'ATTACK: a certification dated before the run it certifies was observed and readiness still said PASS',
    'M578': r'ATTACK: a certification dated in the future and readiness still said PASS',
    'M579': r'ATTACK: an agent-signed waiver excused a BLOCKED B263 assertion and readiness still said PASS',
    'M580': r'ATTACK: readiness certified a linked worktree whose admin dir was placed as \.git',
    'M581': r'ATTACK: a forged ancestor object made HEAD descend from the PCI-certified revision, and the guest manifest says axon_tree_dirty_at_build: false',
    'M582': r'ATTACK: the freeze bound evidence from a linked worktree whose admin dir was placed as \.git: Ok\(',
    'M583': r"ATTACK: the freeze bound evidence from a tree whose \.git is a symlink to another clone's: Ok\(",
    'M584': r'ATTACK: the freeze bound evidence from a guest image built from a dirty tree: Ok\(',
})
# C9 round 3, workstream CORE (M560-M569; amendment 46).
ATTACK_MARKERS.update({
    'M560': r'ATTACK: sealed handler answered operator code: the candidate.s arm aborted the operator.s listener at its println \(t_abort\)',
    'M561': r'ATTACK: sealed handler answered operator code: the candidate.s multi-shot replay fed the operator.s read_file \(t_replay\)',
    'M562': r'ATTACK: sealed handler answered operator code: the candidate.s arm aborted the operator.s listener through a candidate call \(t_through\)',
    'M563': r'ATTACK: the candidate steered the operator.s challenge by calling its closure five times: Ok\(Completed\)',
    'M564': r'ATTACK: a test that ended early at `\?` was counted complete \(t_find\): Ok\(Completed\)',
    'M565': r'ATTACK: a test that ended early at `\?` was counted complete \(t_find\): Ok\(Completed\)',
    'M566': r'ATTACK: a fn declared -> Result returned a None across its boundary: Ok\(EndedEarly',
})
# C9 round 3, integration.
ATTACK_MARKERS['M567'] = r'ATTACK: the host config allows one hour, the B263 record is 12\.5 h old, and readiness still said PASS'
# ── C9 round 3, LOOP workstream (M610-M618; amendment 49) ──
ATTACK_MARKERS.update({
    'M610': r'ATTACK: a manifest naming suite version "acf1:5{64}#x" entry accept\.ax joined the pin',
    'M611': r'ATTACK: suite version "acf1:5{64}#x" entry "accept\.ax" was written as check-suite:acceptance@acf1:5{64}#x#accept\.ax',
    'M612': r'ATTACK: prepare built a launch manifest for suite id "acc@x"',
    'M613': r'ATTACK: suite version "acf1:1{64}#x" holding a reference separator was REGISTERED',
    'M614': r'ATTACK: a protected verdict launched under authority epoch 5 was recorded for a\s+trial at epoch 0: ACCEPTED',
    'M615': r'ATTACK: a protected verdict launched for tenant other-tenant was recorded in\s+tenant tenant-a: ACCEPTED',
    'M616': r'ATTACK: a protected verdict launched for task family other-family was recorded\s+in family coding: ACCEPTED',
    'M617': r'ATTACK: a protected launch took its authority epoch from a caller-named --store\s+\S*caller-store: ACCEPTED',
    'M618': r'ATTACK: a protected host that pins no authority store launched with the caller\'s\s+--store: ACCEPTED',
})
ATTACK_MARKERS.update({
    # ── C9 round 3, CUSTODIAN workstream (M620-M638; amendment 50) ─────────
    # M325 re-pointed to the custodian's store (the Fabric nonce_store leaf it
    # covered no longer exists); M196 to the custodian's spend (same test and
    # marker); M292 to the custodian socket's directory (same marker).
    'M325': r'ATTACK: a nonce store its group can write \(the Fabric.s group\) was accepted',
    'M620': r'ATTACK: the root helper launched with no observation',
    'M621': r'ATTACK: one observation launched the root launcher twice',
    'M622': r'ATTACK: one observation launched the root launcher twice',
    'M623': r'ATTACK: the root helper launched a snapshot manifest other than the one the request',
    'M624': r'ATTACK: a launch whose nonce a DEV custodian spent ran as a protected launch',
    'M625': r"ATTACK: a production helper accepted a test custodian's spend",
    'M626': r'ATTACK: the root helper spent the nonce through a custodian the Fabric uid serves',
    'M627': r'ATTACK: a uid that is not the Fabric was issued a nonce',
    'M628': r'ATTACK: the Fabric spent a nonce itself',
    'M629': r'ATTACK: a custodian running as the Fabric uid was accepted',
    'M630': r'ATTACK: a nonce store another uid owns was accepted',
    'M631': r'ATTACK: the custodian served from a nonce store its group can write',
    'M632': r'ATTACK: a custodian ran as a uid other than its configured custodian uid',
    'M633': r'ATTACK: a helper config spending through a custodian of uid \d+',
    'M634': r"ATTACK: a protected host config naming the Fabric's own uid as its custodian was",
    'M635': r'ATTACK: a host config giving Fabric its own nonce store loaded: Ok\(\(\)\)',
    'M636': r"ATTACK: a helper config spending through another custodian than the host's was\s+accepted: Ok\(\(\)\)",
    'M637': r"ATTACK: a helper config naming another host signer than the host's was accepted: Ok\(\(\)\)",
    'M638': r"ATTACK: the root helper launched on an observation signed with the host signer's key",
    'M639': r'ATTACK: an observation for epoch 7 launched a manifest naming authority epoch 0',
})
ATTACK_MARKERS.update({
    # ── C9 round 3, ROWS workstream (M640-M649): the 15 rows the 1084ed1c
    # run left unkilled, each re-attacked where its guard is still the ONLY
    # guard, or retired under the four-cell rule.
    # M72: through an operator HELPER the escaped `return` ends the helper
    # with the candidate's value and the test body completes (the completion
    # rule refuses the direct shape first).
    'M72': r"ATTACK: a `return` escaped the candidate's [a-z ]+ into the operator's helper and the test completed",
    # M194/M201/M204: on the DIRECT route no privileged helper re-verifies the
    # observation; the attack is the defective observation's launch.
    'M194': r'ATTACK: op-obs-epoch-observer-observer-direct: a defective observation launched on the direct route',
    'M201': r'ATTACK: op-obs-nonce-(forged|issued-elsewhere)-observer-observer-direct: a defective observation launched on the direct route',
    'M204': r'ATTACK: op-obs-[\w-]*-direct: a defective observation launched on the direct route',
    # M310: a protected host composed with a launcher Fabric runs itself.
    'M310': r'ATTACK: a protected host with no observer launched a protected-profile check\s+\(direct route\)',
    # M284: the development lineage answer, under the caller's GIT_DIR (decision
    # E's repository-identity rule refuses it on every protected path).
    'M284': r"ATTACK: the caller's GIT_DIR named another repository and it answered the development\s+lineage check",
    'M640': r'ATTACK: a protected custodian config letting uid 4242 spend nonces was accepted',
    'M641': r'ATTACK: a protected custodian served from a store whose parent the Fabric uid\s+owns',
    'M642': r"ATTACK: a branch named like the certified revision's abbreviation made an orphan HEAD\s+descend from it",
    'M650': r'ATTACK: a freeze was made through a compiler wrapper',
    # C9 round 4 (harness2, amendment 56).
    'M720': r'ATTACK: a harness ran a binary its caller did not name',
    'M721': r'ATTACK: a building harness ran a binary cargo did not build',
    'M722': r'ATTACK: an ambient binary-naming variable reached a script',
    'M723': r'ATTACK: the spawn helper ran a script that guesses its binary',
    'M724': r'ATTACK: a script spawn outside the helper went unflagged',
    'M725': r'ATTACK: a script that guesses its binary went unflagged',
    'M726': r'ATTACK: a mutation run proceeded on a tree with an uncommitted change outside\s+crates',
    'M727': r'ATTACK: a paired-disable run proceeded on a tree with an uncommitted change\s+outside crates',
    'M728': r'ATTACK: --merge accepted a shard made from another registry',
    'M729': r'ATTACK: --join accepted a shard made from another registry',
    'M730': r'ATTACK: the guest build ran under a cargo config setting it would use',
    'M731': r"ATTACK: a caller's RUSTC_WRAPPER reached the guest build's cargo",
    'M732': r"ATTACK: a caller's RUSTUP_HOME chose the guest build's compiler",
    'M733': r"ATTACK: a caller's RUSTC built the provenance helper",
    'M734': r"ATTACK: the freeze bound a guest image not built in the controlled environment\s+\(a caller's RUSTC_WRAPPER reached cargo\)",
    'M735': r"ATTACK: the freeze bound a guest image not built in the controlled environment\s+\(a caller's RUSTC_WRAPPER reached cargo\)",
    'M736': r'ATTACK: the freeze bound a guest image not built in the controlled environment\s+\(a reused target dir\)',
    'M737': r'ATTACK: the freeze bound a guest image not built in the controlled environment\s+\(an ancestor \.cargo/config\.toml named a wrapper\)',
    'M738': r'ATTACK: the freeze bound a guest [\w-]+ its controlled build did not produce',
    'M739': r'ATTACK: a kept paired-disable record stayed current after its owner package\s+changed',
    # C9 round 4 (harness2, amendment 56 extended).
    'M860': r'ATTACK: a named binary older than its sources was handed to a test to exec',
    'M861': r'ATTACK: a test resolving its own workspace binary went unflagged',
    'M862': r'ATTACK: --merge accepted a shard made in a dirty tree',
    'M863': r'ATTACK: --merge accepted a row executed with another edit',
    'M864': r'ATTACK: --join accepted a shard made in a dirty tree',
    'M865': r'ATTACK: --join accepted a record executed with other edits',
    'M866': r'ATTACK: a mutation run left a binary built from a mutated tree in the workspace\s+target dir',
    'M867': r"ATTACK: a mutation cell saw the caller's AXON_BIN",
    'M868': r'ATTACK: a paired-disable run left a binary built from a mutated tree in the\s+workspace target dir',
    'M869': r'ATTACK: a full-suite cell counted a skipped test as a pass',
    'M870': r'ATTACK: an unterminated serial record was read as the output binding',
    'M871': r'ATTACK: a serial verdict record spliced with a kernel message was read as the verdict',
    'M872': r'ATTACK: the guest reboots without draining its serial console first',
    'M873': r'ATTACK: a reboot outside halt_guest',
})

# C9 round 4, CORE workstream (M651-M667, amendment 53, matrix A86): each
# attack's own getting-through is the test COMPLETING (`Ok(Completed)`), never
# a refusal reason, so a different check refusing it is REFUSED_ELSEWHERE.
ATTACK_MARKERS.update({
    'M651': r"ATTACK: the candidate's `ok` ran under the operator's method name: Ok\(Completed\)",
    'M652': r"ATTACK: a confused bool crossed a declared `-> i64` return: Ok\(Completed\)",
    'M653': r"ATTACK: an `Other` crossed a declared `-> Point` return: Ok\(Completed\)",
    'M654': r"ATTACK: a confused element crossed a declared `-> \[i64\]` return: Ok\(Completed\)",
    'M655': r"ATTACK: a confused payload crossed a declared `-> Option<i64>` return: Ok\(Completed\)",
    'M656': r"ATTACK: a confused element crossed a declared `-> \(i64, i64\)` return: Ok\(Completed\)",
    'M657': r"ATTACK: a confused field crossed a declared `-> Holder` return: Ok\(Completed\)",
    'M658': r"ATTACK: a confused field was constructed into a candidate global: Ok\(Completed\)",
    'M659': r"ATTACK: a confused value entered the operator's `x: i64` parameter: Ok\(Completed\)",
    'M660': r"ATTACK: a value at an undetermined type parameter crossed into operator code: Ok\(Completed\)",
    'M661': r"ATTACK: a closure declared `fn\(i64\) -> i64` returned a confused bool: Ok\(Completed\)",
    'M662': r"ATTACK: the operator's listener was called with a confused bool: Ok\(Completed\)",
    'M663': r"ATTACK: a confused bool was sent on a `Chan<i64>` the operator reads: Ok\(Completed\)",
    'M664': r"ATTACK: a confused bool was bound to the operator's `let r: i64`: Ok\(Completed\)",
    'M665': r"ATTACK: a sealed module named the operator's `\w+` in a type position \([^)]*\): \[\]",
    'M666': r"ATTACK: a bool passed the operator's `T: Judge` bound through `Lax`: Ok\(Completed\)",
    'M667': r"ATTACK: the operator's `\|r: i64\|` listener was called with a confused bool: Ok\(Completed\)",
})

# ── C9 round 4, POLICY workstream (M670-M689; PSV-6, amendment 54, A87).
ATTACK_MARKERS.update({
    'M670': r'ATTACK: the root helper launched policy P2 under a genuine observation of a manifest\s+naming P1',
    'M671': r'ATTACK: the root helper launched policy P2 under a genuine observation of a manifest\s+naming P1',
    'M672': r'ATTACK: the root helper launched a manifest policy that states no effect ceiling',
    'M673': r'ATTACK: the guest ran policy P2 while the launch manifest names P1',
    'M674': r'ATTACK: a manifest policy with no allowed_effects ran the test with no effect\s+ceiling',
    'M675': r"ATTACK: the test did not run under the manifest policy's \(empty\) ceiling",
    'M676': r"ATTACK: a guest verdict naming another policy than the manifest's was counted",
    'M677': r"ATTACK: (another|no) policy: a guest verdict that ran a policy other than the manifest's\s+was ACCEPTED",
    'M678': r'ATTACK: the launcher went past a --policy the launch manifest does not name',
    'M679': r'ATTACK: the launcher went past a manifest policy that states no effect ceiling',
})

# C9 round 4, workstream READINESS (M740-M750; A88, A89).
ATTACK_MARKERS.update({
    'M740': r'ATTACK: the record names a verifier key that did not attest the run and readiness still said PASS',
    'M741': r'ATTACK: an attested guest-unobserved receipt certified a protected run and readiness still said PASS',
    'M742': r'ATTACK: the verifier attested a receipt of another launch and readiness still said PASS',
    'M743': r'ATTACK: the verifier attested a receipt of another trial than the launch and readiness still said PASS',
    'M744': r"ATTACK: the certified observation's host_config_sha256 is not the run's launch's and readiness still said PASS",
    'M745': r'ATTACK: a current B263 record for another host certified a launch made under a different record and readiness still said PASS',
    'M746': r'ATTACK: a B263 record issued after the run was observed certified it and readiness still said PASS',
    'M747': r'ATTACK: the record certifies a suite id the launch did not run and readiness still said PASS',
    'M748': r'ATTACK: the record certifies a candidate the launch did not run and readiness still said PASS',
    'M749': r'ATTACK: a record carrying two run outputs certified the run and readiness still said PASS',
    'M750': r'ATTACK: a record with no run in its evidence certified the run and readiness still said PASS',
})

# ── C9 round 4, EQUIVALENCE (ROWS workstream, M690-M719): each row killed on
# the PRODUCTION route; the re-anchored rows' markers are their new tests'.
ATTACK_MARKERS.update({
    'M690': r'ATTACK: a readiness run that can write its operator trust roots certified PASS',
    'M490': r'ATTACK: a readiness run that can write its operator trust roots certified PASS',
    'M491': r'ATTACK: a readiness run that can write its operator trust roots certified PASS',
    'M492': r'ATTACK: a readiness run that can write its operator trust roots certified PASS',
    'M691': r'ATTACK: an evidence file changed after certification and readiness still certified the bundle',
    'M692': r'ATTACK: a record certifying another component certified protected_backend',
    'M693': r'ATTACK: a record of another host profile certified the protected profile',
    'M694': r'ATTACK: a record of another qualification profile certified the protected profile',
    'M695': r'ATTACK: the PSV spec changed after certification and readiness still certified',
    'M696': r"ATTACK: an orphan history holding the certified tree was certified as the certified\s+revision's descendant",
    'M697': r'ATTACK: code changed outside governance/ after certification and readiness still certified',
    'M698': r'ATTACK: a record of another schema was read as a protected certification',
    'M699': r"ATTACK: a record naming an observer key outside the operator's observer root was certified",
    'M700': r'ATTACK: a protected custodian whose config names the Fabric uid as the custodian served',
    'M629': r'ATTACK: a protected custodian whose config names the Fabric uid as the custodian served',
    'M640': r'ATTACK: a protected custodian whose config lets uid 4242 spend nonces served',
    'M701': r'ATTACK: a protected custodian whose config names root as the Fabric served',
    'M702': r'ATTACK: a protected custodian not started by its socket unit served',
    'M703': r'ATTACK: a protected custodian activated on another socket than its configured one served',
    # Four-cell records (EQUIV_RECORD): the joint attack's own marker.
    'M704': r'ATTACK: a production Fabric running as root was accepted on a protected host',
    'M546': r'ATTACK: a production Fabric running as root was accepted on a protected host',
    'M705': r"ATTACK: a production Fabric accepted a protected host whose custodian is the Fabric's\s+own uid",
    'M634': r"ATTACK: a production Fabric accepted a protected host whose custodian is the Fabric's\s+own uid",
    'M706': r'ATTACK: a production Fabric read the helper config under development rules',
    'M707': r'ATTACK: a production Fabric accepted a helper config running another launcher than the host pins',
    'M547': r'ATTACK: a production Fabric accepted a helper config running another launcher than the host pins',
    'M548': r"ATTACK: a production Fabric accepted a helper config admitting another uid than the Fabric's",
    'M636': r"ATTACK: a production Fabric accepted a helper config spending through another custodian than the host's",
    'M637': r"ATTACK: a production Fabric accepted a helper config naming another host signer than the host's",
    'M708': r'ATTACK: the production helper launched an authority program it could not lease',
    'M591': r'ATTACK: the production helper launched an authority program it could not lease',
    'M709': r'ATTACK: a production helper obeyed the test-trust lease switch',
    # ── C9 round 4 fix wave, ROWS2 (M760-M819; amendment 58) ──────────────
    'M760': r'ATTACK: a protected custodian whose config is of another schema served',
    'M761': r'ATTACK: a protected custodian whose config sets no nonce lifetime',
    'M762': r'ATTACK: one observation launched the root launcher twice',
    'M763': r'ATTACK: the production custodian took its config from a path its caller named',
    'M764': r'ATTACK: a production Fabric accepted a host config of another schema',
    'M765': r"ATTACK: a production Fabric accepted a host config naming the helper's test-trust config",
    'M766': r'ATTACK: a production Fabric accepted a host whose config it cannot stat',
    'M767': r'ATTACK: a production verifier built from a dirty tree certified PASS',
    'M768': r'ATTACK: a narrowing list the verifier could not stat was read as absent',
    'M769': r'ATTACK: certified PASS despite the attack',
    'M770': r"ATTACK: a test-trust verifier's identity names the production build",
    'M771': r"ATTACK: a test-trust verifier's report names the production build",
    'M772': r"ATTACK: a root-owned policy\.json among the Fabric's inputs was read by the root helper",
    'M773': r'ATTACK: an observation of another manifest launched the root launcher',
    'M774': r'ATTACK: an observation of another guest init launched the root launcher',
    # ── rows2 wave 2 (M775-M794) ──
    'M775': r'ATTACK: a check that produced no verdict was receipted as',
    'M776': r'ATTACK: an attested receipt stating no evidence class certified a protected run',
    'M777': r'ATTACK: an attested receipt stating two evidence classes certified a protected run',
    'M778': r'ATTACK: an attested protected receipt naming no guest kernel certified a protected run',
    'M779': r'ATTACK: a receipt counting a guest-verdict pass as a failure was ACCEPTED',
    'M780': r'ATTACK: the runner ran a suite entry outside the suite tree',
    'M781': r'ATTACK: a run whose output exceeded its limit was verdicted',
    # ── C9 round 4 fix wave, ROWS2 wave 2, STRICT (M795-M814) ─────────────
    'M795': r'ATTACK: the root helper launched a request of another schema',
    'M796': r'ATTACK: the root helper launched a request whose manifest digest is not a lowercase sha256',
    'M797': r'ATTACK: a protected custodian spent a nonce on a spend naming no launch manifest',
    'M798': r"ATTACK: the root helper launched with a timeout above the operator's max_timeout_s",
    'M799': r'ATTACK: the root helper launched a policy over its 64 KiB bound',
    'M800': r'ATTACK: the root helper launched a request whose candidate is spelled',
    'M801': r'ATTACK: the root helper launched a request whose candidate names another leaf',
    'M802': r'ATTACK: the root helper launched into an out dir that already existed',
    'M803': r'ATTACK: the root helper launched into an out dir the Fabric uid made',
    'M804': r'ATTACK: the root helper launched into its own psv inputs dir',
    'M805': r'ATTACK: the root helper read a root-owned candidate directory and launched',
    'M806': r'ATTACK: a protected custodian answered a request of another schema',
    'M807': r'ATTACK: the preflight probe list was printed for a host config load refuses \(a relative launcher path\)',
    'M808': r'ATTACK: the preflight probe list was printed for a host config load refuses \(a host config of another schema\)',
    'M809': r'ATTACK: a committed code change was certified while git diff failed',
    'M810': r'ATTACK: a \.gitignored \.env was ignored as a change, and readiness still certified the tree',
    'M811': r'ATTACK: op-obs-disown-observer-observer-direct: a defective observation launched on the direct route',
    'M812': r'ATTACK: the record names a verifier key that did not attest the run and readiness still said PASS',
    'M813': r'ATTACK: a protected custodian served from a store that is a symlink',
    'M814': r'ATTACK: readiness certified a directory inside a clone',
    # ── C9 round 4 fix wave, ROWS2 wave 2, LOOP (M815-M859) ────────────────
    'M815': 'ATTACK: an evaluation of another scope was admitted',
    'M816': 'ATTACK: an evaluation of another experiment was admitted',
    'M817': 'ATTACK: an evaluation made under another plan was admitted',
    'M818': 'ATTACK: an evaluation made under another freeze was admitted',
    'M819': 'ATTACK: an evaluation with a third arm was admitted',
    'M820': 'ATTACK: an evaluation listing the admitter as a subject issuer was admitted',
    'M821': 'ATTACK: an evaluation naming the admitter as its evaluator was admitted',
    'M822': 'ATTACK: an untrusted admitter admitted',
    'M823': 'ATTACK: a verdict with no recorded verifier counted',
    'M824': 'ATTACK: a mechanism-test admission counted confirmation evidence',
    'M825': 'ATTACK: an evaluation journalled before its freeze was admitted',
    'M826': 'ATTACK: an admission never journalled by `admit` activated',
    'M827': 'ATTACK: an admission record that does not re-derive',
    'M828': r'a (Reject|Inconclusive) admission activated',
    'M829': 'ATTACK: a protected decision counted stored counters',
    'M830': 'ATTACK: a context receipt other than the one the episode names was recorded',
    'M831': 'ATTACK: an episode whose context did not bind \\(expected != observed\\) was recorded',
    'M832': 'ATTACK: a sidecar of status refused was recorded',
    'M834': 'ATTACK: an ack with a field no ack has was recorded',
    'M835': 'ATTACK: an ack whose pin state is not pinned was recorded',
    'M836': 'ATTACK: an ack pinning another policy id was recorded',
    'M837': 'ATTACK: an ack pinning another shortlist was recorded',
    'M838': "ATTACK: an ack whose candidate list is not its candidate_set_ref's was recorded",
    'M839': 'ATTACK: an ambiguous ack \\(a second, different ack pinning the same policy and view\\) was recorded',
    'M840': 'ATTACK: a projection other than the one the episode names was recorded',
    'M841': 'ATTACK: a projection of another sidecar policy was recorded',
    'M842': 'ATTACK: verification evidence the episode does not cite was recorded',
    'M843': 'ATTACK: a canonical episode other than the one the sidecar names was recorded',
    'M844': "ATTACK: a sidecar dropping the canonical episode's known spend was recorded",
    'M845': 'ATTACK: a sidecar stating a cost the canonical episode does not know was recorded',
    'M846': 'ATTACK: a sidecar whose cost is not the canonical spend converted was recorded',
    'M847': "ATTACK: an episode whose controls_ref is MiCode's not-produced marker was recorded",
    'M848': 'ATTACK: an episode of a revoked policy was recorded',
    'M849': 'ATTACK: a second episode for a recorded trial was recorded',
    'M850': 'ATTACK: a receipt recording two suite versions decided the task',
    'M852': 'ATTACK: a protected activation counted contexts observed by an observer the operator withdrew',
    'M853': 'ATTACK: an ack of another schema was joined',
    'M854': 'ATTACK: an ack of another schema was joined',
    'M855': 'ATTACK: an ack over another candidate view was joined',
    'M856': 'ATTACK: an ack over another candidate view was joined',
    'M851': r"another trial's evidence: IntakeOutcome",
    'M857': 'ATTACK: a trial delivered with a context other than the one its intaken episode names counted',
    # C9 round 4 fix wave, rows3 (amendment 59).
    'M880': r"ATTACK: a nested build's failure printed inside a passing test was taken for the\s+row's own compile error",
    'M881': r"ATTACK: a nested build's failure printed inside a passing test was taken for a\s+broken build",
    'M882': r"ATTACK: a nested build's failure printed inside a passing test was taken for a\s+broken build",
    'M883': r'ATTACK: a baseline that did not build kept no output',
    'M884': r'ATTACK: a mutated cell that did not pass kept no output',
    'M885': r'ATTACK: a paired-disable cell whose test did not build kept no output',
    'M886': r'ATTACK: a paired-disable full-suite cell that did not build kept no output',
    'M887': r'ATTACK: a paired-disable cell whose test failed kept no output',
    'M888': r"ATTACK: a mutated cell left the run's interpreter changed and the rows after it ran on",
    'M889': r"ATTACK: a mutated cell left the run's interpreter changed and the rows after it ran on",
    'M890': r"ATTACK: a mutated cell left the run's interpreter changed and the rows after it ran on",
    'M891': r'ATTACK: a prerequisite a cell replaced was not rebuilt from the clean tree',
    'M892': r'ATTACK: a paired-disable run left a binary built from a mutated tree in the\s+workspace target dir',
    'M893': r'ATTACK: a paired-disable run left a binary built from a mutated tree in the\s+workspace target dir',
    'M894': r'ATTACK: an ignored output a test wrote into the crate made a current binary read as\s+stale',
    # C9 round 4b fix wave, rows4a (amendment 61).
    'M940': r'ATTACK: an execution attested by a verifier the operator does not trust counted',
    'M941': r'ATTACK: a protected admission accepted an execution attested by a verifier the\s+operator withdrew',
    'M942': r'ATTACK: an execution attested by a verifier qualified only for development\s+backends counted',
    'M943': r'ATTACK: a protected admission accepted an execution attested by a verifier no\s+longer qualified',
    'M944': r"ATTACK: an agent-signed B263 record stood in for the operator's qualification and readiness still said PASS",
    'M945': r'ATTACK: no launch manifest: an unobserved execution leg was counted as protected',
    'M946': r'ATTACK: a launch manifest that is not a sha256: an unobserved execution leg was counted as protected',
    'M947': r'ATTACK: a second launch manifest: an unobserved execution leg was counted as protected',
    'M948': r'ATTACK: a trust-root key is a symlink, and readiness still certified PASS',
    'M949': r'ATTACK: a trust-root key is owned by uid 1000, and readiness still certified PASS',
    'M950': r'ATTACK: the trust root is other-writable, and readiness still certified PASS',
    'M951': r"ATTACK: a context signature presenting the observer's key but made by another\s+key counted",
    'M952': 'ATTACK: an evaluation with no trusted verifier: the evaluation was recorded',
    'M953': 'ATTACK: a policy outside the plan was supplied: the evaluation was recorded',
    'M954': "ATTACK: an evaluation under another scope than its plan's: the evaluation was recorded",
    'M955': "ATTACK: an evaluation under another scope than its plan's: the evaluation was recorded",
    'M956': 'ATTACK: a second evaluation of a frozen experiment: the evaluation was recorded',
    'M957': 'ATTACK: a second evaluation of a frozen experiment: the evaluation was recorded',
    'M958': 'ATTACK: an unassigned trial was carried in: the evaluation was recorded',
    'M959': 'ATTACK: a future-dated preflight: the evaluation was recorded',
    'M960': 'ATTACK: a trial preflighted before the plan froze: the evaluation was recorded',
    'M961': 'ATTACK: a trial delivered twice: the evaluation was recorded',
    'M962': "ATTACK: a trial whose context is another tenant's counted",
    'M963': "ATTACK: an episode bound to another tenant's context was intaken",
    'M964': "ATTACK: an episode of the incumbent's policy counted for the challenger arm",
    'M965': 'ATTACK: bind_episode bound an episode to a policy whose bytes it did not run',
    'M966': 'ATTACK: an arm assigned two policies: the population was issued',
    'M967': 'ATTACK: only one arm assigned: the population was issued',
    'M968': 'ATTACK: a subset of the task manifest: the population was issued',
    'M969': "ATTACK: a task assigned more often than the plan's repetitions: the population was issued",
    'M970': 'ATTACK: a trial assigned a policy outside the plan: the population was issued',
    'M971': 'ATTACK: a trial assigned a policy outside the plan: the population was issued',
    'M972': 'ATTACK: one trial id issued for two tasks: the population was issued',
    'M973': 'ATTACK: one trial id issued for two tasks: the population was issued',
    'M974': 'ATTACK: a trial assigned twice: the population was issued',
    'M975': 'ATTACK: an evaluation never journalled was admitted',
    'M976': 'ATTACK: a config breaking role separation was written \\(registered for two roles\\)',
    'M977': 'ATTACK: a config breaking role separation was written \\(is also a trusted verifier\\)',
    'M978': 'ATTACK: an evaluation record edited in the store was admitted',
    'M979': 'ATTACK: a store write followed a symlinked directory out of the store',
    'M980': 'ATTACK: a store write followed a symlinked directory out of the store',
    'M981': 'ATTACK: a candidate split across two arms was accepted on its passing half',
    'M982': "ATTACK: a stranger's violation report was recorded",
    'M983': "ATTACK: a subject's clearance of its own trial was recorded",
    'M984': 'ATTACK: a clearance whose signature does not verify was recorded',
    'M985': 'ATTACK: an empty task manifest was registered',
    'M986': 'ATTACK: an unsorted task manifest was registered',
    'M987': 'ATTACK: a task manifest from a principal that is no admitter was registered',
    'M988': 'ATTACK: a plan froze over a planted task manifest',
    'M989': 'ATTACK: a population over an edited task manifest was issued',
    'M990': 'ATTACK: an empty candidate list was registered',
    'M991': 'ATTACK: an unsorted candidate list was registered',
    'M992': 'ATTACK: a candidate list from a principal that is no admitter was registered',
    'M993': 'ATTACK: a policy was stored over a planted candidate list',
    'M994': 'ATTACK: a policy was stored over an edited candidate list',
    'M995': 'ATTACK: an order rule the code does not run: the plan froze',
    'M996': 'ATTACK: a 100% quality margin: the plan froze',
    'M997': 'ATTACK: an economic threshold above 100%: the plan froze',
    'M998': 'ATTACK: a store write followed a symlinked directory out of the store',
    'M999': 'failed: unsigned: \\[TrialResult[^\\]]*outcome: VerifiedPass',
    'M1000': 'ArmResult .*left: [1-9]\\d*\\s+right: 0',
    'M1001': 'ATTACK: a trial delivered with a context other than the one its intaken episode names counted',
    'M1006': 'ATTACK: a frozen plan was registered again',
    'M1007': 'ATTACK: a plan edited in the store decided an admission',
    'M1008': 'ATTACK: a plan with no approval_ref: the plan froze',
    'M1009': 'ATTACK: a candidate frozen in a second experiment: the plan froze',
    'M1010': 'ATTACK: a manifest smaller than the planned units: the plan froze',
    'M1011': 'ATTACK: a candidate EVO never proposed: the plan froze',
    'M1012': 'ATTACK: a candidate of another parent: the plan froze',
    'M1013': "ATTACK: a plan whose controls are not its policies': the plan froze",
    'M1014': 'ATTACK: a plan with a start blocker was evaluated',
    'M1015': 'ATTACK: an assignment for another scope: the population was issued',
    'M1016': 'ATTACK: an assignment from a principal that is no admitter: the population was issued',
    'M1017': "ATTACK: an assignment from the scope's EVO proposer: the population was issued",
    'M1018': 'ATTACK: a second population was issued',
    'M1019': 'ATTACK: a trial id of another experiment was issued again',
    'M1002': 'mutated receipt \\(input tree swapped, digests re-derived\\): the laundered trials counted as verified passes',
    'M1003': "ATTACK: a development-backend verification decided a protected trial's unknown\\s+kind",
    'M1004': 'guest-unobserved: \\[TrialResult.*\\n\\s*left: [1-9]\\d*\\n\\s*right: 0',
    'M1005': 'ATTACK: a verdict whose delivered attestation does not verify counted',
})

# C9 round 4b, CORE2 workstream (M920-M939, M1140-M1156; amendment 60,
# matrix A86): as above, each attack's own getting-through is the test
# COMPLETING (`Ok(Completed)`).
_DECL = r"ATTACK: an i64 crossed a declared `{}`: Ok\(Completed\)"
ATTACK_MARKERS.update({
    'M920': r"ATTACK: a value of another integer width crossed a declared integer type \(w4\w+\): Ok\(Completed\)",
    'M921': r"ATTACK: a u8 crossed a declared u16: Ok\(Completed\)",
    'M922': r"ATTACK: an i64 crossed a declared u8 without taking its width: Ok\(Completed\)",
    'M923': r"ATTACK: a non-closure crossed a declared fn type: Ok\(Completed\)",
    'M924': r"ATTACK: a call through a local ran the operator's fn of the same name: Ok\(Completed\)",
    'M925': _DECL.format("Dict"),
    'M926': r"ATTACK: an Uncertain wrapper crossed a declared plain type: Ok\(Completed\)",
    'M927': r"ATTACK: a Temporal crossed a declared Uncertain: Ok\(Completed\)",
    'M928': r"ATTACK: an Uncertain of another inner type crossed a declared Uncertain<i64>: Ok\(Completed\)",
    'M929': r"ATTACK: a plain value of another type crossed a declared Uncertain<i64>: Ok\(Completed\)",
    'M930': r"ATTACK: a plain value crossed a declared bare Uncertain: Ok\(Completed\)",
    'M931': r"ATTACK: an `Other::A` crossed a declared `-> Grade` return: Ok\(Completed\)",
    'M932': _DECL.format(r"\[i64\]"),
    'M933': _DECL.format(r"\(i64, i64\)"),
    'M934': _DECL.format(r"str\|bool"),
    'M935': _DECL.format("Chan<i64>"),
    'M936': _DECL.format("Option<i64>"),
    'M937': _DECL.format("Result<i64, str>"),
    'M938': _DECL.format("f64"),
    'M939': _DECL.format("bool"),
    'M1140': _DECL.format("str"),
    'M1141': _DECL.format(r"\(\)"),
    'M1142': _DECL.format("Decimal"),
    'M1143': _DECL.format("Pt"),
    'M1144': _DECL.format("Gr"),
    'M1145': r"ATTACK: a bool crossed a type parameter the arguments bound to i64: Ok\(Completed\)",
    'M1146': r"ATTACK: a bool crossed a declared `dyn Strict`: Ok\(Completed\)",
    'M1147': r"ATTACK: a confused variant field crossed a declared `-> Wr<i64>`: Ok\(Completed\)",
    'M1148': r"ATTACK: a value queued before the channel crossed `Chan<i64>` was never cast: Ok\(Completed\)",
    'M1149': r"ATTACK: a u8 crossed a declared refinement of i64: Ok\(Completed\)",
    'M1150': r"ATTACK: a bool passed the operator's `T: Judge` bound through `Lax`: Ok\(Completed\)",
    'M1151': r"ATTACK: a confused bool crossed a declared `-> i64` return: Ok\(Completed\)",
    'M1152': r"ATTACK: a confused bool was sent on a `Chan<i64>` the operator reads: Ok\(Completed\)",
    'M1153': r"ATTACK: the operator's listener was called with a confused bool: Ok\(Completed\)",
    'M1154': r"ATTACK: a closure declared `fn\(i64\) -> i64` returned a confused bool: Ok\(Completed\)",
    'M1155': r"ATTACK: a confused bool crossed a declared `-> i64` return: Ok\(Completed\)",
    'M1156': r"ATTACK: sealed code reached the operator \(direct call\): Ok\(Completed\)",
    'M1157': r"ATTACK: a bool crossed a declared `u8`: Ok\(Completed\)",
})

# C9 round 4b, harness3 (amendment 63): the guest image's build provenance.
ATTACK_MARKERS.update({
    'M1180': r'ATTACK: the guest build began under a directory any uid can write',
    'M1181': r"ATTACK: an ancestor config written after begin wrapped the guest build's rustc",
    'M1182': r"ATTACK: a cargo config planted after begin reached the guest build's compiler",
    'M1183': r'ATTACK: a cargo config written during a guest build step left that step succeeded',
    'M1184': r'ATTACK: a guest cargo step outside its table ran \(a --config naming a rustc wrapper\)',
    'M1185': r"ATTACK: the freeze bound a guest build whose recorded invocation was not its table's \(extra RUSTFLAGS naming a linker\)",
    'M1186': r"ATTACK: the freeze bound a guest build whose invocations were not each held to begin's config \(a config that appeared during the runner's build\)",
    'M1187': r'ATTACK: the freeze bound a guest image whose binaries were not exactly the protected builds \(no recorded build of the runner\)',
    'M1188': r"ATTACK: the freeze bound a guest build not of the pinned toolchain \(another channel's toolchain\)",
    'M1189': r'ATTACK: the rootfs was assembled from a binary the controlled build did not produce',
    'M1190': r'ATTACK: the freeze bound a guest build not made in a private copy \(an ancestor any uid could write',
    'M1191': r"ATTACK: a mksquashfs on the caller's PATH made the rootfs",
    'M1192': r"ATTACK: a caller's KCFLAGS/CC/CROSS_COMPILE/PATH reached the kernel build",
    'M1193': r'ATTACK: the kernel was built from a tarball that is not the pinned one',
    'M1194': r'ATTACK: the freeze bound a guest image component built outside the controlled environment \(no kernel build record',
    'M1195': r"ATTACK: the freeze bound a guest image component built outside the controlled environment \(a vmlinux other than the controlled kernel build's\)",
    'M1196': r"ATTACK: the freeze bound a guest image component built outside the controlled environment \(a kernel make run with the caller's KCFLAGS\)",
    'M1197': r"ATTACK: the freeze bound a guest image component built outside the controlled environment \(a rootfs\.sqfs other than the controlled assembly's\)",
    'M1198': r"ATTACK: the freeze bound a guest image component built outside the controlled environment \(a rootfs made (with other mksquashfs flags|in the caller's environment)\)",
})

# C9 round 4b, workstream ROWS4B (M1020-M1139; amendment 62).
ATTACK_MARKERS.update({
    'M1020': r"ATTACK: the privileged helper's report names another schema",
    'M1021': r'ATTACK: the privileged helper exited EXIT_UNKNOWN after the launch',
    'M1022': r'ATTACK: the privileged helper reported an error after the launch',
    'M1023': r'ATTACK: the launcher changed during the launch \(the helper reported unchanged=false\)',
    'M1024': r'ATTACK: the privileged helper changed during the launch',
    'M1025': r'ATTACK: a B263 record claims another issuer than the key that signed it',
    'M1026': r'ATTACK: a B263 record counting no PASS assertion',
    'M1027': r'ATTACK: a B263 record whose counts\.BLOCKED disagrees with its assertions',
    'M1028': r'ATTACK: a BLOCKED assertion with no waiver',
    'M1029': r'ATTACK: a waiver states no reason for the BLOCKED assertion',
    'M1030': r'ATTACK: a waiver that expired before the decision',
    'M1031': r'ATTACK: a record whose end is after the decision time, under no maximum age',
    'M1032': r"ATTACK: a B263 record that does not identify the VMM's jailer",
    'M1033': r'ATTACK: a B263 record stating no caveat',
    'M1034': r'ATTACK: a waiver bound to another B263 record',
    'M1035': r'ATTACK: a B263 record signed by a key no qualification root holds, naming that key',
    'M1036': r'ATTACK: an issuer-signed record of another schema',
    'M1037': r'ATTACK: an issuer-signed record qualifying another profile',
    'M1038': r'ATTACK: a host manifest that pins no VMM engine',
    'M1039': r'ATTACK: a record qualifying another firecracker than the host manifest pins',
    'M1040': r'ATTACK: a host manifest whose artifacts were built from a dirty tree',
    'M1041': r'ATTACK: a record qualifying another profile manifest',
    'M1042': r'ATTACK: an issuer-signed file of another schema waived a BLOCKED assertion',
    'M1043': r'ATTACK: a qualification root holding no key qualified a signed record',
    'M1044': r'ATTACK: a request requiring wasm32, and it ran',
    'M1045': r'ATTACK: a request requiring a machine-state checkpoint, and it ran',
    'M1046': r'ATTACK: a hermetic \(reproducible\) grant, and it ran',
    'M1047': r'ATTACK: a request requiring a network broker, and it ran',
    'M1048': r'ATTACK: a request for the native_process engine, and it ran',
    'M1049': r'ATTACK: a deny-all grant on evidence that does not show x1 PASS',
    'M1050': r'ATTACK: a path-scoped grant on a profile that does not preserve path scopes',
    'M1051': r'ATTACK: a request requiring os=linux, and it ran',
    'M1052': r'ATTACK: a request for hardware isolation \(os=none\) was receipted',
    'M1053': r'ATTACK: a path-scoped grant on the host interpreter, and it ran',
    'M1054': r'ATTACK: an interpreter_run on the host backend, and it ran',
    'M1055': r'ATTACK: a guest policy longer than the guest cmdline budget',
    'M1056': r'ATTACK: a protected request naming executable `axon` was run',
    'M1057': r'ATTACK: a protected request naming another guest interpreter digest was run',
    'M1058': r'ATTACK: with the authority store unavailable the request was authorized at epoch 0',
    'M1059': r'ATTACK: a check whose argv carried an element the run ignored was run',
    'M1060': r'unwrap_err\(\)` on an `Ok` value: Submission',
    'M1061': r'ATTACK: a suite edited after its registration judged the candidate',
    'M1062': r'ATTACK: axon-os admission refused a program writing files under a net-only grant',
    'M1063': r'ATTACK: a request with a different input under an existing op id was answered',
    'M1064': r'ATTACK: an orphan intended under a superseded epoch was resumed under the new one',
    'M1065': r'ATTACK: a request under a superseded epoch was journalled',
    'M1066': r'ATTACK: a run of a cancelled branch was dispatched',
    'M1067': r'ATTACK: the epoch moved between submit and launch, and the check was launched',
    'M1068': r"ATTACK: a request allowed to spend more than its grant's budget ran",
    'M1069': r'ATTACK: a request governed by the all-zero placeholder policy was accepted',
    'M1070': r'ATTACK: an allowlist owned by another uid excused an untracked target/',
    'M1071': r'ATTACK: an other-writable allowlist excused an untracked target/',
    'M1072': r'ATTACK: a tree whose \.git is a symlink to another repository was described as a clean',
    'M1073': r'ATTACK: a certified revision naming a blob answered the lineage',
    'M1074': r'ATTACK: nine nested tags of a revision the orphan HEAD does not descend from',
    'M1075': r'ATTACK: an abbreviation naming two objects answered the lineage from one of them',
    'M1076': r"ATTACK: build provenance ran the repository's filter driver as the builder",
    'M1077': r'ATTACK: (status|cancel): an op was served to a grant it was not submitted under',
    'M1078': r'ATTACK: a host signer key that does not derive its pin was not refused',
    'M1079': r'ATTACK: a group-readable \(0440\) host signer key was not refused',
    'M1080': r'ATTACK: a host signer key owned by another uid was accepted',
    'M1081': r'ATTACK: a blob holding other bytes than its name was materialized',
    'M1082': r'ATTACK: a blob holding other bytes than its name was materialized',
    'M1083': r'ATTACK: a manifest of another tree was materialized',
    'M1085': r'ATTACK: a tree whose \.git is a symlink to another repository was described as a clean',
    'M1084': r"ATTACK: an orphan HEAD brute-forced to share the certified revision's abbreviation",
})

# C9 round 4b, ROWS4B wave 2 (M1086-M1098; amendment 62).
ATTACK_MARKERS.update({
    'M1086': r'ATTACK: a git that failed \(a corrupt index\) read as a clean tree',
    'M1087': r'ATTACK: build provenance ran a filter driver from the worktree config as the builder',
    'M1089': r'ATTACK: an untracked file hidden by info/exclude, with a name check-ignore cannot be',
    'M1090': r'ATTACK: a version naming two contents for one path was materialized',
    'M1091': r"ATTACK: a blob planted under another content's name before publication was materialized",
    'M1092': r'ATTACK: (status|cancel): an op was served under a grant the operator revoked',
    'M1093': r'ATTACK: a grant bound to another principal authorized this one',
    'M1094': r'ATTACK: a host whose protected-host config does not load served a development call',
    'M1095': r'ATTACK: an interpreter_run whose argv carried an element the run ignores, and it ran',
    'M1096': r'ATTACK: an interpreter_run of an operator check suite, and it ran',
    'M1097': r'ATTACK: an allowlist reached through a symlink excused an untracked target/',
    'M1098': r'ATTACK: a grant file widened after the registry pinned it authorized a run',
    'M1099': r'process_scoped/local-interpreter "" protected\s*\n\s*left: Ok',
    'M1100': 'left: Ok\\(\\(\\)\\)\\s+right: Err\\(\\"the admitted grant gives the check workload',
})

# C9 round 4b, INTEGRATE (M1392-M1397; amendment 64): the refusal-site gate's own guards.
ATTACK_MARKERS.update({
    'M1392': 'ATTACK: a refusal site added to a NOT YET SCANNED file went unreported',
    'M1393': 'ATTACK: the freeze reading of the gate held with a protected file NOT YET SCANNED',
    'M1394': 'ATTACK: an unrowed refusal in the anchored seal region was not scanned',
    'M1395': 'ATTACK: a REGIONS anchor that is not unique was accepted',
    'M1396': 'ATTACK: the freeze bound evidence from a tree whose refusal-site coverage does not hold at a freeze',
    'M1397': 'ATTACK: the freeze bound evidence from a tree whose refusal-site coverage holds only outside a freeze',
})

# C9 round 4b, INTEGRATE-A (M1200-M1269; amendment 64).
ATTACK_MARKERS.update({
    'M1200': 'ATTACK: a price schedule over the byte limit: ',
    'M1201': 'ATTACK: an empty container nested 33 deep: ',
    'M1202': 'ATTACK: a value nested 33 deep: ',
    'M1203': 'ATTACK: an object with keys at depth 32: ',
    'M1204': 'ATTACK: an integer of 2\\^53: ',
    'M1205': 'ATTACK: an integer of 2\\^64-1: ',
    'M1206': 'ATTACK: a float: ',
    'M1207': 'ATTACK: a value over the byte limit: ',
    'M1210': 'ATTACK: an episode whose scope is a positional array: ',
    'M1211': 'ATTACK: an episode whose status is \\{"completed":null\\}: ',
    'M1212': 'ATTACK: a policy whose mode is \\{"shortlist_only":null\\}: ',
    'M1213': 'ATTACK: a pilot plan with zero independent units: ',
    'M1214': 'ATTACK: an ACF request whose approval_ref is empty: ',
    'M1215': 'ATTACK: a pilot plan whose independent unit is empty: ',
    'M1216': 'ATTACK: a pilot plan whose independent unit is 513 characters: ',
    'M1217': 'ATTACK: an episode whose input workspace is a cl22: reference: ',
    'M1218': 'ATTACK: a pilot plan with zero independent units: ',
    'M1219': 'ATTACK: an ACF request with memory_bytes 2\\^53: ',
    'M1220': 'ATTACK: an episode with no attempt_refs: ',
    'M1221': 'ATTACK: a pilot plan with 257 live evidence refs: ',
    'M1222': 'ATTACK: a pilot plan naming one live evidence ref twice: ',
    'M1223': 'ATTACK: an episode with no projection_ref: ',
    'M1224': 'ATTACK: an episode whose usage carries an unknown field: ',
    'M1225': 'ATTACK: an episode with no projection_ref: ',
    'M1226': 'ATTACK: an episode whose usage carries an unknown field: ',
    'M1228': 'ATTACK: a candidate id with a space: ',
    'M1229': 'ATTACK: a 129-byte candidate id: ',
    'M1230': "ATTACK: a candidate id starting with '\\.': ",
    'M1231': 'ATTACK: a candidate id with a space: ',
    'M1232': 'ATTACK: an episode whose output_workspace_ref has uppercase hex: ',
    'M1233': 'ATTACK: an episode whose input workspace is a cl22: reference: ',
    'M1234': 'ATTACK: an evaluation request naming an empty subject issuer: ',
    'M1235': 'ATTACK: a schedule in currency "usd": ',
    'M1237': 'ATTACK: a policy of schema axon\\.closed-loop\\.policy/2: ',
    'M1238': 'ATTACK: an episode with no attempt_refs: ',
    'M1239': 'ATTACK: an episode naming one attempt twice: ',
    'M1240': 'ATTACK: an ACF request with cpu_millicores 0: ',
    'M1242': 'ATTACK: an ACF request with 129 arguments: ',
    'M1243': 'ATTACK: an ACF request argument of 8193 characters: ',
    'M1245': 'ATTACK: an episode with unknown usage and a cost: ',
    'M1246': 'ATTACK: an episode with final usage and no cost: ',
    'M1247': 'ATTACK: an episode with final usage and unresolved liability: ',
    'M1248': 'ATTACK: a passed episode whose run failed: ',
    'M1249': 'ATTACK: a passed episode that matched no check: ',
    'M1250': 'ATTACK: a passed episode naming no checked output: ',
    'M1251': 'ATTACK: a passed episode citing no evidence: ',
    'M1252': 'ATTACK: an outcome_unknown episode with a failed verdict: ',
    'M1254': 'ATTACK: a receipt with 129 evidence refs: ',
    'M1255': 'ATTACK: a passed receipt whose run failed: ',
    'M1256': 'ATTACK: a passed receipt with exit code 1: ',
    'M1257': 'ATTACK: a passed receipt that matched no check: ',
    'M1258': 'ATTACK: a passed receipt whose evidence the worker reported: ',
    'M1259': 'ATTACK: a passed receipt with no evidence: ',
    'M1260': 'ATTACK: an outcome_unknown receipt with a failed verdict: ',
    'M1261': 'ATTACK: an outcome_unknown receipt with an exit code: ',
    'M1262': 'ATTACK: a receipt with unknown usage and a cost: ',
    'M1265': 'ATTACK: a pause naming a target policy: ',
    'M1267': 'ATTACK: a transition from epoch 1 to epoch 0: ',
    'M1208': 'ATTACK: an episode with final usage and unresolved liability: ',
    'M1209': 'ATTACK: a passed episode whose run failed: ',
    'M1227': 'ATTACK: a passed receipt whose run failed: ',
    'M1236': 'ATTACK: a passed receipt with exit code 1: ',
    'M1241': 'ATTACK: a passed receipt whose evidence the worker reported: ',
    'M1244': 'ATTACK: an outcome_unknown receipt with an exit code: ',
    'M1253': 'ATTACK: a receipt with unknown usage and a cost: ',
    'M1263': 'ATTACK: a pause naming a target policy: ',
    'M1269': 'ATTACK: a passed episode naming no checked output: ',
})

# C9 round 4b, INTEGRATE-B (M1270-M1299; amendment 64): checks.rs.
ATTACK_MARKERS.update({
    'M1270': r'ATTACK: a policy shortlisting a candidate outside the registered list was stored',
    'M1271': r'ATTACK: a context granting a non-concrete \(backslash\) path: the trial counted',
    'M1272': r'ATTACK: a context granting a glob pattern as a path: the trial counted',
    'M1273': r'ATTACK: a context granting a path that leaves the workspace: the trial counted',
    'M1274': r'ATTACK: a trial run under an expired preflight context: the trial counted',
    'M1275': r'ATTACK: a preflight observed by the parent that expected it \(an echo\): the trial counted',
    'M1276': r'ATTACK: a preflight observed by no recognized observer: the trial counted',
    'M1277': r'ATTACK: a trial run in the primary integration checkout: the trial counted',
    'M1278': r'ATTACK: a read-only \(critic\) role granted a write set: the trial counted',
    'M1279': r'ATTACK: an implementation role with no explicit write set: the trial counted',
    'M1280': r'ATTACK: an episode bound to a context of another operation: the trial counted',
    'M1281': r'ATTACK: an episode recorded under another authority epoch: the trial counted',
    'M1282': r'ATTACK: an ACF projection of another sidecar policy: the trial counted',
    'M1283': r'ATTACK: an execution under a supervisor policy the projection does not map: the trial counted',
    'M1284': r'ATTACK: an execution request other than the one the episode names: the trial counted',
    'M1285': r'ATTACK: an execution request of another task: the trial counted',
    'M1286': r'ATTACK: an execution request of another trial: the trial counted',
    'M1287': r'ATTACK: an execution request of another attempt: the trial counted',
    'M1288': r'ATTACK: an execution request of another operation: the trial counted',
    'M1289': r'ATTACK: an execution receipt of another execution: the trial counted',
    'M1290': r'ATTACK: an execution that ran on another input workspace: the trial counted',
    'M1291': r"ATTACK: a failure whose execution left another output than the episode's: the trial counted",
    'M1292': r'ATTACK: a completed episode whose execution receipt records a failure: the trial counted',
    'M1293': r'ATTACK: a completion resting on an execution receipt the worker reported: the trial counted',
    'M1294': r"ATTACK: an episode run under other controls than its policy's: the trial counted",
    'M1295': r'ATTACK: check_shortlist applied a policy under drifted pilot controls',
    'M1296': r"ATTACK: a pass whose checked output is not the episode's output: the trial counted",
    'M1297': r'ATTACK: the paired-trial preflight admitted observed facts other than the expected',
    'M1298': r'ATTACK: check_context_current admitted a context of another authority epoch',
    'M1299': r'ATTACK: bind_episode let a subject issuer establish its own outcome',
})
# ── C9 round 4b, INTEGRATE-C (amendment 64) ──
ATTACK_MARKERS.update({
    'M1300': 'ATTACK: an unauthenticated ledger line was rolled forward under the operator key',
    'M1301': 'ATTACK: a keyed ledger \\(head MAC stripped\\) was read without its key',
    'M1302': 'ATTACK: a keyed ledger truncated under a rewritten head was served',
    'M1303': 'ATTACK: a keyed ledger head was read without its key',
    'M1304': 'ATTACK: a ledger entry whose seq is not its position was served',
    'M1305': 'ATTACK: a ledger edited in place \\(chain broken\\) was served',
    'M1306': 'ATTACK: a ledger truncated below its head was not refused as store corruption',
    'M1307': 'ATTACK: a ledger whose last entry is not the one its head acknowledges was served',
    'M1308': 'ATTACK: two ledger lines past the head were served',
    'M1309': 'ATTACK: a ledger truncated with its head deleted served a revoked policy',
    'M1310': 'ATTACK: a store whose ledger was deleted \\(anchor kept\\) reissued its history',
    'M1311': 'ATTACK: a store whose ledger, head and anchor were deleted reissued its history',
    'M1312': 'ATTACK: a ledger replaced by another consistent ledger was served',
    'M1313': 'ATTACK: a tenant directory that is a symlink was accepted in the projection',
    'M1314': 'ATTACK: a scope family directory that is a symlink was read as the projection',
    'M1315': 'ATTACK: a pointer.json no ledger transition projects was accepted',
    'M1316': 'ATTACK: a scope whose pointer.json was deleted was served',
    'M1317': "ATTACK: an edited pointer.json was accepted as the ledger's projection",
    'M1318': 'ATTACK: an untrusted issuer revoked the active policy',
    'M1319': 'ATTACK: an untrusted issuer designated the incumbent-of-record',
    'M1320': 'ATTACK: an EVO proposer designated the incumbent-of-record',
    'M1321': "ATTACK: a second incumbent-of-record replaced the scope's",
    'M1322': 'ATTACK: a policy of another scope was designated incumbent-of-record',
    'M1323': 'ATTACK: an EVO candidate was designated incumbent-of-record',
    'M1324': 'ATTACK: a revoked policy was designated incumbent-of-record',
    'M1325': 'ATTACK: a new task pinned a revoked active policy',
    'M1326': 'ATTACK: a transition id reused for different content was applied',
    'M1327': 'ATTACK: an untrusted issuer paused the scope',
    'M1328': 'ATTACK: Compute Fabric \\(a trusted verifier listed as admitter\\) paused the scope',
    'M1329': 'ATTACK: a transition built on a stale epoch was applied',
    'M1330': 'ATTACK: a transition built on a stale epoch was applied',
    'M1331': 'ATTACK: a transition expecting a policy that is not active was applied',
    'M1332': 'ATTACK: the active policy was activated again over itself',
    'M1333': 'ATTACK: a revoked candidate was activated',
    'M1334': 'ATTACK: a policy of another scope was made active',
    'M1335': 'ATTACK: a baseline whose issuer is now Compute Fabric was activated',
    'M1336': 'ATTACK: a baseline whose issuer is now an EVO proposer was activated',
    'M1337': "ATTACK: a rollback citing another authority than its predecessor's was applied",
    'M1338': 'ATTACK: a rollback relabelled its predecessor as a mechanism test',
    'M1339': 'ATTACK: a candidate reported unsafe after its admission was activated',
    'M1340': 'ATTACK: the incumbent-of-record was activated over an active policy \\(a rollback without its rules\\)',
    'M1341': "ATTACK: an unadmitted candidate was activated on the incumbent-of-record's baseline",
    'M1342': 'ATTACK: the incumbent-of-record was activated as a mechanism test',
    'M1343': 'ATTACK: a baseline whose issuer is no longer trusted was activated',
    'M1344': 'ATTACK: a real activation took a mechanism-test fixture as its incumbent',
})
# ── end INTEGRATE-C ──
# C9 round 4b, INTEGRATE-D (M1345-M1371; amendment 64).
ATTACK_MARKERS.update({
    'M1345': r'ATTACK: a schedule whose content is not its ref priced the cohort',
    'M1346': r'ATTACK: a schedule pinned by a sha256 ref priced the cohort',
    'M1347': r'ATTACK: a schedule of another schema priced the cohort',
    'M1348': r'ATTACK: a schedule covering nothing priced the cohort',
    'M1349': r'ATTACK: a schedule repeating a coverage priced the cohort',
    'M1350': r'ATTACK: a schedule claiming execution coverage priced the cohort',
    'M1351': r'ATTACK: a request naming another schedule was joined',
    'M1352': r'ATTACK: resolve_opaque read a sha256 ref as the content ref',
    'M1353': r'ATTACK: a request in another currency was joined',
    'M1354': r'ATTACK: a usage naming another schedule was priced',
    'M1355': r'ATTACK: a usage in another currency was priced',
    'M1356': r'ATTACK: an attempt named by two usages was counted twice',
    'M1357': r'ATTACK: a receipt of another attempt was joined to the request',
    'M1358': r'ATTACK: a receipt paired with two different requests was joined',
    'M1359': r'ATTACK: an attempt reported by two different receipts was counted twice',
    'M1360': r'ATTACK: a request breaking its contract was joined',
    'M1361': r'ATTACK: a receipt breaking its contract was joined',
    'M1362': r'ATTACK: an episode in a shape its schema refuses was summarized',
    'M1363': r'ATTACK: parse admitted a transition whose fence skips an epoch',
    'M1364': r'ATTACK: a plan comparing a policy with itself: the plan froze',
    'M1365': r'ATTACK: a candidate of another scope: the plan froze',
    'M1366': r'ATTACK: a candidate over another candidate view: the plan froze',
    'M1367': r'ATTACK: a candidate adding a tool: the plan froze',
    'M1368': r'ATTACK: a candidate claiming an authority expansion: the plan froze',
    'M1369': r'ATTACK: a policy built in code claiming an authority expansion validated',
    'M1370': r'ATTACK: a re-registered plan was reported frozen as',
    'M1371': r'ATTACK: a plan with no missing-data rule: the plan froze',
})

# C9 round 4b, INTEGRATE-E (M1375-M1380; amendment 64).
ATTACK_MARKERS.update({
    'M1375': r'ATTACK: a trial requested and delivered but never issued was judged',
    'M1376': r'ATTACK: a ledger holding a line that is not an entry was read as the ledger',
    'M1377': r'ATTACK: an evaluation record edited in the store and re-encoded was admitted',
    'M1378': r'ATTACK: an episode naming its policy by a non-cl22 alias was intaken',
    'M1379': r'ATTACK: an episode naming its policy by a non-cl22 alias was intaken',
    'M1380': r'ATTACK: a stored verification attestation edited in place was admitted on',
})

# C9 round 4b, INTEGRATE-2 (amendment 64).
ATTACK_MARKERS.update({
    'M1372': 'ATTACK: a pass over zero matched checks counted',
    'M1373': 'ATTACK: a LIBRARY_PRIMITIVE row was counted among the killed',
    'M1374': 'ATTACK: a SIBLING-ONLY edit was run as an active row',
    'M1400': 'ATTACK: a policy with an empty shortlist was stored',
    'M1401': 'ATTACK: check_shortlist applied a policy outside its scope or candidate view',
    'M1402': 'ATTACK: a verification citing its own execution request as evidence counted as a pass',
    'M1403': 'ATTACK: bind_acf joined a pass over bytes the verifier never checked',
    'M1386': 'ATTACK: a policy its admission never admitted was activated',
    'M1387': "ATTACK: another scope's admission made its candidate active here",
    'M1388': 'ATTACK: an admission against a parked incumbent displaced the active policy',
    'M1389': 'ATTACK: evidence evaluated at an older epoch activated a policy',
    'M1390': 'ATTACK: mechanism-test evidence activated a policy as a real one',
    'M1391': 'ATTACK: a plan with deployment disabled made its candidate active',
})

# C9 round 4b, INTEGRATE-3 (amendment 64): the five LIBRARY_PRIMITIVE rows are
# killed by their library tests, M1232 is ACTIVE again on the CLI revoke route,
# M1450 is the armed-kill latch.
ATTACK_MARKERS.update({
    'M1214': 'ATTACK: validate_against admitted a value matching two oneOf branches',
    'M1217': 'ATTACK: validate_against admitted .*, which its pattern does not match',
    'M1223': 'ATTACK: validate_against admitted an object missing a required field',
    'M1224': 'ATTACK: validate_against admitted a field additionalProperties:false closes',
    'M1232': 'ATTACK: a revocation naming a reference that is not 64 lowercase hex was recorded',
    'M1233': 'ATTACK: an Acf1Ref deserialized from a reference of another scheme',
    'M1450': 'ATTACK: a run started after its kill was armed cleared the latch and ran',
})

# C9 round 4b, workstream GAPS (M1470-M1486; amendment 65).
ATTACK_MARKERS.update({
    'M1474': r'ATTACK: the root launcher inherited signal dispositions its caller set',
    'M1475': r'ATTACK: the root helper ran with signals its caller blocked',
    'M1476': r"ATTACK: the root launcher ran under its caller's umask",
    'M1477': r"ATTACK: the root helper kept its caller's working directory",
    'M1478': r'ATTACK: a descriptor the caller left open reached the root',
    'M1479': r'ATTACK: the root launcher may dump core',
    'M1480': r'ATTACK: the root launcher ran under resource limits its caller lowered',
    'M1481': r'ATTACK: the root helper runs with SIGPIPE at its default action',
    'M1482': r"ATTACK: the root launcher ran under its caller's open-file limit",
    'M1483': r'ATTACK: the root helper spent the nonce through a custodian program the operator\s+never pinned',
    'M1484': r'ATTACK: a custodian whose executable another uid can rewrite \(mode 0775\) was trusted',
    'M1485': r'ATTACK: a production helper launched with no custodian program pin',
    'M1486': r'ATTACK: the B263 record states a host it did not measure',
    'M1470': r"ATTACK: the freeze bound a guest image built with a rustc other than the operator's",
    'M1471': r"ATTACK: the freeze bound a guest image whose build recorded a host tool the operator's",
    'M1472': r'ATTACK: the freeze bound a guest image with no operator host-toolchain pin',
    'M1473': r'ATTACK: the freeze accepted a host-toolchain pin owned by uid',
})

# C9 round 4b, workstream FINAL (M1487; amendment 66): harden()'s environment
# clear, on the route where it is the only guard.
ATTACK_MARKERS.update({
    'M1487': r'ATTACK: the root helper printed its stack, with addresses, to its caller',
    'M1488': r'ATTACK: a wrapped script that guesses its binary ran',
    'M1489': r'ATTACK: the root helper spent the nonce through a custodian program the operator\s+never pinned',
})

# C9 round 4b, workstream PDFAST (M1500-M1519; amendment 67): the consumer
# selection of a paired-disable record.
ATTACK_MARKERS.update({
    'M1500': r'ATTACK: --join accepted a record that names no consumer selection',
    'M1501': r'ATTACK: --join accepted a consumer skipped without a reason',
    'M1502': r'ATTACK: --join accepted a record that skipped a consumer the graph reaches',
    'M1503': r'ATTACK: --join accepted a passing full-suite cell that ran none of its consumers',
    'M1504': r'ATTACK: a kept paired-disable record stayed current after a package it never ran',
    'M1505': r'ATTACK: --join accepted records run on two different toolchains',
})

# C9 round 4b, workstream OBSERVER (M1520-M1548; amendment 68; matrix A94):
# the observer service and the helper's --observe relay.
ATTACK_MARKERS.update({
    'M1520': r'ATTACK: a protected observer running as the Fabric uid was accepted',
    'M1521': r'ATTACK: a protected observer config admitting the Fabric uid as its caller was\s+accepted',
    'M1522': r'ATTACK: the observer started with a key another uid can read \(mode 440\)',
    'M1523': r'ATTACK: the observer started with a key the Fabric uid owns',
    'M1524': r'ATTACK: the observer started with a key the observer root does not hold',
    'M1525': r'ATTACK: the observer served from a store its group can write',
    'M1526': r'ATTACK: the observer ran as a uid its config does not name',
    'M1527': r'ATTACK: the observer observed for a uid that is not its caller',
    'M1528': r'ATTACK: the observer answered a request of another schema',
    'M1529': r'ATTACK: the observer signed a manifest for another profile than the protected one',
    'M1530': r'ATTACK: the observer recorded and signed a nonce that names a path',
    'M1531': r'ATTACK: the observer signed a launch manifest naming another host_config_sha256 than it\s+measured',
    'M1532': r'ATTACK: the observer signed a launch manifest naming another launcher_sha256 than it\s+measured',
    'M1533': r'ATTACK: the observer signed a launch manifest naming another firecracker_sha256 than it\s+measured',
    'M1534': r'ATTACK: the observer signed a launch manifest naming another guest\.kernel_sha256 than it\s+measured',
    'M1535': r'ATTACK: the observer signed a launch manifest naming another guest\.rootfs_sha256 than it\s+measured',
    'M1536': r'ATTACK: the observer signed a launch manifest naming another suite\.registry_sha256 than it\s+measured',
    'M1537': r'ATTACK: the observer signed a launch manifest naming another qualification_sha256 than it\s+measured',
    'M1538': r'ATTACK: the observer signed a launch manifest naming another profile_manifest_sha256 than it\s+measured',
    'M1539': r'ATTACK: the observer signed a launch manifest naming another verifier_sha256 than it\s+measured',
    'M1540': r'ATTACK: the observer signed a second observation for one nonce',
    'M1541': r'ATTACK: the helper relayed an observation from a socket a uid other than the observer.s\s+serves',
    'M1542': r'ATTACK: the helper relayed an observation from an observer program the operator\s+never pinned',
    'M1543': r"ATTACK: the helper relayed a dev observer's observation",
    'M1544': r'ATTACK: the helper relayed an observation for a parent that is not the Fabric uid',
    'M1545': r'ATTACK: the helper relayed an observe request of another schema',
    'M1546': r'ATTACK: a production helper config relaying from an observer service of uid\s+991',
    'M1547': r'ATTACK: a production Fabric accepted a protected host whose observer is a program run\s+as the Fabric uid',
    'M1548': r'ATTACK: a production observer took its config from a path its caller named',
    'M1549': r'ATTACK: the observer signed a launch manifest naming another \S+ than it\s+measured',
})

# C9 round 4b, workstream SMALLFIX (M1580-M1582; amendment 70).
ATTACK_MARKERS.update({
    'M1580': r'ATTACK: b263_qualify.sh records an x3 reason that b263_host.py did not derive',
    'M1581': r'ATTACK: the signed x3 reason asserts WSL2/Hyper-V of a host measured as virt',
    'M1582': r'ATTACK: an uppercase-hex verifier key is accepted by the lookup',
})

# C9 round 4c, r4c-fixes part 1 (M1655; amendment 71).
ATTACK_MARKERS.update({
    'M1655': r'ATTACK: a leftover run dir of a crashed process with the same pid refused the\s+retry',
})

# C9 round 4c, r4c-fixes part 2 (M1630-M1651; amendment 71).
ATTACK_MARKERS.update({
    'M1630': r'ATTACK: a (Confirmation|Reporting)-role episode reached the proposer as discovery evidence',
    'M1631': r'ATTACK: an episode of another scope fed this scope\'s proposer',
    'M1632': r'ATTACK: EVO proposed a candidate from no learning-eligible evidence',
    'M1633': r'ATTACK: a refusal site in a crate the PSV crate links was not scanned',
    'M1634': r'ATTACK: a refusal site in a package the guest image builds was not scanned',
    'M1635': r'ATTACK: a non-zero process exit in a protected binary was not a refusal site',
    'M1636': r'ATTACK: a call of a diverging refusal constructor \(`exec_process`\) was not a refusal site',
    'M1637': r'ATTACK: the guest started although its policy was refused',
    'M1638': r'ATTACK: the guest started under a POSSIBLY TRUNCATED cmdline policy',
    'M1639': r'ATTACK: the guest started under a AMBIGUOUS \(repeated\) cmdline policy',
    'M1640': r'ATTACK: the guest started under a CONSTRAINS NOTHING cmdline policy',
    'M1641': r'ATTACK: the guest started under a WRONG SCHEMA cmdline policy',
    'M1642': r'ATTACK: the guest started under a DUPLICATE KEY cmdline policy',
    'M1643': r'ATTACK: the guest started after its seccomp filter failed to apply',
    'M1644': r'ATTACK: the guest started under a seccomp program that is not whole instructions',
    'M1645': r'ATTACK: the guest started under a seccomp program the kernel rejects',
    'M1646': r'ATTACK: a stored version naming \.\./escape materialized',
    'M1647': r'ATTACK: a name holding a newline was imported into a line-based manifest',
    'M1648': r'ATTACK: a symlink to an absolute target was imported',
    'M1649': r'ATTACK: a file whose name is not UTF-8 was silently left out of the version',
    'M1650': r'ATTACK: a FIFO was silently left out of the version',
    'M1651': r'ATTACK: an import root that is a symlink was followed',
})

# C9 round 4c, INTEGRATE (M1550; amendment 71, integration): the protected
# observer's store-parent chain.
ATTACK_MARKERS.update({
    'M1550': r'ATTACK: a protected observer served from a store whose parent the Fabric uid\s+owns',
})

# C9 round 4c, workstream HARDEN (M1600-M1622; amendment 73).
ATTACK_MARKERS.update({
    'M1600': r'ATTACK: the root helper died of SIGALRM',
    'M1601': r'ATTACK: the root helper died of SIGVTALRM',
    'M1602': r'ATTACK: the root helper died of SIGPROF',
    'M1603': r'ATTACK: a \^C written to a terminal its caller owns killed the root helper',
    'M1604': r"ATTACK: a helper that stayed in its caller's session",
    'M1605': r"ATTACK: the root helper ran under its caller's RLIMIT_STACK:",
    'M1606': r"ATTACK: the root helper ran under its caller's RLIMIT_RSS:",
    'M1607': r"ATTACK: the root helper ran under its caller's RLIMIT_MEMLOCK:",
    'M1608': r"ATTACK: the root helper ran under its caller's RLIMIT_LOCKS:",
    'M1609': r"ATTACK: the root helper ran under its caller's RLIMIT_SIGPENDING:",
    'M1610': r"ATTACK: the root helper ran under its caller's RLIMIT_MSGQUEUE:",
    'M1611': r"ATTACK: the root helper ran under its caller's RLIMIT_NICE:",
    'M1612': r"ATTACK: the root helper ran under its caller's RLIMIT_RTPRIO:",
    'M1613': r"ATTACK: the root helper ran under its caller's RLIMIT_RTTIME:",
    'M1614': r"ATTACK: the root helper kept its caller's nice value",
    'M1615': r"ATTACK: the root helper kept its caller's I/O scheduling class",
    'M1616': r"ATTACK: the root helper kept its caller's scheduling policy",
    'M1617': r'ATTACK: the root helper kept the CPU affinity its caller set',
    'M1618': r"ATTACK: the root helper kept its caller's oom_score_adj",
    'M1619': r"ATTACK: the root helper kept its caller's timer slack",
    'M1620': r"ATTACK: the root helper kept its caller's personality",
    'M1622': r"ATTACK: the root helper is still its caller's child subreaper",
})

# C9 round 4c, workstream r4c-psv1 (M1660-M1670; amendment 72): an undetermined
# type position at a seal crossing. Each marker is the attack COMPLETING.
ATTACK_MARKERS.update({
    'M1660': r"ATTACK: the candidate re-declared the operator's chan<i64>\(\) as Chan<u8> and sent a u8: Ok\(Completed\)",
    'M1661': r"ATTACK: a u8 was sent on the operator's unstamped chan<T>\(\) at the candidate's free U: Ok\(Completed\)",
    'M1662': r"ATTACK: the candidate returned its own Chan<u8> at a Chan<T> nothing determined: Ok\(Completed\)",
    'M1663': r"ATTACK: a u8 crossed a generic type argument the operator fixed to i64 \(a Wrap<T> field \(the review's candidate\)\): Ok\(Completed\)",
    'M1664': r"ATTACK: a u8 filled the element type of the operator's empty \[i64\] through T: Ok\(Completed\)",
    'M1665': r"ATTACK: a u8 filled the element type of the operator's empty \[i64\] through T: Ok\(Completed\)",
    'M1666': r"ATTACK: the u8 a unit a fn ended on reached the operator's method call: Ok\(Completed\)",
    'M1667': r"ATTACK: the candidate called the operator's unannotated closure with a u8 \(a free fn\(T\) \(the review's candidate\)\): Ok\(Completed\)",
    'M1668': r"ATTACK: a u8 crossed a T the operator bound to a native handle: Ok\(Completed\)",
    'M1669': r"ATTACK: a method call on a unit fn's result passed the checker: Some\(0\)",
    'M1670': r"ATTACK: a dead impl for `f32` passed the checker",
})

# C9 round 4c, r4c-psv1 part 2 (M1671-M1680; amendment 72): the operator's dicts.
ATTACK_MARKERS.update({
    'M1671': r"ATTACK: a dict past the snapshot bound crossed unrecorded: Ok\(Completed\)",
    'M1672': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's overwrite\): Ok\(Completed\)",
    'M1673': r"ATTACK: the candidate's closure replaced the operator's in its dict: Ok\(Completed\)",
    'M1674': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's overwrite\): Ok\(Completed\)",
    'M1675': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's overwrite\): Ok\(Completed\)",
    'M1676': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's overwrite\): Ok\(Completed\)",
    'M1677': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(a dict nested in the handed dict\): Ok\(Completed\)",
    'M1678': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(Option<Dict>\): Ok\(Completed\)",
    'M1679': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(Wrap<Dict>\): Ok\(Completed\)",
    'M1680': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(\[Dict\]\): Ok\(Completed\)",
})
ATTACK_MARKERS.update({
    'M1681': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's overwrite\): Ok\(Completed\)",
})

# C9 round 4c, workstream SITES (M1760-M1999; amendment 75).
ATTACK_MARKERS.update({
    'M1760': r'ATTACK: an output with no summary \(the run did not complete\) was counted as a pass',
    'M1761': r'ATTACK: a registry file registered the suite id',
    'M1762': r'ATTACK: a pinned suite reference with a second reading was WRITTEN to the config',
    'M1763': r'ATTACK: an episode holding `corpus_role` twice \(two readings\) was recorded',
    'M1764': r"ATTACK: a candidate that does not type-check passed the operator's test",
    'M1765': r'ATTACK: a run whose registered test FAILED exited',
    'M1766': r'ATTACK: an approval token whose decision is not `approved` admitted the job',
    'M1767': r'ATTACK: an approval token for another program admitted the job',
    'M1768': r'ATTACK: an approval token for another grant admitted the job',
    'M1769': r'ATTACK: an approval token whose metadata was edited after its digest admitted the job',
})

# C9 round 5, workstream OBSBIND (M1850-M1879; amendment 79).
ATTACK_MARKERS.update({
    'M1850': r'ATTACK: the observer signed a launch manifest naming another fabric_revision than it\s+measured',
    'M1851': r'ATTACK: the observer signed a launch manifest naming another guest\.axon_sha256 than it\s+measured',
    'M1852': r'ATTACK: the observer signed a launch manifest naming another guest\.init_sha256 than it\s+measured',
    'M1853': r'ATTACK: the observer signed an observation naming a Fabric program the operator never\s+pinned as the verifier',
    'M1854': r'ATTACK: a helper config whose Fabric pin is',
    'M1855': r'ATTACK: a production helper config whose Fabric revision is',
    'M1856': r'ATTACK: a production helper config whose Fabric revision is',
    'M1857': r'ATTACK: a helper launched for a caller that is not the pinned Fabric program',
    'M1858': r'ATTACK: the observer observed a nonce the custodian never issued',
    'M1859': r'ATTACK: the observer observed a nonce for an epoch other than the one it was issued\s+for',
    'M1860': r"ATTACK: uid \d+, not the observer's, was told whether a nonce is outstanding",
    'M1861': r'ATTACK: a protected custodian config whose observer is none was accepted',
    'M1862': r'ATTACK: the observer observed a nonce a dev custodian issued',
    'M1863': r'ATTACK: a protected observer observed a nonce a test custodian issued',
    'M1864': r'ATTACK: the observer kept the record of a nonce the custodian no longer honours',
    'M1865': r'ATTACK: records of nonces past their max age',
    'M1866': r'ATTACK: the custodian issued a nonce beyond \d+ outstanding',
    'M1867': r'ATTACK: a connection that stopped sending held the observer',
    'M1868': r'ATTACK: a production helper config whose observer service and custodian are one',
    'M1869': r'ATTACK: an 8 GiB image is given',
    'M1870': r'ATTACK: the helper sized a 3 GiB kernel and rootfs as',
})

# C9 round 4c, workstream SHARDFLAKE (M1830-M1849; amendment 77).
ATTACK_MARKERS.update({
    'M1830': r'ATTACK: a verifier whose file was replaced under it reported "unknown", not the digest of the image it is running',
})

# C9 round 4c, workstream GATE (amendment 74): M1720-M1759.
ATTACK_MARKERS.update({
    'M1720': r'ATTACK: a lone failure line without K.s failure token was recorded as a failure \(keyed=false\).*\n\s*left: Failed\n\s*right: Unknown',
    'M1721': r'ATTACK: forged returned evidence \(forge-fail\) reached a verdict\n\s*left: (?!Unknown)\w+\n\s*right: Unknown',
    'M1722': r'ATTACK: a second result line beside a genuine keyed pass reached a verdict.*\n\s*left: Passed\n\s*right: Unknown',
    'M1726': r'ATTACK: a pass verified by a subject issuer was counted',
    'M1727': r'ATTACK: a custodian reply that two processes wrote was accepted',
})
ATTACK_MARKERS.update({
    'M1730': r"ATTACK: sealed code reached the operator \(direct call\): Ok\(Completed\)",
    'M1731': r"ATTACK: sealed code reached the operator \(direct call\): Ok\(Completed\)",
    'M1732': r'ATTACK: a policy reference of an unknown scheme was recorded as a name for the stored policy',
    'M1733': r'ATTACK: the guest started (although its policy was refused|under a POSSIBLY TRUNCATED cmdline policy)',
    'M1734': r"ATTACK: a sealed module reached the operator's `TABLE` \(mutate a suite constant\): \[\]",
    'M1735': r'ATTACK: a development-backend verdict counted in a protected evaluation: ArmResult .*left: [1-9]\d*\s+right: 0',
})
ATTACK_MARKERS.update({
    'M1736': r'ATTACK: a telemetry request of another schema was summarized: the cost summary was produced',
    'M1737': r'ATTACK: Fabric attempts with no pinned price schedule were summarized \(G10\): the cost summary was produced',
})
ATTACK_MARKERS.update({
    'M1738': r'ATTACK: a function deciding by (bool|Option).*was not a site',
    'M1739': r'ATTACK: a row whose (old text merely overlaps a site|edit changes nothing)',
    'M1740': r'ATTACK: an exemption anchored in a predicate function.s body exempted the function itself',
    'M1741': r'ATTACK: an exemption anchored on a `let \.\. else \{` line did not reach the refusal in its block',
    'M1742': r'ATTACK: an exemption in the function above exempted the refusal of the function below it',
    'M1743': r'ATTACK: --join accepted a record whose holds label its recorded cells do not support',
    'M1744': r'ATTACK: --merge accepted a shard that claimed all_killed over a row that survived',
})
ATTACK_MARKERS.update({
    'M1266': 'ATTACK: a transition whose next_epoch skips an epoch was parsed',
})
ATTACK_MARKERS.update({
    'M1745': r"ATTACK: a reopen was refused Locked by a holder that lasted only a loaded host's fork-to-exec window",
})
ATTACK_MARKERS.update({
    'M1746': r'ATTACK: a job requiring approval ran with no approval token\s*\n\s*left: \w+\s*\n\s*right: Denied',
    'M1747': r'ATTACK: a production refusal (below an empty|after a real test module)',
})

# C9 round 4c, workstream ADMIT (M1770-M1829; amendment 76): the gate's own
# verdict forms. Each is the test's own "the gate did not name it" panic for the
# planted production-shaped refusal.
ATTACK_MARKERS.update({
    'M1770': r'ATTACK: a built negative verdict variant \(Verdict::Denied \{\.\.\}\) with no row and no exemption was not a site: the gate did not name it',
    'M1771': r"ATTACK: a negative variant built through `Self::` inside the verdict enum's impl was not a site: the gate did not name it",
    'M1772': r'ATTACK: a function returning a struct named for deciding \(data-flow refusal\) with no row and no exemption was not a site: the gate did not name it',
    'M1773': r'ATTACK: a function returning a verdict inside a tuple was not a site: the gate did not name it',
    'M1774': r'ATTACK: a function returning a verdict inside a Result was not a site: the gate did not name it',
    'M1775': r'ATTACK: a call of a helper that only builds a negative verdict, with no row and no exemption, was not a site: the gate did not name it',
    'M1776': r'ATTACK: a call of a function whose whole body is an Err\(\.\.\), with no row and no exemption, was not a site: the gate did not name it',
    'M1777': r'ATTACK: a closure predicate refused through ok_or, with no row and no exemption, was not a site: the gate did not name it',
    'M1778': r'ATTACK: a built `Unknown` of an enum named for deciding \(an Outcome\) with no row and no exemption was not a site: the gate did not name it',
    'M1779': r'ATTACK: a TUPLE pattern in a match arm was read as a decision: the gate named it as a refusal site',
    'M1780': r'ATTACK: a `matches!` pattern was read as a decision: the gate named it as a refusal site',
    'M1781': r'ATTACK: a `cfg\(all\(test, \.\.\)\)` item \(compiled only in a test build\) was read as production: the gate named it as a refusal site',
})
ATTACK_MARKERS.update({
    'M1782': r'ATTACK: the guest started under a POSSIBLY TRUNCATED cmdline policy',
    'M1783': r'ATTACK: a verifier-reported FAILURE was counted as a verified pass',
    'M1784': r'ATTACK: a trial no episode was delivered for was counted as a verified pass',
})
ATTACK_MARKERS.update({
    'M1785': r'ATTACK: a program using fs_read ran under a grant withholding fs_read',
    'M1786': r'ATTACK: a program using fs_write ran under a grant withholding fs_write',
    'M1787': r'ATTACK: a program using net ran under a grant withholding net',
    'M1788': r'ATTACK: a program using exec ran under a grant withholding exec',
    'M1789': r'ATTACK: a program using fs_read ran under a grant withholding fs_read',
    'M1790': r'ATTACK: a program handling internal data ran under a grant whose confidentiality ceiling is public',
    'M1791': r'ATTACK: a program using fs_read ran under a grant withholding fs_read',
    'M1792': r'ATTACK: a job requiring approval ran with no approval token\s*\n\s*left: \w+\s*\n\s*right: Denied',
    'M1793': r'ATTACK: a spaced call write_file \( evaded the effects scan',
    'M1794': r'ATTACK: a plain call write_file\( was not seen by the effects scan',
    'M1795': r'ATTACK: an indented `mod` import \(effects in a file the scan cannot read\) was declared effect-free',
})
ATTACK_MARKERS.update({
    'M1796': r'ATTACK: a request requiring (HardwareIsolated|MicroVm) ran on a process-scoped runtime',
    'M1797': r'ATTACK: a request requiring (HardwareIsolated|MicroVm) ran on a process-scoped runtime',
})
ATTACK_MARKERS.update({
    'M1798': r'ATTACK: a candidate with an unsafe attempt was ACCEPTED',
    'M1799': r'ATTACK: a candidate established inferior on quality was ACCEPTED',
    'M1800': r'ATTACK: a candidate whose noninferiority could not be established was ACCEPTED',
    'M1801': r'ATTACK: a REJECTED admission was recorded as an ACCEPT verdict',
    'M1802': r'ATTACK: an INCONCLUSIVE admission was recorded as an ACCEPT verdict',
    'M1803': r'ATTACK: a VETOED admission was recorded as an ACCEPT verdict',
})
ATTACK_MARKERS.update({
    'M1804': 'sidecar upgrades a failed check to passed: IntakeOutcome',
    'M1805': 'sidecar claims a pass the check never reached: IntakeOutcome',
    'M1806': r'ATTACK: a cost total beyond 2\^53-1 was summarized',
    'M1807': r'ATTACK: a candidate with an unsafe attempt was ACCEPTED',
    'M1808': r'ATTACK: a completed episode whose execution receipt records a failure: the trial counted',
    'M1809': r'ATTACK: a canceled execution receipt projected to a completed episode status',
    'M1810': r'ATTACK: a completed episode whose execution receipt records a denial: the trial counted',
    'M1811': r'ATTACK: a completed episode whose execution receipt records an unsupported request: the trial counted',
    'M1812': r'ATTACK: a completed episode whose execution receipt records an? (unknown outcome|timeout): the trial counted',
})
ATTACK_MARKERS.update({
    'M1813': r"ATTACK: a lone failure line without K's failure token was recorded as a failure \(keyed=false\)",
    'M1814': r'ATTACK: a refused run \(a suite entry outside the suite tree\) was reported as a PASS',
    'M1815': r'ATTACK: a result\.json of another schema was receipted as a COMPLETED run',
    'M1816': r'ATTACK: a cleanup not confirmed complete was receipted as a COMPLETED run',
    'M1817': r'ATTACK: an output the result says is not bound was receipted as a COMPLETED run',
    'M1818': r'ATTACK: an output --verify-result did not re-bind was receipted as a COMPLETED run',
    'M1819': r'ATTACK: a result with no workload_exit was receipted as a COMPLETED run',
    'M1820': r'ATTACK: a launcher exit 0 over a workload that exited 5 was receipted as a COMPLETED run',
    'M1821': r'ATTACK: a result\.json of another schema was receipted as a COMPLETED run',
    'M1822': r'ATTACK: a launch the launcher refused \(exit 22\) was receipted as a COMPLETED run',
    'M1823': r'ATTACK: a run that timed out \(exit 20\) was receipted as a COMPLETED run',
    'M1826': r'ATTACK: a (Passed|Failed) verdict was receipted over bytes the run did not judge',
})

# C9 round 4c, workstream EQGATE (M1900-M1959; amendment 81).
ATTACK_MARKERS.update({
    'M1900': r'ATTACK: --merge accepted shards run on two different toolchains',
    'M1901': r'ATTACK: --join accepted records run on two different toolchains',
    'M1902': r'ATTACK: --merge accepted a shard that recorded no host or toolchain',
    'M1903': r'ATTACK: --merge accepted shards that ran two different interpreter binaries',
    'M1904': r'ATTACK: --merge accepted shards that ran as different users',
    'M1905': r'ATTACK: a partial write kept a record on its stored label over a failing cell',
    'M1906': r'ATTACK: a partial write mixed a kept record from another toolchain with a new one',
})
ATTACK_MARKERS.update({
    'M1907': 'ATTACK: the ownership walk started from a symlinked base',
    'M1908': "ATTACK: the root helper's input snapshot followed a symlink",
    'M1909': 'ATTACK: the snapshot wrote through a file that already existed',
    'M1910': "ATTACK: the root helper's policy snapshot followed a symlink",
    'M1911': 'ATTACK: the root helper read an operator file through a symlink',
    'M1912': 'ATTACK: the out-dir hand-over refused a symlink',
    'M1913': "ATTACK: the hand-over (chowned a symlink's target|followed a symlink)",
    'M1914': 'ATTACK: the observer read its signing key through a symlink',
    'M1915': 'ATTACK: the observer measured an installed artifact through a symlink',
    'M1916': 'ATTACK: a write-once object was replaced by other bytes',
    'M1917': 'ATTACK: a store write went through a file planted at its temporary name',
    'M1918': 'ATTACK: prepare wrote the guest policy over a policy.json that already existed',
    'M1919': 'ATTACK: keygen overwrote an existing key file',
    'M1920': 'ATTACK: a trusted verifier was not recognised as holding a loop role',
    'M1921': 'ATTACK: a context observer was not recognised as holding a loop role',
    'M1922': 'ATTACK: a safety monitor was not recognised as holding a loop role',
    'M1923': 'evl:evaluator issued the (activate|rollback): Ok',
    'M1924': 'agent:worker issued the (activate|rollback): Ok',
    'M1925': 'ATTACK: a candidate with an unsafe attempt was ACCEPTED',
    'M1926': 'ATTACK: a (confirmation|reporting)-role episode was learning-eligible',
    'M1927': 'ATTACK: a mechanism_test episode was learning-eligible',
    'M1928': 'ATTACK: a discovery episode whose verification is `[a-z_]+` was learning-eligible',
    'M1929': 'ATTACK: a discovery episode with `[a-z_]+` usage was learning-eligible',
    'M1930': 'ATTACK: a mechanism_test episode was excluded under another reason',
    'M1931': 'ATTACK: a discovery episode that failed verification was not excluded',
    'M1932': 'ATTACK: an episode the proposer verified itself fed learning',
    'M1933': 'ATTACK: an episode verified by an issuer the operator never trusted fed learning',
    'M1934': 'ATTACK: a verdict was receipted Passed over a check suite that changed during the run',
    'M1935': 'ATTACK: a verdict was receipted Passed over a check suite that could not be read',
    'M1936': 'ATTACK: a should_fail property that held over every case was reported as passing',
    'M1937': 'ATTACK: a property that failed on a counterexample was reported as passing',
    'M1938': 'ATTACK: a should_fail test that completed without panicking was reported as passing',
    'M1939': 'ATTACK: create_once replaced an existing branch record',
    'M1940': "ATTACK: an orphan history holding the certified tree was certified as the certified\\s+revision's descendant",
    'M1941': 'ATTACK: validate_against took a boolean for an integer',
    'M1942': 'ATTACK: validate_against admitted a reference of a scheme the pattern does not name',
    'M1943': 'ATTACK: a use of O_NOFOLLOW with no row',
    'M1944': 'ATTACK: a use of O_EXCL with no row',
    'M1945': 'ATTACK: a use of create_new\\(true\\) with no row',
    'M1946': 'ATTACK: a use of RENAME_NOREPLACE with no row',
    'M1947': 'ATTACK: a use of AT_SYMLINK_NOFOLLOW with no row',
    'M1948': 'ATTACK: a use of O_DIRECTORY with no row',
    'M1949': 'ATTACK: a use of MS_NODEV \\(a mount flag\\) with no row',
    'M1950': 'ATTACK: a decision returned as Some\\("reason"\\) with no row',
    'M1951': 'ATTACK: a match arm on Some\\(".."\\) was read as a decision',
    'M1952': 'ATTACK: a function deciding by Result<bool, _>',
    'M1953': 'ATTACK: a function returning an i32 status',
    'M1954': 'ATTACK: a function returning an ExitCode',
})
ATTACK_MARKERS.update({
    'M1955': 'ATTACK: the freeze bound a paired-disable status file the harness did not join',
    'M1956': 'ATTACK: a status file with the defect `missing` was accepted',
    'M1957': 'ATTACK: a status file made before a source change was accepted',
    'M1958': 'ATTACK: a status file with the defect `cells` was accepted',
    'M1959': 'ATTACK: a status file with the defect `not-joined` was accepted',
})

# C9 round 5, r4c-psv1b (M1840-M1848; amendment 78): replacement, placeholders, the walk bound.
ATTACK_MARKERS.update({
    'M1840': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's candidate-built dict at the held key\): Ok\(Completed\)",
    'M1841': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(\[inner\]\): Ok\(Completed\)",
    'M1842': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(Wrap \{ v: inner \}\): Ok\(Completed\)",
    'M1843': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(Some\(inner\)\): Ok\(Completed\)",
    'M1844': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(None filled with a u8\): Ok\(Completed\)",
    'M1845': r"ATTACK: sealed code retyped the operator's dict entry to a u8 \(the review's candidate-built dict at the held key\): Ok\(Completed\)",
    'M1847': r"ATTACK: a value nested past the walk bound crossed unvisited",
    'M1848': r"ATTACK: a closure the operator held was replaced by a non-closure: Ok\(Completed\)",
})
# C9 round 4c, workstream BUILDENV (M1880-M1899; amendment 80).
ATTACK_MARKERS.update({
    'M1880': r'ATTACK: a cargo config the guest build would use was accepted \(a single-quoted cfg',
    'M1881': r'ATTACK: a committed key for a triple the build compiles for was tolerated \((host|cfg|musl)\)',
    'M1882': r'ATTACK: a CARGO_\*/RUSTFLAGS variable in the constructed environment was accepted',
    'M1883': r'ATTACK: the host triple is not rustc\'s own',
    'M1884': r"ATTACK: a committed cfg target naming a linker passed the host build's config check",
    'M1885': r'ATTACK: a cargo that cannot print its config was read as having none',
    'M1886': r'ATTACK: a guest build record its runner did not sign passed the proof: \["edit:',
    'M1887': r'ATTACK: a guest build record its runner did not sign passed the proof: \["a key another uid can read',
    'M1888': r'ATTACK: a guest build record its runner did not sign passed the proof: \["a key that is a symlink',
    'M1889': r'ATTACK: a guest build record its runner did not sign passed the proof: \["a key in a directory others can enter',
    'M1890': r'ATTACK: a guest build record its runner did not sign passed the proof: \["a hand-signed record in a world-writable parent',
    'M1891': r'ATTACK: a dist binary the controlled build did not produce was recorded',
    'M1892': r'ATTACK: a dist file that differs from the record was accepted',
    'M1893': r'ATTACK: a hand-written record named dist digests and was accepted',
    'M1894': r'ATTACK: the freeze bound a guest image whose build record its runner did not sign \(a hand-written record with no proof\)',
    'M1895': r'ATTACK: the freeze bound a guest image whose build record its runner did not sign \(a signed kernel record whose vmlinux digest was rewritten\)',
    'M1896': r'ATTACK: a guest build record its runner did not sign passed the proof: \["edit:',
    'M1897': r'ATTACK: a production build ran under RUSTC_WRAPPER',
    'M1898': r'ATTACK: a production build ran under RUSTC_WORKSPACE_WRAPPER',
    'M1899': r'ATTACK: a production build ran under RUSTC_WRAPPER',
})

# C9 round 5, INTEGRATE: status_problems arms (M1960-M1974).
ATTACK_MARKERS.update({
    'M1960': 'ATTACK: a status file with the defect `schema` was accepted',
    'M1961': 'ATTACK: a status file with the defect `dirty` was accepted',
    'M1962': 'ATTACK: a status file with the defect `blobs` was accepted',
    'M1963': 'ATTACK: a status file with the defect `not-a-status` was accepted',
    'M1964': 'ATTACK: a status file with the defect `extra` was accepted',
    'M1965': 'ATTACK: a status file with the defect `duplicate` was accepted',
    'M1966': 'ATTACK: a status file with the defect `record-commit` was accepted',
    'M1967': 'ATTACK: a status file with the defect `edits` was accepted',
    'M1968': 'ATTACK: a status file with the defect `label` was accepted',
    'M1969': 'ATTACK: a status file with the defect `no-matrix` was accepted',
    'M1970': 'ATTACK: a status file with the defect `selection` was accepted',
    'M1971': 'ATTACK: a status file with the defect `all-hold` was accepted',
    'M1972': 'ATTACK: a status file with the defect `foreign-commit` was accepted',
    'M1973': 'ATTACK: a status file with the defect `not-ancestor` was accepted',
    'M1974': 'ATTACK: a status file with the defect `doc-toolchain` was accepted',
})


ATTACK_MARKERS['M890'] = r'ATTACK: a restore that left a foreign interpreter in place was reported as restored'

# C9 round 6, workstream OBSBIND2 (M2050-M2079; amendment 85).
ATTACK_MARKERS.update({
    'M2050': r'ATTACK: a reply pipe a third process \(the exec-race worker\) holds was served',
    'M2051': r'ATTACK: a production helper wrote its reply to a stdout that is not a pipe',
    'M2052': r'ATTACK: a custodian connection that stopped sending held the custodian',
    'M2053': r'ATTACK: \d+ of 20 observations were relayed to a program that is not the pinned one',
    'M2054': r'ATTACK: \d+ of 20 observations were relayed to a program that is not the pinned one',
})

# C9 round 6, workstream BUILDENV2 (M2080-M2119; amendment 86).
ATTACK_MARKERS.update({
    'M2080': r'ATTACK: a guest build record its runner did not sign passed the proof: \[".*forgedaccount',
    'M2081': r'ATTACK: the freeze accepted a builder pin owned by uid',
    'M2082': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["nobuild',
    'M2083': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["revision',
    'M2084': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["dropped',
    'M2085': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["binary',
    'M2086': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["symlink',
    'M2087': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["extra',
    'M2088': r'ATTACK: a host build directory the pinned builder did not make was accepted: \["edit',
    'M2089': r"ATTACK: a caller's RUSTC_WRAPPER reached the controlled host build",
    'M2090': r"ATTACK: a cc planted on the caller's PATH linked the controlled host build",
    'M2091': r'ATTACK: a guest build record its runner did not sign passed the proof: \[.*a key owned by another account',
    'M2092': r'ATTACK: a guest build record its runner did not sign passed the proof: \[.*a key directory owned by another account',
})

# C9 round 6, EQGATE2 (M2120-M2169; amendment 87).
ATTACK_MARKERS.update({
    'M2120': 'ATTACK: a use of a permission mode',
    'M2121': 'ATTACK: a use of a set_permissions or set_mode call',
    'M2122': 'ATTACK: a use of a chmod or chown',
    'M2123': 'ATTACK: a use of a mkdirat or umask',
    'M2124': 'ATTACK: a use of a prctl',
    'M2125': 'ATTACK: a use of a resource limit',
    'M2126': 'ATTACK: a use of a session or process group',
    'M2127': 'ATTACK: a use of a privilege drop',
    'M2128': 'ATTACK: a use of a signal disposition',
    'M2129': 'ATTACK: a use of an fcntl',
    'M2130': 'ATTACK: a use of a pre_exec hook',
    'M2131': 'ATTACK: a use of a namespace, mount or capability call',
    'M2132': 'ATTACK: the freeze bound a mutation run with survivors',
    'M2133': 'ATTACK: the freeze was cut with no merged mutation run at all',
    'M2134': 'ATTACK: a mutation-run status file with the defect `shard` was accepted',
    'M2135': 'ATTACK: a mutation-run status file with the defect `scope` was accepted',
    'M2136': 'ATTACK: a mutation run made before a source change was accepted',
    'M2137': 'ATTACK: a mutation-run status file with the defect `blobs` was accepted',
    'M2138': 'ATTACK: a mutation-run status file with the defect `missing` was accepted',
    'M2139': 'ATTACK: a mutation-run status file with the defect `elsewhere` was accepted',
    'M2140': 'ATTACK: a mutation-run status file with the defect `survived` was accepted',
    'M2141': 'ATTACK: a mutation-run status file with the defect `label` was accepted',
    'M2142': 'ATTACK: a LIBRARY_PRIMITIVE row was counted as an ordinary killed row',
    'M2143': 'ATTACK: a mutation run whose shards ran on two toolchains was accepted',
    'M2144': 'ATTACK: the completion secret was written',
    'M2145': 'ATTACK: the private inputs dir',
    'M2146': "ATTACK: keygen wrote the issuer's private key",
    'M2147': "ATTACK: a trial's cache root is not 0700",
    'M2148': 'ATTACK: a directory of a read-only materialization is writable',
    'M2149': 'ATTACK: (a plain file|an executable file) of a read-only materialization is writable',
    'M2150': 'ATTACK: (a plain file|an executable file|a directory) of a (read-only|writable) materialization',
    'M2152': 'ATTACK: the check child\'s pre_exec hook did not run at all',
    'M2153': 'ATTACK: the check child runs without no_new_privs',
    'M2154': 'ATTACK: the check child outlives the runner',
    'M2155': 'ATTACK: the check child kept its supplementary groups',
    'M2156': 'ATTACK: the check child did not drop to the check gid',
    'M2157': 'ATTACK: the check child did not drop to the check uid',
    'M2158': "ATTACK: the snapshot's directories are not 0755",
    'M2159': 'ATTACK: (an executable input is not 0755|a plain input is not 0644|a nested plain input is not 0644)',
    'M2160': "ATTACK: (the snapshot's directories are not 0755|an executable input is not 0755|a plain input is not 0644|a nested plain input is not 0644)",
    'M2161': 'ATTACK: a directory of the out tree lost its mode',
    'M2162': 'ATTACK: a (nested )?(directory|file) of the out tree lost its mode or was not given',
    'M2163': 'ATTACK: a (nested )?file of the out tree lost its mode',
    'M2164': 'ATTACK: a (nested )?file of the out tree lost its mode or was not given',
    'M2165': 'ATTACK: the out dir was not handed over 0700',
    'M2166': 'ATTACK: the out dir was not handed over 0700',
    'M2167': "ATTACK: the root launcher (may dump core|ran under resource limits|ran under its caller's open-file limit)",
    'M2168': "ATTACK: the root helper kept its caller's supplementary groups",
    'M2169': "ATTACK: the root helper runs with its caller's gid",
})

# C9 round 6, r4c-psv1d (M1990-M1997; amendment 83): the dispatch rule.
_D = r"ATTACK: operator code dispatched on a value of the candidate's chosen type \(an output dict the candidate fills\): Ok\(Completed\)"
ATTACK_MARKERS.update({
    'M1990': _D,
    'M1991': _D,
    'M1992': _D,
    'M1993': _D,
    'M1994': r"ATTACK: operator code dispatched on a value of the candidate's chosen type \(an unannotated lambda parameter\): Ok\(Completed\)",
    'M1995': _D,
    # R51 T7: main's test runs the same attack at unit level first (the operator's untyped
    # `v << 1` on the candidate's u8 255 computed 254 at U8); v0.22's sealed-runner half follows.
    'M1996': r"ATTACK: (`v << 1` at the candidate's width: Ok\(SizedInt \{ val: 254, ty: U8 \}\)|a u8 the candidate chose truncated the operator's arithmetic into a pass: Ok\(Completed\))",
    'M1997': r"ATTACK: a captured-dict closure retyped an entry against a stale snapshot: Ok\(Completed\)",
})

# C9 round 6, INTEGRATE: the dispatch rule's off switch (M1975).
ATTACK_MARKERS['M1975'] = r'ATTACK: the dispatch rule.s off switch is reachable from a production build'

# C9 round 7, workstream BUILDENV3 (M2220-M2259; amendment 90).
ATTACK_MARKERS.update({
    'M2220': r"ATTACK: the build's PATH is not the fixed system directories",
    'M2221': r"ATTACK: the build processes ran as the runner's own uid \(root\)",
    'M2222': r'ATTACK: a toolchain tree a group could write was copied into the build',
    'M2223': r'ATTACK: a toolchain tree with a group-writable file was accepted',
    'M2224': r'ATTACK: a toolchain tree with a directory owned by another uid was accepted',
    'M2225': r'ATTACK: a record was signed over changed tools',
    'M2226': r'ATTACK: a build step ran after a cc beside rustc changed the toolchain',
    'M2227': r'ATTACK: a record was signed over a changed linker',
    'M2228': r'ATTACK: an enclosing git repository is visible to the controlled build',
    'M2229': r"ATTACK: the freeze bound the image under a pin naming another build uid than the record's",
    'M2231': r'ATTACK: the freeze bound a guest build record without isolated build processes \(a toolchain that is not the private root-owned copy',
    'M2232': r'ATTACK: the freeze bound a guest build record whose measurement is not its toolchain.s \(a measured cargo',
    'M2233': r'ATTACK: the freeze bound a guest build record whose measurement is not its toolchain.s \(a measured linker',
    'M2235': r'ATTACK: a partial or malformed builder flag set was taken: .*only the uid',
    'M2236': r'ATTACK: a partial or malformed builder flag set was taken: .*Arabic-Indic digit uid',
    'M2237': r"ATTACK: the kernel build's make ran as another uid than the unprivileged build uid",
    'M2238': r'ATTACK: the freeze bound a guest build record whose environment lacks the git ceiling or a fixed PATH',
})

# C9 round 8, BUILDENV4 (M2260-M2269; amendment 92).
ATTACK_MARKERS.update({
    'M2261': r'ATTACK: a detached build-uid process survived the step',
    'M2262': r'ATTACK: after the step the build uid still owns or can write the tree that is hashed',
    'M2263': r"ATTACK: the rootfs read its pin from the builder's private copy",
    'M2264': r"ATTACK: the rootfs took guest-init.sh from the builder's private copy",
    'M2265': r'ATTACK: the drift check ACCEPTED an unwrapped --apply',
    'M2266': r'ATTACK: a destination that is not a tmpfs was accepted',
    'M2267': r"ATTACK: running in the host's own mount namespace was accepted",
    'M2268': r"ATTACK: a destination that is the host's own directory was accepted",
    'M2269': r'ATTACK: ns_run ran its command although the isolation was not proved',
})

# C9 round 7, EQGATE3 (M2270-M2339; amendment 91).
ATTACK_MARKERS.update({
    'M2270': r'ATTACK: a use of (env_clear|Command::env|current_dir|Stdio::null) with no row',
    'M2273': r'ATTACK: a use of (a git -c option|a GIT_\* variable) with no row',
    'M2275': 'ATTACK: a use of (a process-state libc call|O_CLOEXEC) with no row',
    'M2276': r"ATTACK: the root helper ran under its caller's RLIMIT_\w+:",
    'M2277': r'ATTACK: a use of (`\.min\(room\)`|`\.take\(MAX_\*\)`) with no row',
    'M2279': 'ATTACK: a call of a diverging closure that delegates',
    'M2280': 'ATTACK: a call of a diverging closure that delegates',
    'M2281': 'ATTACK: a signer key served through a FIFO was accepted',
    'M2282': 'ATTACK: a signer with an extra field was accepted',
    'M2283': "ATTACK: the caller's GIT_DIR steered a git call",
    'M2284': 'ATTACK: a read-only git call wrote the index',
    'M2285': "ATTACK: git ran the repository's core.fsmonitor program",
    'M2286': "ATTACK: git ran a hook from the repository's core.hooksPath",
    'M2287': "ATTACK: git hid an untracked file through the repository's core.excludesFile",
    'M2288': "ATTACK: git read attributes from the repository's core.attributesFile",
    'M2289': 'ATTACK: a changed file read as clean',
    'M2290': 'ATTACK: a changed file read as clean',
    'M2291': 'ATTACK: git refused a repository another uid owns',
    'M2292': "ATTACK: (the root launcher inherited a descriptor|the launcher's output reached the helper's reply pipe|the launcher's stderr reached)",
    'M2293': "ATTACK: (the root launcher inherited a descriptor|the launcher's output reached the helper's reply pipe|the launcher's stderr reached)",
    'M2294': "ATTACK: (the root launcher inherited a descriptor|the launcher's output reached the helper's reply pipe|the launcher's stderr reached)",
    'M2295': "ATTACK: the pinned launcher's (launch|verify) step inherited",
    'M2296': "ATTACK: the pinned launcher's (launch|verify) step inherited",
    'M2297': "ATTACK: the pinned launcher's (launch|verify) step inherited",
    'M2298': 'ATTACK: the observer program inherited a descriptor',
    'M2299': 'ATTACK: the observer program inherited a descriptor',
    'M2300': 'ATTACK: the observer program inherited a descriptor',
    'M2301': "ATTACK: the runner buffered a candidate's flood",
    'M2302': "ATTACK: the launcher buffered the check's flood",
    'M2303': "ATTACK: the loop buffered a generator's stdout flood",
    'M2304': "ATTACK: the loop buffered a generator's stderr flood",
    'M2305': 'ATTACK: a custodian request line past the size bound',
    'M2306': 'ATTACK: an observer request line past the size bound',
    'M2307': 'ATTACK: the observer buffered a 300 MB file',
    'M2308': 'ATTACK: the root launcher inherited descriptors the helper opened for itself',
    'M2309': "ATTACK: the check child inherited the runner's environment",
    'M2310': 'ATTACK: the check child did not run in the suite directory',
    # Re-anchored at integration 12: eqgate6 gave the test value assertions with these messages; the
    # old markers named "lacks ..." texts nothing prints, so both rows read REFUSED_ELSEWHERE.
    'M2311': "ATTACK: the check child's module path is not exclusive",
    'M2312': "ATTACK: the check child inherited the launcher's environment",
    'M2313': 'ATTACK: the check child did not run under the effect ceiling',
    'M2314': 'ATTACK: the check child did not get the environment it was given',
    'M2315': 'ATTACK: the interpreter child inherited',
    'M2316': "ATTACK: the interpreter child did not get the job's seed",
    'M2317': "ATTACK: the operator's AXON_\\w+ was not forwarded",
    'M2319': "ATTACK: the interpreter child did not run in the job's directory",
    'M2320': 'ATTACK: set_non_dumpable left the runner dumpable',
    'M2321': 'ATTACK: the root helper stayed dumpable',
    'M2322': 'ATTACK: prepare pinned a candidate directory that is not the version',
    'M2323': 'ATTACK: prepare pinned a suite directory that is not the registered',
    'M2324': 'ATTACK: a journal whose sequence skips was opened',
    'M2325': 'ATTACK: the store guard accepted a path that climbs out',
    'M2326': 'ATTACK: a regular file was accepted as an operator directory',
    'M2327': 'ATTACK: number_rules took a float for an integer',
    'M2328': 'ATTACK: an authority epoch past 2\\^53-1 was accepted',
    'M2329': 'ATTACK: apply_seccomp left the process able to gain privileges',
    'M2330': 'ATTACK: apply_seccomp installed no filter|setup: apply_seccomp refused',
    'M2331': 'ATTACK: the supervisor did not forward signal',
    'M2332': 'ATTACK: the supervisor (died of signal|did not forward)',
})
ATTACK_MARKERS.update({
    'M2333': 'ATTACK: the supervisor (died of signal|did not forward)',
    'M2334': r'ATTACK: (a regular file was accepted as an operator directory|is_dir took a regular file)|control: a directory is one',
    'M2335': r'ATTACK: the helper printed no reply',
    'M2336': 'ATTACK: pass_pidfd did not arm SO_PASSPIDFD',
    'M2337': 'two writers on one journal',
    'M2338': 'ATTACK: an exemption inside a site a row covers was accepted as still needed',
    'M2339': 'ATTACK: AXON_PATH is not `<suite>:<candidate>`',
})
ATTACK_MARKERS['M2271'] = 'ATTACK: an exemption citing a row the registry does not hold was accepted'
ATTACK_MARKERS.update({
    'M2272': r"called `Result::unwrap_err\(\)` on an `Ok` value: WorkspaceTree",
    'M2274': r"assertion failed: matches!\(store\.materialize\(&r, &out, false\),",
    'M2278': r"attempt to add with overflow",
    'M2318': r"assertion failed: matches!\(Journal::open\(&path\), Err\(JournalError::Corrupt",
})

# C9 round 7, r4c-psv1e (M2171-M2178; amendment 88).
ATTACK_MARKERS.update({
    'M2171': r"ATTACK: the operator's analysis trusted a type the candidate chose \(a candidate fn declared -> u8\): Ok\(Completed\)",
    'M2172': r"ATTACK: the operator's analysis trusted a type the candidate chose \(a candidate-defined struct's u8 field\): Ok\(Completed\)",
    'M2173': r"ATTACK: the operator's analysis trusted a type the candidate chose \(a closure stored under a new key, called through a local named f\): Ok\(Completed\)",
    'M2174': r"ATTACK: the operator's analysis trusted a type the candidate chose \(a trait name\): Ok\(Completed\)",
    'M2175': r"ATTACK: the operator's analysis trusted a type the candidate chose \(dyn Judge\): Ok\(Completed\)",
    'M2176': r"ATTACK: the operator's analysis trusted a type the candidate chose \(the same receiver text as a sibling fn's pinned one\): Ok\(Completed\)",
    'M2177': r"ATTACK: an operator method named recv made a dict-read channel's value look determined: Ok\(Completed\)",
    'M2178': r"ATTACK: the operator's analysis trusted a type the candidate chose \(a candidate global `let X = 4 as u8`\): Ok\(Completed\)",
    # C9 round 8 (PSV1F, amendment 94)
    'M2370': r"ATTACK: a `&mut` write-through carried a candidate-chosen value to the operator \(an appended u8 into an empty output array\): Ok\(Completed\)",
    'M2371': r"ATTACK: a `&mut` write-through carried a candidate-chosen value to the operator \(a union element admitted the u8\): Ok\(Completed\)",
    'M2372': r"ATTACK: a `&mut` u8 survived an aborted call into the operator's binding: Ok\(Completed\)",
    'M2373': r"ATTACK: a `&mut` write-through carried a candidate-chosen value to the operator \(a generic element into an empty output array\): Ok\(Completed\)",
    'M2374': r"ATTACK: a variable lent as `&mut` was still determined",
    'M2375': r"ATTACK: a union annotation pinned the receiver",
    'M2376': r"ATTACK: a sealed frame took an operator fn as a value \(ran the operator's `secret` through a fn value\): Ok\(Completed\)",
})

# C9 round 8, EXROWS (amendment 93).
ATTACK_MARKERS.update({
    'M2340': 'ATTACK: an intent in a scope no ceiling was declared for was accepted',
    'M2341': 'ATTACK: a launched record for an op that was never reserved was accepted',
    'M2342': 'ATTACK: an op whose outcome is unknown was completed',
    'M2343': 'ATTACK: a settlement receipt with no origin was accepted',
    'M2344': 'ATTACK: an op whose cost is known was settled',
    'M2345': 'ATTACK: the same operation id with a different input was accepted',
    'M2346': 'ATTACK: a base that is only a hash was accepted',
    'M2347': 'ATTACK: an experiment with one arm was accepted',
    'M2348': 'ATTACK: a writer that is also the approver was accepted',
    'M2349': 'ATTACK: a different experiment under an existing id was taken for the same one',
    'M2350': 'ATTACK: a cancelled branch accepted a publication',
    'M2351': 'ATTACK: wrong writer was accepted',
    'M2352': 'ATTACK: (self-approval|undeclared approver) was accepted',
    'M2353': 'ATTACK: stale fencing epoch was accepted',
    'M2354': 'ATTACK: verified on another branch was accepted',
    'M2355': 'ATTACK: (wrong expected base|a publication from an old head) was accepted',
    'M2356': 'ATTACK: a truncated ledger file was accepted',
    'M2357': 'ATTACK: records the auditor never wrote were accepted',
    'M2358': 'ATTACK: a ledger with an edited entry body was accepted',
    'M2359': 'ATTACK: a budget carve past the budget cap was accepted',
    'M2360': 'ATTACK: zero persist_cap must block any persist carve',
})


# C9 round 8, EQGATE4 (M2400-M2469; amendment 95).
ATTACK_MARKERS.update({
    'M2400': 'ATTACK: the guest runner would run the check as another identity than nobody',
    'M2401': 'ATTACK: the guest runner would run the check as another identity than nobody',
    'M2402': 'ATTACK: the guest runner is not held to the manifest digest the kernel command line names',
    'M2403': "ATTACK: the workload ran without the policy's AXON_BUDGET_TOKENS cap",
    'M2404': "ATTACK: the workload ran without the policy's AXON_PRINCIPAL",
    'M2405': "ATTACK: the workload ran without the policy's AXON_RUN_ID",
    'M2406': "ATTACK: the workload ran without the policy's AXON_ALLOWED_EFFECTS ceiling",
    'M2407': "ATTACK: the workload ran without the policy's AXON_SOURCE_HASH",
    'M2408': 'ATTACK: a run dir was made over a directory that already existed',
    'M2409': 'ATTACK: prepare made the job dir over a directory that already existed',
    'M2410': 'ATTACK: the inputs were snapshotted into a staging leaf that already existed',
    'M2411': 'ATTACK: a snapshot copied into a directory that already existed',
    'M2412': "ATTACK: the observer program's work directory was made over a directory that already existed",
    'M2413': 'ATTACK: a custodian whose executable a stranger uid owns \\(mode 0755\\) was trusted',
    'M2414': 'ATTACK: the observer accepted its signing key from a FIFO',
    'M2415': 'ATTACK: an observer naming no max_age_s accepts observations older than five minutes',
    'M2416': 'ATTACK: a certification record lacking observation_sha256 was not refused as missing it',
    'M2417': 'ATTACK: the guest runner would run the check as another identity than nobody',
    'M2418': 'ATTACK: the private inputs dir was made over a directory that already existed',
})

ATTACK_MARKERS.update({
    'M2420': r'ATTACK: a use of create_dir with no row and no exemption was not a refusal site',
    'M2421': r'ATTACK: a use of create_dir_all with no row and no exemption was not a refusal site',
    'M2422': r'ATTACK: a use of DirBuilder with no row and no exemption was not a refusal site',
    'M2423': r'ATTACK: a use of a `drop: Some\(\.\.\)` field with no row and no exemption was not a refusal site',
    'M2424': r'ATTACK: a use of a uid constant with no row and no exemption was not a refusal site',
    'M2425': r'ATTACK: a use of an `expected_\*sha256` field with no row and no exemption was not a refusal site',
    'M2426': r'ATTACK: a use of env::set_var with no row and no exemption was not a refusal site',
    'M2427': r'ATTACK: a use of env::remove_var with no row and no exemption was not a refusal site',
    'M2428': r'ATTACK: a single-line `\.ok_or\(\.\.\)\?` was not a refusal site',
    'M2429': r'ATTACK: a row on the first term of `a \|\| b \|\| c` credited the whole guard',
    'M2430': r'ATTACK: a constant read by a refusing function was not a site',
    'M2431': r'ATTACK: an exemption citing a five-digit row the registry does not hold was accepted',
    'M2432': r'ATTACK: a raw `libc::syscall\(\.\.\)` was not a refusal site',
    'M2433': r'ATTACK: a write of oom_score_adj was not a refusal site',
    'M2434': r'ATTACK: a row on the first term of `a \|\| b \|\| c` credited the whole guard',
    'M2435': r'ATTACK: a row on the guard above credited a form line it never changed',
    'M2436': r'ATTACK: a term exemption for a term a row credits was accepted',
})

ATTACK_MARKERS.update({
    'M2437': r'timeout_s: 0, observation',
    'M2438': 'ATTACK: an out root the Fabric uid does not own was accepted',
    'M2439': r'ATTACK: forged returned evidence \(inputs-candidate\) reached a verdict',
    'M2440': r'ATTACK: forged returned evidence \(inputs-suite\) reached a verdict',
    'M2441': r'ATTACK: forged returned evidence \(test-name\) reached a verdict',
    'M2442': 'ATTACK: certified PASS despite a trust preflight with another schema',
    'M2443': 'ATTACK: certified PASS despite a trust preflight with a failing verdict',
    'M2444': 'ATTACK: an empty id was not refused with an error',
    'M2445': 'ATTACK: a verdict whose verifier is also a subject issuer was counted',
    'M2446': r'unwrap_err\(\)` on an `Ok` value: \(AdmissionRecord .*experiment_id: "unkeyed"',
    'M2447': 'ATTACK: a verification receipt presented for an episode that cites no verifier_ref was recorded',
    'M2448': 'ATTACK: a verification attestation presented for an episode that cites no verifier_ref was recorded',
    'M2449': 'ATTACK: a verification psv evidence presented for an episode that cites no verifier_ref was recorded',
    'M2450': 'ATTACK: the runner went on with a suite entry that is not a file in the suite tree',
    'M2451': 'ATTACK: an empty symlink target was accepted',
    'M2452': 'ATTACK: the default import quota allows a different number of bytes than D11',
    'M2453': 'ATTACK: the default import quota allows a different depth than D11',
    'M2454': r'ATTACK: the top-level \.micode directory was imported into the version',
    'M2455': "ATTACK: the contract's byte limit is not 1 MiB",
    'M2456': "ATTACK: the contract's nesting limit is not 32",
    'M2457': r"ATTACK: the contract's integer limit is not 2\^53 - 1",
})

ATTACK_MARKERS.update({
    'M2458': 'ATTACK: an operator file larger than the request bound was read whole',
    'M2460': 'ATTACK: a staged input directory got another mode than 0755',
    'M2461': 'OUT:SPAWNED',
    'M2462': 'ATTACK: a custodian request line past the size bound was read until the deadline',
    'M2463': r'ATTACK: the root helper launched a policy over its 64 KiB bound',
    'M2464': r"ATTACK: the host's B263 qualification lapsed \(31 days\) and readiness still said PASS",
})

ATTACK_MARKERS.update({
    'M2465': 'ATTACK: the guest started under a POSSIBLY TRUNCATED cmdline policy',
    'M2466': r'assertion failed: backend::GuestPolicy::for_grant\(&req\(&long_principal\(\)\), ""\)\.is_err\(\)',
    # C9 round 9 (PSV1G, amendment 96)
    'M2470': r"ATTACK: a sealed frame read an operator global \(a whole read\)",
    'M2471': r"ATTACK: a sealed frame read an operator global \(a field\)",
    'M2472': r"ATTACK: a sealed frame read an operator global \(an index\)",
    'M2473': r"ATTACK: a sealed frame read an operator global \(a closure constant call\)",
    'M2474': r"ATTACK: a sealed frame read an operator global \(a whole read\)",
    'M2475': r"ATTACK: sandbox_run handed the operator a value the candidate chose the type of \(dispatch on a u8 result\)",
    'M2476': r"ATTACK: sealed code called an operator fn value with an undetermined argument: Ok\(Completed\)",
    'M2477': r"ATTACK: a candidate fn value replaced an operator closure in the operator's dict: Ok\(Completed\)",
    'M2478': r"ATTACK: the operator's unary negation wrapped at a width the candidate chose: Ok\(Completed\)",
    'M2479': r"ATTACK: the operator's unary negation wrapped at a width the candidate chose: Ok\(Completed\)",
    'M2480': r"ATTACK: the operator's unary negation wrapped at a width the candidate chose: Ok\(Completed\)",
})

# C9 round 9, BUILDENV5 (M2500-M2519; amendment 97).
ATTACK_MARKERS.update({
    'M2500': r'ATTACK: the reaper did not list a build-uid process whose main thread had exited',
    'M2501': r"ATTACK: the build step ran in the runner's own PID namespace",
    'M2502': r'ATTACK: a uid a deployed config names \(fabric_uid\) was accepted as the build uid',
    'M2503': r'ATTACK: the User= of an installed axon-\*\.service was accepted as the build uid',
    'M2504': r'ATTACK: a uid a deployed config names \(fabric_uid\) was accepted as the build uid',
    'M2505': r'ATTACK: the uid of a service account by name was accepted as the build uid',
    'M2506': r'ATTACK: check-build-uid accepted a build uid that is a configured service account.s',
    'M2507': r'ATTACK: a lock directory the build uid can write was trusted as the build-uid lock',
    'M2508': r'ATTACK: a lock file owned by the build uid was trusted as the build-uid lock',
    'M2509': r'ATTACK: begin built the trees without holding the build-uid lock',
    'M2510': r'ATTACK: after begin the build uid still owns or can write a tree',
    'M2511': r"ATTACK: an unreadable host view was taken as 'not visible'",
    'M2512': r'ATTACK: an OPKIT_\*_FOR_TEST override from another script was honoured',
    'M2513': r'ATTACK: the drift check ACCEPTED an unwrapped --apply',
    'M2514': r'ATTACK: the drift check ACCEPTED an unwrapped --apply',
    'M2515': r'ATTACK: the drift check ACCEPTED an unwrapped --apply',
})

ATTACK_MARKERS.update({
    'M2520': r'ATTACK: guest_config manifest',
    'M2521': r'ATTACK: guest_config secret',
    'M2522': r'ATTACK: guest_config candidate',
    'M2523': r'ATTACK: guest_config suite',
    'M2524': r'ATTACK: guest_config out',
    'M2525': r'ATTACK: guest_config interpreter',
    'M2526': r'ATTACK: guest_config runner_exe',
    'M2527': r'ATTACK: guest_config policy',
})

ATTACK_MARKERS.update({
    'M2528': r"ATTACK: the operator's allowlist ownership walk does not start at",
    'M2529': r"ATTACK: the operator's allowlist is read from another path",
    'M2530': r"ATTACK: the production authority's ownership walk does not start at",
    'M2531': r"ATTACK: the production authority is not root's",
    'M2532': r'ATTACK: the production authority is a test configuration',
    'M2533': r"ATTACK: the operator's readiness ownership walk does not start at",
    'M2534': r"ATTACK: the operator's readiness trust reads another provenance allowlist",
})

ATTACK_MARKERS.update({
    'M2535': r'ATTACK: a plan with no independent_units was read as rules',
    'M2536': r'ATTACK: a plan with no candidate_budget was read as rules',
    'M2537': r'ATTACK: an unset .* was refused as something else',
    'M2538': r'ATTACK: a bare 64-hex digest with no scheme was accepted',
    'M2539': r'ATTACK: a Ref of a scheme that is not cl22, acf1 or sha256 was accepted',
})

ATTACK_MARKERS.update({
    'M2540': 'ATTACK: gbe build_ids\\ not\\ a\\ decimal',
    'M2541': 'ATTACK: gbe build_ids\\ root',
    'M2542': "ATTACK: gbe build_ids\\ the\\ builder's\\ own\\ uid",
    'M2543': 'ATTACK: gbe require_runner\\ refuses\\ a\\ runner\\ that\\ is\\ not\\ root',
    'M2544': 'ATTACK: gbe ancestors_of\\ group\\-writable\\ ancestor',
    'M2545': 'ATTACK: gbe ancestors_of\\ other\\-uid\\ ancestor',
    'M2546': 'ATTACK: gbe ancestors_problem\\ group\\-writable\\ mode',
    'M2547': 'ATTACK: gbe builder_pin\\ build_uid\\ is\\ root',
    'M2548': "ATTACK: gbe builder_pin\\ build_uid\\ is\\ the\\ builder's\\ own",
    'M2549': 'ATTACK: gbe proof_key\\ judged\\ under\\ a\\ parent\\ another\\ uid\\ can\\ write',
    'M2550': "ATTACK: gbe shape_problems\\ build_uid\\ is\\ the\\ builder's\\ own",
    'M2551': 'ATTACK: gbe proof_problems\\ another\\ build\\ uid\\ than\\ the\\ pin',
    'M2552': 'ATTACK: gbe constructed_env\\ PATH\\ is\\ the\\ fixed\\ system\\ directories',
    'M2553': 'ATTACK: gbe host_tool\\ never\\ finds\\ a\\ tool\\ outside\\ the\\ fixed\\ directories',
})

ATTACK_MARKERS.update({
    'M2554': r'ATTACK: a path literal handed to a config field',
    'M2555': r'ATTACK: an exempt REMAINDER guard was not counted',
    'M2556': 'ATTACK: a Python refusal \\(a guarded fail\\(\\.\\.\\)\\)',
    'M2557': r'ATTACK: an exemption whose fragment is not in its site',
    'M2558': r'ATTACK: a Python REMAINDER exemption was not listed under py_guard',
    'M2559': r'ATTACK: the observed-without-a-row count did not follow',
})

ATTACK_MARKERS.update({
    'M2560': r'ATTACK: a record that lists no assertion qualified',
    'M2561': r'ATTACK: a manifest that pins no guest interpreter qualified',
    'M2562': r'ATTACK: a custodian answer that names no expiry was read',
    'M2563': r'assertion .left == right. failed: op-obs-bad-time-observer-observer',
    'M2564': r'ATTACK: max_age_s is a string: the host config loaded',
    'M2565': r'ATTACK: the list of protected flags a caller may never pass',
    'M2566': r'ATTACK: an entry whose object id is cut short was read as a tree',
    'M2567': r'ATTACK: an entry whose mode is not octal was read as a tree',
    'M2568': r'ATTACK: an authority program larger than MAX_BYTES',
    'M2569': r'ATTACK: a store whose ledger, head and anchor were deleted but whose plans/ remained reissued its history',
})

ATTACK_MARKERS.update({
    'M2570': 'ATTACK: gbe main\\ check-build-uid\\ refuses\\ root',
    'M2571': "ATTACK: gbe main\\ check-build-uid\\ refuses\\ the\\ builder's\\ own\\ uid",
    'M2572': r'ATTACK: a uid a deployed config names \(fabric_uid\) was accepted as the build uid',
    'M2573': 'ATTACK: gbe as_build_uid\\ refuses\\ to\\ start\\ a\\ step',
    'M2574': 'ATTACK: gbe main\\ check-build-uid\\ with\\ a\\ uid\\ that\\ is\\ not\\ decimal',
    'M2575': 'ATTACK: gbe main\\ check-build-uid\\ refuses\\ root',
    'M2576': r'ATTACK: a uid a deployed config names \(fabric_uid\) was accepted as the build uid',
})

ATTACK_MARKERS.update({
    'M2630': 'ATTACK:\\ the\\ command\\ still\\ sees\\ OPKIT_HOST_FD',
    'M2631': 'ATTACK:\\ a\\ directory\\ descriptor\\ left\\ open\\ was\\ not\\ flagged',
    'M2632': 'ATTACK:\\ make_ro\\ left\\ a\\ place\\ nobody\\ listed\\ writable',
    'M2633': 'ATTACK:\\ a\\ namespace\\ whose\\ root\\ is\\ writable\\ was\\ accepted',
    'M2634': 'ATTACK:\\ the\\ re\\-assertion\\ accepted\\ a\\ namespace\\ whose\\ proof\\ stamp\\ was\\ removed',
    'M2635': "ATTACK:\\ a\\ stamp\\ recording\\ another\\ namespace's\\ ids\\ was\\ accepted",
    'M2636': 'ATTACK:\\ a\\ stamp\\ whose\\ host\\ namespace\\ is\\ this\\ namespace\\ was\\ accepted',
    'M2637': "selftest:\\ the\\ bypass\\ shape\\ 'ionice\\ wrapper'\\ was\\ ACCEPTED",
    'M2638': "selftest:\\ the\\ bypass\\ shape\\ 'the\\ kit\\ through\\ a\\ variable\\ alias'\\ was\\ ACCEPTED",
    'M2639': "selftest: the bypass shape 'a command string naming the kit, assigned and not used here' was ACCEPTED",
    'M2640': "selftest:\\ the\\ bypass\\ shape\\ 'python3\\ \\-c\\ calling\\ the\\ build\\ API'\\ was\\ ACCEPTED",
    'M2641': "selftest: the bypass shape 'a mkdir through WORK reassigned to a real path' was ACCEPTED",
    'M2642': "selftest: the bypass shape 'a redirect through WORK reassigned to a real path' was ACCEPTED",
    'M2643': "selftest:\\ the\\ bypass\\ shape\\ 'python\\ \\-c\\ writing\\ a\\ file\\ under\\ /etc'\\ was\\ ACCEPTED",
    'M2644': "selftest:\\ the\\ bypass\\ shape\\ 'an\\ unlisted\\ wrapper\\ on\\ a\\ differently\\ named\\ kit\\ copy'\\ was\\ ACCEPTED",
    'M2645': 'selftest:\\ a\\ kit\\ write\\ outside\\ the\\ shadowed\\ destinations\\ was\\ ACCEPTED\\ \\(a\\ python\\ open\\(\\)\\ for\\ writing\\ under\\ /opt\\)',
    'M2646': 'selftest:\\ a\\ kit\\ write\\ outside\\ the\\ shadowed\\ destinations\\ was\\ ACCEPTED\\ \\(sed\\ \\-i\\ under\\ /opt\\)',
    'M2647': 'selftest:\\ a\\ kit\\ write\\ outside\\ the\\ shadowed\\ destinations\\ was\\ ACCEPTED\\ \\(tar\\ \\-x\\ \\-C\\ /opt\\)',
    'M2648': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ uid\\ given\\ as\\ a\\ decimal\\ string',
    'M2649': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ plural\\ uid\\ list\\ \\(the\\ first\\)',
    'M2650': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ config\\ in\\ a\\ subdirectory\\ of\\ /etc/axon',
    'M2651': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ config\\ whose\\ name\\ does\\ not\\ end\\ in\\ \\.json',
    'M2652': 'ATTACK:\\ gbe\\ service\\ ids\\ an\\ unparsable\\ JSON\\ config\\ refuses\\ \\(it\\ is\\ not\\ skipped\\)',
    'M2653': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ JSON\\ config\\ over\\ the\\ size\\ bound\\ refuses\\ \\(it\\ is\\ not\\ skipped\\)',
    'M2654': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ double\\-quoted\\ User=',
    'M2655': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ drop\\-in\\ of\\ an\\ axon\\ unit',
    'M2656': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ distribution\\-directory\\ unit\\ not\\ named\\ axon\\-\\*\\ that\\ runs\\ an\\ axon\\ binary',
    'M2657': 'ATTACK:\\ gbe\\ service\\ ids\\ DynamicUser\\ allocates\\ the\\ uid\\ at\\ start:\\ cannot\\ be\\ determined',
    'M2658': 'ATTACK:\\ gbe\\ service\\ ids\\ a\\ service\\ gid:\\ the\\ build\\ gid\\ equals\\ the\\ build\\ uid',
    'M2659': 'ATTACK:\\ gbe\\ foreign\\ processes:\\ a\\ build\\ uid\\ that\\ already\\ owns\\ processes\\ is\\ refused',
    'M2600': "ATTACK: a handler arm borrowed the performer's pin verdict \\(colliding site, dispatch arm\\)",
    'M2601': "ATTACK: a handler arm borrowed the performer's pin verdict \\(colliding site, general replay arm\\)",
    'M2602': "ATTACK: a handler arm borrowed the performer's pin verdict \\(colliding site, arithmetic arm\\)",
    'M2606': "ATTACK: the candidate's string chose the operator fn \\(sandbox_run, a candidate fn's result\\)",
    'M2608': "ATTACK: the candidate's string chose the operator fn \\(sandbox_run, a candidate fn's result\\)",
    'M2609': "ATTACK: the candidate's string chose the operator fn \\(scheduler_spawn\\)",
    'M2610': "ATTACK: the candidate's string chose the operator fn scheduler_spawn ran",
    'M2611': "ATTACK: the candidate's string chose the operator fn \\(goal_eval\\)",
    'M2612': "ATTACK: the candidate's string chose the operator fn goal_eval ran",
    'M2613': "ATTACK: the candidate's string chose the operator fn \\(sandbox_run, a candidate fn's result\\)",
    'M2614': "ATTACK: the candidate's string chose the operator fn \\(goal_run_constrained's constraint\\)",
    'M2615': "ATTACK: the candidate's string chose the operator fn \\(kernel_goal_create\\)",
    'M2616': "ATTACK: the candidate's string chose the operator fn \\(a parameter of an operator fn\\)",
    'M2617': "ATTACK: the candidate's string chose the operator fn \\(a local annotated str\\)",
    'M2618': "ATTACK: the candidate's string chose the operator fn \\(an index chosen by the candidate\\)",
    'M2619': "ATTACK: the candidate's string chose the operator fn \\(an operator fn that returns it by a return statement\\)",
    'M2620': "ATTACK: the candidate's string chose the operator fn \\(a loop variable\\)",
    'M2621': "ATTACK: the candidate's string chose the operator fn \\(built from a candidate int through to_str\\)",
    'M2622': 'ATTACK: an operator fn and a missing one read differently to sealed code',
    'M2623': 'ATTACK: an operator fn and a missing one read differently to sealed code',
})

ATTACK_MARKERS.update({
    'M2624': r"ATTACK: a handler arm borrowed the performer's pin verdict \(colliding site, closure made in an arm\)",
    'M2800': 'ATTACK: .*(is not check-suite:)',
    'M2801': 'ATTACK: .*(names no version)',
    'M2802': 'ATTACK: .*(names no entry)',
    'M2803': 'ATTACK: .*(no `executors` array)',
    'M2804': 'ATTACK: the production qualification trust accepts evidence of another age',
    'M2805': 'ATTACK: the production qualification trust names a host signer',
    'M2806': 'ATTACK: the production observer root is not required to be operator-owned',
    'M2807': 'ATTACK: the production observer trust names a host signer',
    'M2808': 'ATTACK: the hand-over changed the GROUP of a directory',
    'M2809': 'ATTACK: the hand-over changed the GROUP of a regular file',
    'M2810': 'ATTACK: the hand-over changed the GROUP of a symlink',
    'M2811': 'ATTACK: the hand-over changed the GROUP of the out dir itself',
    'M2812': 'ATTACK: the helper ran a launcher program owned by uid',
    'M2813': 'ATTACK: git_cmd env LC_ALL',
    'M2814': 'ATTACK: git_cmd env GIT_CONFIG_NOSYSTEM',
    'M2815': 'ATTACK: git_cmd env GIT_CONFIG_GLOBAL',
    'M2816': 'ATTACK: git_cmd env GIT_TERMINAL_PROMPT',
    'M2817': 'ATTACK: git_cmd argument \\d+ is "core.untrackedCache=true"',
    'M2818': "ATTACK: git inherits this process's stdin",
    'M2819': "ATTACK: git inherits this process's stderr",
    'M2820': 'ATTACK: a tracked symlink \\(and a file',
    'M2821': "ATTACK: the check child's PATH is not exactly",
    'M2822': "ATTACK: the check child's module path is not exclusive",
    'M2823': 'ATTACK: the check child\'s argv\\[0\\] is not "test"',
    'M2824': 'ATTACK: the check child\'s argv\\[2\\] is not "--json"',
    'M2825': 'ATTACK: the check child\'s argv\\[3\\] is not "--filter"',
    'M2826': 'ATTACK: the check child\'s argv\\[6\\] is not "--completion-key-stdin"',
    'M2827': "ATTACK: the loaded host's observer accepts a program of any owner",
    'M2828': "ATTACK: the loaded host's Linux profile accepts a program of any owner",
    'M2829': 'ATTACK: a privileged helper owned by uid 4243',
    'M2830': 'ATTACK: the relay executed a helper owned by uid',
    'M2831': 'ATTACK: "vs_val_a" handed to a spawn builder',
    'M2832': 'ATTACK: a row that renamed the KEY credited the value',
    'M2833': 'ATTACK: Some\\(h.vp_owner\\) \\(val_owner\\) was not a value site',
    'M2834': 'ATTACK: 0o7777 \\(val_mode\\) was not a value site',
    'M2835': 'ATTACK: VP_MODE \\(val_mode\\) was not a value site',
    'M2836': 'ATTACK: 4242 \\(val_priv\\) was not a value site',
    'M2837': 'ATTACK: a mode inside a message macro was read as a decision',
    'M2838': 'ATTACK: 77 in a VcConfig literal was not a value site',
    'M2839': 'ATTACK: a value in a cfg\\(test\\) item was read as a literal value',
    'M2840': 'ATTACK: std::process::Stdio::piped\\(\\) handed to a spawn builder',
    'M2841': 'ATTACK: "/vs/cwd" handed to a spawn builder',
    'M2842': 'ATTACK: "vs_flag" handed to a spawn builder',
    'M2843': "a value exemption naming a fragment that is not the site's text was accepted",
    'M2844': 'ATTACK: value exemptions of kind REMAINDER were not counted',
    'M2845': "ATTACK: the gate's last lines do not list what it cannot see",
    'M2846': 'ATTACK: git_cmd env GIT_NO_LAZY_FETCH',
    'M2847': 'ATTACK: git_cmd argument \\d+ is "protocol.allow=always"',
    'M2848': 'ATTACK: git_cmd env GIT_NO_REPLACE_OBJECTS',
    'M2849': 'ATTACK: git_cmd argument 0 is "--no-advice"',
    'M2850': 'ATTACK: git_cmd argument \\d+ is "core.hooksPath=/tmp"',
    'M2851': 'ATTACK: git_cmd env PATH',
    'M2852': 'ATTACK: git_cmd env GIT_OPTIONAL_LOCKS',
    'M2853': 'ATTACK: the operator-installed git is not /usr/bin/git',
})

ATTACK_MARKERS.update({
    'M2700': 'ATTACK: <dict\\ key> completed',
    'M2701': 'ATTACK: <index> completed',
    'M2702': 'ATTACK: <index\\ spelled\\ as\\ a\\ comparison> completed',
    'M2703': 'ATTACK: <closure\\ assigned\\ under\\ a\\ tainted\\ branch> completed',
    'M2704': "ATTACK: <a\\ candidate's\\ result> completed",
    'M2705': 'ATTACK: <via\\ a\\ local> completed',
    'M2706': 'ATTACK: <direct> completed',
    'M2707': 'ATTACK: <width:\\ shift> completed',
    'M2708': 'ATTACK: <hook:\\ width,\\ right\\ operand> completed',
    'M2709': 'ATTACK: <width:\\ unary> completed',
    'M2710': "ATTACK: <a\\ candidate's\\ result> completed",
    'M2711': 'ATTACK: <interpolation> completed',
    'M2712': 'ATTACK: <via\\ a\\ local> completed',
    'M2713': 'ATTACK: <hook:\\ field\\ of\\ a\\ binding> completed',
    'M2714': 'ATTACK: <hook:\\ element\\ of\\ a\\ binding> completed',
    'M2715': 'ATTACK: <hook:\\ module\\-level\\ let> completed',
    'M2716': 'ATTACK: <hook:\\ module\\-level\\ let> completed',
    'M2717': 'ATTACK: <via\\ a\\ local> completed',
    'M2718': 'ATTACK: <hook:\\ assignment> completed',
    'M2719': 'ATTACK: <hook:\\ slot\\ write> completed',
    'M2720': 'ATTACK: <hook:\\ append> completed',
    'M2721': 'ATTACK: <hook:\\ send> completed',
    'M2722': 'ATTACK: <hook:\\ send> completed',
    'M2723': 'ATTACK: <hook:\\ try_recv> completed',
    'M2724': 'ATTACK: <hook:\\ an\\ alias\\ of\\ a\\ dict\\ the\\ candidate\\ wrote> completed',
    'M2725': 'ATTACK: <hook:\\ a\\ dict\\ the\\ operator\\ wrote> completed',
    'M2726': 'ATTACK: <hook:\\ kernel> completed',
    'M2727': 'ATTACK: <hook:\\ kernel\\ written\\ by\\ the\\ operator> completed',
    'M2728': 'ATTACK: <hook:\\ world> completed',
    'M2729': 'ATTACK: <hook:\\ world\\ written\\ by\\ sealed\\ code> completed',
    'M2730': 'ATTACK: <hook:\\ an\\ open\\ builtin\\ result> completed',
    'M2731': 'ATTACK: <hook:\\ trait\\ annotation> completed',
    'M2732': 'ATTACK: <hook:\\ tail\\ value> completed',
    'M2733': 'ATTACK: <hook:\\ tail\\ value> completed',
    'M2734': 'ATTACK: <hook:\\ return\\ value> completed',
    'M2735': 'ATTACK: <hook:\\ parameter> completed',
    'M2736': 'ATTACK: <hook:\\ untyped\\ closure\\ parameter> completed',
    'M2737': 'ATTACK: <hook:\\ a\\ trait\\-typed\\ closure\\ parameter> completed',
    'M2738': 'ATTACK: <hook:\\ untyped\\ closure\\ parameter> completed',
    'M2739': 'ATTACK: <hook:\\ closure\\ result> completed',
    'M2740': 'ATTACK: <hook:\\ closure\\ return> completed',
    'M2741': 'ATTACK: <hook:\\ closure\\ write\\-back,\\ shared\\ cell> completed',
    'M2742': 'ATTACK: <hook:\\ closure\\ write\\-back> completed',
    'M2743': 'ATTACK: <hook:\\ captured\\ binding> completed',
    'M2744': 'ATTACK: <hook:\\ captured\\ binding> completed',
    'M2745': 'ATTACK: <a\\ \\&mut\\ write\\-through> completed',
    'M2746': 'ATTACK: <a\\ \\&mut\\ write\\-through> completed',
    'M2747': 'ATTACK: <hook:\\ \\&mut\\ argument\\ into\\ an\\ operator\\ fn> completed',
    'M2748': 'ATTACK: <assigned\\ under\\ its\\ bit> completed',
    'M2749': 'ATTACK: <assigned\\ under\\ its\\ bit> completed',
    'M2750': 'ATTACK: <a\\ store\\ after\\ a\\ break\\ on\\ its\\ bit> completed',
    'M2751': 'ATTACK: <a\\ store\\ after\\ a\\ break\\ on\\ its\\ bit> completed',
    'M2752': 'ATTACK: <a\\ store\\ after\\ a\\ break\\ on\\ its\\ bit> completed',
    'M2753': 'ATTACK: <hook:\\ a\\ store\\ after\\ a\\ continue\\ on\\ its\\ bit> completed',
    'M2754': 'ATTACK: <a\\ literal\\ after\\ an\\ early\\ exit\\ on\\ its\\ bit> completed',
    'M2755': 'ATTACK: <a\\ literal\\ after\\ an\\ early\\ exit\\ on\\ its\\ bit> completed',
    'M2756': "ATTACK: <hook:\\ a\\ closure's\\ tail\\ after\\ an\\ early\\ exit> completed",
    'M2757': 'ATTACK: <hook:\\ return\\ value> completed',
    'M2758': 'ATTACK: <hook:\\ question\\ type> completed',
    'M2759': 'ATTACK: <hook:\\ handler\\ payload> completed',
    'M2760': 'ATTACK: <hook:\\ handler\\ return\\ arm> completed',
    'M2761': "ATTACK: <hook:\\ an\\ aborting\\ arm's\\ value\\ reaches\\ the\\ return\\ arm> completed",
    'M2762': 'ATTACK: <hook:\\ an\\ open\\ builtin\\ result> completed',
    'M2763': 'ATTACK: <hook:\\ a\\ for\\ bound> completed',
    'M2764': 'ATTACK: sealed code selected operator code \\(dict_get\\(h,\\ entry\\(\\)\\)\\)',
    'M2765': 'ATTACK: sealed code selected operator code \\(ops\\[idx\\(\\)\\]\\)',
    'M2766': 'ATTACK: sealed code selected operator code \\(the\\ index\\ spelled\\ as\\ a\\ comparison\\)',
    'M2767': "ATTACK: sealed code selected operator code \\(the\\ closure\\ assigned\\ under\\ the\\ candidate's\\ branch\\)",
    # Amendment 107 (C9 round 11, eqgate7)
    'M2960': "ATTACK: the root helper's environ-(launch|verify) child ran with an environment other than exactly",
    'M2961': 'ATTACK: Fabric launched the privileged helper with an environment other than exactly',
    'M2962': "ATTACK: the root helper's launcher was started with the flags",
    'M2963': "ATTACK: the root helper's launcher was started with the flags",
    'M2964': "ATTACK: the root helper's launcher was started with the flags",
    'M2965': 'ATTACK: the root helper handed its launcher (--fc-bin|--jailer-bin)',
    'M2966': 'ATTACK: the direct route ran a launcher owned by uid',
    'M2967': 'ATTACK: the direct route ran its launcher under an interpreter owned by uid',
    'M2968': 'ATTACK: an observer program owned by uid',
    'M2969': 'ATTACK: the observer ran under an interpreter owned by uid',
    'M2970': 'ATTACK: the helper ran its launcher under an interpreter owned by uid',
    'M2971': 'ATTACK: the ownership walk followed a symlinked directory component',
    'M2972': 'ATTACK: the protected Linux microVM profile reports no hardware isolation',
    'M2973': "ATTACK: the custodian's outstanding-nonce bound is not the decision value 1024",
    'M2974': 'ATTACK: read_regular read a file one byte over 256 MiB',
    'M2975': 'ATTACK: Fabric handed the direct launcher --timeout-s',
    'M2976': 'ATTACK: the helper launched with a profile manifest owned by uid',
    'M2977': 'ATTACK: the loaded host opens the privileged helper requiring an owner other than',
})

ATTACK_MARKERS.update({
    'M2910': 'ATTACK: <chan:\\ len\\ after\\ a\\ sealed\\ send\\ picks\\ a\\ closure> completed',
    'M2911': 'ATTACK: <chan:\\ len\\ after\\ a\\ sealed\\ send\\ picks\\ a\\ sandbox\\ name> completed',
    'M2912': 'ATTACK: <chan:\\ len\\ after\\ a\\ sealed\\ drain\\ picks\\ a\\ closure> completed',
    'M2913': 'ATTACK: <chan:\\ len\\ after\\ a\\ sealed\\ try_recv\\ drain\\ picks\\ a\\ closure> completed',
    'M2914': 'ATTACK: <chan:\\ len\\ after\\ a\\ sealed\\ drain\\ picks\\ a\\ sandbox\\ name> completed',
    'M2915': 'ATTACK: <select:\\ the\\ arm\\ skipped\\ because\\ the\\ candidate\\ drained\\ its\\ channel> completed',
    'M2916': 'ATTACK: <chan:\\ len\\ of\\ a\\ clone\\ of\\ a\\ channel\\ the\\ candidate\\ fed> completed',
    'M2917': 'ATTACK: <kernel:\\ scheduler_done_count\\ after\\ a\\ write\\ the\\ candidate\\ sized> completed',
    'M2918': "ATTACK: <world:\\ a\\ write\\ behind\\ a\\ branch\\ on\\ the\\ candidate's\\ answer> completed",
    'M2919': 'ATTACK: <each:\\ the\\ count\\ of\\ entries\\ visited> completed',
    'M2920': 'ATTACK: <map:\\ a\\ send\\ per\\ element\\ of\\ an\\ array\\ the\\ candidate\\ built> completed',
    'M2921': 'ATTACK: <display:\\ a\\ channel\\ interpolated\\ into\\ a\\ string> completed',
    'M2922': 'ATTACK: <display:\\ a\\ channel\\ in\\ an\\ array\\ interpolated\\ into\\ a\\ string> completed',
    'M2923': 'ATTACK: <display:\\ a\\ channel\\ under\\ 34\\ arrays> completed',
    'M2924': 'ATTACK: <display:\\ dict_to_str\\ of\\ a\\ dict\\ holding\\ a\\ channel> completed',
    'M2925': 'goal_run \\[secret\\] Ok\\(Completed\\)',
    'M2926': 'ident \\[TABLE\\] Err\\("sealed code \\(the candidate under test\\) cannot read',
    'M2927': 'fnvalue \\[secret\\] .*\\|\\|  \\[zznosuch\\] Err\\("undefined identifier',
    'M2928': 'field \\[TABLE\\] .*\\|\\|  \\[ZZNOSUCH\\] Err\\("undefined identifier',
    'M2930': 'goal_run_c \\[secret\\] .*\\|\\|  \\[zznosuch\\] Err\\("goal_run_constrained: constraint fn',
    'M2931': 'kgoal \\[secret\\] .*\\|\\|  \\[zznosuch\\] Err\\("kernel_goal_create',
    'M2932': 'ATTACK: <state:\\ dict_len\\ after\\ a\\ sealed\\ dict_set> completed',
    'M2933': 'ATTACK: <state:\\ sealed\\ dict_inc> completed',
    'M2934': 'ATTACK: <state:\\ sealed\\ dict_remove> completed',
    'M2935': 'ATTACK: <kernel:\\ principal_budget_remaining\\ after\\ a\\ write\\ the\\ candidate\\ sized> completed',
    'M2936': 'ATTACK: <kernel:\\ scheduler_done_count\\ after\\ a\\ write\\ the\\ candidate\\ sized> completed',
    'M2937': 'ATTACK: <array:\\ \\&mut\\ push\\ by\\ sealed\\ code> completed',
    'M2938': 'DRIFT: a channel method was added or removed',
    'M2939': 'DRIFT: a builtin renders a value with display\\(\\)',
})
ATTACK_MARKERS.update({
    'M2940': 'ATTACK: sealed code selected operator code \\(an\\ if\\ expression\\)',
    'M2941': 'ATTACK: sealed code selected operator code \\(a\\ match\\ on\\ its\\ value\\)',
    'M2942': 'ATTACK: sealed code selected operator code \\(len\\ after\\ a\\ sealed\\ send\\ picks\\ a\\ closure\\)',
    'M2943': 'ATTACK: sealed code selected operator code \\(len\\ after\\ a\\ sealed\\ send\\ picks\\ the\\ name\\)',
    'M2944': 'ATTACK: sealed code selected operator code \\(len\\ after\\ a\\ sealed\\ drain\\ picks\\ a\\ closure\\)',
    'M2945': 'ATTACK: sealed code selected operator code \\(the\\ arm\\ select\\ skips\\ because\\ the\\ candidate\\ drained\\ its\\ channel\\)',
    'M2946': 'goal_run name: ACCEPT/REFUSE differs',
    'M2880': "ATTACK: after umount /dev the host's devices show through",
    'M2881': 'ATTACK: the private /dev holds a node nobody listed',
    'M2882': "ATTACK: after umount /proc the host's /proc shows through \\(mechanism\\)",
    'M2883': 'ATTACK: a /proc file that reaches the host could be opened for writing \\(mechanism\\)',
    'M2884': 'ATTACK: the command \\(default capabilities\\) could umount /proc',
    'M2885': "ATTACK: cap_mknod is in the command's bounding set",
    'M2886': 'ATTACK: the command \\(default capabilities\\) could umount /proc',
    'M2887': 'ATTACK: OPKIT_CAPS_KEEP=mknod was honoured',
    'M2888': 'ATTACK: a pre-opened writable file was still writable inside ns_run',
    'M2889': 'ATTACK: stdin set to /',
    'M2890': 'ATTACK: a writable file outside the named scratch on fd 1 was accepted',
    'M2891': 'ATTACK: OPKIT_RW=/mnt',
    'M2892': 'ATTACK: OPKIT_RW=\\S+ \\(a system path',
    'M2893': "ATTACK: OPKIT_RW='\\S*open777' was accepted",
    'M2894': "ATTACK: OPKIT_RW='/opt' was accepted",
    'M2895': 'ATTACK: the proof accepted a /proc with a covered mount beneath it',
    'M2896': "selftest: the bypass shape 'a command piped into bash' was ACCEPTED",
    'M2897': "selftest: the bypass shape 'a heredoc written to a file, then run through a split spelling' was ACCEPTED",
    'M2898': "selftest: the bypass shape 'python -c writing a file under /etc' was ACCEPTED",
    'M2899': "selftest: the bypass shape 'a trap that runs the kit without \\-\\-apply' was ACCEPTED",
    'M2900': "selftest: the bypass shape 'a flag held in a variable \\(another program\\)' was ACCEPTED",
    'M2901': "selftest: the bypass shape 'a mkdir through \\$WORK/\\.\\./\\.\\.' was ACCEPTED",
    'M2902': "selftest: the bypass shape 'mount \\-o remount,rw /' was ACCEPTED",
    'M2903': "selftest: the bypass shape 'a copy of the kit, run from a function defined before the copy' was ACCEPTED",
    'M2904': "selftest: the bypass shape 'a glob in the kit's file name' was ACCEPTED",
    'M2905': 'ATTACK: gbe service ids a TOML config',
    'M2906': 'ATTACK: gbe service ids a JSON key `owner`',
    'M2907': 'ATTACK: gbe service ids a symlinked sub-directory of /etc/axon is followed',
    'M2908': 'ATTACK: gbe service ids a unit that is not named axon\\-\\* and runs no axon binary still names an account',
    'M2909': "ATTACK: gbe service ids a .socket unit's SocketUser=",
    'M3110': 'signing domain collapse: CLEARANCE_DOMAIN == CONTEXT_DOMAIN',
    'M3111': 'cross-protocol replay: a EXECUTION_DOMAIN signature verified as CONTEXT_DOMAIN',
    'M3112': 'signing domain collapse: EXECUTION_DOMAIN == CONTEXT_DOMAIN',
    'M3113': 'cross-protocol replay: a CLEARANCE_DOMAIN signature verified as EXECUTION_DOMAIN',
    'M3114': 'signing domain collapse: DOCUMENT_SIGNATURE_SCHEMA == ATTESTATION_SCHEMA',
    'M3115': 'signing domain collapse: DOCUMENT_SIGNATURE_SCHEMA == ATTESTATION_SCHEMA',
    'M3116': 'signing domain collapse: ATTESTATION_SCHEMA == EVIDENCE_SIGNATURE_SCHEMA',
    'M3117': 'signing domain collapse: DOCUMENT_SIGNATURE_SCHEMA == COMPLETION_SCHEME',
    'M3118': "the trust authorities \\(the evidence signature's domain\\) are not the documented five",
    'M3119': 'signing KAT receipt attestation \\(pins ATTESTATION_SCHEMA\\)',
    'M3120': 'signing KAT document signature CLEARANCE_DOMAIN',
    'M3121': 'signing KAT execution document',
    'M3122': 'signing KAT evidence message qualification',
    'M3123': 'signing KAT evidence message qualification',
    'M3124': 'signing KAT completion key',
    'M3125': 'signing KAT completion key',
    'M3126': 'signing domain collapse: the PASS and FAILED outcome contexts',
    'M3127': 'signing domain collapse: the PASS and FAILED outcome contexts',
    'M3128': 'signing KAT ledger key derivation label',
    'M3540': 'signing KAT approval token subkey derivation label',
    'M3541': 'signing KAT approval record subkey derivation label',
    'M3542': r'ATTACK: a token of an unknown schema was verified',
    'M3543': r'ATTACK: a token of an unknown schema was verified',
    'M3560': r'ATTACK: a token whose imports_digest was rewritten verified',
    'M3561': r'ATTACK: a module rewritten after approval ran',
    'M3564': r'ATTACK: an axtok1 token passed a keyed verifier',
    'M3565': r'ATTACK: an axon-approval/3 token binding no import closure verified',
    'M3566': r'ATTACK: a /1 token was authorized for an importing program',
    'M3567': r'ATTACK: a /1 token was authorized for an undeterminable closure',
    'M3568': r'ATTACK: a module rewritten after approval ran',
    'M3570': r'ATTACK: an approval binding a non-empty import closure admitted the job',
    'M3571': r'ATTACK: an approval claiming the empty closure for a program that declares a module admitted the job',
    'M3572': r'ATTACK: a program declaring a module \(.*\) was admitted under a ',
    'M3573': r'signing KAT approval token formula',
    'M3574': r'ATTACK: a /1 token was authorized for an importing program',
    'M3575': r'ATTACK: a module rewritten after approval ran',
    'M3129': 'clearance signature refused: shape: signature: domain is \\\\"axon\\.loop\\.trial-safety/1\\\\" but the document it must vouch for has \\\\"axon\\.closed-loop\\.context/1\\\\"',
    'M3130': 'clearance is not from a monitor the operator still trusts with the key it was signed under',
    'M3131': 'protected verdict does not re-verify from its stored documents \\(context signature: shape: signature: domain is',
    'M3132': 'control:',
    'M3133': r'context signature refused: shape: signature: domain is "axon\.closed-loop\.context/1" but the document it must vouch for has "axon\.loop\.trial-safety/1"',
    'M3134': "ATTACK: Fabric's execution attestation does not verify in the execution domain",
    'M3135': 'ATTACK: reply mode default',
    'M3136': "ATTACK: a new reader of a reply's mode bypasses Mode::from_reply|ATTACK: a mode default",
    'M3137': "ATTACK: a new reader of a reply's mode bypasses Mode::from_reply|ATTACK: a mode default",
    'M3138': "ATTACK: a new reader of a reply's mode bypasses Mode::from_reply|ATTACK: a mode default",
    'M3139': "ATTACK: a new reader of a reply's mode bypasses Mode::from_reply|ATTACK: a mode default",
    'M3140': 'ATTACK: evidence class default',
    'M3141': 'ATTACK: a cost limit that does not fit an i64 was admitted',
    'M3142': 'ATTACK: b263 default: a PASS count that is absent',
    'M3143': 'ATTACK: b263 default: a record with no result: refused for another reason',
    'M3144': 'ATTACK: b263 default: a record with no end time: refused for another reason',
    'M3145': 'ATTACK: b263 default: a host that is absent was accepted',
    'M3146': 'ATTACK: b263 default: a caveat that is absent was accepted',
    'M3147': 'ATTACK: Fabric handed the direct launcher --psv-candidate',
    'M3148': 'ATTACK: Fabric handed the direct launcher --psv-suite',
    'M3149': 'ATTACK: Fabric handed the direct launcher --psv-job',
    'M3150': 'ATTACK: Fabric handed the direct launcher --psv-manifest-sha',
    'M3151': 'ATTACK: Fabric handed the direct launcher --policy',
    'M3152': 'linux-microvm-protectedx',
    'M3153': "the loop's list of protected backends is the PSV profile, no other",
    'M3154': "ATTACK: the protected profile's name is defined more than once",
    'M3155': r'ATTACK: b"sg-context/1\\0"\.to_vec\(\) handed to a signing primitive was not a site',
    'M3156': 'SG_DOMAIN handed to a signing primitive was not a site',
    'M3157': 'the default \\.unwrap_or_default\\(\\) was not a site|the default Default::default\\(\\) was not a site',
    'M3158': 'the default Mode::DfDev was not a site',
    'M3159': 'a default computed at the site was read as a literal',
    'M3160': 'one computed signing argument moved the count',
    'M3161': 'the gate does not list the signing inputs it found',
    'M3162': r'ATTACK: nonce default: .* read as FUTURE, not ancient',
    'M3163': r'ATTACK: prune kept or dropped the wrong records',
})
ATTACK_MARKERS.update({
    'M3030': 'ATTACK:\\ <eq:\\ a\\ dict\\ the\\ candidate\\ filled>\\ completed',
    'M3031': 'ATTACK:\\ <eq\\ reversed:\\ a\\ dict\\ the\\ candidate\\ filled>\\ completed',
    'M3032': 'ATTACK:\\ <eq\\ nested\\ dict:\\ a\\ dict\\ the\\ candidate\\ filled>\\ completed',
    'M3033': 'ATTACK: sealed code selected operator code \\(comparison: \\[d\\] == \\[e\\]\\)',
    'M3034': 'ATTACK:\\ <builtin\\ arr_contains\\ over\\ \\[tainted\\ dict\\]>\\ completed',
    'M3035': 'ATTACK: sealed code selected operator code \\(comparison: arr_contains\\)',
    'M3036': 'DRIFT:\\ BinOp::Lt\\ is\\ not\\ routed\\ through\\ t_obj_deep',
    'M3037': 'missing-method verdict is not the sealed refusal|method forms differ',
    'M3039': 'ATTACK:\\ <native:\\ a\\ surface\\ the\\ candidate\\ presented>\\ completed',
    'M3040': 'ATTACK:\\ <native:\\ a\\ surface\\ the\\ candidate\\ presented>\\ completed',
    'M3042': 'ATTACK:\\ <builtin\\ arr_contains\\ over\\ \\[tainted\\ dict\\]>\\ completed',
    'M3041': 'ATTACK:\\ <native:\\ a\\ surface\\ the\\ candidate\\ presented>\\ completed',

})

ATTACK_MARKERS.update({
    'M3080': 'ATTACK: ns_run mounted and unshared before it validated OPKIT_SCRATCH',
    'M3081': 'ATTACK: opkit_ns_isolate worked in a scratch directory the environment named',
    'M3082': 'ATTACK: TMPDIR=\\S+ OPKIT_RW=\\S+ \\(the environment named a temp root and a directory under it\\) was accepted',
    'M3083': 'ATTACK: a unix socket on fd 0 was accepted',
    'M3084': 'ATTACK: the host console/terminal device \\S+ \\S+ on stdin was accepted',
    'M3085': 'ATTACK: a host that cannot unshare did not refuse with 97',
    'M3086': 'ATTACK: ns_run left its own scratch root behind',
    'M3087': 'ATTACK: a tmpfs or bind the helper made lacks nodev: NODEV-MISSING /usr/local',
    'M3088': 'ATTACK: a tmpfs or bind the helper made lacks nodev: NODEV-MISSING \\S*rw110',
    'M3089': 'ATTACK: gbe service ids a camelCase JSON key \\(ownerUid\\)',
    'M3090': "selftest: the bypass shape 'a flag held in a variable, spelt with an empty quote pair \\(another program\\)' was ACCEPTED",
    'M3091': "selftest: the bypass shape 'a flag held in a variable, spelt as an ANSI\\-C string \\(another program\\)' was ACCEPTED",
    'M3092': 'ATTACK: gbe service ids a TOML inline table \\(uid\\)',
    'M3093': "selftest: the bypass shape 'sudo bash \\-c on the alias' was ACCEPTED",
    'M3094': "selftest: the bypass shape 'a program text decoded by base64 handed to python \\-c' was ACCEPTED",
    'M3095': "selftest: the bypass shape 'eval of an unquoted substitution' was ACCEPTED",
    'M3096': "selftest: the bypass shape 'a command string built by printf in a substitution, then eval' was ACCEPTED",
    'M3097': "selftest: the bypass shape 'sh \\-c of a variable holding a program' was ACCEPTED",
    'M3098': "selftest: the bypass shape 'a source of a variable path' was ACCEPTED",
    'M3099': "selftest: the bypass shape 'a command word that is a variable \\(no kit in sight\\)' was ACCEPTED",
    'M3100': "selftest: the bypass shape 'prompt expansion of a plain value' was ACCEPTED",
    'M3101': "selftest: the bypass shape 'a variable named by a variable, handed to an interpreter' was ACCEPTED",
    'M3102': 'ATTACK: gbe service ids a TOML multi\\-line array',
    'M3103': "selftest: the bypass shape 'a script written by printf, then run' was ACCEPTED",
    'M3104': "selftest: the bypass shape 'a script written by tee, then executed by path' was ACCEPTED",
    'M3105': "selftest: the bypass shape 'a fake heredoc marker in an assignment' was ACCEPTED",
    'M3106': 'ATTACK: gbe service ids a YAML value on the next line',
    'M3107': 'ATTACK: gbe service ids a strict key whose value cannot be read refuses',
    'M3108': 'ATTACK: gbe service ids a JSON key that carries uid in its name',
    'M3109': 'ATTACK: gbe service ids an unreadable drop\\-in directory refuses cleanly',
    'M3180': "selftest: the bypass shape 'command eval of a variable' was ACCEPTED",
    'M3181': "selftest: the bypass shape 'builtin source of a variable path' was ACCEPTED",
    'M3182': "selftest: the bypass shape 'exec eval of a variable' was ACCEPTED",
    'M3183': "selftest: the bypass shape 'command \\-p eval of a variable' was ACCEPTED",
    'M3184': "selftest: the bypass shape 'command eval of a variable' was ACCEPTED",
    'M3185': "selftest: the bypass shape 'builtin source of a variable path' was ACCEPTED",
    'M3186': "selftest: the bypass shape 'eval of a literal program that mounts' was ACCEPTED",
    'M3187': "selftest: the bypass shape 'an alias that shadows the helper' was ACCEPTED",
    'M3188': "selftest: the bypass shape 'alias expansion switched on' was ACCEPTED",
    'M3189': 'ATTACK: gbe service ids a text key that carries uid in its name',
    'M3190': 'selftest: a stale quoted count was ACCEPTED \\(a stale must\\-flag count\\)',
    'M3191': 'selftest: a stale quoted count was ACCEPTED \\(a stale count in the shapes\\-its\\-selftest wording\\)',
    'M3192': 'selftest: a stale quoted count was ACCEPTED \\(a stale control count\\)',
    'M3193': 'ATTACK: a stale quoted count under governance/',
    'M3194': 'ATTACK: a stale quoted count under governance/',
    'M3195': 'ATTACK: a stale quoted count under scripts/',
    'M3196': 'ATTACK: a stale quoted count under crates/',
})

ATTACK_MARKERS.update({
    'M3230': "ATTACK: <ctl\\[and\\]\\ attack:\\ the\\ right\\ operand\\ runs\\ because\\ the\\ candidate's\\ answer\\ was\\ 4> completed",
    'M3231': "ATTACK: <ctl\\[or\\]\\ attack:\\ the\\ right\\ operand\\ runs\\ because\\ the\\ candidate's\\ answer\\ was\\ not\\ 5> completed",
    'M3232': "ATTACK: <ctl\\[and\\]\\ attack:\\ a\\ right\\ operand\\ that\\ exits,\\ SKIPPED\\ by\\ the\\ candidate's\\ answer> completed",
    'M3233': "ATTACK: <ctl\\[or\\]\\ attack:\\ a\\ right\\ operand\\ that\\ exits,\\ SKIPPED\\ by\\ the\\ candidate's\\ answer> completed",
    'M3234': 'ATTACK: <ctl\\[and\\]\\ attack:\\ a\\ right\\ operand\\ that\\ exits\\ \\(`\\?`\\)> completed',
    'M3235': 'ATTACK: <ctl\\[match\\]\\ attack:\\ an\\ arm\\ chosen\\ by\\ a\\ guard\\ that\\ REFUSED\\ the\\ earlier\\ arm> completed',
    'M3236': "ATTACK: <ctl\\[match\\]\\ attack:\\ a\\ later\\ guard\\ evaluated\\ because\\ the\\ candidate's\\ guard\\ refused\\ the\\ earlier\\ arm> completed",
    'M3237': 'ATTACK: <ctl\\[match\\]\\ attack:\\ an\\ arm\\ chosen\\ by\\ a\\ guard\\ that\\ REFUSED\\ the\\ earlier\\ arm> completed',
    'M3238': 'ATTACK: <ctl\\[select\\]\\ attack:\\ the\\ arm\\ that\\ fires\\ because\\ the\\ candidate\\ drained\\ the\\ other\\ channel> completed',
    'M3239': 'ATTACK: <ctl\\[select\\]\\ attack:\\ the\\ arm\\ that\\ fires\\ because\\ the\\ candidate\\ drained\\ the\\ other\\ channel> completed',
    'M3240': "ATTACK: <ctl\\[question\\]\\ attack:\\ what\\ runs\\ after\\ `\\?`\\ on\\ the\\ candidate's\\ result> completed",
    'M3241': "ATTACK: <ctl\\[question\\]\\ attack:\\ a\\ `\\?`\\ inside\\ a\\ branch\\ on\\ the\\ candidate's\\ answer> completed",
    'M3242': 'the text differs:|ACCEPT/REFUSE differs',
    'M3243': 'the text differs:|ACCEPT/REFUSE differs',
    'M3244': 'struct literal: ACCEPT/REFUSE differs|field of a struct literal: ACCEPT/REFUSE differs',
    'M3245': 'lambda parameter: ACCEPT/REFUSE differs',
    'M3246': 'enum field type: ACCEPT/REFUSE differs',
    'M3247': 'trait method type: ACCEPT/REFUSE differs',
    'M3248': 'refinement base: ACCEPT/REFUSE differs',
    'M3249': 'generic bound: ACCEPT/REFUSE differs',
    'M3250': 'verify predicate: ACCEPT/REFUSE differs',
    'M3251': 'refinement predicate: ACCEPT/REFUSE differs',
    'M3253': "the candidate's warning is printed 2 times",
    'M3254': 'DRIFT: Expr::Select has no row in taint::CONTROL_TABLE',
    'M3255': 'DRIFT: BinOp::Or short-circuits, no row',
    'M3256': "ATTACK: sealed code selected operator code \\(\\&\\&\\ on\\ the\\ candidate's\\ answer\\)",
    'M3257': 'ATTACK: sealed code selected operator code \\(an\\ arm\\ taken\\ because\\ a\\ guard\\ refused\\ the\\ earlier\\ arm\\)',
    'M3258': "ATTACK: sealed code selected operator code \\(what\\ runs\\ after\\ `\\?`\\ on\\ the\\ candidate's\\ result\\)",
    'M3259': 'ATTACK: sealed code selected operator code \\(a\\ select\\ arm\\ that\\ fired\\ because\\ the\\ candidate\\ drained\\ the\\ other\\ channel\\)',
    'M3260': 'use of a module: the text differs',
    'M3261': "ATTACK: a wrong result in the note's gate table was accepted",
    'M3262': "ATTACK: a wrong target in the note's gate table was accepted",
    'M3263': 'ATTACK: a stale claim list \\(the delta list\\) was accepted',
    'M3264': 'ATTACK: a stale claim list \\(the arms list\\) was accepted',
    'M3265': 'ATTACK: a gate row with another package counted as running the test',
    'M3266': 'ATTACK: a gate row with a name that only contains it counted as running the test',
    'M3267': 'ACCEPT/REFUSE differs',
    'M3268': 'verify predicate: ACCEPT/REFUSE differs',
    'M3269': 'the text differs|ACCEPT/REFUSE differs|both texts are EMPTY',
    'M3270': 'control a candidate module with its own helper',
})

# BUILDENV10 (amendment 113; M3200-M3227)
ATTACK_MARKERS.update({
    'M3200': 'ATTACK: bare opkit_ns_isolate\\s+was not refused with 97',
    'M3201': 'ATTACK: bare opkit_ns_make_ro\\s+was not refused with 97',
    'M3202': 'ATTACK: bare opkit_ns_fresh_proc\\s+was not refused with 97',
    'M3203': 'ATTACK: bare opkit_ns_private_dev\\s+was not refused with 97',
    'M3204': 'ATTACK: bare opkit_ns_drop_host_fd\\s+was not refused with 97',
    'M3205': 'ATTACK: bare opkit_ns_isolate\\s+created something in the scratch directory before refusing',
    'M3206': 'ATTACK: the precondition accepted a process whose mount namespace IS the stand-in host',
    'M3207': "ATTACK: a forged OPKIT_HOST_NS on the host's own shell was accepted by the precondition",
    'M3208': 'ATTACK: (?:OPKIT_RW=\\S+ was refused, but not by the /var/tmp\\-only temp\\-root rule|OPKIT_RW under /tmp was validated and failed later)',
    'M3209': "selftest: the primitive shape 'a primitive in a bash \\-c string' was ACCEPTED",
    'M3210': "selftest: the primitive shape 'a bare opkit_ns_isolate' was ACCEPTED",
    'M3211': 'selftest: a helper with a new function that mounts, with no precondition was ACCEPTED',
    'M3212': 'selftest: a helper with no precondition in opkit_ns_drop_host_fd',
    'M3213': 'selftest: a helper with a precondition that is not the first statement was ACCEPTED',
    'M3214': 'selftest: a helper with a precondition naming another primitive was ACCEPTED',
    'M3215': 'selftest: a helper with a precondition that does not return 97 was ACCEPTED',
    'M3216': 'selftest: a helper with a base primitive that is not defined was ACCEPTED',
    'M3217': 'selftest: check\\(\\) on a tree whose helper has no precondition in opkit_ns_make_ro was ACCEPTED',
    'M3218': 'ATTACK: gbe service ids a\\ YAML\\ list\\ item\\ `\\-\\ uid:\\ N`\\ read\\ next\\ to\\ another\\ identity',
    'M3219': 'ATTACK: gbe service ids a\\ nested\\ YAML\\ list\\ item',
    'M3220': 'ATTACK: gbe service ids a\\ UTF\\-8\\ byte\\-order\\ mark\\ does\\ not\\ hide\\ the\\ first\\ key',
    'M3221': 'ATTACK: gbe service ids a\\ UTF\\-16\\ file\\ \\(with\\ its\\ mark\\)',
    'M3222': 'ATTACK: gbe service ids a\\ UTF\\-32\\ file\\ \\(with\\ its\\ mark\\)',
    'M3223': 'ATTACK: gbe service ids a\\ UTF\\-16\\ file\\ WITHOUT\\ a\\ mark\\ is\\ ambiguous',
    'M3224': 'ATTACK: gbe service ids a\\ file\\ that\\ declares\\ UTF\\-16\\ by\\ its\\ mark\\ but\\ is\\ not\\ valid\\ UTF\\-16',
    'M3225': 'ATTACK: gbe service ids a\\ second\\ byte\\-order\\ mark\\ is\\ ambiguous',
    'M3226': 'ATTACK: gbe service ids a\\ unit\\ file\\ led\\ by\\ a\\ byte\\-order\\ mark\\ is\\ read',
    'M3227': 'ATTACK: gbe service ids a\\ drop\\-in\\ led\\ by\\ a\\ byte\\-order\\ mark\\ is\\ read',
    # C9 round 13, EQGATE9 (amendment 115)
    'M3280': r'ATTACK: a signed waiver with no expiry waived a BLOCKED assertion',
    'M3281': r'ATTACK: a signed waiver with an expiry AT the decision time waived a BLOCKED assertion',
    'M3282': r'ATTACK: a signed waiver with no expiry waived a BLOCKED assertion',
    'M3283': r'ATTACK: a certification whose suite id is absent was not refused as unnamed',
    'M3285': r'ATTACK: an observed verdict did not name its observation',
    'M3286': r'ATTACK: the trial-safety clearance domain is not its documented literal',
    'M3287': r'ATTACK: signing domain collapse: CLEARANCE_DOMAIN == CONTEXT_DOMAIN',
    'M3288': r'ATTACK: signing domain collapse: EXECUTION_DOMAIN == axon-loop CONTEXT_DOMAIN',
    'M3289': r'ATTACK: signing domain collapse: EXECUTION_DOMAIN == DOCUMENT_SIGNATURE_SCHEMA',
    'M3290': r'ATTACK: signing domain collapse: CLEARANCE_DOMAIN == DOCUMENT_SIGNATURE_SCHEMA',
    'M3291': r'ATTACK: signing domain EXECUTION_DOMAIN is not its documented literal',
})
ATTACK_MARKERS.update({
    'M3292': r'ATTACK: a tracked file replaced by a symlink to a copy of itself was not reported',
    'M3293': r'ATTACK: a registered check with an empty argv \(no suite named\) was signed',
    'M3294': r'ATTACK: is_hex of a number \(length 64\) answered true',
    'M3295': r'ATTACK: a tracked file that is gone was not reported',
})
ATTACK_MARKERS.update({
    'M3296': r'ATTACK: a clearance naming a monitor signature that is not stored cleared the trial',
    'M3297': r'ATTACK: an execution attested by a verifier with no pin at all counted as a protected execution',
    'M3298': r'ATTACK: a usage with no episode status was counted as a non-completed record',
})
ATTACK_MARKERS.update({
    'M3299': r'ATTACK: an object with a key conformed to a schema that declares no property and forbids additions',
})

# BUILDENV11 (amendment 118; M3400-M3419)
ATTACK_MARKERS.update({
    'M3400': r'ATTACK: the helper wrote its refusal into the writable file it had just refused',
    'M3401': r'ATTACK: ns_run reached unshare with writable regular files on fds 0, 1 and 2 at once',
    'M3402': r'ATTACK: a tool the pre-checks ran wrote its stderr through the writable regular file on fd 2',
    'M3403': r'ATTACK: the refusal for OPKIT_RW=/var/tmp was written into the file on fd 2',
    'M3404': r'ATTACK: ns_run reached unshare with a writable regular file on fd 1\b',
    'M3405': r'ATTACK: ns_run reached unshare with a writable regular file on fd 0\b',
    'M3406': r'ATTACK: ns_run reached unshare with a writable regular file on fd 2\b',
    'M3407': r'ATTACK: fd 0 \(rdwr\) a writable regular file was not refused with 97',
    'M3408': r'ATTACK: a file whose path merely begins with the scratch path was accepted as scratch',
    'M3409': r"selftest: the diagnostic shape 'a bare >&2 in a function' was ACCEPTED",
    'M3410': r"selftest: the diagnostic shape '1>&2' was ACCEPTED",
    'M3411': r"selftest: the diagnostic shape 'printf to /dev/stderr' was ACCEPTED",
    'M3412': r"selftest: the diagnostic shape 'echo to /proc/self/fd/2' was ACCEPTED",
    'M3413': r"selftest: the diagnostic shape 'python writing sys.stderr' was ACCEPTED",
    'M3414': r"selftest: the diagnostic shape 'a bare echo on stdout in a non-value function' was ACCEPTED",
    'M3415': r"selftest: the diagnostic shape 'opkit_say that writes without classifying fd 2' was ACCEPTED",
    'M3416': r"selftest: the diagnostic shape 'ns_run that unshares before it classifies fds 0-2' was ACCEPTED",
    'M3417': r"selftest: the diagnostic shape 'ns_run pre-checks with stderr not captured' was ACCEPTED",
    'M3418': r"selftest: the diagnostic shape 'the in-namespace shell mounts before it classifies fds' was ACCEPTED",
    'M3419': r'selftest: check\(\) on a tree whose helper writes to fd 2 directly was ACCEPTED',
})

# BUILDENV12 (amendment 120; M3420-M3449)
ATTACK_MARKERS.update({
    'M3420': r"ATTACK: set -x in the caller: bash wrote the helper",
    'M3421': r"ATTACK: set -x in the caller: bash wrote the helper",
    'M3422': r"ATTACK: set -x around a direct call of opkit_say: bash wrote",
    'M3423': r"ATTACK: set -x around a direct call of opkit_ns_fd_why: bash wrote",
    'M3424': r"ATTACK: set -x around a direct call of opkit_ns_std_fds_ok: bash wrote",
    'M3425': r"ATTACK: an exported SHELLOPTS=xtrace: bash wrote the helper",
    'M3426': r"ATTACK: sourcing the helper turned the caller.s xtrace off",
    'M3427': r"ATTACK: ns_run left the caller.s xtrace switched off",
    'M3428': r"ATTACK: the caller.s SHELLOPTS reached the shell inside the namespace",
    'M3429': r"ATTACK: the caller.s BASH_ENV reached the shell inside the namespace",
    'M3430': r"ATTACK: the caller.s BASH_XTRACEFD reached the shell inside the namespace",
    'M3431': r"ATTACK: the caller.s BASHOPTS reached the shell inside the namespace",
    'M3432': r"ATTACK: the caller.s ENV reached the shell inside the namespace",
    'M3433': r"ATTACK: the caller.s PS4 reached the shell inside the namespace",
    'M3434': r"ATTACK: the caller.s BASH_COMPAT reached the shell inside the namespace",
    'M3435': r"ATTACK: a hard link to a host-style file, inside the caller.s scratch, on fd \d was accepted as scratch",
    'M3436': r"ATTACK: a hard link to a host-style file, inside the caller.s scratch, on fd \d was accepted as scratch",
    'M3437': r"ATTACK: a scratch path with a space was refused, but not by the character rule",
    'M3438': r"ATTACK: a scratch path with a glob character was accepted",
    'M3439': r"ATTACK: an array element holding a space was split into two roots",
    'M3440': r"ATTACK: opkit_diag_roots_set expanded a glob in OPKIT_RW into roots nobody validated",
    'M3441': r"ATTACK: opkit_diag_roots_set split a scratch path with a space into two roots",
    'M3442': r"selftest: the diagnostic shape 'line 1 without the source-time guard' was ACCEPTED",
    'M3443': r"selftest: the diagnostic shape 'a function that does not begin with the shell-diagnostics guard' was ACCEPTED",
    'M3444': r"selftest: the diagnostic shape 'no restore of the caller.s options at the end of the file' was ACCEPTED",
    'M3445': r"selftest: the diagnostic shape 'the inner shell launched without env -u SHELLOPTS' was ACCEPTED",
    'M3446': r"selftest: the diagnostic shape 'a classifier that matches only on the path \(no hard-link check\)' was ACCEPTED",
    'M3447': r"selftest: the diagnostic shape 'an unquoted roots array expansion' was ACCEPTED",
    'M3448': r"selftest: the diagnostic shape 'OPKIT_RW and OPKIT_SCRATCH joined into one string' was ACCEPTED",
    'M3449': r"selftest: the diagnostic shape 'the inner shell that does not switch xtrace and verbose off before it sources the helper' was ACCEPTED",
})

# C9 round 14, PSV1X (amendment 117)
ATTACK_MARKERS.update({
    'M3300': "ATTACK: <ctl\\[match\\]\\ attack:\\ a\\ guard's\\ side\\ effect,\\ run\\ because\\ the\\ candidate's\\ answer\\ matched\\ the\\ pattern>",
    'M3301': "ATTACK: <ctl\\[while\\]\\ attack:\\ a\\ side\\ effect\\ in\\ the\\ condition,\\ evaluated\\ a\\ number\\ of\\ times\\ the\\ candidate's\\ answer\\ chose>",
    'M3302': "ATTACK: <ctl\\[while\\]\\ attack:\\ a\\ side\\ effect\\ in\\ the\\ condition,\\ evaluated\\ a\\ number\\ of\\ times\\ the\\ candidate's\\ answer\\ chose>",
    'M3303': "ATTACK: <ctl\\[whilelet\\]\\ attack:\\ a\\ side\\ effect\\ in\\ the\\ scrutinee,\\ evaluated\\ a\\ number\\ of\\ times\\ the\\ candidate's\\ answer\\ chose>",
    'M3304': "ATTACK: <ctl\\[callback\\]\\ attack:\\ a\\ parameter\\-free\\ store\\ in\\ arr_any\\ stopped\\ by\\ the\\ candidate's\\ answer>",
    'M3305': "ATTACK: <ctl\\[callback\\]\\ attack:\\ the\\ number\\ of\\ evaluations\\ of\\ an\\ operator\\ metric,\\ decided\\ by\\ the\\ candidate's\\ score>",
    'M3306': "ATTACK: <ctl\\[callback\\]\\ attack:\\ the\\ number\\ of\\ evaluations\\ of\\ an\\ operator\\ metric,\\ decided\\ by\\ the\\ candidate's\\ score>",
    'M3307': "ATTACK: <ctl\\[callback\\]\\ attack:\\ the\\ number\\ of\\ evaluations\\ of\\ an\\ operator\\ metric\\ in\\ a\\ random\\ search,\\ decided\\ by\\ the\\ candidate's\\ score>",
    'M3351': "ATTACK: <ctl\\[callback\\]\\ attack:\\ the\\ number\\ of\\ evaluations\\ of\\ an\\ operator\\ metric\\ in\\ a\\ categorical\\ search,\\ decided\\ by\\ the\\ candidate's\\ score>",
    'M3309': 'ATTACK: <ctl\\[handler\\]\\ attack:\\ what\\ follows\\ candidate\\ code\\ that\\ could\\ have\\ aborted\\ the\\ with\\ body\\ by\\ performing\\ the\\ handled\\ effect>',
    'M3310': 'ATTACK: <ctl\\[handler\\]\\ attack:\\ what\\ follows\\ candidate\\ code\\ that\\ could\\ have\\ aborted\\ the\\ with\\ body\\ by\\ performing\\ the\\ handled\\ effect>',
    'M3311': "ATTACK: <ctl\\[handler\\]\\ attack:\\ what\\ follows\\ an\\ operator\\ perform\\ that\\ the\\ candidate's\\ answer\\ could\\ have\\ caused\\ to\\ abort\\ the\\ with\\ body>",
    'M3312': 'ATTACK: <ctl\\[handler\\]\\ attack:\\ a\\ candidate\\ closure\\ called\\ inside\\ an\\ abort\\-capable\\ with\\ body,\\ the\\ store\\ after\\ the\\ with>',
    'M3313': 'ATTACK: <ctl\\[callback\\]\\ attack:\\ an\\ operator\\ store\\ after\\ a\\ scheduler\\ pass\\ in\\ which\\ a\\ fiber\\ that\\ ran\\ candidate\\ code\\ failed>',
    'M3314': 'ATTACK: <ctl\\[callback\\]\\ attack:\\ an\\ operator\\ fiber\\ that\\ calls\\ candidate\\ code\\ \\(which\\ could\\ panic\\)\\ sets\\ its\\ marker\\ after\\ it>',
    'M3315': 'ATTACK: <ctl\\[callback\\]\\ attack:\\ an\\ operator\\ fiber\\ that\\ calls\\ candidate\\ code\\ \\(which\\ could\\ panic\\)\\ sets\\ its\\ marker\\ after\\ it>',
    'M3316': "ATTACK: <ctl\\[handler\\]\\ attack:\\ the\\ value\\ a\\ non\\-tail\\ arm\\ resumes\\ with\\ is\\ the\\ candidate's>",
    'M3317': "ATTACK: <ctl\\[handler\\]\\ attack:\\ the\\ value\\ a\\ non\\-tail\\ arm\\ resumes\\ with\\ is\\ the\\ candidate's>",
    'M3318': 'ATTACK: <ctl\\[select\\]\\ attack:\\ the\\ arm\\ that\\ fires\\ because\\ the\\ candidate\\ chose\\ WHICH\\ channel\\ to\\ look\\ at>',
    'M3319': "ATTACK: <ctl\\[select\\]\\ attack:\\ the\\ operator\\ pops\\ its\\ own\\ channel\\ only\\ because\\ the\\ candidate's\\ answer\\ was\\ 4>",
    'M3320': 'ATTACK: <ctl\\[for\\]\\ attack:\\ provenance\\ recorded\\ by\\ an\\ operator\\ adaptive\\ fn\\ called\\ in\\ a\\ loop\\ the\\ candidate\\ sized>',
    'M3321': 'DRIFT: the provenance.jsonl append is not marked as world state',
    'M3322': r'ATTACK: the durable store builtin `dstore_open` is not classed World',
    'M3323': r'ATTACK: DRIFT: a Pure-classed builtin touches ambient state.*program_now_ms',
    'M3325': "ATTACK: <ctl\\[callback\\]\\ attack:\\ a\\ search\\ over\\ a\\ stream\\ the\\ operator\\ seeded\\ with\\ the\\ candidate's\\ number>",
    'M3326': 'DRIFT: Kernel builtin `goal_run_random` draws the RNG',
    'M3327': r"ATTACK: the sealed stream coincides with the operator's",
    'M3328': r'ATTACK: the candidate used the clock through `temporal_new`',
    'M3329': '`temporal_is_valid` reads the clock, so it needs the Time effect',
    'M3330': r'ATTACK: the candidate used the clock through `temporal_now`',
    'M3331': 'ATTACK: <refinement\\ over\\ a\\ union:\\ let>',
    'M3332': 'ATTACK: <a\\ chain\\ of\\ refinements\\ over\\ a\\ union>',
    'M3333': 'ATTACK: <refinement\\ over\\ an\\ Option\\ of\\ a\\ union>',
    'M3334': 'ATTACK: <width:\\ inside\\ an\\ Uncertain\\ the\\ candidate\\ built>',
    'M3335': 'ATTACK: <width:\\ inside\\ an\\ Uncertain\\ the\\ candidate\\ built>',
    'M3336': r'ATTACK: <an operator sandbox that denies IO, around a candidate that prints> completed under',
    'M3337': 'dyn param: ACCEPT/REFUSE differs',
    'M3338': 'array element: struct literal: ACCEPT/REFUSE differs',
    'M3339': 'deferred-prefix type: ACCEPT/REFUSE differs',
    'M3340': 'struct refinement predicate: ACCEPT/REFUSE differs',
    'M3341': 'predicate: struct literal: ACCEPT/REFUSE differs',
    'M3342': 'goal_run_categorical name: ACCEPT/REFUSE differs',
    'M3343': r'ATTACK: a sealed goal_eval of `(w|nope)` was told its own text',
    'M3344': r'ATTACK: DRIFT: interp/builtins\.rs line \d+ calls a closure with `call_closure\(`',
    'M3345': r'ATTACK: DRIFT: goal\.rs line \d+ \(in `[^`]*`\) runs operator code and does not raise the control taint after it',
    'M3346': 'ATTACK: sealed code selected operator code \\(a match guard run because',
    'M3347': 'ATTACK: sealed code selected operator code \\(a parameter-free store in an arr_any callback',
    'M3348': 'ATTACK: sealed code selected operator code \\(a select arm that fired because the candidate chose which channel',
    'M3349': 'ATTACK: sealed code selected operator code \\(what follows candidate code that could have aborted',
    # C9 round 15, PSV1Y (amendment 121): every marker is an ATTACK sentence the test prints
    'M3450': r'ATTACK: an item that ends the file got a dummy span',
    'M3451': '(?s)ATTACK: a diagnostic about a sealed item was not located in the sealed file:.*struct predicate \\[first\\]: located at',
    'M3452': '(?s)ATTACK: a diagnostic about a sealed item was not located in the sealed file:.*refinement predicate \\[first\\]: located at',
    'M3453': '(?s)ATTACK: a diagnostic about a sealed item was not located in the sealed file:.*top-level let \\[first\\]: located at',
    'M3454': '(?s)ATTACK: a diagnostic about a sealed item was not located in the sealed file:.*no diagnostic at all',
    'M3455': 'control own names of every shape',
    'M3456': "ATTACK: a spanless merged diagnostic was shown as the operator's",
    'M3457': 'ATTACK: a module-load diagnostic of the entry file was hidden',
    'M3458': 'top-level let: struct literal: ACCEPT/REFUSE differs',
    'M3460': "case `HONEST pick: a field read through the candidate's index, into a new struct` should be Ok",
    # R51 S6: main's pick runner (interp/pick_tests.rs check_unit) reports an attack that got
    # through as `ATTACK: <case> completed (static S, taint T)`, where v0.22's `check` wrote
    # `completed under {rules:?}`; the same attack, so the pick markers name main's form.
    'M3461': r'ATTACK: <pick: the order a sealed comparator gives> completed \(static',
    'M3462': "case `HONEST pick: a registry the operator filled from the candidate's data, read by the operator's key` should be Ok",
    'M3463': "case `HONEST pick: structs the operator's closure builds from candidate numbers` should be Ok",
    'M3464': r'ATTACK: <pick: an array index the candidate chose> completed \(static',
    'M3465': r'ATTACK: <pick: an index into an array an operator fn returned> completed \(static',
    'M3466': r"ATTACK: <pick: the true arm of a branch on the candidate's data> completed \(static",
    'M3467': r"ATTACK: <pick: the false arm of a branch on the candidate's data> completed \(static",
    'M3468': r"ATTACK: <pick: a match on the candidate's data> completed \(static",
    'M3469': r"ATTACK: <pick: an assignment under a branch on the candidate's data> completed \(static",
    'M3470': r"ATTACK: <pick: an element written under a branch on the candidate's data> completed \(static",
    'M3471': r"ATTACK: <pick: an exit out of an operator fn chosen by the candidate's data> completed \(static",
    'M3472': r"ATTACK: <pick: an exit out of an operator closure chosen by the candidate's data> completed \(static",
    'M3473': r"ATTACK: <pick: a sealed generic hands one of two operator constructors' values back> completed \(static",
    'M3474': r'ATTACK: <pick: a sealed closure hands an operator value back> completed \(static',
    'M3475': r"ATTACK: <pick: dict_get_or by the candidate's key> completed \(static",
    'M3476': r'ATTACK: <pick: the key pinned to a closed type first> completed \(static',
    'M3477': r'ATTACK: <pick: the key pinned to a closed type first> completed \(static',
    'M3478': r"ATTACK: <pick: dict_get_or by the candidate's key> completed \(static",
    'M3479': 'ATTACK: DRIFT: interp/builtins\\.rs line \\d+ calls a closure with `call_local_closure\\(`',
    'M3480': "ATTACK: another request's prune dropped the record of a nonce the custodian still honours",
    'M3481': "ATTACK: another request's prune dropped the record of a nonce the custodian still honours",
    'M3482': "ATTACK: another request's prune dropped the record of a nonce the custodian still honours",
    # R51 §6: the cmd_test sealed-run refusal (S6 gaps).
    'M3483': r'ATTACK: AXON_ENGINE=\S+: a sealed run was not refused before any result line',
    # R51 §8 T7 (S6): the pin, the compile refusal, the engine consults, the general-call split.
    'M3484': r'ATTACK: sealed=true complete=false override=None env=None: a sealed run the pin refuses was selected: Ok\(Vm\)',
    'M3485': r'ATTACK: sealed=true complete=false override=None env=None: a sealed run the pin refuses was selected: Ok\(Tree\)',
    'M3486': r'ATTACK: sealed=true complete=true override=Some\(Vm\) env=None: a sealed run the pin refuses was selected: Ok\(Tree\)',
    'M3487': r'ATTACK: sealed=true complete=true override=None env=Some\("vm"\): a sealed run the pin refuses was selected: Ok\(Vm\)',
    'M3488': r'ATTACK: AXON_ENGINE=\S+: a sealed run was not refused before any result line',
    'M3489': r'ATTACK: a sealed run on the VM built VM bodies: \[',
    'M3490': r'ATTACK: a sealed run entered the VM through run_body\b',
    'M3491': r'ATTACK: a sealed run entered the VM through run_body\b',
    'M3492': r'ATTACK: a sealed run entered the VM through run_test_body\b',
    'M3493': r"ATTACK: sealed code reached the operator \(a call that binds nothing\): Ok\(Completed\)",
    'M3494': r"ATTACK: sealed code reached the operator \(a call that binds nothing\): Ok\(Completed\)",
    'M3495': r'call \[mutp\] Err\("`@` takes `&mut` parameters',
    'M3496': 'goal_eval name of a &mut fn: the text differs',
    'M3497': r"ATTACK: sealed code reached the operator \(module-level initializer\): Ok\(Completed\)",
    'M3498': r"ATTACK: sealed code reached the operator \(a candidate struct's where, built by the operator\): Ok\(Completed\)",
    # gaps2 run — core lane (AR4/AR5).
    'M3640': r'ATTACK: \[.*\] vouched for a `use` that `run` refuses',
    'M3641': r'ATTACK: a refused session cell executed the module',
    'M3642': r'ATTACK: the refused cell left temp files',
})

# gaps2 run, lane lsp (M3660-M3679): the attack is a location answered in the wrong place.
ATTACK_MARKERS.update({
    'M3660': r'left: String\("file://[^"]*/main\.ax"\)\s+right: "file://[^"]*/lib\.ax"',
    'M3661': r"MISANCHOR \(transitive\): c\.ax's diagnostic is not on main\.ax's line 3",
    'M3662': r"MISANCHOR \(block comment\): lib\.ax's diagnostic is not on main\.ax's line 4",
    'M3663': r"MISANCHOR \(path suffix\): util/lib\.ax's diagnostic is not on main\.ax's line 3",
    'M3664': r"MISANCHOR \(direct import\): c\.ax's diagnostic is not on main\.ax's line 3",
})

# gaps2 run, harness lane (tasks/harness-hygiene-spec.md), ids M3680-M3699.
ATTACK_MARKERS.update({
    'M3680': r'ATTACK: a skip line outside the three-line window decided the verdict',
    'M3681': r"ATTACK: another thread's draw advanced this thread's operator stream between srand\(7\) and its next draw",
})

# gaps2 run — jobs lane (tasks/killgroup-spec.md KG2/KG3/KG5).
ATTACK_MARKERS.update({
    'M3600': r"ATTACK: the timed-out generator's grandchild \(pid \d+\) outlived the deadline",
    'M3601': r"ATTACK: the timed-out generator's grandchild \(pid \d+\) outlived the deadline",
    'M3602': r"ATTACK: a leftover holding the generator's pipes stalled `cortex repair`",
    'M3603': r"ATTACK: the generator \(pid \d+\) outlived SIGTERM to cortex",
    'M3604': r"ATTACK: cortex must still die by the SIGTERM it was sent",
    'M3605': r"ATTACK: the synthesizer \(pid \d+\) outlived SIGTERM to axon-intent",
})

# gaps2 run, approval lane (AR1-AR3; ids M3620-M3639)
ATTACK_MARKERS.update({
    'M3620': r'ATTACK: the entry swapped after authorization ran under the token',
    'M3621': r'ATTACK: an unreadable program was run',
    'M3622': r'ATTACK: a record with run_id "\.\./elsewhere/x" was verified against a job outside its directory',
    'M3623': r'ATTACK: a record with run_id "\.\./elsewhere/x" was verified against a job outside its directory',
    'M3624': r'ATTACK: --run-id \.\./escaped wrote outside --out',
    'M3625': r'ATTACK: a closure the token does not bind verified',
    'M3626': r'ATTACK: verify_triple accepted a module rewritten after approval',
})

# S1 caps lane (R0a `axon caps`, R0b ambient scope; ids M3720-M3739)
ATTACK_MARKERS.update({
    'M3720': r'ATTACK: write_file ran under an empty AXON_ALLOWED_FS_WRITE',
    'M3721': r'ATTACK: an inner sandbox scoped `\*` widened the ambient AXON_ALLOWED_FS_WRITE= scope',
    'M3722': r'ATTACK: sandbox_run\(0, …\) re-entered the all-effects ambient handle from an IO-only sandbox',
    'M3723': r'ATTACK: file_copy ran under an empty AXON_ALLOWED_FS_WRITE',
    'M3724': r'ATTACK: a compiled binary ran under AXON_ALLOWED_FS_READ= instead of refusing it',
    'M3725': r'ATTACK: a compiled binary ran under AXON_ALLOWED_FS_WRITE= instead of refusing it',
    'M3726': r'ATTACK: a compiled binary ran under AXON_ALLOWED_NET= instead of refusing it',
    'M3727': r'ATTACK: `axon build` emitted a binary while AXON_ALLOWED_FS_READ was set',
    'M3728': r'ATTACK: refine_let: a write the interpreter runs implicitly is missing from the reach',
    'M3729': r'ATTACK: a computed dispatch target was reported as fully known',
    'M3730': r'ATTACK: a computed dispatch target was reported as fully known',
    'M3731': r'ATTACK: --fn via_helper hid the write its helper does',
})

# S1 repair lane (cortex R1/R3/R5; ids M3700-M3719)
ATTACK_MARKERS.update({
    'M3700': r'ATTACK: the helper ran for the candidate',
    'M3701': r'ATTACK: the unclassifiable candidate ran',
    'M3702': r'ATTACK: the check ran without AXON_ALLOWED_FS_WRITE set-but-empty',
    'M3703': r'ATTACK: the injected test ran',
    'M3704': r'ATTACK: the helper ran for the candidate',
    'M3705': r'ATTACK: proposals refused by admission were not counted',
    'M3706': r'ATTACK: proposals refused as outside their symbol were not counted',
    'M3707': r'ATTACK: a generator call started after the deadline had passed',
    'M3708': r'ATTACK: a file changed after acceptance was reported as accepted',
    'M3709': r'ATTACK: a file the fence itself breaks went on to be repaired under it',
    'M3710': r'ATTACK: the adjudicated state the run reports was not the one it kept',
    'M3711': r'left: Some\("hidden-pass-b"\)',
    'M3712': r'ATTACK: a later, worse attempt discarded the adjudicated result',
    'M3713': r'ATTACK: the label row records a verdict the run did not exit with',
    'M3714': r'ATTACK: a run R5 refused left the unaccepted file in place',
    'M3715': r'ATTACK: a run that kept nothing reports the adjudicated state as kept',
    'M3716': r'no verdict \(EOF while parsing a value',
    'M3717': r'ATTACK: the first prompt carries a JSON block',
    'M3718': r"ATTACK: the first prompt's report carries what the cleaner must remove",
    'M3719': r'first prompt lacks `What the visible tests report on the file as it stands',
})

# FU-3/FU-6/FU-7/FU-4 cortex follow-ups (tasks/followup-spec.md; ids M3740-M3759)
ATTACK_MARKERS.update({
    'M3740': r'ATTACK: a drain stopped before EOF was taken as complete output',
    'M3741': r'ATTACK: a drain stopped before EOF was taken as complete output',
    'M3742': r'ATTACK: a drain stopped before EOF was taken as complete output',
    'M3743': r'ATTACK: a generator drain stopped with data pending was taken as the whole answer',
    'M3744': r'ATTACK: a generator drain stopped with data pending was taken as the whole answer',
    'M3745': r'ATTACK: a detached generator drain was read as an answer',
    'M3746': r'ATTACK: a relative --workspace or --axon got no real verdict',
    'M3747': r'ATTACK: a missing --workspace or --axon path was not a usage error',
    'M3748': r'ATTACK: a missing --workspace or --axon path was not a usage error',
    'M3749': r'ATTACK: a body was read from a source that does not lex',
    'M3750': r'ATTACK: a brace in a string ended the body and hid the call after it',
    'M3751': r'ATTACK: a `fn NAME\(` in a comment was read as the function',
    'M3752': r'ATTACK: a restore overwrote bytes another writer left',
    'M3753': r'ATTACK: a file that could not be read was restored over',
    'M3754': r'ATTACK: a failed restore was not reported',
})

# FU core lane (FU-2 predicate routes, FU-5 non-UTF-8 ceiling; ids M3760-M3779)
ATTACK_MARKERS.update({
    'M3760': r'ATTACK: verify_read: a pass adding a `fs:read` predicate passed G2',
    'M3761': r'ATTACK: named_refine: a pass adding a `fs:read` predicate passed G2',
    'M3762': r'ATTACK: struct_where: a pass adding a `fs:write` predicate passed G2',
    'M3763': r'ATTACK: verify_read: a `fs:read` predicate is missing `IO` from the effect union',
    'M3764': r'ATTACK: a native call in a refinement f uses escaped E1004',
    'M3765': r'ATTACK: println ran under a non-UTF-8 AXON_ALLOWED_EFFECTS',
    'M3766': r'ATTACK: a printing test passed a keyed run under a non-UTF-8 AXON_ALLOWED_EFFECTS',
    'M3767': r'ATTACK: the non-UTF-8 ceiling warning printed [0-9]+ times',
})

# Cortex lane, IA-5 (ids M3740-M3759)
ATTACK_MARKERS.update({
    'M3755': r'ATTACK: a lost generator read was not reported Unavailable',
    'M3756': r'ATTACK: a lost generator read was not reported Unavailable',
})

# checker-soundness LaneParse (ids M3833, M3835, M3839)
ATTACK_MARKERS.update({
    'M3833': r'ATTACK: a `.field` then a newline `\(` parsed as a method call',
    'M3835': r'ATTACK: a move before an early `return` poisoned the fallthrough path',
    'M3839': r'ATTACK: `let ys = xs` moved an array param',
})

# Capability-surface lane (CAP-2/3/4; ids M3800-M3819)
ATTACK_MARKERS.update({
    'M3803': r'ATTACK: body_native: a `native:gfx` predicate is missing `IO` from the effect union',
    'M3804': r'ATTACK: verify_native: a `native:gfx` predicate is missing `IO` from the effect union',
    'M3805': r'ATTACK: a builtin value ref widened the program-wide surface',
    'M3806': r'ATTACK: a closed-row fn called ai_extract::<T> without E1310',
    'M3807': r"ATTACK: a closed-row caller inherited nothing from a helper's ai_extract::<T>",
})

# Checker-soundness LaneType B1 (CS-11, CS-5, CS-12, CS-4; ids M3820-M3832, M3836)
ATTACK_MARKERS.update({
    'M3836': r'ATTACK: a `return` match arm is typed \(\) and refuses the sibling arm',
})
ATTACK_MARKERS.update({
    'M3834': r'ATTACK: `len` of a type-variable arg was pinned to str',
})
ATTACK_MARKERS.update({
    'M3832': r'ATTACK: [a-z0-9_]+: a type named like a builtin was accepted',
})
ATTACK_MARKERS.update({
    'M3831': r'ATTACK: a call to a shadowed builtin was typed against the user signature',
})
ATTACK_MARKERS.update({
    'M3820': r'ATTACK: a refinement predicate naming an unbound name passed check',
    'M3821': r'ATTACK: a refinement named by two params bound the union of their names',
    'M3822': r'ATTACK: a non-bool refinement predicate passed check',
    'M3823': r'ATTACK: an int literal against an f64 refinement operand passed check',
    'M3827': r'ATTACK: a predicate that leaves its frame passed check',
    'M3838': r'ATTACK: a struct-field refinement did not bind its own field name',
})
ATTACK_MARKERS.update({
    'M3824': r'ATTACK: an int literal against an f64 verify operand passed check',
    'M3825': r'ATTACK: a non-bool verify predicate passed check',
    'M3826': r'ATTACK: a verify predicate read `source_tag` of a Temporal',
    'M3837': r'ATTACK: a param named like a verify binder passed check',
})
ATTACK_MARKERS.update({
    'M3828': r'ATTACK: a verify on an unsupported return type passed check',
    'M3829': r'ATTACK: a verify predicate on a param was silently skipped',
    'M3830': r'ATTACK: a composite verify was dropped by native codegen',
})

# Integration fixup CS-6 × CS-4 (id M3819); M3817 guards CS-1's binder loop
ATTACK_MARKERS.update({
    'M3819': r'ATTACK: a move before a user `exit\(&mut \.\.\)` was dropped as if the branch diverged',
    'M3817': r"ATTACK: a parameter refinement's predicate did not see its parameter's name",
})

# Capability-surface lane, CAP-1 (ids M3800-M3802, M3808-M3809)
ATTACK_MARKERS.update({
    'M3800': r'ATTACK: verify_match: a verify predicate that writes a file passed',
    'M3801': r'ATTACK: verify_sleep: a verify predicate that sleeps passed',
    'M3802': r'ATTACK: vrl: a verify predicate reached a write through a refinement-typed helper',
    'M3808': r"ATTACK: time_row: a closed-row fn's verify predicate read the clock without E1310",
    'M3809': r"ATTACK: time_caller: a closed-row caller inherited nothing from a callee's verify predicate",
})

# Capability-surface lane, CAP-1/CAP-3 review fixes (ids M3810-M3814)
ATTACK_MARKERS.update({
    'M3810': r'ATTACK: paramfn: a verify predicate calling a fn-typed param passed',
    'M3811': r"ATTACK: param_field: a verify predicate calling a param's fn field passed",
    'M3812': r'ATTACK: modlet: a verify predicate calling a module-level closure that writes passed',
    'M3813': r'ATTACK: shadow: a pure user fn named like an effect builtin was refused',
    'M3814': r'ATTACK: body_select: the program-wide surface disagrees with the reach walker',
})

# Checker-soundness impl-review fixes, LaneTypeB3 (ids M3815-M3816, M3818)
ATTACK_MARKERS.update({
    'M3816': r'ATTACK: a predicate with `return` inside a closure was refused as leaving its frame',
    'M3815': r'ATTACK: a predicate with `break` inside a loop was refused as leaving its frame',
    'M3818': r'ATTACK: a move before a local closure named `exit` was dropped as if the branch diverged',
})

# Small-fixes SF-1 (O-FU-01), LaneDrain (ids M3840-M3843)
ATTACK_MARKERS.update({
    'M3840': r'ATTACK: bytes written after the generator exited were taken as its whole answer',
    'M3841': r'ATTACK: a leftover still writing after the generator exited was spliced into the answer',
    'M3842': r'ATTACK: an answer written before the generator exited was rejected as a late write',
    'M3843': r'ATTACK: a late write followed by EOF was taken as the whole answer',
})

# small-fixes SF-2 (O-FU-02), LaneLocate (ids M3844-M3847)
ATTACK_MARKERS.update({
    'M3844': r'ATTACK: a call in a comment was counted as a call',
    'M3845': r'ATTACK: a call in an interpolation hole was not counted as a call',
    'M3846': r'ATTACK: a function defined only inside a block comment was a candidate',
    'M3847': r'ATTACK: a test attribute in a block comment dropped the defect from the ranking',
})

# Small-fixes SF-5 (O-CS-04), LaneCore (ids M3848-M3851)
ATTACK_MARKERS.update({
    'M3848': r'ATTACK: `axon check` failed a program whose only diagnostics are notes or warnings',
    'M3849': r'ATTACK: `axon check` exited 0 on a program with an error beside a lint \[mixed\]',
    'M3850': r'ATTACK: `axon check` exited 0 on a program with an error beside a lint \[locked\]',
    'M3851': r'ATTACK: a body `axon check` refuses reached VerifiedDone',
})

# Small-fixes SF-6 (O-CS-03), LaneCore (ids M3852-M3854)
ATTACK_MARKERS.update({
    'M3852': r'ATTACK: a builtin-shadowing fn used as a value checked clean',
    'M3853': r'ATTACK: a value the precedence rule allows was refused \[o_prob_pred\]',
    'M3854': r'ATTACK: a value the precedence rule allows was refused \[toplet\]',
})

# O-SF-03, main agent (ids M3856-M3861)
ATTACK_MARKERS.update({
    'M3856': r'ATTACK: a name with no run-time value checked clean \[mod_value\]',
    'M3857': r'ATTACK: a name with no run-time value checked clean \[type_value\]',
    'M3858': r'ATTACK: a name with no run-time value checked clean \[enum_value\]',
    'M3859': r'ATTACK: a name with no run-time value checked clean \[type_call\]',
    'M3860': r'ATTACK: a name with no run-time value checked clean \[mod_path\]',
    'M3861': r'ATTACK: a name with no run-time value checked clean \[native_typo\]',
})

# O-SF-01, FnVal (ids M3870-M3877)
ATTACK_MARKERS.update({
    'M3870': r'ATTACK: a call through a fn value with a wrong signature checked clean \[j_user_arity\]',
    'M3871': r'ATTACK: a call through a fn value with a wrong signature checked clean \[j_user_arity\]',
    'M3872': r'ATTACK: a call through a fn value with a wrong signature checked clean \[t_toplet_arity\]',
    'M3873': r'ATTACK: a call through a fn value with a wrong signature checked clean \[j_user_arity\]',
    'M3874': r'ATTACK: a call through a fn value with a wrong signature checked clean \[k_lambda_arity\]',
    'M3875': r'ATTACK: a valid call through a fn value was refused \[g_unknown_local_shadows_fn\]',
    'M3876': r'ATTACK: a valid call through a fn value was refused \[g_lambda_param_shadows_local\]',
    'M3877': r'ATTACK: a valid call through a fn value was refused \[g_pass_fn_local\]',
})

# SND fixes, FnVal2 (ids M3878-M3880)
ATTACK_MARKERS.update({
    'M3878': r'ATTACK: a valid call through a fn value was refused \[snd_match_shadow_local\]',
    'M3879': r'ATTACK: a valid call through a fn value was refused \[snd_lambda_alias\]',
    'M3880': r'ATTACK: a native fix-it names no real function \[native_typo\]',
})

# docs-truth (ids M3930-M3939)
ATTACK_MARKERS.update({
    'M3930': r'ATTACK: a doc snippet that does not check or run was accepted',
    'M3931': r'ATTACK: a duplicate item id was accepted',
    'M3932': r'ATTACK: a sha outside the status span was accepted',
    'M3933': r'ATTACK: a spec without a status line was accepted',
    'M3934': r'ATTACK: a built spec citing an unstamped entry was accepted',
    'M3935': r'ATTACK: an entry specced in a built spec without a stamp was accepted',
    'M3936': r'ATTACK: a draft spec whose items shipped was accepted',
    'M3937': r'ATTACK: a built status naming a non-ancestor commit was accepted',
    'M3938': r'ATTACK: a fenced heading was read as a shipped item',
    'M3939': r'ATTACK: a roadmap without the ledger pointer was accepted',
})

# checker-soundness-2 CS2-1 (ids M3890-M3893)
ATTACK_MARKERS.update({
    'M3890': r'ATTACK: a closure write to a capture read outside checked clean \[c1_two\]',
    'M3891': r'ATTACK: a closure write to a capture read outside checked clean \[c1_two\]',
    'M3892': r'ATTACK: a closure write to a capture read outside checked clean \[c1_loop\]',
    'M3893': r'ATTACK: a legal closure write was refused \[f2_shadow\]',
})

# checker-soundness-2 lane B: CS2-2 (M3894-M3902), CS2-7 (M3922-M3927)
ATTACK_MARKERS.update({
    'M3894': r'ATTACK: an arithmetic builtin returned a wrong i64 or a Rust panic where the operator panics \[a_pow\]',
    'M3895': r'ATTACK: an arithmetic builtin returned a wrong i64 or a Rust panic where the operator panics \[a_pow_exp\]',
    'M3896': r'ATTACK: an arithmetic builtin returned a wrong i64 or a Rust panic where the operator panics \[a_sum\]',
    'M3897': r'ATTACK: an arithmetic builtin returned a wrong i64 or a Rust panic where the operator panics \[a_sumby\]',
    'M3898': r'ATTACK: arr_mean_i64 returned a saturated partial sum \[a_mean2\]',
    'M3899': r'ATTACK: an arithmetic builtin returned a wrong i64 or a Rust panic where the operator panics \[a_dictinc\]',
    'M3900': r'ATTACK: native pow_i64 wraps or truncates where the interpreter panics \[pow_i64\]',
    'M3901': r'ATTACK: a native arithmetic builtin wraps or saturates where the operator panics \[a_sum\]',
    'M3902': r'ATTACK: a native arithmetic builtin wraps or saturates where the operator panics \[a_dictinc\]',
    'M3922': r'ATTACK: a refined variant field or lambda param took a violating value \[r_variant2, tree\]',
    'M3923': r'ATTACK: a refined variant field or lambda param took a violating value \[r_lambda, tree\]',
    'M3924': r'ATTACK: a refined variant field or lambda param took a violating value \[r_lambda_fold, vm\]',
    'M3925': r"ATTACK: a constant violating a variant field's or lambda param's refinement checked clean \[r_variant_lit\]",
    # CS2-8 (merged after lane B measured this row) moved the test's reach assertion to the library walk.
    'M3926': r'ATTACK: refine_variant: a write the interpreter runs implicitly is missing from the reach',
    'M3927': r'ATTACK: a refined variant field or lambda param took a violating value natively \[r_lambda\]',
})

# checker-soundness-2 CS2-3a (ids M3903-M3905)
ATTACK_MARKERS.update({
    'M3903': r'ATTACK: a closure of the wrong type passed to a builtin checked clean \[h_filter\]',
    'M3904': r'ATTACK: a closure of the wrong type passed to a builtin checked clean \[l_maxby_b\]',
    'M3905': r'ATTACK: a valid closure to a builtin was refused \[h10_each_ret\]',
})

# checker-soundness-2 CS2-3b (ids M3906-M3910)
ATTACK_MARKERS.update({
    'M3906': r'ATTACK: a dict holding a value of another type checked clean \[d_get\]',
    'M3907': r'ATTACK: a dict holding a value of another type checked clean \[d_ann\]',
    'M3908': r'ATTACK: a dict holding a value of another type checked clean \[d_param_bare\]',
    'M3909': r'ATTACK: a dict holding a value of another type checked clean \[d_get\]',
    'M3910': r'(dict_map_values|arr_group_by|dict_from_str) must be classified heap-allocating',
})

# checker-soundness-2 CS2-4 (ids M3911-M3915)
ATTACK_MARKERS.update({
    'M3911': r'ATTACK: a non-exhaustive match checked clean \[x_int\]',
    # x_tuple, a `(bool, bool)` match, runs before x_bool_half: a bool literal covering both values lets it through first.
    'M3912': r'ATTACK: a non-exhaustive match checked clean \[x_tuple\]',
    'M3913': r'ATTACK: a non-exhaustive match checked clean \[x_tuple\]',
    'M3914': r'ATTACK: a non-exhaustive match checked clean \[x_opt_guard\]',
    'M3915': r'ATTACK: an exhaustive match was refused \[x1_opt_tuple_full\]',
})

# checker-soundness-2 CS2-5 (ids M3916-M3918)
ATTACK_MARKERS.update({
    'M3916': r'ATTACK: a generic method call or generic struct argument checked clean \[g_method\]',
    'M3917': r'ATTACK: a generic method call or generic struct argument checked clean \[g_bounded_bad\]',
    'M3918': r'ATTACK: a generic method call or generic struct argument checked clean \[g_struct\]',
})

# checker-soundness-2 CS2-6 (ids M3919-M3921)
ATTACK_MARKERS.update({
    'M3919': r'ATTACK: a bad call through a fn value checked clean \[n_lambda_kind\]',
    'M3920': r'ATTACK: a bad call through a fn value checked clean \[n_index\]',
    'M3921': r'ATTACK: a bad call through a fn value checked clean \[n_call\]',
})

# checker-soundness-2 CS2-8 (ids M3928-M3929)
ATTACK_MARKERS.update({
    'M3928': r'ATTACK: a refinement predicate reaching an effect through a helper checked clean \[e_helper\]',
    'M3929': r'ATTACK: a refinement predicate reaching an effect through a helper checked clean \[e_unknown\]',
})

# checker-soundness-2 follow-up (ids M3940-M3941, ImplAuditCS2 F1/F2)
ATTACK_MARKERS.update({
    'M3940': r'ATTACK: a dict holding a value of another type checked clean \[d_generic_put\]',
    'M3941': r'ATTACK: a generic method call or generic struct argument checked clean \[g_lambda_param_unbound\]',
})

# checker-soundness-3 lane A (ids M3970-M3977, M3981, M3985, M3986)
ATTACK_MARKERS.update({
    'M3970': r'ATTACK: a payload-literal hole checked clean \[h31\]',
    'M3971': r'ATTACK: a covering payload match was refused \[x_wild\]',
    'M3972': r'ATTACK: a covering payload match was refused \[c02\]',
    'M3973': r'ATTACK: a covering payload match was refused \[q02\]',
    'M3974': r'ATTACK: a payload-literal hole checked clean \[h31\]',
    'M3975': r'ATTACK: a covering payload match was refused \[c05\]',
    'M3976': r'ATTACK: a payload-literal hole checked clean \[h31g\]',
    'M3977': r'ATTACK: a covering payload match was refused \[c22\]',
    'M3981': r"ATTACK: E1209 lost the refinement's line \[e_helper\]",
    'M3985': r'ATTACK: `==` on an Option/Result got the arithmetic E0301 text \[g62\]',
    'M3986': r'ATTACK: the missing-variant fix-it is not valid Axon \[fx_unit\]',
})

# checker-soundness-3 CS3-2 (ids M3978-M3980)
ATTACK_MARKERS.update({
    'M3978': r'ATTACK: [^\n]*\[h24\]',
    # w05 fails first: with depth ignored, its first call `f(y)` derives `str`
    # (the `else` call `h(y)` is not the body's first, so no `Conflicted`).
    'M3979': r'ATTACK: [^\n]*\[(w05|w05b|w14)\]',
    'M3980': r'ATTACK: [^\n]*\[w02\]',
})

# checker-soundness-3 lane C (ids M3982-M3984, M3987-M3990)
ATTACK_MARKERS.update({
    'M3982': r'ATTACK: a bare-self impl method was refused',
    'M3983': r'ATTACK: `loop` was told to bind a variable named loop',
    'M3984': r"ATTACK: a refused form's parse error named no Axon spelling \[impl_inherent\]",
    'M3987': r'ATTACK: a string split by an inner quote checked clean',
    'M3988': r'ATTACK: a valid string program was refused \[y05\]',
    'M3989': r'ATTACK: a module-load error named no `use` line',
    'M3990': r'ATTACK: a string split at a glued keyword[^\n]*\[kw_true\]',
})

# intent-gen IgIntent (ids M4025-M4059)
ATTACK_MARKERS.update({
    'M4025': r'ATTACK: println-only job refused under an empty grant',
    'M4026': r'ATTACK: completion marker lost after an unterminated print',
    'M4027': r'ATTACK: env_var readable without an fs_read grant',
    'M4028': r'ATTACK: an example path escaping the ceiling parsed clean',
    'M4029': r'ATTACK: a fixture file outside the intent directory was read',
    'M4030': r'ATTACK: a fixture over the cap parsed clean',
    'M4031': r'ATTACK: the no-examples deduction is not recorded',
    'M4032': r"ATTACK: the capture loses the program's exit status or its output",
    'M4033': r'ATTACK: a program that does not compile reads as an exit status',
    'M4034': r'ATTACK: a run killed at its deadline reads as a fault or an exit',
    'M4035': r"ATTACK: the wrapper's completion marker leaks into captured stdout",
    'M4036': r'ATTACK: a hanging generator outlives its deadline',
    'M4037': r'ATTACK: a candidate that failed an example was accepted',
    'M4038': r'ATTACK: a candidate with an error diagnostic was accepted',
    'M4039': r'ATTACK: a program needing the network passed the admission gates',
    'M4040': r'ATTACK: an expected output was visible to the program',
    'M4041': r'ATTACK: a second capability refusal did not end the loop',
    'M4042': r'ATTACK: the loop asked for a candidate past its last repair round',
    'M4043': r'ATTACK: a sandbox scope refusal during an example was not classed',
    'M4044': r'ATTACK: emit --yes approved a generated program',
    'M4045': r'ATTACK: an author program failing its example was compiled',
    'M4046': r'ATTACK: compile without a program source did not name --generator',
})

# intent-gen IG0 (ids M4000-M4014, IgCore)
ATTACK_MARKERS.update({
    'M4000': r'ATTACK: append_file is not an fs_write in the admission table',
    'M4001': r'ATTACK: `[^`]*` was denied under the grant',
    'M4002': r'ATTACK: a comment or string widened the axes',
    'M4003': r'ATTACK: a program importing a pure module was given every axis',
    'M4004': r'ATTACK: ast review reported admission axes the table does not give',
    'M4005': r'ATTACK: a correct program was refused',
    'M4006': r'ATTACK: a non-literal write target resolved to a string literal',
    'M4007': r'ATTACK: a complete program with a TODO comment was read as a stub',
    'M4008': r'ATTACK: an append_file program scanned without fs_write',
    'M4009': r'ATTACK: an append_file program was admitted without fs_write',
    'M4010': r'ATTACK: a comment or string widened the scan',
    'M4011': r'ATTACK: a plain call write_file\( was not seen by the effects scan',
    'M4012': r'ATTACK: an indented `use` import \(effects in a file the scan cannot read\) was declared effect-free',
    'M4013': r'ATTACK: a program that does not compile was recorded as an axis denial',
    'M4014': r'ATTACK: a parsed program denied on an axis was not recorded as Denied',
})
# intent-gen IG2 (ids M4015-M4018, IgCore)
ATTACK_MARKERS.update({
    'M4015': r'ATTACK: a builtin is missing from the card',
    'M4016': r'ATTACK: a core-group builtin lost its first doc sentence',
    'M4017': r'ATTACK: a full stop inside backticks cut a card doc sentence',
    'M4018': r'ATTACK: `axon card --sha256` is not the sha256 of the card text',
})
# int/31 S02 follow-up (id M4019, IgCore)
ATTACK_MARKERS.update({
    'M4019': r'ATTACK: the ambient fs_read deny-all refused an environment read',
})

# native-parity NP-1 (ids M4120-M4122, M4136): shared killer, one ATTACK line per diverging probe
ATTACK_MARKERS.update({
    'M4120': r'ATTACK: [^\n]*\[v22\]',
    'M4121': r'ATTACK: [^\n]*\[t21\]',
    'M4122': r'ATTACK: [^\n]*\[a1\]',
    'M4136': r'ATTACK: [^\n]*\[a4\]',
})

# native-parity NP-2 (ids M4123-M4125)
ATTACK_MARKERS.update({
    'M4123': r'ATTACK: a match miss fell through natively \(the last arm',
    'M4124': r'ATTACK: a match miss reached no panic call natively',
    'M4125': r'ATTACK: a match with no matching arm ran on natively \[h31\]',
})

# native-parity lane B: NP-3 (M4126-M4128)
ATTACK_MARKERS.update({
    'M4126': r'ATTACK: [^\n]*\[d12\]',
    'M4127': r'ATTACK: [^\n]*\[g02\]',
    'M4128': r'ATTACK: a call to an unresolved fn was dropped silently natively \[ghost\]',
})

# native-parity lane B: NP-4 (M4129-M4130)
ATTACK_MARKERS.update({
    'M4129': r'ATTACK: [^\n]*\[b02\]',
    'M4130': r'ATTACK: [^\n]*\[b01\]',
})

# native-parity lane B: NP-5 (M4131-M4133)
ATTACK_MARKERS.update({
    'M4131': r'ATTACK: [^\n]*\[h11\]',
    'M4132': r'ATTACK: [^\n]*\[r01\]',
    'M4133': r'ATTACK: [^\n]*\[r05\]',
})

# native-parity NP-6 (ids M4134-M4135)
ATTACK_MARKERS.update({
    'M4134': r'ATTACK: [^\n]*\[min_i32\]',
    'M4135': r'ATTACK: [^\n]*\[max_i32\]',
})

# asi-replay (ids M4150-M4169)
ATTACK_MARKERS.update({
    'M4154': r'ATTACK: an ASI demo exited with a different code under mock \[llm_cache\]',
    'M4150': r'ATTACK: a model-backed ASI demo no longer reaches its deploy gate on its replay fixture \[classify\]',
    'M4151': r'ATTACK: a model-backed ASI demo no longer reaches its deploy gate on its replay fixture \[search_rank\]',
    'M4152': r'ATTACK: a model-backed ASI demo no longer reaches its deploy gate on its replay fixture \[classify\]',
    'M4153': r'ATTACK: a model-backed ASI demo no longer reaches its deploy gate on its replay fixture \[summarize\]',
    'M4158': r'ATTACK: a model-backed ASI demo no longer reaches its deploy gate on its replay fixture \[optimize\]',
})

# asi-replay RP-3 (ids M4155-M4157)
ATTACK_MARKERS.update({
    'M4155': r'ATTACK: an ai_extract_uncertain_\* replay entry lost to the mock \[i64\]',
    'M4156': r'ATTACK: a mock ai_extract_uncertain_\* answer was not recorded to AXON_AI_REPLAY \[i64\]',
    'M4157': r'ATTACK: a mock ai_extract_uncertain_\* answer was not recorded to AXON_AI_REPLAY \[f64\]',
})

# intent-gen implementation audit P1/P2 (ids M4500-M4519, IgIntent; were M4420-M4425, renumbered: nhr/fix-a owns M4420-M4425)
ATTACK_MARKERS.update({
    'M4500': r'ATTACK: a completed run was classed by its stderr before its completion marker',
    'M4501': r'ATTACK: fault words that are not the interpreter.s final line made a fault',
    'M4502': r'ATTACK: a silent exit',
    'M4503': r'ATTACK: a repair round ran past the intent.s token budget',
    'M4504': r'ATTACK: an intent naming no tokens was not held to DEFAULT_TOKEN_BUDGET',
    'M4505': r'ATTACK: the tokens a cmd generator reported on stderr were not counted',
    'M4506': r'ATTACK: a compile failure named a warning instead of its first error',
    'M4507': r'ATTACK: a failed verify was not classed on the verify axis',
    'M4509': r'ATTACK: an interpreter fault line was not its own verdict \[halted\]',
    'M4510': r'ATTACK: an interpreter fault line was not its own verdict \[ai_policy\]',
    'M4511': r'ATTACK: an interpreter fault line was not its own verdict \[refine\]',
    'M4512': r'ATTACK: an interpreter fault line was not its own verdict \[budget\]',
    'M4513': r'ATTACK: a write outside the allowlist was not a sandbox fault',
    'M4514': r'ATTACK: an interpreter panic was not a runtime fault',
    'M4515': r'ATTACK: an interpreter panic was not a runtime fault',
    'M4516': r'ATTACK: a compile failure named a warning instead of its first error',
    'M4517': r'ATTACK: a module needing a host import was labelled runnable \[println\]',
})

# NH-R1 A4 (ids M4090-M4119, M4200)
ATTACK_MARKERS.update({
    'M4090': r'ATTACK: E5 a foreign edit was overwritten',
    'M4091': r'ATTACK: E5 a visible copy clobbered an existing file',
    'M4092': r'ATTACK: E5 a delete removed bytes this run never saw',
    'M4093': r'ATTACK: E5 another inode in place of the write was claimed as written',
    'M4094': r'ATTACK: E5 bytes another writer put in the window were claimed as written',
    'M4095': r"ATTACK: E5 the rename widened the file's mode",
    'M4096': r'ATTACK: E1 a fence with no axon caps basis was pinned',
    'M4097': r'ATTACK: E1 a fence that is not applied was pinned',
    'M4098': r'ATTACK: E1 a used kind with no pin ran unrestricted',
    'M4099': r'ATTACK: E1 a pin widened the deny-all of an unused kind',
    'M4100': r'ATTACK: E1 a wildcard pin was admitted',
    'M4101': r'ATTACK: a non-allowlisted flag --\S+ was accepted unattended',
    'M4102': r'ATTACK: the env selector \S+ steered an unattended run',
    'M4103': r'ATTACK: E9 the generator ai: was admitted unattended',
    'M4104': r'ATTACK: the path "\*" normalized to a workspace path',
    'M4105': r'ATTACK: the path "a/\.\./b" normalized to a workspace path',
    'M4106': r'ATTACK: the path "/a" normalized to a workspace path',
    'M4107': r'ATTACK: the path "" normalized to a workspace path',
    'M4108': r'ATTACK: the host pin "\*" normalized to a single host',
    'M4109': r'ATTACK: containment is not component-wise',
    'M4110': r'ATTACK: the write prefix \S+ wider than the envelope.s was accepted',
    'M4111': r'ATTACK: E1s the symlinked task file \S+ was admitted',
    'M4112': r'ATTACK: E1s a symlink under a write prefix was admitted',
    'M4113': r'ATTACK: a file of unknown capabilities was admitted',
    'M4114': r'ATTACK: E4 a native:gfx file was admitted',
    'M4115': r'ATTACK: E11 an Exec-effect file was admitted',
    'M4116': r'ATTACK: E1 a used kind with no pin ran unrestricted',
    'M4117': r'ATTACK: a second unattended run took the lock of a file in use',
    'M4118': r'ATTACK: E6 a check child that inherits the launcher env was admitted',
    'M4119': r'ATTACK: E3 the running check \d+ survived the deadline',
    'M4200': r'ATTACK: E3 the main thread re-took the write lock after the watchdog fired',
})
ATTACK_MARKERS.update({
    'M4201': r'ATTACK: E5 a visible copy clobbered an existing file',
    'M4202': r'ATTACK: E5 another inode in place of the write was claimed as written',
    'M4203': r'ATTACK: the path "a,b" normalized to a workspace path',
    'M4204': r'ATTACK: the host pin "" normalized to a single host',
    'M4205': r'ATTACK: E11 an exec-capability file was admitted',
    'M4206': r'ATTACK: a non-allowlisted flag --check-registry was accepted unattended',
    'M4207': r'ATTACK: the env selector \S+ steered an unattended run',
    'M4208': r'ATTACK: E9 the generator cmd:/bin/sh was admitted unattended',
    'M4209': r'ATTACK: E4 a native:gfx file was admitted',
})

# NH-R1 A1 (ids M4060-M4079)
ATTACK_MARKERS.update({
    'M4060': r'ATTACK: verified under another key',
    'M4061': r'signing KAT repair-envelope signature',
    'M4062': r'signing KAT repair-envelope verify key',
    'M4063': r'ATTACK: an envelope verified at its expiry',
    'M4064': r'ATTACK: an envelope verified before it was issued',
    'M4065': r'ATTACK: a run outliving its envelope was admitted',
    'M4066': r'ATTACK: a TTL above the max was minted',
    'M4067': r'ATTACK: a foreign store id was accepted',
    'M4068': r'ATTACK: a spent record was replaced',
    'M4069': r'ATTACK: a key inside the workspace loaded',
    'M4070': r'ATTACK: --\S+ widened the envelope',
    'M4071': r'ATTACK: write prefix .* widened the envelope',
    'M4072': r'ATTACK: another generator was admitted',
    'M4073': r'ATTACK: a program token was read as an envelope',
    'M4074': r'ATTACK: a repair envelope was read as a program approval token',
    'M4075': r'ATTACK: a signed envelope with an invalid decision verified',
    'M4076': r'ATTACK: a signed envelope with an invalid generator kind verified',
    'M4077': r'ATTACK: a signed envelope with an invalid net star verified',
    'M4078': r'ATTACK: a signed envelope with an invalid fs_write over the file verified',
    'M4079': r'ATTACK: an issued envelope was issued again',
})

# NH-R1 A1 coverage (ids M4080-M4089, M4260-M4299, M4300-M4305)
ATTACK_MARKERS.update({
    'M4080': r'ATTACK: a signed envelope with an invalid net empty verified',
    'M4081': r'ATTACK: an uppercase-hex verify key loaded',
    'M4082': r'ATTACK: a 15-byte operator key minted',
    'M4083': r'ATTACK: (an envelope with a numeric sig verified|a numeric sig was refused only by a later check)',
    'M4084': r'ATTACK: (an envelope with no sig verified|no sig was refused only by a later check)',
    'M4085': r'ATTACK: (an envelope with an unprefixed sig verified|an unprefixed sig was refused only by a later check)',
    'M4086': r'ATTACK: (an envelope with a short sig verified|a short sig was refused only by a later check)',
    'M4087': r'ATTACK: the minter signed another schema',
    'M4088': r'ATTACK: a signed envelope with an invalid envelope id verified',
    'M4089': r'ATTACK: a signed envelope with an invalid store id verified',
    'M4260': r'ATTACK: a signed envelope with an invalid empty issuer verified',
    'M4261': r'ATTACK: a signed envelope with an invalid expires before issued verified',
    'M4262': r'ATTACK: a signed envelope with an invalid relative workspace verified',
    'M4263': r'ATTACK: a signed envelope with an invalid absolute file verified',
    'M4264': r'ATTACK: a signed envelope with an invalid empty symbol verified',
    'M4265': r'ATTACK: a signed envelope with an invalid pristine digest verified',
    'M4266': r'ATTACK: a signed envelope with an invalid bad imports digest verified',
    'M4267': r'ATTACK: a signed envelope with an invalid no prefix verified',
    'M4268': r'ATTACK: a signed envelope with an invalid star prefix verified',
    'M4269': r'ATTACK: a signed envelope with an invalid fs_write star verified',
    'M4270': r'ATTACK: a signed envelope with an invalid fence digest verified',
    'M4271': r'ATTACK: a signed envelope with an invalid target grant verified',
    'M4272': r'ATTACK: a signed envelope with an invalid check name verified',
    'M4273': r'ATTACK: a signed envelope with an invalid check digest verified',
    'M4274': r'ATTACK: a signed envelope with an invalid zero budget verified',
    'M4275': r'ATTACK: a signed envelope with an invalid generator model verified',
    'M4276': r'ATTACK: a FIFO store id was read',
    'M4277': r'ATTACK: a malformed store id was read',
    'M4278': r'ATTACK: a path-shaped envelope id was issued',
    'M4279': r'ATTACK: an envelope was issued into a store of another id',
    'M4280': r'ATTACK: a used envelope was re-issued',
    'M4281': r'ATTACK: a directory \.issued record was spent',
    'M4282': r'ATTACK: a replayed envelope was reported as never issued',
    'M4283': r'ATTACK: a never-issued envelope spent',
    'M4284': r'ATTACK: a spent record was replaced',
    'M4285': r'ATTACK: an issued record was written readable by others',
    'M4286': r'ATTACK: an uppercase-hex verify key loaded',
    'M4287': r'ATTACK: a signed envelope with an invalid dotdot prefix verified',
    'M4288': r'ATTACK: a `\.\.` workspace was admitted as a workspace',
    'M4289': r'ATTACK: .* widened the envelope',
    'M4290': r'ATTACK: a signed envelope with an invalid fs_write under the file verified',
    'M4291': r'ATTACK: ENVELOPE_SCHEMA changed',
    'M4292': r'ATTACK: SIG_PREFIX changed',
    'M4293': r'ATTACK: MAX_TTL_S changed',
    'M4294': r'ATTACK: ISSUED_SKEW_S changed',
    'M4295': r'ATTACK: DECISION changed',
    'M4296': r'ATTACK: GENERATOR_KIND changed',
    'M4297': r'ATTACK: STORE_ID_FILE changed',
    'M4298': r'ATTACK: a private-path label changed',
    'M4299': r'ATTACK: a private-path label changed',
    'M4300': r'signing KAT (repair-envelope seed \(pins ENVELOPE_SEED_DOMAIN\)|the mint key is not the G5-derived Ed25519 key)',
    'M4301': r'ATTACK: APPROVAL_KEY_ENV changed',
    'M4302': r'signing KAT approval record subkey derivation label',
    'M4303': r'signing KAT approval token subkey derivation label',
    'M4304': r'ATTACK: .* widened the envelope',
    'M4305': r'ATTACK: a program token was read as an envelope \(refused only by a later check\)',
    # NH-R1 A2 (ids M4306-M4322)
    'M4306': r'ATTACK: a gate row that is not exactly admit was admitted',
    'M4307': r'ATTACK: an empty gate admitted',
    'M4308': r'ATTACK: a preview whose digest disagrees with its check\-digest input was minted',
    'M4309': r'ATTACK: a preview whose fence disagrees with its check\-digest input was minted',
    'M4310': r'ATTACK: a preview for another symbol was minted',
    'M4311': r'ATTACK: a preview for another check was minted',
    'M4312': r'ATTACK: a zero TTL was minted',
    'M4313': r'ATTACK: an envelope was issued for an unwritable \-\-out',
    'M4314': r'ATTACK: an envelope was minted by a cortex binary that changed while it ran',
    'M4315': r'ATTACK: the minter did not record the cortex binary it invoked',
    'M4316': r'ATTACK: the verify key was exported readable by others',
    'M4317': r'ATTACK: an existing verify\-key file was overwritten',
    'M4318': r'ATTACK: an envelope was minted from a preview that failed',
    'M4319': r'ATTACK: a preview with another schema was minted',
    'M4320': r'ATTACK: a preview with a duplicate key was minted',
    'M4321': r'ATTACK: a preview with an unknown field was minted',
    'M4322': r'ATTACK: the envelope was not issued into the store it names',
})

# NH-R1 A3 (ids M4210-M4215): cortex repair --unattended phase A/B.
ATTACK_MARKERS.update({
    'M4210': r'ATTACK: NH-R1 S13 a file changed during the witness run was graded',
    'M4211': r'ATTACK: NH-R1 S5 an admitted run did not spend its envelope',
    'M4212': r'ATTACK: NH-R1 S6 the env selector',
    'M4213': r'ATTACK: NH-R1 S6 an envelope with another',
    'M4214': r'ATTACK: NH-R1 S6 an envelope with another',
    'M4215': r'ATTACK: NH-R1 S6 an envelope with another',
})

# R6 L2 run records (ids M4216-M4218)
ATTACK_MARKERS.update({
    'M4216': r'ATTACK: R6 L2 an admitted run did not write its started and terminal records',
    'M4217': r'ATTACK: R6 L2 an admitted run did not write its started and terminal records',
    'M4218': r'ATTACK: R6 L2 the terminal record names another exit code',
})

# NH-R1 A2 cortex preview (ids M4323-M4331)
ATTACK_MARKERS.update({
    'M4323': r"ATTACK: the preview's fence is not the runner's pinned fence",
    'M4324': r"ATTACK: the preview's check digest is not the runner's",
    'M4325': r'ATTACK: a symlink under a write prefix was previewed',
    'M4326': r'ATTACK: a symlinked task file was previewed',
    'M4327': r'ATTACK: an fs_write pin over the task file was previewed',
    'M4328': r'ATTACK: a check registry was accepted with \-\-envelope\-preview',
    'M4329': r'ATTACK: a preview input was accepted by plain grant',
    'M4330': r'ATTACK: a cmd: generator was admitted by the preview',
    'M4331': r"ATTACK: the preview's target grant is not the runner's",
})

# R6 L1/L3 run ledger (ids M4332-M4388)
ATTACK_MARKERS.update({
    'M4332': r'ATTACK: a run\-record key was derived from a short operator key',
    'M4333': r'ATTACK: the run\-record subkey equals the axon\-os record subkey',
    'M4334': r'ATTACK: an uppercase\-hex run\-record key loaded',
    'M4335': r'ATTACK: a non\-string seal was reported as',
    'M4336': r'ATTACK: a missing seal was reported as',
    'M4337': r'ATTACK: an uppercase\-hex seal verified',
    'M4338': r'ATTACK: a record with a cl22 envelope digest that is not 64 lowercase hex validated',
    'M4339': r'ATTACK: a record with an after\-tree entry with an empty path validated',
    'M4340': r'ATTACK: a record with a pinned tree entry with a malformed digest validated',
    'M4341': r'ATTACK: a record with another schema validated',
    'M4342': r'ATTACK: a record with another task family validated',
    'M4343': r'ATTACK: a record with a path\-shaped envelope id validated',
    'M4344': r'ATTACK: a record with an envelope digest with no cl22 prefix validated',
    'M4345': r'ATTACK: a record with a null prev after seq 0 validated',
    'M4346': r'ATTACK: a record with a terminal field on a started record validated',
    'M4347': r'ATTACK: a record with a started enforcement that is not an array validated',
    'M4348': r'ATTACK: a record with a started record with no pinned tree validated',
    'M4349': r'ATTACK: a record with a started field on a terminal record validated',
    'M4350': r'ATTACK: a record with an empty outcome validated',
    'M4351': r'ATTACK: a record with no exit code validated',
    'M4352': r'ATTACK: a record with exit 0 with both an accepted artifact and a refusal validated',
    'M4353': r'ATTACK: a record with an exit\-1 record carrying an accepted artifact validated',
    'M4354': r'ATTACK: a record with an accepted artifact with an empty path validated',
    'M4355': r'ATTACK: a record with an accepted artifact with a malformed digest validated',
    'M4356': r'ATTACK: a record with no write journal validated',
    'M4357': r'ATTACK: a record with a write with an empty site validated',
    'M4358': r'ATTACK: a record with a write with an empty path validated',
    'M4359': r'ATTACK: a record with a write with a malformed before digest validated',
    'M4360': r'ATTACK: a record with a write with a malformed after digest validated',
    'M4361': r'ATTACK: a record with a write with neither digest validated',
    'M4362': r'ATTACK: a record with no pinned tree after validated',
    'M4363': r'ATTACK: a head was judged as a record by',
    'M4364': r'ATTACK: a non\-canonical line was accepted',
    'M4365': r'ATTACK: a record missing a null field was accepted',
    'M4366': r'ATTACK: a record was judged as a head by',
    'M4367': r'ATTACK: a sealed head with a malformed record digest was read',
    'M4368': r'ATTACK: a path\-shaped ledger id was read',
    'M4369': r'ATTACK: an append onto a ledger behind its head was accepted',
    'M4370': r'ATTACK: a run was recorded into a ledger its envelope does not name',
    'M4371': r'ATTACK: (an append after a torn record was accepted|a torn record was refused only by a later check)',
    'M4372': r'ATTACK: an append under a head copied from another ledger was accepted',
    'M4373': r'ATTACK: a path\-shaped envelope id was marked unrecorded',
    'M4374': r'ATTACK: a failed started append read as truncation',
    'M4375': r'ATTACK: a rewritten outcome audited without a seal\-break',
    'M4376': r'ATTACK: RUN_RECORD_DOMAIN changed',
    'M4377': r'ATTACK: RECORD_SCHEMA changed',
    'M4378': r'ATTACK: HEAD_SCHEMA changed',
    'M4379': r'ATTACK: SEAL_PREFIX changed',
    'M4380': r'ATTACK: TASK_FAMILY changed',
    'M4381': r'ATTACK: a run ledger file name changed',
    'M4382': r'ATTACK: a run ledger file name changed',
    'M4383': r'ATTACK: a run ledger file name changed',
    'M4384': r'ATTACK: ACCEPTED_EXITS changed',
    'M4385': r'ATTACK: a run ledger private\-path kind changed',
    'M4386': r'ATTACK: a run ledger private\-path kind changed',
    'M4387': r'ATTACK: a malformed seal was refused only by the MAC compare',
    'M4388': r'ATTACK: a signed envelope with an invalid run ledger id verified',
})

# R6 L3 audit-runs (ids M4389-M4391)
ATTACK_MARKERS.update({
    'M4389': r'ATTACK: a consumed envelope with no run record audited clean',
    'M4390': r'ATTACK: an unverifiable file in \-\-envelopes was skipped',
    'M4391': r'ATTACK: records naming a different envelope digest audited clean',
})

# NH-R1 security review fixes, cortex lane (ids M4400-M4449)
ATTACK_MARKERS.update({
    'M4400': r'ATTACK: E5 an edit between the re\-hash and the rename was overwritten silently',
    'M4401': r'ATTACK: E5 an edit between the re\-hash and the rename was overwritten silently',
    'M4402': r'ATTACK: E5 a delete removed an edit made between its re\-hash and its unlink',
    'M4403': r"ATTACK: E3 a FIFO in the target's place stalled a CAS read",
    'M4404': r"ATTACK: E3 a FIFO in the target's place stalled a CAS read",
    'M4405': r'ATTACK: E5 a file created between the re\-hash and the rename was clobbered',
    'M4406': r'ATTACK: NH-R1 security F1 a host with no opt-in file ran unattended',
    'M4407': r'ATTACK: NH-R1 security F1 a host with an opt-in owned by uid 1 ran unattended',
    'M4408': r'ATTACK: NH-R1 security F1 a host with an opt-in of mode 0640 ran unattended',
    'M4409': r'ATTACK: NH-R1 security F1 a host with an opt-in naming no decision record ran unattended',
    'M4410': r'ATTACK: NH-R1 security F1 a host with an opt-in holding a line that is not its decision ran unattended',
    'M4411': r'ATTACK: NH-R1 security F1 a host with an opt-in naming two decision records ran unattended',
    'M4412': r"ATTACK: NH-R1 security F2 a \.env \(cwd\) answered an unattended run's generator \(AXON_AI_MOCK\)",
    'M4413': r'ATTACK: NH-R1 security F2 a \.env lookup that already ran was reported as forbidden',
    'M4414': r'ATTACK: NH-R1 security F4 a relative \-\-read\-prefix pin was previewed',
    'M4416': r'ATTACK: NH-R1 security F4 a relative \-\-read\-prefix pin was previewed',
    'M4417': r'ATTACK: NH-R1 security F6 an fs_read pin over the operator directory above both keys ran',
    'M4418': r'ATTACK: NH-R1 security F6 an fs_write pin over a directory under the spent store ran',
    'M4419': r'ATTACK: NH-R1 security F6 an fs_write pin over the spent store ran',
    'M4420': r'ATTACK: NH-R1 security F6 an fs_write pin over the verify key ran',
    'M4421': r'ATTACK: NH-R1 security F6 an fs_read pin over the run-record seal key ran',
    'M4422': r'ATTACK: NH-R1 security F6 an fs_write pin over the spent store ran',
    'M4423': r'ATTACK: NH-R1 security F7 a PATH interpreter other than the hashed one got past phase A',
    'M4425': r'ATTACK: NH-R1 security F11 a dstore file was admitted',
    'M4426': r'ATTACK: NH-R1 security F8 a run holding its write lock outlived its deadline',
    'M4427': r'ATTACK: NH-R1 security F8 a watchdog armed after its deadline skipped the restore',
    'M4428': r'ATTACK: NH-R1 security F8 a check stalled before the watchdog was armed outlived the deadline',
    'M4429': r'ATTACK: NH-R1 security F8 a static child outlived the deadline before the watchdog was armed',
    'M4430': r'ATTACK: NH-R1 security F5 an fs_write pin over an imported module ran',
    'M4431': r'ATTACK: NH-R1 security F5 a check ran on an import closure changed by an earlier check',
    'M4432': r'ATTACK: NH-R1 security F5 a check ran on an import closure changed by an earlier check',
    'M4433': r'ATTACK: NH-R1 S13 a file changed during the witness run was graded \(outside\)',
    'M4434': r'ATTACK: NH-R1 security build AXON_AI_MOCK in the real environment answered',
    'M4435': r'ATTACK: NH-R1 security build AXON_AI_REPLAY in the real environment ran unattended',
})

# NH-R1 security re-review fixes, cortex side (ids M4520-M4539)
ATTACK_MARKERS.update({
    'M4520': r'ATTACK: NH-R1 security N1 HTTP_PROXY ',
    'M4521': r'ATTACK: NH-R1 security N1 HTTPS_PROXY ',
    'M4522': r'ATTACK: NH-R1 security N1 ALL_PROXY ',
    'M4523': r'ATTACK: NH-R1 security N2 an opt-in in a parent owned by another uid was admitted',
    'M4524': r'ATTACK: NH-R1 security N2 an opt-in in a parent other users can write was admitted',
    'M4525': r'ATTACK: NH-R1 security N2 an opt-in in a sticky parent other users can create in was admitted',
    'M4526': r'ATTACK: NH-R1 security N2 an opt-in in a parent reached through a symlink was admitted',
    'M4527': r'ATTACK: NH-R1 security F1 a host with an opt-in in an /etc/axon other users can write ran unattended',
    'M4528': r'ATTACK: NH-R1 security N4 a symlink to the run ledger under the write pin ran',
    'M4529': r'ATTACK: NH-R1 security N4 a \-\-read\-prefix pin with a symlink under it was previewed',
    'M4530': r'ATTACK: NH-R1 security N4 a symlink to the run ledger under the write pin ran',
    'M4531': r'ATTACK: NH-R1 security F6 an fs_write pin over a directory under the run ledger ran',
    'M4532': r'ATTACK: NH-R1 security N3 a write on a filesystem without RENAME_EXCHANGE was not refused clearly',
    'M4533': r'ATTACK: NH-R1 security N3 a write on a filesystem without RENAME_EXCHANGE was not refused clearly',
    'M4534': r'ATTACK: NH-R1 security N3 a create-by-write on a filesystem without RENAME_EXCHANGE was not refused clearly',
    'M4535': r'ATTACK: NH-R1 security N3 a write on a filesystem without RENAME_EXCHANGE was not refused clearly',
    'M4536': r'ATTACK: NH-R1 security N3 the attended fallback clobbered a file created before its rename',
    'M4537': r'ATTACK: NH-R1 security N3 an attended write on a filesystem without RENAME_EXCHANGE was refused',
    'M4538': r'ATTACK: NH-R1 security N3 an attended repair on ntfs3 was refused',
    'M4539': r'ATTACK: NH-R1 security N3 the attended fallback deleted an edit made before its unlink',
})

# NH-R1 security re-review 2 fixes (ids M4540-M4559)
ATTACK_MARKERS.update({
    'M4540': r'ATTACK: NH-R1 security N8 the attended fallback clobbered a file created at its exclusive rename',
    'M4541': r"ATTACK: NH-R1 security N8 the attended delete's rename-back clobbered a file created at the target",
    'M4542': r'ATTACK: NH-R1 security N8 a write without hard links was not refused clearly',
    'M4543': r'ATTACK: NH-R1 security N7 a run in a user namespace passed the host opt-in',
    'M4544': r'ATTACK: NH-R1 security N7 the id map "0 0 4294967295\\n1 1 1\\n" was admitted',
    'M4545': r'ATTACK: NH-R1 security N7 the id map "0 1000 1\\n" was admitted',
    'M4546': r'ATTACK: NH-R1 security N1 AXON_AI_BASE_URL=http:// ',
    'M4547': r'ATTACK: NH-R1 security N1 AXON_AI_BASE_URL=http:// ',
    'M4548': r'ATTACK: NH-R1 security N8 a write without hard links was not refused clearly',
    'M4549': r'ATTACK: NH-R1 security N8 the Q4 placement left a temp file',
    'M4550': r'ATTACK: NH-R1 security N8 the attended fallback clobbered a file created at its exclusive rename',
    'M4551': r'ATTACK: NH-R1 A3 the default build answered \["repair", "--unattended"',
    'M4552': r'ATTACK: NH-R1 A3 the default build answered \["grant", "--envelope-preview"',
})

# NH-R1 security review fixes, crates side (ids M4450-M4461)
_SEC_F6 = r'ATTACK: an envelope was minted with '
ATTACK_MARKERS.update({
    'M4450': r'ATTACK: an envelope with a relative fs_read pin "data" was minted',
    'M4451': _SEC_F6 + r'fs_write pin \S+/spent reaching its spent store',
    'M4452': _SEC_F6 + r'fs_write pin \S+/alias/x reaching its spent store',
    'M4453': _SEC_F6 + r'fs_read pin \S+/spent reaching its spent store',
    'M4454': _SEC_F6 + r'fs_read pin \S+-f6-3 reaching its spent store',
    'M4455': _SEC_F6 + r'fs_write pin \S+/spent/x\.used reaching its spent store',
    'M4456': r'ATTACK: the operator key was handed to the cortex preview child',
    'M4457': _SEC_F6 + r'fs_write pin \S+/verify\.pub reaching its verify key',
    'M4458': _SEC_F6 + r'fs_write pin \S+/record\.key reaching its run\-record key',
    'M4459': _SEC_F6 + r'fs_write pin \S+/runs reaching its run ledger',
    'M4460': _SEC_F6 + r'fs_write pin \S+/spent reaching its spent store',
    'M4461': r'ATTACK: a garbled \.used record skipped the digest check with no finding',
})

# R28 audit ledger, model calls (id M4570)
ATTACK_MARKERS.update({
    'M4570': r'ATTACK: a model call audited outside the AI class: `ai_extract_uncertain_i64`',
})

# asi-fixes AF-2 (ids M4608-M4616, M4624, M4625)
ATTACK_MARKERS.update({
    'M4608': r'ATTACK: cross-arm move refused a valid program \[h2\]',
    'M4609': r'ATTACK: a move in a live arm escaped the match \[hp1\]',
    'M4610': r'ATTACK: a break-escaping move discarded with its arm \[hmbr\]',
    'M4611': r'ATTACK: inner-loop break kept a returning arm live \[hminner\]',
    'M4612': r'ATTACK: return xs in for x in xs refused \[h3b\]',
    'M4613': r'ATTACK: returned a moved value \[hp5\]',
    'M4614': r'ATTACK: loop return marked value moved after loop \[lp1\]',
    'M4615': r'ATTACK: break move in loop body forgotten \[hp8\]',
    'M4616': r'ATTACK: guard read a moved value \[gm\]',
    'M4624': r'ATTACK: a closure named exit read as a diverging call \[ex\]',
    'M4625': r'ATTACK: a name re-bound in every arm refused \[rj\]',
})

# checker-soundness-4 CS4-1: the if join (ids M4700-M4704)
ATTACK_MARKERS.update({
    'M4700': r'ATTACK: a re-bind in every if branch was refused \[rjif\]',
    'M4701': r'ATTACK: an if join dropped a move \[ibrk\]',
    'M4702': r'ATTACK: an if join dropped a move \[shi\]',
    'M4703': r'ATTACK: a re-bind in every if branch was refused \[ifbrk_ok\]',
    'M4704': r'ATTACK: a re-bind in every if branch was refused \[rjdif\]',
})

# asi-fixes AF-5 acid gate (id M4623)
ATTACK_MARKERS.update({
    'M4623': r'ATTACK: acid test passed without running: a crashing axon \(rc 101\)',
})

# lang-forms LF-4: sibling-directory modules (ids M4665-M4679; M4671 withdrawn)
ATTACK_MARKERS.update({
    'M4665': r'ATTACK: a module beside its importer was not found',
    'M4666': r'ATTACK: a sibling module shadowed AXON_PATH',
    'M4667': r'ATTACK: EXCLUSIVE searched the entry dir',
    'M4668': r'ATTACK: a module was resolved from a world-writable directory',
    'M4669': r'ATTACK: a sealed run searched the entry dir',
    'M4670': r'ATTACK: the lock pinned a different closure',
    'M4672': r'ATTACK: caps resolved from the staging dir',
    'M4675': r'ATTACK: the build cache reused a binary after its sibling module changed',
    'M4677': r'ATTACK: a sibling module skipped the import-edge capability check',
    'M4678': r'ATTACK: a module was resolved from a group-writable directory',
    'M4679': r'ATTACK: a relative entry path lost its sibling module',
})

# lang-forms LF-1 (ids M4640-M4643, M4661, M4676)
ATTACK_MARKERS.update({
    'M4640': r'ATTACK: Ok\(\(\)\) was refused at parse',
    'M4641': r'ATTACK: \(\) => was parsed as unit',
    'M4642': r'ATTACK: a \(\) pattern passed check and panicked',
    'M4643': r'ATTACK: fmt wrote a W0008 empty block',
    'M4661': r'ATTACK: a \(\) arm was skipped natively',
    'M4676': r'ATTACK: a unit match arm was skipped natively without a refusal',
})

# lang-forms LF-3 / LF-3b (ids M4652-M4656, M4658-M4660, M4662-M4664, M4674)
ATTACK_MARKERS.update({
    'M4652': r'ATTACK: for \(a, b\) in was refused at parse',
    'M4653': r'ATTACK: a for-tuple binding was untyped',
    'M4654': r'ATTACK: a destructure error landed on line 1',
    'M4655': r'ATTACK: a destructure error landed on line 1',
    'M4656': r'ATTACK: a nested for pattern bound nothing',
    'M4658': r'ATTACK: for \(a, b\) over a range was accepted',
    'M4659': r'ATTACK: fmt leaked __forpat_',
    'M4660': r'ATTACK: fmt leaked __tup_',
    'M4662': r'ATTACK: for over a dict blamed len',
    'M4663': r'ATTACK: the three-clause for lost its help',
    'M4664': r'ATTACK: for over a dict blamed len',
    'M4674': r'ATTACK: for \(a, b\) diverged natively',
})

# lang-forms LF-2 (ids M4644-M4651, M4673)
ATTACK_MARKERS.update({
    'M4644': r'ATTACK: if let was refused at parse',
    'M4645': r'ATTACK: if let was refused at parse',
    'M4646': r'ATTACK: fmt rewrote if let as match',
    'M4647': r'ATTACK: an else-if-let chain overflowed the stack',
    'M4648': r'ATTACK: if let without else named a match arm',
    'M4649': r'ATTACK: an irrefutable if let named a match arm',
    'M4650': r'ATTACK: fmt rewrote a user match',
    'M4651': r'ATTACK: fmt broke an else-if-let chain',
    'M4673': r'ATTACK: if let diverged natively',
})

# asi-fixes AF-3: bare variant name in a pattern, E0409 (ids M4617-M4619, M4626-M4629)
ATTACK_MARKERS.update({
    'M4617': r'ATTACK: bare variant name bound as catch-all \[v1\]',
    'M4618': r'ATTACK: Some\(Green\) bound instead of compared \[v5\]',
    'M4619': r'ATTACK: legal binding refused \[v4\]',
    'M4626': r'ATTACK: \(Green, n\) bound instead of compared \[v9\]',
    'M4627': r'ATTACK: legal binding refused \[sh\]',
    'M4628': r'ATTACK: the if-let catch-all refused as a variant \[iflet_synthetic\]',
    'M4629': r'ATTACK: Some\(Green\) bound instead of compared \[v10\]',
})

# asi-fixes AF-1 / AF-4: ai_extract::<T> runs and every extract is recorded
# (ids M4600-M4607, M4620-M4622)
ATTACK_MARKERS.update({
    'M4600': r'ATTACK: ai_extract::<str> passed check and was dropped natively',
    'M4601': r'ATTACK: ai_extract::<T> panicked not callable',
    'M4602': r'ATTACK: ai_extract::<bool> dispatched to the i64 target',
    'M4603': r'ATTACK: interp mock differs from native stub',
    'M4604': r'ATTACK: a sandboxed ai_extract::<T> skipped the host check',
    'M4605': r'ATTACK: an AI answer carried no world taint',
    'M4606': r'ATTACK: a model call audited outside the AI class',
    'M4607': r"ATTACK: a closed-row caller inherited nothing from a helper's ai_extract::<T>",
    'M4620': r'ATTACK: extract left no ai_call record',
    'M4621': r'ATTACK: extract cost uncounted',
    'M4622': r'ATTACK: live extract tokens stored as 0',
})

# checker-soundness-4 lane S4c: CS4-3 tuple patterns are type-checked, CS4-4 a nested
# wrapper-lambda call derives a kind (ids M4713-M4718)
ATTACK_MARKERS.update({
    'M4713': r'ATTACK: a tuple pattern of the wrong shape checked clean',
    'M4714': r'ATTACK: a valid tuple match was refused \[ics_w4\]',
    'M4715': r'ATTACK: a valid tuple match was refused',
    'M4716': r'ATTACK: a wrong-kind argument through a nested wrapper call checked clean',
    'M4717': r'ATTACK: a wrapper-lambda program that runs was refused',
    'M4718': r'ATTACK: a wrapper-lambda program that runs was refused',
})

# checker-soundness-4 CS4-2 (fmt half) (ids M4709-M4711)
ATTACK_MARKERS.update({
    'M4709': r'ATTACK: fmt turned a literal brace into a slot',
    'M4710': r'ATTACK: fmt changed a brace pattern',
    'M4711': r'ATTACK: fmt wrote a slot that does not re-parse',
})

# checker-soundness-4 CS4-2 (lexer half) (ids M4705-M4708, M4712)
ATTACK_MARKERS.update({
    'M4705': r'ATTACK: a string literal in a slot was refused',
    'M4706': r'ATTACK: a "\{" string changed meaning',
    'M4707': r'ATTACK: a string literal in a slot was refused',
    'M4708': r'ATTACK: a string literal in a slot was refused',
    'M4712': r'ATTACK: a slot string outside an expression changed meaning silently',
})

# ceilings CE-1, CE-7, CE-8, CE-2, CE-10, CE-4, CE-6, O-AF-09 (ids M4680-M4699)
ATTACK_MARKERS.update({
    'M4680': r'ATTACK: an operator net scope left the AI endpoint unpinned',
    'M4681': r'ATTACK: a declared host outside the operator net scope was pinned',
    'M4682': r'ATTACK: a goal_run metric reached a model without an AI grant',
    'M4683': r'ATTACK: a native AI bridge with no key returned instead of stopping',
    'M4684': r'ATTACK: a declared fallback was not the native no-key reply',
    'M4685': r'ATTACK: a native no-key ai_complete ignored the declared fallback',
    'M4686': r'ATTACK: a ceiling with a missing key was accepted',
    'M4687': r'ATTACK: a misspelled ceiling key was ignored',
    'M4688': r'ATTACK: a ceiling the run may rewrite was accepted',
    'M4689': r'ATTACK: the env var widened the ceiling.s effects',
    'M4690': r'ATTACK: a native binary ran past an operator ceiling',
    'M4691': r'ATTACK: a ceilinged run reached an ungranted capability without R45',
    'M4692': r'ATTACK: a callee.s larger budget widened the caller.s budget',
    'M4693': r'ATTACK: an ai_extract call escaped the fn.s AI budget',
    'M4694': r'ATTACK: an unbudgeted helper laundered AI calls past the caller.s budget',
    'M4695': r'ATTACK: a call was dispatched without room for its reply',
    'M4696': r'ATTACK: a model reply was not charged to the run token cap',
    'M4697': r'ATTACK: an ai_extract call escaped the run token cap',
    'M4698': r'ATTACK: a billed unusable extract reply was not recorded or charged',
    'M4699': r'ATTACK: a billed unparsed reply dropped its tokens',
})

# ceilings CE-6 ai_calls (id M4740, overflow block)
ATTACK_MARKERS.update({
    'M4740': r'ATTACK: a ceiling.s ai_calls did not cap the run.s model calls',
})

# ceilings CE-5 (ids M4741-M4749, overflow block)
ATTACK_MARKERS.update({
    'M4741': r'ATTACK: a run went past its steps ceiling \(tree\)',
    'M4742': r'ATTACK: a run went past its steps ceiling \(vm\)',
    'M4743': r'ATTACK: a fused while loop ran past the step ceiling',
    'M4744': r'ATTACK: a fused for loop ran past the step ceiling',
    'M4745': r'ATTACK: (calls were not counted as steps|a run went past its steps ceiling \(tree\))',
    'M4746': r'ATTACK: the engines stopped at different steps',
    'M4747': r'ATTACK: a run went past its wall_ms ceiling',
    'M4748': r'ATTACK: a run went past its steps ceiling',
    'M4749': r'ATTACK: the ceiling.s steps did not narrow the env var',
})

# genviab-b2 GV-1 (ids M4720-M4732): the run's outcome record, not its stderr
ATTACK_MARKERS.update({
    'M4720': r'ATTACK: a record without this run.s nonce decided the run',
    'M4721': r'ATTACK: a run with no outcome record was graded as the program.s exit',
    'M4722': r'ATTACK: a capture run was launched without an outcome pipe',
    'M4723': r'ATTACK: the program read the outcome nonce',
    'M4724': r'ATTACK: a program.s own exit was graded as a fault',
    'M4725': r'ATTACK: a type error was not reported as a compile outcome',
    'M4726': r'ATTACK: a spawned process inherited the outcome fd',
    'M4727': r'ATTACK: a verb other than run accepted the outcome fd',
    'M4728': r'ATTACK: an overreach after an unterminated eprint was not a sandbox fault',
    'M4729': r'ATTACK: two outcome records were accepted',
    'M4730': r'ATTACK: the replay-divergence exit wrote no fault record',
    'M4731': r'ATTACK: a completed job was sealed as a denial by its stderr',
    'M4732': r'ATTACK: a step-ceiling stop was recorded as the program.s exit 9',
})

# ceilings audit fixes ICE-1..ICE-3 (ids M4750-M4756, overflow block)
ATTACK_MARKERS.update({
    'M4750': r'ATTACK: lambda entries were not counted as steps \(tree\)',
    'M4751': r'ATTACK: lambda entries were not counted as steps \(vm\)',
    'M4752': r'ATTACK: each test restarted the ceiling.s steps',
    'M4753': r'ATTACK: each test restarted the ceiling.s ai_calls',
    'M4754': r'ATTACK: one ceiling in two spellings was refused',
    'M4755': r'ATTACK: each test restarted the ceiling.s steps',
    'M4756': r'ATTACK: run meters leaked across runs',
})

# guest-fs GF-1 (ids M4760-M4763, guest-fs block M4760-M4769)
ATTACK_MARKERS.update({
    'M4760': r'ATTACK: --source-fd opened FILE instead of reading the fd',
    'M4761': r'ATTACK: fd 0 \(stdin\) carried the program',
    'M4762': r'ATTACK: run_start did not hash the fd.s bytes',
    'M4763': r'ATTACK: a --source-fd run of .*main\.ax differs from the path run',
})

# guest-fs GF-2 (ids M4764, M4769, guest-fs block M4760-M4769)
ATTACK_MARKERS.update({
    'M4764': r'ATTACK: fd \d+ is close-on-exec: the workload would not inherit its program',
    'M4769': r'ATTACK: a symlinked program was followed',
})

# guest-fs GF-3 (ids M4765-M4767, guest-fs block M4760-M4769)
ATTACK_MARKERS.update({
    'M4765': r'ATTACK: under fs none a path syscall was not refused with EACCES',
    'M4766': r'ATTACK: i386 syscall \d+ got through the arch check',
    'M4767': r'ATTACK: fs none left the write path scope open',
})

# genviab-b3 B3-7 runtime (ids M4776-M4777, b3 block M4770-M4789)
ATTACK_MARKERS.update({
    'M4776': r'ATTACK: a module-level let read outside the grant',
    'M4777': r'ATTACK: a module-level let used an effect the grant withholds',
})

# genviab-b3 B3-3 (ids M4770-M4775, b3 block M4770-M4789)
ATTACK_MARKERS.update({
    'M4770': r'ATTACK: the program read the outcome nonce from /proc/self/environ',
    'M4771': r'ATTACK: a malformed nonce installed an outcome channel',
    'M4772': r"ATTACK: a spawned process opened the interpreter's /proc files",
    'M4773': r"ATTACK: a job's own exit inside its sandbox was sealed as completed",
    'M4774': r'ATTACK: an exit before main was sealed as completed',
    'M4775': r'ATTACK: a job that stopped itself was sealed as completed',
})

# genviab-b3 B3-6 (id M4778, b3 block M4770-M4789)
ATTACK_MARKERS.update({
    'M4778': r'ATTACK: the signal was named twice',
})

# genviab-b3 B3-7 static (ids M4779, M4781, b3 block M4770-M4789)
ATTACK_MARKERS.update({
    'M4779': r"ATTACK: a contained main.s module-level let reached an ungranted capability",
    'M4781': r'ATTACK: a contained main called a module-level lambda that reached an ungranted capability',
})

# genviab-b3 B3-5 (id M4780, b3 block M4770-M4789)
ATTACK_MARKERS.update({
    'M4780': r'ATTACK: a missing ceiling was reported as two ceilings',
})

# genviab-b3 B3-7/B3-3 implementation-audit fixes (ids M4782-M4786, b3 block M4770-M4789)
ATTACK_MARKERS.update({
    'M4782': r"a contained helper was charged a plain module let's initialiser",
    'M4783': r'a shadowed module lambda was followed',
    'M4784': r'ATTACK: a nonce fd with its writer still open was waited on or accepted',
    'M4785': r'ATTACK: a contained helper called a closure a module let built',
    'M4786': r'ATTACK: a contained helper called a fn value a module let holds',
})

# containment-b4 C-1/C-2/C-4 (ids M4790-M4805, block M4790-M4809)
ATTACK_MARKERS.update({
    'M4790': r'ATTACK: a read through an in-prefix symlink reached a file outside the grant',
    'M4791': r'ATTACK: a write through an in-prefix symlink landed outside the grant',
    'M4792': r'ATTACK: a /proc magic link was followed under a scope',
    'M4793': r'ATTACK: a renamed symlink re-pointed the grant',
    'M4794': r'FALSE REFUSAL: renaming an in-prefix link was refused',
    'M4795': r'ATTACK: a dangling link created a file outside the grant',
    'M4796': r'ATTACK: /proc/self/root reached outside the grant',
    'M4797': r'ATTACK: a non-path link text matched a relative grant',
    'M4798': r'FALSE REFUSAL: a missing in-prefix file exited 8',
    'M4799': r'FALSE REFUSAL: a link between granted prefixes was refused',
    'M4800': r'ATTACK: the durable store wrote through a symlinked dir',
    'M4801': r'ATTACK: the outcome file was read as the program',
    'M4802': r'FALSE REFUSAL: the grant root itself was refused',
    'M4803': r'ATTACK: a write through /proc/self/root created a file outside the grant',
    'M4804': r'ATTACK: a nested sandbox widened the fs scope',
    'M4805': r'FALSE REFUSAL: a returned sandbox still scoped its caller',
})

# nhr-evidence b4 Lane B (ids M4810-M4819, block M4810-M4829)
ATTACK_MARKERS.update({
    'M4810': r'ATTACK: NH-R1 a FIFO under a write root spent the envelope',
    'M4811': r'ATTACK: NH-R1 a FIFO under a write root spent the envelope \(a write prefix that is a FIFO\)',
    'M4812': r'ATTACK: the pinned tree blocked on a FIFO',
    'M4813': r'ATTACK: a failed started append left no \.unrecorded marker',
    'M4814': r'ATTACK: a run went on after its started append failed',
    'M4815': r"ATTACK: R6 the watchdog's terminal record names another exit code",
    'M4816': r"ATTACK: R6 the watchdog's terminal record names another outcome",
    'M4817': r'ATTACK: R6 the watchdog path wrote no terminal record',
    'M4818': r'ATTACK: a repair envelope (was not refused by name on the job path|authorized the replay of a job)',
    'M4819': r'ATTACK: a special file in a pinned tree failed the walk',
})

# nhr-evidence b4 Lane B, NE-2 refusal coverage (ids M4820-M4824, block M4810-M4829)
ATTACK_MARKERS.update({
    'M4820': r'ATTACK: a special file at or under a write root was admitted',
    'M4821': r'ATTACK: a special file at or under a write root was admitted',
    'M4822': r'ATTACK: a special file at or under a write root was admitted',
    'M4823': r'ATTACK: a special file at or under a write root was admitted',
    'M4824': r'ATTACK: a special file at or under a write root was admitted',
})

# ci-hygiene CH-4 (ids M4830, b4 Lane C block M4830-M4849)
ATTACK_MARKERS.update({
    'M4830': r'ATTACK: android_lifecycle skipped before the host half \(A\) ran',
})

# nhr-evidence b4 NE-8 NRV-1 / NRV-2 (ids M4870-M4875, block M4870-M4879). M4547's marker is unchanged.
ATTACK_MARKERS.update({
    'M4870': r'ATTACK: NE-8 NRV-1 an AI endpoint with a backslash was admitted',
    'M4871': r'ATTACK: NE-8 NRV-1 an AI endpoint with userinfo was admitted',
    'M4872': r'ATTACK: NE-8 NRV-1 a `.` in the authority checked "a\.trusted\.io", the client dials "evil\.example"',
    'M4873': r'ATTACK: NE-8 NRV-2 a fifo at the task file path was not refused at phase A',
    'M4874': r'ATTACK: NE-8 NRV-2 a fifo at the envelope path was not refused at phase A',
    'M4875': r'ATTACK: NE-8 NRV-2 a fifo at the task file path was not refused at phase A',
})

# cere-loopback (ids M4880-M4881, block M4880-M4889). M4546/M4547's markers are unchanged.
ATTACK_MARKERS.update({
    'M4880': r'ATTACK: NH-R1 2-N1 the wire privacy of http://10\.0\.0\.5/v1 was judged wrong',
    'M4881': r'ATTACK: NH-R1 security N1 AXON_AI_BASE_URL=http:// ',
})

# enable-gaps lane N (M4890-M4909). The amended rows' markers are unchanged.
ATTACK_MARKERS.update({
    'M4890': r'ATTACK: O-NHR-08 the endpoint authority of https://API\.anthropic\.com dropped or changed its port',
    'M4891': r'ATTACK: O-NHR-08 an envelope pinned to 127\.0\.0\.1:9 ran at https://127\.0\.0\.1:8443',
    'M4892': r'ATTACK: O-NHR-08 an axon-approval/4 envelope verified for a run',
    'M4893': r'ATTACK: O-NHR-08 the endpoint "api\.anthropic\.com" without a valid port verified',
    'M4894': r'ATTACK: EG-1 the audit no longer reads a retired axon-approval/4 envelope',
    'M4895': r'ATTACK: O-NHR-08 an axon-approval/4 envelope was not refused by name',
    'M4896': r'ATTACK: a repair envelope was read as a program approval token',
    'M4897': r'ATTACK: O-NHR-08 the endpoint "api\.anthropic\.com" without a valid port verified',
    'M4898': r'ATTACK: O-NHR-07 a capped pinned tree went unreported',
    'M4899': r'ATTACK: O-NHR-07 a malformed pinned-tree entry was admitted',
    'M4900': r"ATTACK: O-NHR-07 a file over the walk's hash bytes was read until the walk stopped",
    'M4901': r'ATTACK: O-NHR-07 (a check that wrote 20000 files left the run: no terminal record|a capped terminal tree carries no stop marker)',
    'M4902': r'ATTACK: O-NHR-07 a terminal walk past its deadline went on',
    'M4903': r'ATTACK: O-NHR-07 a capped terminal tree carries no stop marker',
    'M4904': r'ATTACK: O-NHR-07 a run over the tree cap went on',
    'M4905': r'ATTACK: O-NHR-07 a capped pinned tree went unreported',
    'M4906': r'ATTACK: O-NHR-07 a malformed pinned-tree entry was admitted',
    'M4907': r'ATTACK: EGA-4 a path cut from a stopped tree read as deleted',
    'M4908': r'ATTACK: O-NHR-07 an expired walk budget hashed the rest of the file',
    'M4909': r'ATTACK: a special file in a pinned tree failed the walk',
})


# enable-gaps EG-4 lane I-A (ids M4910-M4925, block M4910-M4969)
ATTACK_MARKERS.update({
    'M4910': r'ATTACK: a gate row that is not exactly admit was admitted',
    'M4911': r'ATTACK: an envelope was minted over a refused gate row',
    'M4912': r'ATTACK: an existing verify-key file was overwritten',
    'M4913': r'ATTACK: an existing run-record key file was overwritten',
    'M4914': r'ATTACK: an initialised store was initialised again',
    'M4915': r'ATTACK: the cortex preview ran for a mint command line without --by',
    'M4916': r'ATTACK: the preview was not asked of `cortex grant --envelope-preview`',
    'M4917': r'ATTACK: the preview was not asked of `cortex grant --envelope-preview`',
    'M4918': r"ATTACK: the cortex preview child read the minter's stdin",
    'M4919': r'ATTACK: an envelope was minted by a cortex binary that changed while it ran',
    'M4920': r'ATTACK: the envelope does not bind the run ledger it records into',
    'M4921': r'ATTACK: an envelope was minted over a refused gate row',
    'M4922': r'ATTACK: an envelope living past MAX_TTL_S was minted',
    'M4923': r'ATTACK: an envelope was issued for an --out that cannot be written',
    'M4924': r'ATTACK: the mint record does not name its schema axon-intent-mint/1',
    'M4925': r"ATTACK: a budget flag's value was bound to another budget field",
})


# enable-gaps EG-4 lane I-B (ids M4970-M5010, block M4970-M5029)
ATTACK_MARKERS.update({
    'M4970': r'ATTACK: intent case `second-examples` parsed clean',
    'M4971': r'ATTACK: intent case `allowed-no-colon` parsed clean',
    'M4972': r'ATTACK: intent case `allowed-bad-exec` parsed clean',
    'M4973': r'ATTACK: intent case `allowed-bad-max-label` parsed clean',
    'M4974': r'ATTACK: intent case `allowed-unknown-key` parsed clean',
    'M4975': r'ATTACK: intent case `budget-no-colon` parsed clean',
    'M4976': r'ATTACK: intent case `budget-not-integer` parsed clean',
    'M4977': r'ATTACK: intent case `budget-unknown-key` parsed clean',
    'M4978': r'ATTACK: intent case `empty-goal` parsed clean',
    'M4979': r'ATTACK: intent case `no-allowed` parsed clean',
    'M4980': r'ATTACK: intent case `seed-not-u64` parsed clean',
    'M4981': r'ATTACK: a malformed example was refused without naming its line',
    'M4982': r'ATTACK: intent case `fixture-head-no-colon` parsed clean',
    'M4983': r'ATTACK: intent case `path-dotdot-under-prefix` parsed clean',
    'M4984': r'ATTACK: intent case `path-under-absolute-prefix` parsed clean',
    'M4985': r'ATTACK: intent case `inline-over-cap` parsed clean',
    'M4986': r'ATTACK: intent case `inline-over-cap` parsed clean',
    'M4987': r'ATTACK: intent case `from-without-base` parsed clean',
    'M4988': r'ATTACK: intent case `from-dotdot` parsed clean',
    'M4989': r'ATTACK: intent case `from-fifo` parsed clean',
    'M4990': r'ATTACK: intent case `item-before-example` parsed clean',
    'M4991': r'ATTACK: intent case `stray-fence` parsed clean',
    'M4992': r'ATTACK: intent case `fence-not-fixture` parsed clean',
    'M4993': r'ATTACK: intent case `unclosed-fence` parsed clean',
    'M4994': r'ATTACK: intent case `colon-then-item` parsed clean',
    'M4995': r'ATTACK: intent case `run-header-not-run` parsed clean',
    'M4996': r'ATTACK: intent case `duplicate-example-name` parsed clean',
    'M4997': r'ATTACK: intent case `example-without-runs` parsed clean',
    'M4998': r'ATTACK: intent case `not-an-item` parsed clean',
    'M4999': r'ATTACK: intent case `stdout-bad-form` parsed clean',
    'M5000': r'ATTACK: intent case `exit-out-of-range` parsed clean',
    'M5001': r'ATTACK: intent case `second-exit` parsed clean',
    'M5002': r'ATTACK: intent case `unknown-item` parsed clean',
    'M5003': r'ATTACK: intent case `repeated-item` parsed clean',
    'M5004': r'ATTACK: intent case `trailing-colon` parsed clean',
    'M5005': r'ATTACK: intent case `last-example-without-runs` parsed clean',
    'M5006': r'ATTACK: intent case `examples-empty` parsed clean',
    'M5007': r'ATTACK: intent case `repeated-item-spelled-apart` parsed clean',
    'M5008': r'ATTACK: normalized_example_path admitted `/etc/passwd`, which a join would place outside the staging directory',
    'M5009': r'ATTACK: intent case `allowed-dotdot` parsed clean',
    'M5010': r'ATTACK: intent case `budget-negative` parsed clean',
})


# enable-gaps EG-4 lane I-C (ids M5030-M5065, block M5030-M5089). M4504's marker is unchanged.
ATTACK_MARKERS.update({
    'M5030': r'ATTACK: max_repair_rounds above MAX_REPAIR_ROUNDS was not clamped',
    'M5031': r"ATTACK: an exhausted loop's refusal is not exit 5 \(low confidence\)",
    'M5032': r'ATTACK: the approval hides a capability the generator was refused',
    'M5033': r"ATTACK: the gates' refusal was not fed back to the generator",
    'M5034': r"ATTACK: the failed example's diff was not fed back",
    'M5035': r"ATTACK: `axon card` inherited the caller's environment",
    'M5036': r'ATTACK: the language card was asked for with another argv',
    'M5037': r"ATTACK: `axon card` ran without the caller's PATH",
    'M5038': r'ATTACK: a hung `axon card` was not reported as timed out',
    'M5039': r'ATTACK: a failed `axon card` was taken as the card',
    'M5040': r'ATTACK: an empty `axon card` answer was taken as the card',
    'M5041': r'ATTACK: the candidate was checked with another argv',
    'M5042': r'ATTACK: the candidate was checked with another argv',
    'M5043': r'ATTACK: the candidate was checked with another argv',
    'M5044': r"ATTACK: `axon check` did not run in the candidate's directory",
    'M5045': r"ATTACK: `axon check` inherited the caller's environment",
    'M5046': r"ATTACK: `axon check` ran without the caller's PATH",
    'M5047': r'ATTACK: a hung `axon check` was not reported as timed out',
    'M5048': r"ATTACK: a fixture with an absolute path was written outside the example's directory",
    'M5049': r"ATTACK: a sandbox that could not start a run was graded as the program's own failure",
    'M5050': r"ATTACK: the candidate's scratch dir is not private \(0700\)",
    'M5051': r'ATTACK: an intent naming no tokens was not held to DEFAULT_TOKEN_BUDGET',
    'M5052': r"ATTACK: a lifted program the gates refused was reported without the gates' own refusal",
    'M5053': r'ATTACK: the transcript is not tagged axon-intent-gen/1',
    'M5054': r'left: String\("axon-intent-lift/2"\)',
    'M5055': r'ATTACK: a default LoopConfig did not allow exactly MAX_REPAIR_ROUNDS \(3\) repair rounds',
    'M5056': r'ATTACK: an intent naming no tokens was not held to DEFAULT_TOKEN_BUDGET',
    'M5057': r"ATTACK: the checker's feedback was not capped at 2048 bytes",
    'M5058': r'ATTACK: a default deadline \(CHECK_TIMEOUT 60 s, EXAMPLE_TIMEOUT 20 s\) cut a good candidate short',
    'M5059': r'ATTACK: a default deadline \(CHECK_TIMEOUT 60 s, EXAMPLE_TIMEOUT 20 s\) cut a good candidate short',
    'M5060': r'ATTACK: the candidate was checked with another argv',
    'M5061': r'ATTACK: a default LoopConfig did not allow exactly MAX_REPAIR_ROUNDS \(3\) repair rounds',
    'M5062': r'ATTACK: a default deadline \(CHECK_TIMEOUT 60 s, EXAMPLE_TIMEOUT 20 s\) cut a good candidate short',
    'M5063': r'ATTACK: a default deadline \(CHECK_TIMEOUT 60 s, EXAMPLE_TIMEOUT 20 s\) cut a good candidate short',
    'M5064': r'ATTACK: a candidate that merely failed its example was classed as a sandbox scope refusal',
    'M5065': r"ATTACK: the failed example's diff was not fed back",
})


# enable-gaps EG-4 lane I-D1 (ids M5090-M5112, block M5090-M5129)
ATTACK_MARKERS.update({
    'M5090': r'ATTACK: a draft that does not typecheck was not refused as does-not-typecheck',
    'M5091': r'ATTACK: a draft with no entry point was not refused as no-entry-point',
    'M5092': r'ATTACK: an empty body was not refused as empty-or-stub-body',
    'M5093': r'ATTACK: a draft writing an unasked output was not refused as outputs-mismatch',
    'M5094': r'ATTACK: a program writing an unasked output beside the asked one shipped',
    'M5095': r'ATTACK: a program writing only part of the asked outputs earned the outputs match',
    'M5096': r'ATTACK: a deduction refused a draft on its own',
    'M5097': r'ATTACK: a deduction refused a draft on its own',
    'M5098': r'ATTACK: a deduction refused a draft on its own',
    'M5099': r'ATTACK: the rubric weight W_OUTPUTS_MATCH is not 15',
    'M5100': r'ATTACK: the rubric weight W_NO_UNCERTAINTY is not 15',
    'M5101': r'ATTACK: the rubric weight W_EXAMPLES is not 10',
    'M5102': r'ATTACK: the deduction for unmatched outputs is not named outputs-not-matched',
    'M5103': r'ATTACK: the deduction for uncertainty notes is not named uncertainty-notes',
    'M5104': r'ATTACK: the deduction for missing examples is not named no-examples',
    'M5105': r'ATTACK: compile without a program source fell back to another source',
    'M5106': r'ATTACK: the lift report could not be written and compile went on',
    'M5107': r'ATTACK: the generation transcript could not be written and compile went on',
    'M5108': r'ATTACK: a triple with no approval token verified',
    'M5109': r'ATTACK: an unrecognized invocation did not exit 2',
    'M5110': r'ATTACK: an author program failing its example was compiled',
    'M5111': r'ATTACK: an author program failing its example was compiled',
    'M5112': r'ATTACK: approve --reject wrote an approval',
})


# enable-gaps EG-4 lane I-D2 (ids M5130-M5137, block M5130-M5149)
ATTACK_MARKERS.update({
    'M5130': r'ATTACK: a repeated \-\-spent-store was accepted',
    'M5131': r'ATTACK: an audit-runs without \-\-spent-store was parsed',
    'M5132': r'ATTACK: an audit-runs without \-\-run-ledger was parsed',
    'M5133': r'ATTACK: a symlink in \-\-envelopes was followed',
    'M5134': r'ATTACK: two different envelopes with one id were audited',
    'M5135': r'ATTACK: an unverifiable file in \-\-envelopes was skipped',
    'M5136': r'ATTACK: an audit ran without the operator key',
    'M5137': r'ATTACK: records naming a different envelope digest audited clean',
})


# enable-gaps EG-4 lane I-E (ids M5150-M5170, block M5150-M5209).
ATTACK_MARKERS.update({
    'M5150': r'ATTACK: `--generator cmd:` with no path was accepted',
    'M5151': r'ATTACK: `--generator ai:` with no model was accepted',
    'M5152': r'ATTACK: an unknown generator spec was accepted',
    'M5153': r'ATTACK: an `ai:` generator was accepted by a build without the ai feature',
    'M5154': r'ATTACK: an answer over the candidate cap became a candidate',
    'M5155': r'ATTACK: an answer over the candidate cap became a candidate',
    'M5156': r"ATTACK: a failing generator's output became a candidate",
    'M5157': r'ATTACK: an ai: generator whose call failed yielded a candidate',
    'M5158': r'ATTACK: an ai: generator past its deadline yielded a candidate',
    'M5159': r"ATTACK: a generator's reported tokens were not counted as reported",
    'M5160': r'ATTACK: a program needing exec was granted it under a ceiling with exec none',
    'M5161': r"ATTACK: a program above the ceiling's label was granted",
    'M5162': r'ATTACK: a program needing net was granted it under a ceiling with no net hosts',
    'M5163': r'ATTACK: an axis the program does not use was granted',
    'M5164': r'ATTACK: a source that does not parse declared fewer than every effect',
    'M5165': r'ATTACK: a program with no `fn main` was read as having an entry',
    'M5166': r'ATTACK: a program with an unclosed brace type-checked under the mock',
    'M5167': r'ATTACK: a program declaring more than its grant was admitted',
    'M5168': r'ATTACK: an unknown --risk word "[a-z]*" was read as a risk tier',
    'M5169': r'ATTACK: a stub program the confidence gate refuses was resolved',
    'M5170': r'ATTACK: a NotAdmissible refusal does not exit 8',
})

# enable-gaps EG-2 review fixes (ids M5210-M5211, block M5210-M5219). M5211 matches its test's own
# assertion text (a false finding, not an attack getting through; precedent M02/M03/M5054).
ATTACK_MARKERS.update({
    'M5210': r'ATTACK: EGR-1 a terminal walk listed more than TREE_MANIFEST_BYTES of names with no stop',
    'M5211': r'EGR-3: a journaled write to an over-cap path was also reported as unattributed-change',
})

# tuple-patterns TP-1..TP-4 (ids M5220-M5228, block M5220-M5239)
ATTACK_MARKERS.update({
    'M5220': r'ATTACK: a tuple pattern component of the wrong type checked clean',
    'M5221': r'ATTACK: a tuple pattern component of the wrong type checked clean',
    'M5222': r'ATTACK: a nested tuple pattern of the wrong shape checked clean',
    'M5226': r'ATTACK: a tuple pattern component of the wrong type checked clean',
    'M5227': r'ATTACK: a tuple pattern component of the wrong type checked clean',
    'M5223': r'ATTACK: a nested tuple pattern of the wrong shape checked clean',
    'M5224': r'ATTACK: a nested tuple pattern of the wrong shape checked clean',
    'M5225': r'ATTACK: a tuple pattern in a struct field checked clean',
    'M5228': r'ATTACK: a valid tuple match was refused \[tp_w2\]',
    'M5229': r'ATTACK: a tuple pattern component of the wrong type checked clean',
    'M5230': r'ATTACK: a tuple pattern component of the wrong type checked clean',
    'M5231': r'ATTACK: a valid tuple match was refused \[tp_k20\]',
})

# release-contract RC-2..RC-5 (ids M5260-M5268, block M5260-M5279)
ATTACK_MARKERS.update({
    'M5260': r'ATTACK: the card text changed without a card version bump',
    'M5261': r'ATTACK: axon card does not print its card version',
    'M5262': r'ATTACK: a behaviour change shipped without a MINOR bump',
    'M5263': r'ATTACK: a card change shipped without a MINOR bump',
    'M5264': r'ATTACK: a tag was accepted that is not the released version',
    'M5265': r'ATTACK: a tag was accepted that is not the released version',
    'M5266': r'ATTACK: a newly refused tracked program shipped without a behaviour change',
    'M5267': r"ATTACK: a released card version's sha was rewritten",
    'M5268': r'ATTACK: the release ledger hides a behaviour change from the compat diff',
    # [REVISED: impl audit 2026-11-11] M5269-M5274
    'M5269': r'ATTACK: a near-miss behaviour marker',
    'M5270': r'ATTACK: a malformed release heading',
    'M5271': r'ATTACK: a card change was not named in the CHANGELOG \(released\)',
    'M5272': r'ATTACK: a card change was not named in the CHANGELOG \(unreleased\)',
    'M5273': r'ATTACK: a card change was not named in the CHANGELOG \(`card 30`\)',
    'M5274': r'ATTACK: a truncated compat sweep was accepted',
})

# checker-soundness-5 CS5-1..CS5-5 (ids M5240-M5249 and checker-soundness-4's M4719)
ATTACK_MARKERS.update({
    'M5240': r'ATTACK: a struct or variant pattern field of the wrong type checked clean',
    'M5241': r'ATTACK: a struct or variant pattern field of the wrong type checked clean',
    'M5242': r'ATTACK: a sub-pattern of a tuple pattern of the wrong type checked clean',
    # f30 (`S::C { o: Some(x) }`, `let y: u8 = x`) precedes g03 in the controls.
    'M5243': r'ATTACK: a valid pattern match was refused \[cs5_(f30|g03)\]',
    'M5248': r'ATTACK: a valid pattern match was refused \[cs5_a15\]',
    'M5244': r'ATTACK: a typed lambda param of the wrong type checked clean',
    # l02/l12 (`|x: u8|` given an int literal) precede l13 in the controls.
    'M5245': r'ATTACK: a valid pattern match was refused \[cs5_l(02|12|13|16|19)\]',
    'M5246': r'ATTACK: a tuple pattern on a late-resolved subject checked clean',
    'M5247': r'ATTACK: a valid pattern match was refused \[cs5_a26\]',
    'M5250': r'ATTACK: a valid call through a fn value was refused \[snd_lambda_alias\]',
    'M4719': r'ATTACK: a pattern of another enum checked clean',
    'M5249': r'ATTACK: a pattern of another enum checked clean',
    'M5251': r'ATTACK: a pattern of another enum checked clean \[(k1|w2|w3|w4)\]: a valid match was refused',
    'M5252': r'ATTACK: a pattern of another enum checked clean \[w1\]: a valid match was refused',
    'M5253': r'ATTACK: a tuple pattern on a late-resolved subject checked clean \[c3\]',
})

# authoring-gap AG-1/AG-2 (ids M5280-M5299)
ATTACK_MARKERS.update({
    'M5280': r'ATTACK: AG-2 habit `is` gave no help',
    'M5281': r'ATTACK: AG-2 habit `record` gave no help',
    'M5282': r'ATTACK: AG-2 habit `repeat` gave no help',
    'M5283': r'ATTACK: AG-2 habit `suffix` gave no help',
    'M5284': r'ATTACK: AG-2 habit `fn_value` gave no help',
    'M5285': r'ATTACK: AG-2 habit `fn_nested` gave no help',
    'M5286': r'ATTACK: AG-2 habit `brace` gave no help',
    'M5287': r'ATTACK: AG-2 habit `type_in_fn` gave no help',
    'M5288': r'ATTACK: AG-2 habit `type_brace` gave no help',
    'M5289': r'ATTACK: AG-2 habit `pow` gave no help',
    'M5290': r'ATTACK: AG-2 habit `deref` gave no help',
    'M5291': r'ATTACK: AG-2 `record` took the dict row',
    'M5292': r'ATTACK: AG-2 `record` took the walrus row',
    'M5293': r'ATTACK: AG-2 `type_brace` fired on `let x \{`',
    'M5294': r'ATTACK: AG-2 `fn_nested` fired mid-expression',
    'M5295': r'ATTACK: AG-2 `repeat` fired on an index',
    'M5296': r'ATTACK: AG-2 `suffix` fired on a name before a type',
    'M5297': r"ATTACK: the card's habit rows are not the fixture's rows",
    'M5298': r"ATTACK: the card's habit rows are not the fixture's rows",
    'M5299': r'ATTACK: the card text changed without a card version bump',
})

# generation levers LV-1 `axon grammar` (ids M5300-M5304, M5309-M5310)
ATTACK_MARKERS.update({
    'M5300': r'ATTACK: axon grammar printed nothing',
    'M5301': r'ATTACK: recognizer treats \? as \*',
    'M5302': r'ATTACK: grammar dropped an accepted construct',
    'M5303': r'ATTACK: grammar accepts text the parser rejects',
    'M5304': r'ATTACK: grammar over MAX_GRAMMAR_BYTES: a 16,385-byte grammar was not refused',
    'M5309': r'ATTACK: grammar accepts text the parser rejects',
    'M5310': r'ATTACK: grammar accepts text the parser rejects',
})

# generation-levers LV-3 (ids M5305-M5308)
ATTACK_MARKERS.update({
    'M5305': r'ATTACK: auto kept a section no rule selected',
    'M5306': r'ATTACK: the safety net did not add `json` after E0001 `json_prase`',
    'M5307': r'ATTACK: --card-sections full changed the card',
    'M5308': r'ATTACK: kept sections are not in card order',
})

# xlang-route XL-3 (ids M5320-M5322)
ATTACK_MARKERS.update({
    'M5320': r'ATTACK: repair prompt dropped the reference section',
    'M5321': r'ATTACK: reference program over cap',
    'M5322': r'ATTACK: None rendered a reference section',
})

# axon-jobctl's request to end and its orphan calls (ids M5340-M5348)
ATTACK_MARKERS.update({
    'M5340': r"ATTACK: the orphan \(pid \d+\) of a job whose leader lives is not the leader's child",
    'M5341': r"ATTACK: the orphan \(pid \d+\) of a job whose leader lives is not the leader's child",
    'M5342': r'ATTACK: a leader that could not be made a subreaper was started',
    'M5343': r"ATTACK: the terminated job's grandchild \(pid \d+\) was not asked to end",
    'M5344': r'ATTACK: a leader outside its own group \(pid \d+\) was not asked to end',
    'M5345': r'ATTACK: the daemon \(pid \d+\) was not killed',
    'M5346': r'ATTACK: the daemon \(pid \d+\) was not killed',
    'M5347': r'ATTACK: the daemon \(pid \d+\) was killed and not reaped',
    'M5348': r'ATTACK: a command name stood in for the parent and the group',
})

# FI-96: Forge documents attached to a registered experiment (ids M5360-M5367)
ATTACK_MARKERS.update({
    'M5360': r'ATTACK: a request under a replaced plan_ref, its profile naming the current plan was attached',
    'M5361': r'ATTACK: a profile naming another experiment was attached',
    'M5362': r'ATTACK: a store whose ledger, head and anchor were deleted but whose forge-experiment-profiles/ remained reissued its history',
    'M5363': r'ATTACK: a store whose ledger, head and anchor were deleted but whose forge-performance-reports/ remained reissued its history',
    'M5364': r'ATTACK: a store whose ledger, head and anchor were deleted but whose forge-evidence-payloads/ remained reissued its history',
    'M5365': r'ATTACK: a store whose ledger, head and anchor were deleted but whose forge-experiment-profiles/ remained reissued its history',
    'M5366': r'ATTACK: a store whose ledger, head and anchor were deleted but whose forge-performance-reports/ remained reissued its history',
    'M5367': r'ATTACK: a store whose ledger, head and anchor were deleted but whose forge-evidence-payloads/ remained reissued its history',
})
