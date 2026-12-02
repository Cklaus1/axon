# Forge Semantic profile

The Semantic profile is Axon Forge v0.3, byte for byte.

- Normative text: the v0.3 package pinned in `integration/INPUT_LOCK.json` (`Axon_Forge_Build_Files_v0_3.zip`, sha256 `e126f400a40829303b0007c2a0a6de4da219de7f7df7bf8c06e21f7c4718baa7`).
- v0.4 does not copy, edit or restate any v0.3 file. If this document and v0.3 disagree, v0.3 governs the Semantic profile.
- v0.3 schema `$id` values (`https://axon-forge/spec/v0.3/...`), the `axon.forge.*` wire names, the v0.3 conformance vectors C001-C015 and the Cortex v0.23 gates `G*-r23-*` stay valid and unchanged.
- Cortex v0.23 keeps pinning Forge at `0.3.0` (`forge-cortex-binding.schema.json` has `forge_version: "0.3.0"`). A consumer that needs only program semantics has no reason to move to v0.4.

## Naming

"Axon Forge" in v0.3 and in Cortex v0.23 means this profile. New text SHOULD say "Forge Semantic" when it means program semantics specifically and "Forge" when it means the whole compiler.

## Use by the Intelligence profile

- Guard SHOULD compare changes with `SemanticDiff` where a frontend lowers to SIR, and fall back to text and test evidence otherwise.
- A ForgePrimitive whose implementation is source code MAY be built through a `BuildProgram` and carry the resulting `BuildGraph` identity.
- `CapabilityRequest` and `ResourceProjection` are reused unchanged.
