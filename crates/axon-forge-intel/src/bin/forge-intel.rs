//! `forge-intel`: the command line of the Forge Intelligence profile.
//!
//! No verb is implemented in this build; the verbs arrive with spec item
//! FI-11. Every invocation prints the usage text and exits 2 (usage).

const USAGE: &str = "\
usage: forge-intel <verb> [arguments]

No verb is implemented in this build (tasks/forge-intel-spec.md FI-11).
JSON in, JSON out. Exit 0 on success, 2 on usage, 3 on refusal.
";

fn main() {
    eprint!("{USAGE}");
    std::process::exit(2);
}
