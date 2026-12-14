//! `axon-lean` CLI: Lean 4 -> native via the Axon meta compiler.
//!
//! Subcommands:
//!   translate  T2: Lean .lean -> Rust .rs (decidable subset)
//!   lower      T1: LeanDeclsWire JSON -> PolyModule IR JSON
//!   emit-ll    T1: LeanDeclsWire JSON -> LLVM IR .ll
//!   compile    T2 end-to-end: .lean -> .rs -> native .so via axon-polyglot

use std::path::PathBuf;

use axon_lean::{lower_lean_decls_json, translate_lean_to_rust};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: axon-lean <translate|lower|emit-ll|compile> ...");
        std::process::exit(2);
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];

    match cmd {
        "translate" => {
            // translate <in.lean> <out.rs> [module]
            if rest.len() < 2 {
                eprintln!("usage: axon-lean translate <in.lean> <out.rs> [module]");
                std::process::exit(2);
            }
            let src = std::fs::read_to_string(&rest[0]).expect("read lean file");
            let module = rest.get(2).cloned().unwrap_or_else(|| {
                PathBuf::from(&rest[0])
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "lean_mod".into())
            });
            match translate_lean_to_rust(&src, &module) {
                Ok(rust) => {
                    std::fs::write(&rest[1], rust).expect("write rust file");
                    println!("OK translated {} -> {}", rest[0], rest[1]);
                }
                Err(e) => {
                    eprintln!("T2 translation failed: {e}");
                    std::process::exit(1);
                }
            }
        }
        "lower" => {
            // lower <decls.json> <out_ir.json>
            if rest.len() < 2 {
                eprintln!("usage: axon-lean lower <decls.json> <out_ir.json>");
                std::process::exit(2);
            }
            let json = std::fs::read_to_string(&rest[0]).expect("read wire json");
            let (module, report) = lower_lean_decls_json(&json).expect("lower");
            std::fs::write(&rest[1], module.to_json_pretty().expect("to_json")).expect("write ir");
            println!(
                "OK lowered {} decls, rejected {} unsound, skipped {}",
                report.lowered.len(),
                report.rejected_unsound.len(),
                report.skipped.len()
            );
            for r in &report.rejected_unsound {
                eprintln!("SOUNDNESS GATE rejected: {r}");
            }
        }
        "emit-ll" => {
            // emit-ll <decls.json> <out.ll>
            if rest.len() < 2 {
                eprintln!("usage: axon-lean emit-ll <decls.json> <out.ll>");
                std::process::exit(2);
            }
            let json = std::fs::read_to_string(&rest[0]).expect("read wire json");
            let (module, _report) = lower_lean_decls_json(&json).expect("lower");
            let ll = axon_polyglot::emit_llvm_ir(&module).expect("emit llvm");
            std::fs::write(&rest[1], ll).expect("write ll");
            println!("OK emitted LLVM IR -> {}", rest[1]);
        }
        "compile" => {
            // compile <in.lean> <out.so> — T2 end-to-end via axon-polyglot rust frontend
            if rest.len() < 2 {
                eprintln!("usage: axon-lean compile <in.lean> <out.so>");
                std::process::exit(2);
            }
            let src = std::fs::read_to_string(&rest[0]).expect("read lean file");
            let module = PathBuf::from(&rest[0])
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "lean_mod".into());
            let rust = translate_lean_to_rust(&src, &module).expect("T2 translate");
            // Build a throwaway cargo workspace so the existing Rust frontend
            // (manifest-based) can compile the translated source.
            let work = std::env::temp_dir().join(format!("axon_lean_compile_{}", std::process::id()));
            let pkg = work.join("pkg");
            std::fs::create_dir_all(pkg.join("src")).expect("mkdir work");
            let rs_path = pkg.join("src").join(format!("{module}.rs"));
            // The Rust frontend links through an executable bin target; emit a
            // `main.rs` that re-exports the translated module so the existing
            // pipeline (cargo metadata -> bin target -> LTO -> .so) is reused.
            std::fs::write(&rs_path, rust).expect("write rs");
            std::fs::write(
                pkg.join("src").join("main.rs"),
                format!("#[path = \"{module}.rs\"]\nmod {module};\n\nfn main() {{\n    // T2 artifact is a library; main exists only to satisfy the bin-target linker.\n    let _ = {module}::main_marker();\n}}\n"),
            )
            .expect("write main.rs");
            std::fs::write(
                pkg.join("Cargo.toml"),
                format!("[package]\nname = \"{module}_t2\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
            )
            .expect("write manifest");
            let opts = axon_polyglot::FullProgramOptions {
                cache_dir: work.join("cache"),
                ..Default::default()
            };
            // The rust frontend links an executable; for the Lean path we want a
            // dlopen-able `.so`, so compile the bin and then rebuild a shared
            // object from the same translated source with clang -shared.
            let exe_out = work.join(format!("{module}_t2_bin"));
            let receipt = axon_polyglot::compile_rust_workspace(&pkg, Some(&exe_out), &opts)
                .expect("compile rust workspace");
            let so_path = std::path::Path::new(&rest[1]);
            // Compile the translated Rust to a cdylib with rustc directly
            // (clang cannot parse .rs); this yields the dlopen-able `.so`.
            let status = std::process::Command::new("rustc")
                .args(["--edition", "2021", "-C", "opt-level=3", "--crate-type", "cdylib", "-o"])
                .arg(so_path)
                .arg(&rs_path)
                .status()
                .expect("run rustc cdylib");
            if !status.success() {
                eprintln!("clang -shared failed");
                std::process::exit(1);
            }
            println!(
                "OK compiled Lean -> native: {} (bin receipt: {}, shared lib: {})",
                rest[1],
                receipt.output_path.display(),
                so_path.display()
            );
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
