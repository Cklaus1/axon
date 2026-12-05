use std::fs;
use std::process::Command;

use axon_polyglot::{BuildUnitSpec, LtoMode, MetaBuildDriver, MetaBuildGraph};

#[test]
fn test_wave4_lto_none_thinlto_cache_and_c_local_headers() {
    let tmp = std::env::temp_dir().join(format!(
        "axon_polyglot_wave4_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let src_dir = tmp.join("src");
    let cache_dir = tmp.join("cache");
    fs::create_dir_all(&src_dir).unwrap();

    fs::write(src_dir.join("local_math.h"), "int local_mul_add(int a, int b);\n").unwrap();
    let lib_src = "#include \"local_math.h\"\nint local_mul_add(int a, int b) { return a * b + 7; }\n";
    let main_src = "#include <stdio.h>\n#include \"local_math.h\"\nint main(void) { printf(\"%d\\n\", local_mul_add(6, 7)); return 0; }\n";

    let mut graph = MetaBuildGraph::new("wave4_c_headers");
    graph.add_node("lib", BuildUnitSpec::C { source: lib_src.into() }, vec![]);
    graph.add_node("main", BuildUnitSpec::C { source: main_src.into() }, vec![]);

    // 1. LtoMode::None fast incremental native .o path + local header include path
    let out_none = tmp.join("prog_none");
    let mut driver = MetaBuildDriver::new(&cache_dir);
    driver.lto_config.lto_mode = LtoMode::None;
    driver.lto_config.c_include_dirs.push(src_dir.clone());
    let rec_none = driver
        .build_with_options(&graph, &[], true, Some(&out_none))
        .expect("build --lto none with local C header");
    assert!(out_none.is_file());
    let stdout_none = String::from_utf8(
        Command::new(&out_none).output().unwrap().stdout,
    )
    .unwrap();
    assert_eq!(stdout_none.trim(), "49");
    // Temporary per-build work/ directory must be pruned after build to avoid cache bloat
    assert!(!cache_dir.join(&rec_none.content_digest).join("work").exists());

    // 2. LtoMode::Thin populates lld thinlto_cache under unit_bc_cache/thinlto_cache
    let out_thin = tmp.join("prog_thin");
    driver.lto_config.lto_mode = LtoMode::Thin;
    let _rec_thin = driver
        .build_with_options(&graph, &[], true, Some(&out_thin))
        .expect("build --lto thin with thinlto_cache");
    assert!(cache_dir.join("unit_bc_cache").join("thinlto_cache").is_dir());
    let stdout_thin = String::from_utf8(
        Command::new(&out_thin).output().unwrap().stdout,
    )
    .unwrap();
    assert_eq!(stdout_thin.trim(), "49");

    let _ = fs::remove_dir_all(&tmp);
}
