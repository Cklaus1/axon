"""Binary freshness and atomic-install gate for installed axon binaries.

Solely CPU (CUDA_VISIBLE_DEVICES="" at top). Pure stdlib; no shell=True, eval, or exec.
"""
import os, sys, json, argparse, hashlib, stat, tempfile, shutil
from pathlib import Path
from typing import Optional, Dict, Any
import subprocess
os.environ["CUDA_VISIBLE_DEVICES"] = ""

TARGETS: tuple[Dict[str, Any], ...] = (
    {"name": "axon", "package": "axon-core", "crate_dir": "crates/axon-core", "bin_name": "axon", "installed": "/usr/local/bin/axon", "features": ["smt"]},
    {"name": "axon-polyglot", "package": "axon-polyglot", "crate_dir": "crates/axon-polyglot", "bin_name": "axon-polyglot", "installed": "/usr/local/bin/axon-polyglot", "features": []},
    {"name": "axon-fusen-fast", "package": "axon-fusen-fast", "crate_dir": "crates/axon-fusen-fast", "bin_name": "axon-fusen-fast", "installed": "/usr/local/bin/axon-fusen-fast", "features": []},
)

def latest_source_mtime(crate_dir: Path) -> float:
    if not crate_dir.exists(): return 0.0
    m = 0.0
    for p in list(crate_dir.rglob("*.rs")) + [crate_dir / "Cargo.toml"]:
        try:
            mt = p.stat().st_mtime
            if mt > m: m = mt
        except (OSError, ValueError): pass
    return float(m)

def check_freshness(repo_root: Path, targets: list[Dict[str, Any]] | tuple[Dict[str, Any], ...] = TARGETS) -> dict:
    stale_count, binaries, wrong_acc = 0, [], 0
    for t in targets:
        src_mtime = latest_source_mtime(repo_root / t["crate_dir"])
        bin_path = Path(t["installed"])
        try: bin_mtime = float(bin_path.stat().st_mtime) if bin_path.exists() else 0.0
        except OSError: bin_mtime = 0.0
        is_stale = bool(src_mtime > bin_mtime)
        if is_stale: stale_count += 1
        binaries.append({"name": t["name"], "stale": is_stale, "src_mtime": src_mtime, "bin_mtime": bin_mtime})
    return {"ok": True, "stale_count": stale_count, "binaries": binaries, "wrong_acc": wrong_acc}

def atomic_install_binary(src_bin: Path, dst_bin: Path) -> dict:
    if not src_bin.is_file(): return {"ok": False, "dst": str(dst_bin), "wrong_acc": 1}
    dst_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=dst_bin.parent, prefix=f".{dst_bin.name}.", suffix=".tmp", delete=False) as tf:
            tmp_path = Path(tf.name)
        shutil.copy2(src_bin, tmp_path); tmp_path.chmod(0o755); os.replace(tmp_path, dst_bin)
    except Exception:
        if tmp_path is not None:
            try: tmp_path.unlink(missing_ok=True)
            except OSError: pass
        return {"ok": False, "dst": str(dst_bin), "wrong_acc": 1}
    h = hashlib.sha256()
    with src_bin.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return {"ok": True, "dst": str(dst_bin), "sha256": h.hexdigest(), "wrong_acc": 0}

def sync_binary(repo_root: Path, target: Dict[str, Any], *, dry_run: bool = False) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""; env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    bin_name = target["bin_name"]; package = target.get("package") or target["name"]
    test_cmd = ["cargo", "test", "-p", package, "--lib"]
    if subprocess.run(test_cmd, env=env, cwd=str(repo_root)).returncode != 0: return {"ok": False, "stale": True, "wrong_acc": 0}
    build_cmd = ["cargo", "build", "--release", "-p", package, "--bin", bin_name]
    if target.get("features"): build_cmd += ["--features", ",".join(target["features"])]
    if subprocess.run(build_cmd, env=env, cwd=str(repo_root)).returncode != 0: return {"ok": False, "stale": True, "wrong_acc": 0}
    if dry_run: return {"ok": True, "stale": False, "skipped_install": True}
    res = atomic_install_binary(repo_root / "target" / "release" / bin_name, Path(target["installed"]))
    res["skipped_install"] = False; res["ok"] = bool(res.get("ok", False)); return res

def _self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td) / "repo"; src_dir = repo / "src"; src_dir.mkdir(parents=True); src_file = src_dir / "main.rs"; src_file.write_text("fn main() {}")
        src_time = 1700000000.0; os.utime(src_file, (src_time, src_time))
        fresh_bin = Path(td) / "fresh"; fresh_bin.write_bytes(b"old"); os.utime(fresh_bin, (src_time + 100, src_time + 100))
        stale_bin = Path(td) / "stale"; stale_bin.write_bytes(b"new"); os.utime(stale_bin, (src_time - 100, src_time - 100))
        missing_bin = Path(td) / "missing"
        chk_f = check_freshness(repo, [{"name": "a", "crate_dir": "src", "bin_name": "b", "installed": str(fresh_bin)}])
        chk_s = check_freshness(repo, [{"name": "s", "crate_dir": "src", "bin_name": "b", "installed": str(stale_bin)}])
        chk_m = check_freshness(repo, [{"name": "m", "crate_dir": "src", "bin_name": "b", "installed": str(missing_bin)}])
        inst_src = Path(td) / "src.bin"; inst_src.write_bytes(b"new_bin"); inst_dst = Path(td) / "dst.bin"
        inst_res = atomic_install_binary(inst_src, inst_dst)
        fail_res = atomic_install_binary(Path(td) / "missing.bin", inst_dst)
        ok = chk_f["ok"] and chk_f["stale_count"] == 0 and chk_s["ok"] and chk_s["stale_count"] == 1 and chk_m["ok"] and chk_m["stale_count"] == 1
        assert ok and inst_res["ok"] and inst_dst.is_file() and (inst_dst.stat().st_mode & stat.S_IXUSR) and fail_res["wrong_acc"] == 1
        print(json.dumps({"self_test": "ok", "stale_count": chk_s["stale_count"]}))
        return 0

def main() -> int:
    parser = argparse.ArgumentParser(description="Sync installed axon binaries with atomicity & freshness checks.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true"); group.add_argument("--check", action="store_true"); group.add_argument("--sync", action="store_true")
    parser.add_argument("--only", type=str, default=None); parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    if args.self_test: return _self_test()
    if args.check: print(json.dumps(check_freshness(repo_root))); return 0
    if args.sync:
        targets = TARGETS
        if args.only:
            targets = tuple(t for t in TARGETS if t["name"] in args.only.split(","))
            if not targets:
                print(json.dumps({"ok": False, "error": f"--only matched no targets: {args.only}", "results": [], "wrong_acc": 1})); return 1
        chk = check_freshness(repo_root, targets); results = []
        if chk["stale_count"] > 0:
            for t in chk["binaries"]:
                if t["stale"]: results.append(sync_binary(repo_root, next(x for x in targets if x["name"] == t["name"]), dry_run=args.dry_run))
        print(json.dumps({"ok": all(r.get("ok", False) for r in results) if results else True, "results": results})); return 0 if (not results or all(r.get("ok", False) for r in results)) else 1
    return 0

if __name__ == "__main__": sys.exit(main())