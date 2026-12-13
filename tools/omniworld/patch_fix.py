#!/usr/bin/env python3
"""Apply the two surgical patches to cereworld_aaa_taste_distiller_and_ablation.py."""
import pathlib

p = pathlib.Path("tools/omniworld/cereworld_aaa_taste_distiller_and_ablation.py")
src = p.read_text()

# --- Patch 1: _run_vjepa_motion_on_clip ---
old_vjepa = '''        rpc = json.dumps({"slot": "motion", "path": f"/v1/media/files/{tmp_clip.name}", "device": "cuda:0", "num_frames": 16})
        bus_py = THIS_DIR / "cereomni_sensory_bus.py"
        # Use torch venv if sensory bus prefers it, else current python
        py_bin = "/var/lib/axon-forge/venvs/omni-sensory/bin/python"
        if not Path(py_bin).is_file():
            py_bin = sys.executable
        res = subprocess.run(
            [py_bin, str(bus_py), "--rpc-json", rpc],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if res.returncode != 0:
            return {"ok": False, "error": (res.stderr or res.stdout or "rpc_failed")[-220:]}
        obj = _extract_json_obj(res.stdout)'''

new_vjepa = '''        obj = run_slot_via_venv({
            "slot": "motion",
            "path": f"/v1/media/files/{tmp_clip.name}",
            "device": "cuda:0",
            "num_frames": 16,
        }, timeout_s=90)'''

assert old_vjepa in src, "ERROR: old_vjepa block not found"
src = src.replace(old_vjepa, new_vjepa, 1)

# --- Patch 2: _run_clap_audio_on_video evaluate_audio_taste call ---
old_clap = '''        ares = evaluate_audio_taste(
            str(tmp_wav),
            kind="bgm",
            biome=biome,
            use_omni=False,
        )'''

new_clap = '''        ares = evaluate_audio_taste(
            f'/v1/media/files/{tmp_wav.name}',
            kind="bgm",
            mode="fast",
            target_biome=biome,
        )'''

assert old_clap in src, "ERROR: old_clap block not found"
src = src.replace(old_clap, new_clap, 1)

p.write_text(src)
print("PATCH OK")
