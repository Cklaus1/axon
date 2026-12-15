#!/usr/bin/env python3
"""sync_film_studio_nas.py — Clean, resumable Hugging Face downloader for the
Max Film Studio Pack, targeting /mnt/nas/AI-Dev/models/film-studio/ with zero
local NVMe cache bloat.

This script downloads a curated list of Hugging Face repositories required for
an end-to-end AI filmmaking pipeline, sorted smallest to largest so that
downstream fast-model dependencies land first. It writes a manifest after every
repo completion and supports CLI filtering, dry-run, and a hermetic self-test
using a temporary directory and mocked downloader.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional


# Ordered smallest to largest so fast models land first
MAX_STUDIO_REPOS: List[Dict[str, str]] = [
    {"dept": "10_vfx", "subdir": "MatAnyone", "repo_id": "PeiqingYang/MatAnyone", "role": "video_matting"},
    {"dept": "07_voice", "subdir": "Kokoro-82M", "repo_id": "hexgrad/Kokoro-82M", "role": "fast_tts"},
    {"dept": "04_3d_layout", "subdir": "Depth-Anything-V2-Large", "repo_id": "depth-anything/Depth-Anything-V2-Large", "role": "depth_estimation"},
    {"dept": "10_vfx", "subdir": "sam2.1-hiera-large", "repo_id": "facebook/sam2.1-hiera-large", "role": "video_segmentation_roto"},
    {"dept": "04_3d_layout", "subdir": "TRELLIS-image-large", "repo_id": "microsoft/TRELLIS-image-large", "role": "image_to_3d_assets"},
    {"dept": "10_vfx", "subdir": "ic-light", "repo_id": "lllyasviel/ic-light", "role": "relighting"},
    {"dept": "07_voice", "subdir": "VibeVoice-1.5B", "repo_id": "microsoft/VibeVoice-1.5B", "role": "expressive_dialogue_tts"},
    {"dept": "08_music", "subdir": "ACE-Step-v1-3.5B", "repo_id": "ACE-Step/ACE-Step-v1-3.5B", "role": "long_form_film_score"},
    {"dept": "07_voice", "subdir": "chatterbox", "repo_id": "ResembleAI/chatterbox", "role": "emotional_voice_acting_tts"},
    {"dept": "11_upscale", "subdir": "SeedVR2-3B", "repo_id": "ByteDance-Seed/SeedVR2-3B", "role": "video_4k_upscaling_fast"},
    {"dept": "09_foley", "subdir": "HunyuanVideo-Foley", "repo_id": "tencent/HunyuanVideo-Foley", "role": "video_to_audio_foley"},
    {"dept": "03_continuity", "subdir": "Wan2.1-VACE-1.3B", "repo_id": "Wan-AI/Wan2.1-VACE-1.3B", "role": "ref_to_video_continuity_fast"},
    {"dept": "09_foley", "subdir": "MMAudio", "repo_id": "hkchengrex/MMAudio", "role": "video_to_audio_foley_v2a"},
    {"dept": "11_upscale", "subdir": "SeedVR2-7B", "repo_id": "ByteDance-Seed/SeedVR2-7B", "role": "video_4k_upscaling_cinema"},
    {"dept": "04_3d_layout", "subdir": "Hunyuan3D-2", "repo_id": "tencent/Hunyuan3D-2", "role": "high_detail_3d_assets"},
    {"dept": "03_continuity", "subdir": "Wan2.1-VACE-14B", "repo_id": "Wan-AI/Wan2.1-VACE-14B", "role": "ref_to_video_continuity_cinema"},
    {"dept": "02_storyboard", "subdir": "FLUX.2-klein-4B", "repo_id": "black-forest-labs/FLUX.2-klein-4B", "role": "storyboard_keyframes_flux2"},
    {"dept": "02_storyboard", "subdir": "Z-Image-Turbo", "repo_id": "Tongyi-MAI/Z-Image-Turbo", "role": "storyboard_keyframes_fast"},
    {"dept": "05_core_video", "subdir": "Wan2.2-TI2V-5B-Diffusers", "repo_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "role": "core_video_ti2v_5b"},
    {"dept": "06_acting_lipsync", "subdir": "LivePortrait", "repo_id": "KwaiVGI/LivePortrait", "role": "facial_retargeting"},
    {"dept": "06_acting_lipsync", "subdir": "MuseTalk", "repo_id": "TMElyralab/MuseTalk", "role": "realtime_lip_sync"},
    {"dept": "06_acting_lipsync", "subdir": "LatentSync-1.6", "repo_id": "ByteDance/LatentSync-1.6", "role": "diffusion_singing_lip_sync"},
    {"dept": "06_acting_lipsync", "subdir": "hallo3", "repo_id": "fudan-generative-ai/hallo3", "role": "singing_portrait_animator"},
    {"dept": "06_acting_lipsync", "subdir": "Wan2.2-S2V-14B", "repo_id": "Wan-AI/Wan2.2-S2V-14B", "role": "music_video_sound_to_video_14b"},
    {"dept": "05_core_video", "subdir": "Wan2.1-T2V-14B-Diffusers", "repo_id": "Wan-AI/Wan2.1-T2V-14B-Diffusers", "role": "core_video_t2v_14b"},
    {"dept": "12_editorial_qa", "subdir": "larger_clap_music_and_speech", "repo_id": "laion/larger_clap_music_and_speech", "role": "audio_taste_critic"},
    {"dept": "08_music", "subdir": "musicgen-medium", "repo_id": "facebook/musicgen-medium", "role": "instrumental_bgm_stems"},
    {"dept": "08_music", "subdir": "YuE-s1-7B-anneal-en-cot", "repo_id": "m-a-p/YuE-s1-7B-anneal-en-cot", "role": "suno_like_stage1_song_cot"},
    {"dept": "08_music", "subdir": "DiffRhythm-full", "repo_id": "ASLP-lab/DiffRhythm-full", "role": "suno_like_fast_full_song"},
    {"dept": "08_music", "subdir": "YuE-s2-1B-general", "repo_id": "m-a-p/YuE-s2-1B-general", "role": "suno_like_stage2_acoustic"},
    {"dept": "13_ads_trailers", "subdir": "CatVTON", "repo_id": "zhengchong/CatVTON", "role": "virtual_tryon_fashion_ads"},
    {"dept": "13_ads_trailers", "subdir": "UNO", "repo_id": "bytedance-research/UNO", "role": "multi_subject_product_placement"},
    {"dept": "07_voice", "subdir": "F5-TTS", "repo_id": "SWivid/F5-TTS", "role": "zero_shot_spokesperson_voice_clone"},
    {"dept": "12_editorial_qa", "subdir": "Qwen2.5-VL-7B-Instruct", "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct", "role": "ad_trailer_hook_ctr_critic"},
    {"dept": "13_ads_trailers", "subdir": "OmniGen2", "repo_id": "OmniGen2/OmniGen2", "role": "exact_product_placement_compositing"},
    {"dept": "13_ads_trailers", "subdir": "Qwen-Image", "repo_id": "Qwen/Qwen-Image", "role": "ad_typography_posters_thumbnails"},
    {"dept": "13_ads_trailers", "subdir": "Qwen-Image-Edit", "repo_id": "Qwen/Qwen-Image-Edit", "role": "ad_variant_edit_multiaspect_outpaint"},
]

LOCAL_EXISTING_FILM_REPOS: Dict[str, str] = {
    "FLUX.2-klein-4B": "local/existing/FLUX.2-klein-4B",
    "Z-Image-Turbo": "local/existing/Z-Image-Turbo",
    "sdxl-turbo": "local/existing/sdxl-turbo",
    "Wan2.1-T2V-14B-Diffusers": "local/existing/Wan2.1-T2V-14B-Diffusers",
    "Wan2.2-TI2V-5B-Diffusers": "local/existing/Wan2.2-TI2V-5B-Diffusers",
    "MiniMax-H3": "local/existing/MiniMax-H3",
    "LivePortrait": "local/existing/LivePortrait",
    "MuseTalk": "local/existing/MuseTalk",
    "faster-whisper-small.en": "local/existing/faster-whisper-small.en",
}

MANIFEST_FILENAME = "FILM_STUDIO_MANIFEST.json"


def assert_mount_ready(mount_root: Path, allow_nonmount: bool = False) -> None:
    """Raise RuntimeError if not allow_nonmount and not os.path.ismount(str(mount_root))."""
    if not allow_nonmount and not os.path.ismount(str(mount_root)):
        raise RuntimeError(f"Mount root is not a mount point: {mount_root}")


def get_disk_bytes(path: Path) -> int:
    """Calculate size of directory in bytes."""
    if not path.exists():
        return 0
    total = 0
    for entry in os.scandir(path):
        if entry.is_file(follow_symlinks=False):
            total += entry.stat(follow_symlinks=False).st_size
        elif entry.is_dir(follow_symlinks=False):
            total += get_disk_bytes(Path(entry.path))
    return total


def write_json_atomic(path: Path, data: Dict) -> None:
    """Write JSON atomically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def run_download(
    target_root: Path,
    mount_root: Path,
    status_out: Path,
    max_workers: int,
    repos_filter: Optional[List[str]],
    allow_nonmount: bool,
    dry_run: bool,
    download_fn: Optional[Callable] = None,
) -> Dict:
    """Main execution loop to download Hugging Face repositories."""
    assert_mount_ready(mount_root, allow_nonmount=allow_nonmount)
    
    # Redirect HF cache to target_root / '.hf_cache'
    hf_cache_dir = target_root / ".hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    
    os.environ["HF_HOME"] = str(target_root)
    os.environ["HF_DATASETS_CACHE"] = str(hf_cache_dir / "datasets")
    os.environ["HF_HUB_CACHE"] = str(hf_cache_dir / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_cache_dir / "transformers")
    
    manifest_path = target_root / MANIFEST_FILENAME
    
    # Load existing manifest or initialize
    completed = []
    failed = []
    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                existing = json.load(f)
                completed = existing.get("completed", [])
                failed = existing.get("failed", [])
        except Exception:
            pass
            
    completed_ids = {r.get("repo_id") for r in completed}
    failed_ids = {r.get("repo_id") for r in failed}
    
    # Identify candidate pending repos
    pending = []
    for repo in MAX_STUDIO_REPOS:
        if repo["repo_id"] not in completed_ids:
            pending.append(repo)
            
    # Apply CLI filter
    to_run = []
    for repo in pending:
        if repos_filter:
            # Filter by repo_id or subdir
            match = repo["repo_id"] in repos_filter or repo["subdir"] in repos_filter
            if not match:
                continue
        to_run.append(repo)
        
    start_time = time.time()
    total_count = len(to_run)
    
    if download_fn is None:
        try:
            from huggingface_hub import snapshot_download
            def _default_download(repo_id: str, local_dir: str, cache_dir: str, max_workers: int):
                snapshot_download(repo_id=repo_id, local_dir=local_dir, cache_dir=cache_dir, max_workers=max_workers)
            download_fn = _default_download
        except ImportError:
            if not dry_run:
                raise RuntimeError("huggingface_hub not installed. Run pip install huggingface_hub.")
            def download_fn(repo_id: str, local_dir: str, cache_dir: str, max_workers: int):
                pass

    for idx, repo in enumerate(to_run):
        repo_id = repo["repo_id"]
        dept = repo["dept"]
        subdir = repo["subdir"]
        
        dst = target_root / dept / subdir
        dst.mkdir(parents=True, exist_ok=True)
        
        print(f"[{idx+1}/{total_count}] Downloading {repo_id} -> {dept}/{subdir} (role: {repo['role']})")
        
        if dry_run:
            print(f"  DRY-RUN: Skipping actual download.")
            continue
            
        repo_start = time.time()
        success = False
        last_error = ""
        
        # Per-repo retry (2 tries)
        for attempt in range(2):
            try:
                download_fn(repo_id=repo_id, local_dir=str(dst), cache_dir=str(hf_cache_dir), max_workers=max_workers)
                success = True
                break
            except Exception as e:
                last_error = str(e)
                print(f"  Attempt {attempt+1} failed for {repo_id}: {e}")
                time.sleep(1)
                
        repo_elapsed = time.time() - repo_start
        bytes_downloaded = get_disk_bytes(dst)
        
        record = {
            "repo_id": repo_id,
            "dept": dept,
            "subdir": subdir,
            "role": repo["role"],
            "bytes": bytes_downloaded,
            "elapsed_s": repo_elapsed,
            "ts_utc": time.time(),
        }
        
        # Update state lists
        completed = [r for r in completed if r["repo_id"] != repo_id]
        failed = [r for r in failed if r["repo_id"] != repo_id]
        
        if success:
            print(f"  Success in {repo_elapsed:.2f}s ({bytes_downloaded/1e6:.2f} MB)")
            completed.append(record)
        else:
            print(f"  Failed after 2 attempts: {last_error}")
            record["error"] = last_error
            failed.append(record)
            
        # Build updated manifest
        manifest = {
            "completed": completed,
            "failed": failed,
            "pending": [r for r in MAX_STUDIO_REPOS if r["repo_id"] not in {c["repo_id"] for c in completed} and r["repo_id"] not in {f["repo_id"] for f in failed}],
            "max_workers": max_workers,
            "local_existing_repos": LOCAL_EXISTING_FILM_REPOS,
            "target_root": str(target_root),
            "status_out": str(status_out),
        }
        
        # Write manifest and status telemetry after EVERY repo finishes
        write_json_atomic(manifest_path, manifest)
        
        # Calculate global summary for status file
        total_bytes = sum(r["bytes"] for r in completed)
        status_data = {
            "completed_count": len(completed),
            "failed_count": len(failed),
            "pending_count": len(manifest["pending"]),
            "total_downloaded_bytes": total_bytes,
            "last_repo": repo_id,
            "success": success,
            "elapsed_s": time.time() - start_time,
            "ts_utc": time.time(),
        }
        
        # Write to status-out path
        try:
            write_json_atomic(status_out, status_data)
        except Exception as e:
            print(f"  Warning: Failed to write status telemetry to {status_out}: {e}")


def run_self_test() -> None:
    """Run hermetic self-test using TemporaryDirectory and mocked downloader."""
    import tempfile
    
    passed = []
    failed = []
    
    with tempfile.TemporaryDirectory() as tmpdir:
        root_path = Path(tmpdir)
        mock_mount_root = root_path / "mnt"
        mock_target_root = mock_mount_root / "AI-Dev" / "models" / "film-studio"
        mock_status_out = root_path / "telemetry" / "FILM_STUDIO_NAS_DOWNLOAD.json"
        
        mock_mount_root.mkdir(parents=True, exist_ok=True)
        mock_target_root.mkdir(parents=True, exist_ok=True)
        
        # 1. Test Mount Guard Rejection
        try:
            assert_mount_ready(mock_mount_root, allow_nonmount=False)
            failed.append("mount_guard_rejection")
        except RuntimeError:
            passed.append("mount_guard_rejection")
            
        # 1b. Test MAX_STUDIO_REPOS integrity (size, duplicate repo_ids and duplicate subdirs)
        if len(MAX_STUDIO_REPOS) == 37:
            passed.append("repo_count_37")
        else:
            failed.append(f"repo_count_37: expected 37, got {len(MAX_STUDIO_REPOS)}")
            
        repo_ids = [r["repo_id"] for r in MAX_STUDIO_REPOS]
        if len(repo_ids) == len(set(repo_ids)):
            passed.append("no_duplicate_repo_ids")
        else:
            failed.append("no_duplicate_repo_ids: found duplicate repo_ids in MAX_STUDIO_REPOS")
            
        subdirs = [r["subdir"] for r in MAX_STUDIO_REPOS]
        if len(subdirs) == len(set(subdirs)):
            passed.append("no_duplicate_subdirs")
        else:
            failed.append("no_duplicate_subdirs: found duplicate subdirs in MAX_STUDIO_REPOS")
            
        # 2. Mock download_fn that writes a dummy file of size 1024
        download_calls = []
        def mock_download(repo_id: str, local_dir: str, cache_dir: str, max_workers: int) -> None:
            download_calls.append(repo_id)
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            dummy = Path(local_dir) / "model.bin"
            dummy.write_bytes(b"\x00" * 1024)
            
        # 3. Test ordering and download execution (using only first 2 repos to keep it fast)
        run_download(
            target_root=mock_target_root,
            mount_root=mock_mount_root,
            status_out=mock_status_out,
            max_workers=4,
            repos_filter=["MatAnyone", "Kokoro-82M"],
            allow_nonmount=True,
            dry_run=False,
            download_fn=mock_download
        )
        
        # Verify download order
        expected_order = ["PeiqingYang/MatAnyone", "hexgrad/Kokoro-82M"]
        if download_calls == expected_order:
            passed.append("ordering")
        else:
            failed.append(f"ordering: expected {expected_order}, got {download_calls}")
            
        # 4. Verify manifest was written
        manifest_path = mock_target_root / MANIFEST_FILENAME
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as f:
                manifest = json.load(f)
            if len(manifest["completed"]) == 2:
                passed.append("manifest_writing")
            else:
                failed.append(f"manifest_writing: expected 2 completed, got {len(manifest['completed'])}")
        else:
            failed.append("manifest_writing: manifest file not created")
            
        # 5. Verify resume / skip behavior
        # Run again with same filter, should not download anything new (skip already completed)
        download_calls.clear()
        run_download(
            target_root=mock_target_root,
            mount_root=mock_mount_root,
            status_out=mock_status_out,
            max_workers=4,
            repos_filter=["MatAnyone", "Kokoro-82M"],
            allow_nonmount=True,
            dry_run=False,
            download_fn=mock_download
        )
        if len(download_calls) == 0:
            passed.append("resume_skip")
        else:
            failed.append(f"resume_skip: expected 0 new downloads, got {len(download_calls)}")
            
    # Print summary
    summary = {
        "passed": passed,
        "failed": failed,
        "success": len(failed) == 0
    }
    print(json.dumps(summary, indent=2))
    if not summary["success"]:
        sys.exit(1)
    sys.exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Film Studio NAS models from Hugging Face.")
    parser.add_argument("--target-root", default="/mnt/nas/AI-Dev/models/film-studio", help="Target root directory for film studio models.")
    parser.add_argument("--mount-root", default="/mnt/nas/AI-Dev", help="Mount root for safety guard verification.")
    parser.add_argument("--status-out", default="/var/lib/axon-forge/telemetry/FILM_STUDIO_NAS_DOWNLOAD.json", help="Output status JSON path.")
    parser.add_argument("--max-workers", type=int, default=4, help="Number of parallel download workers.")
    parser.add_argument("--repos", help="Optional comma-separated repo_id/subdir filter.")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be downloaded without downloading.")
    parser.add_argument("--self-test", action="store_true", help="Run hermetic self-test and exit.")
    
    args = parser.parse_args()
    
    if args.self_test:
        run_self_test()
        return
        
    repos_filter = None
    if args.repos:
        repos_filter = [r.strip() for r in args.repos.split(",")]
        
    run_download(
        target_root=Path(args.target_root),
        mount_root=Path(args.mount_root),
        status_out=Path(args.status_out),
        max_workers=args.max_workers,
        repos_filter=repos_filter,
        allow_nonmount=False,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()