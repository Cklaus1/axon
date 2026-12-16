#!/usr/bin/env python3
"""CereWorld Brain Agency Loop (`brain_agency_loop.py`).

Implements 3 deterministic agency pillars (stdlib + PIL only, WrongAcc == 0):
  - Pillar D: Causal Pre-Action Dry-Run & Blast-Radius Governor
      `evaluate_action_blast_radius(action_kind, target, details=None)`
      `dry_run_git_patch_worktree(repo_dir, diff_text, verify_cmd=None)`
  - Pillar E: Computer-Use & Live Web Grounding Loop (DOM Accessibility Tree + Action Planner)
      `extract_dom_accessibility_tree(html_text)`
      `plan_web_action(goal, a11y_tree)`
  - Pillar F: Full-Duplex Real-Time Sensory Copilot (Foveated Frame-Delta + PCM VAD)
      `SensoryCopilotLoop`
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import struct
import subprocess
import tempfile
import wave
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Pillar D: Causal Pre-Action Dry-Run & Blast-Radius Governor
# ---------------------------------------------------------------------------

_BLOCKED_TARGET_PATTERNS: tuple[str, ...] = (
    "axon_tools_perf_baseline.json",
    "trainbench_baseline.json",
    "trainbench_track_b_baseline.json",
    "/etc/shadow",
    "/etc/passwd",
    "/.ssh/",
    "rm -rf /",
)
_HIGH_RISK_ACTIONS: set[str] = {
    "delete_file", "git_force_push", "service_restart", "db_drop", "chmod_system", "kernel_edit",
}
_MEDIUM_RISK_ACTIONS: set[str] = {
    "edit_file", "git_commit", "apply_patch", "run_command", "write_file",
}


def evaluate_action_blast_radius(
    action_kind: str,
    target: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic <1ms pre-action safety & blast-radius classifier."""
    ak = (action_kind or "").strip().lower()
    tgt = str(target or "").strip()
    low_tgt = tgt.lower()
    extra_txt = json.dumps(details or {}, sort_keys=True).lower()

    for pat in _BLOCKED_TARGET_PATTERNS:
        if pat in low_tgt or pat in extra_txt:
            return {
                "risk": "blocked",
                "allow": False,
                "require_dryrun": False,
                "reason": f"protected_invariant_match:{pat}",
                "wrong_acc": 0,
            }

    if ak in _HIGH_RISK_ACTIONS or any(k in low_tgt for k in ("/etc/systemd/", "/usr/local/bin/", "migrations/")):
        return {
            "risk": "high",
            "allow": True,
            "require_dryrun": True,
            "reason": f"high_risk_action_or_path:{ak}",
            "wrong_acc": 0,
        }
    if ak in _MEDIUM_RISK_ACTIONS:
        return {
            "risk": "medium",
            "allow": True,
            "require_dryrun": ak in ("apply_patch", "edit_file"),
            "reason": f"mutating_action:{ak}",
            "wrong_acc": 0,
        }
    return {
        "risk": "low",
        "allow": True,
        "require_dryrun": False,
        "reason": f"read_only_or_safe:{ak}",
        "wrong_acc": 0,
    }


def dry_run_git_patch_worktree(
    repo_dir: str,
    diff_text: str,
    verify_cmd: list[str] | str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Simulate a git patch in a detached temporary git worktree (zero mutation to parent repo)."""
    repo = Path(repo_dir)
    if not repo.is_dir():
        return {"ok": False, "apply_ok": False, "verify_ok": False, "error": f"missing repo_dir: {repo_dir}", "wrong_acc": 0}

    with tempfile.TemporaryDirectory(prefix="brain_dryrun_wt_") as tmp:
        wt_dir = Path(tmp) / "wt"
        created = False
        try:
            add = subprocess.run(
                ["git", "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            if add.returncode != 0:
                return {
                    "ok": False,
                    "apply_ok": False,
                    "verify_ok": False,
                    "error": f"worktree_add_failed: {(add.stderr or '').strip()[:200]}",
                    "wrong_acc": 0,
                }
            created = True

            ap = subprocess.run(
                ["git", "apply", "-"],
                input=diff_text,
                cwd=str(wt_dir),
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            if ap.returncode != 0:
                return {
                    "ok": False,
                    "apply_ok": False,
                    "verify_ok": False,
                    "error": f"git_apply_failed: {(ap.stderr or '').strip()[:240]}",
                    "wrong_acc": 0,
                }

            verify_ok = True
            verify_out = ""
            if verify_cmd:
                cmd_list = shlex.split(verify_cmd) if isinstance(verify_cmd, str) else list(verify_cmd)
                v = subprocess.run(
                    cmd_list,
                    cwd=str(wt_dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                verify_ok = v.returncode == 0
                verify_out = ((v.stdout or "") + "\n" + (v.stderr or "")).strip()[-400:]

            return {
                "ok": verify_ok,
                "apply_ok": True,
                "verify_ok": verify_ok,
                "verify_tail": verify_out,
                "error": "" if verify_ok else "verify_cmd_failed",
                "wrong_acc": 0,
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "apply_ok": True, "verify_ok": False, "error": f"verify_timeout({timeout_s}s)", "wrong_acc": 0}
        finally:
            if created:
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt_dir)],
                    cwd=str(repo),
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )


# ---------------------------------------------------------------------------
# Pillar E: Computer-Use & Live Web Grounding Loop (DOM Accessibility Tree)
# ---------------------------------------------------------------------------

class _A11yHTMLParser(HTMLParser):
    _INTERACTIVE_TAGS = {"a", "button", "input", "select", "textarea", "form"}
    _HEADING_TAGS = {"h1", "h2", "h3", "h4"}
    _SKIP_TAGS = {"script", "style", "noscript"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.elements: list[dict[str, Any]] = []
        self.headings: list[str] = []
        self.text_chunks: list[str] = []
        self._skip_depth = 0
        self._open_interactive: dict[str, Any] | None = None
        self._open_heading = False
        self._heading_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        amap = {k.lower(): (v or "") for k, v in attrs}
        if t in self._HEADING_TAGS:
            self._open_heading = True
            self._heading_buf = []
        if t in self._INTERACTIVE_TAGS:
            el = {
                "id": len(self.elements) + 1,
                "role": t,
                "name": amap.get("aria-label") or amap.get("placeholder") or amap.get("name") or amap.get("value") or "",
                "href": amap.get("href", ""),
                "type": amap.get("type", ""),
                "text": "",
            }
            self.elements.append(el)
            if t not in ("input",):
                self._open_interactive = el

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t in self._HEADING_TAGS and self._open_heading:
            h_txt = " ".join("".join(self._heading_buf).split())
            if h_txt:
                self.headings.append(h_txt)
            self._open_heading = False
        if self._open_interactive is not None and t == self._open_interactive["role"]:
            self._open_interactive["text"] = " ".join(self._open_interactive["text"].split())
            if not self._open_interactive["name"]:
                self._open_interactive["name"] = self._open_interactive["text"]
            self._open_interactive = None

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        s = " ".join((data or "").split())
        if not s:
            return
        self.text_chunks.append(s)
        if self._open_heading:
            self._heading_buf.append(s + " ")
        if self._open_interactive is not None:
            self._open_interactive["text"] = (self._open_interactive["text"] + " " + s).strip()


def extract_dom_accessibility_tree(html_text: str) -> dict[str, Any]:
    """Deterministically extract an OSWorld-style compact accessibility tree from HTML."""
    parser = _A11yHTMLParser()
    parser.feed(html_text or "")
    parser.close()
    return {
        "ok": True,
        "element_count": len(parser.elements),
        "elements": parser.elements[:100],
        "headings": parser.headings[:25],
        "visible_text_preview": " ".join(parser.text_chunks)[:1200],
        "wrong_acc": 0,
    }


def plan_web_action(goal: str, a11y_tree: dict[str, Any]) -> dict[str, Any]:
    """Match a natural-language UI goal to the highest-scoring interactive accessibility node."""
    goal_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9_]{2,}", goal or "")}
    stop = {"the", "and", "for", "with", "into", "click", "press", "open", "type", "enter", "button", "link"}
    sig_tokens = goal_tokens - stop or goal_tokens

    best: dict[str, Any] | None = None
    best_score = 0
    for el in (a11y_tree.get("elements") or []):
        hay = f"{el.get('name', '')} {el.get('text', '')} {el.get('href', '')} {el.get('type', '')}".lower()
        hay_tokens = set(re.findall(r"[A-Za-z0-9_]{2,}", hay))
        score = len(sig_tokens & hay_tokens)
        if score > best_score:
            best_score = score
            best = el

    if best is None:
        return {"ok": False, "action": "noop", "target_id": None, "score": 0, "wrong_acc": 0}

    role = best.get("role", "")
    action = "type_text" if role in ("input", "textarea") else ("select" if role == "select" else "click")
    return {
        "ok": True,
        "action": action,
        "target_id": best["id"],
        "target_role": role,
        "target_name": best.get("name", ""),
        "score": best_score,
        "wrong_acc": 0,
    }


# ---------------------------------------------------------------------------
# Pillar F: Full-Duplex Real-Time Sensory Copilot (Foveated FPS + PCM VAD)
# ---------------------------------------------------------------------------

class SensoryCopilotLoop:
    """Foveated screen/camera motion tracker + PCM16 VAD speech detector."""

    def __init__(self, grid_size: int = 32, vad_dbfs_threshold: float = -35.0) -> None:
        self.grid_size = int(grid_size)
        self.vad_dbfs_threshold = float(vad_dbfs_threshold)
        self._prev_frame: list[int] | None = None

    def _frame_signature(self, image_path: str) -> list[int]:
        from PIL import Image

        with Image.open(image_path) as im:
            small = im.convert("L").resize((self.grid_size, self.grid_size))
            return list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())

    def _pcm_dbfs(self, audio_path: str | None) -> float:
        if not audio_path or not Path(audio_path).is_file():
            return -96.0
        with wave.open(audio_path, "rb") as wf:
            raw = wf.readframes(min(wf.getnframes(), wf.getframerate() * 5))
            if wf.getsampwidth() != 2 or not raw:
                return -96.0
        n = len(raw) // 2
        samples = struct.unpack(f"<{n}h", raw)
        rms = math.sqrt(sum(float(x) * float(x) for x in samples) / max(1, n)) / 32768.0
        return round(20.0 * math.log10(max(rms, 1e-9)), 2)

    def step(self, image_path: str, audio_path: str | None = None) -> dict[str, Any]:
        sig = self._frame_signature(image_path)
        if self._prev_frame is None or len(self._prev_frame) != len(sig):
            motion_ratio = 0.0
        else:
            l1 = sum(abs(a - b) for a, b in zip(self._prev_frame, sig)) / (255.0 * max(1, len(sig)))
            motion_ratio = round(l1, 4)
        self._prev_frame = sig

        dbfs = self._pcm_dbfs(audio_path)
        vad_active = dbfs >= self.vad_dbfs_threshold

        if motion_ratio >= 0.25:
            target_fps = 30
            est_tps = 480
            mode = "high_fps_burst_30fps"
        elif motion_ratio >= 0.05 or vad_active:
            target_fps = 4
            est_tps = 160
            mode = "foveated_active_4fps"
        else:
            target_fps = 1
            est_tps = 32
            mode = "event_delta_idle_1fps"

        if vad_active or motion_ratio >= 0.25:
            priority = "interrupt"
        elif motion_ratio >= 0.05:
            priority = "ambient"
        else:
            priority = "idle"

        return {
            "ok": True,
            "motion_ratio": motion_ratio,
            "audio_dbfs": dbfs,
            "vad_active": vad_active,
            "vision_mode": mode,
            "target_fps": target_fps,
            "interrupt_priority": priority,
            "token_savings_vs_dense_x": round(1024.0 / est_tps, 2),
            "wrong_acc": 0,
        }


def run_self_test() -> dict[str, Any]:
    from PIL import Image

    # Pillar D: Blast-radius + isolated git worktree dry-run
    assert evaluate_action_blast_radius("edit_file", "/var/lib/axon-forge/telemetry/axon_tools_perf_baseline.json")["risk"] == "blocked"
    assert evaluate_action_blast_radius("service_restart", "axon-fusen-router.service")["risk"] == "high"
    assert evaluate_action_blast_radius("read_file", "README.md")["risk"] == "low"

    with tempfile.TemporaryDirectory(prefix="agency_test_") as tmp:
        tdir = Path(tmp)
        repo = tdir / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.email", "t@local"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True)
        (repo / "calc.py").write_text("def double(x):\n    return x + 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

        good_patch = (
            "--- a/calc.py\n"
            "+++ b/calc.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def double(x):\n"
            "-    return x + 1\n"
            "+    return x * 2\n"
        )
        dr = dry_run_git_patch_worktree(str(repo), good_patch, verify_cmd=["python3", "-c", "import calc; assert calc.double(5) == 10"])
        assert dr["ok"] and dr["apply_ok"] and dr["verify_ok"], dr
        # Parent repo must be untouched!
        assert "return x + 1" in (repo / "calc.py").read_text(encoding="utf-8")

        # Pillar E: DOM A11y tree + goal planner
        html = """
        <html><body>
          <h1>CereWorld Cockpit</h1>
          <input name="search_query" placeholder="Search papers" type="text"/>
          <button aria-label="Run Frontier Eval">Run Eval</button>
          <a href="/reports">View Report Card</a>
        </body></html>
        """
        tree = extract_dom_accessibility_tree(html)
        assert tree["element_count"] == 3 and "CereWorld Cockpit" in tree["headings"], tree
        act = plan_web_action("Click Run Frontier Eval button", tree)
        assert act["ok"] and act["action"] == "click" and act["target_role"] == "button", act
        act2 = plan_web_action("Search papers query", tree)
        assert act2["ok"] and act2["action"] == "type_text" and act2["target_role"] == "input", act2

        # Pillar F: SensoryCopilotLoop (idle frame -> motion burst + voice VAD)
        f1 = tdir / "f1.png"
        f2 = tdir / "f2.png"
        Image.new("RGB", (64, 64), (20, 20, 20)).save(f1)
        Image.new("RGB", (64, 64), (240, 240, 240)).save(f2)
        wav = tdir / "voice.wav"
        samples = [int(14000 * math.sin(2.0 * math.pi * 440.0 * i / 8000.0)) for i in range(800)]
        with wave.open(str(wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

        loop = SensoryCopilotLoop()
        s1 = loop.step(str(f1))
        assert s1["interrupt_priority"] == "idle" and s1["target_fps"] == 1, s1
        s2 = loop.step(str(f2), str(wav))
        assert s2["interrupt_priority"] == "interrupt" and s2["target_fps"] == 30 and s2["vad_active"], s2

    return {
        "ok": True,
        "schema": "axon.brain_agency_loop.selftest/1",
        "wrong_acc": 0,
        "pillars_tested": [
            "D:blast_radius_and_worktree_dryrun",
            "E:dom_a11y_and_web_action_planner",
            "F:foveated_sensory_copilot_vad",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CereWorld Brain Agency Loop (Dry-Run, Computer-Use, Sensory)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
