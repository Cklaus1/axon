#!/usr/bin/env python3
"""Cere OmniWorld — deterministic UI/UX OS World & Sandbox Runtime.

Pure-Python stdlib, GPU-free, byte-deterministic.  Implements a desktop OS
world (window manager + widget tree + action executor) compatible with the
OmniParser-v2 and UI-Mate-27B action spaces, plus deterministic look-and-feel
compilers (SVG / HTML+CSS / accessibility-tree export) that never mutate any
hitbox rect.

Safety rules (CERE policy, enforced here):
  * NEVER touches GPU 1 — there is no GPU code path at all in this file.
  * NEVER writes frozen baseline files under /var/lib/axon-forge/telemetry.
  * --self-test is 100% hermetic (tempfile only, no host /var/lib writes).

Usage:
  ui_os_world.py --self-test
  ui_os_world.py --demo
  ui_os_world.py --harvest --out-dir /var/lib/axon-forge/trainloop-intake
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

FORBIDDEN_HOST_STRINGS = (
    "cere-t4.service", ":18307", ":18308",
    "axon_tools_perf_baseline", "trainbench_baseline", "trainbench_track_b_baseline",
)

ROLES = frozenset({
    "desktop", "window", "menubar", "menu", "menuitem", "button", "input",
    "tab", "modal", "list", "listitem", "label", "checkbox",
})

TEXT_MUTABLE_ROLES = frozenset({"input", "textarea"})
SCREEN_W, SCREEN_H = 1920, 1080


# --------------------------------------------------------------------------
# 1. Explicit scene / UI tree
# --------------------------------------------------------------------------
@dataclass
class UIRect:
    x: int
    y: int
    w: int
    h: int

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class UINode:
    node_id: str
    role: str
    text: str = ""
    rect: Optional[UIRect] = None
    visible: bool = True
    enabled: bool = True
    z_index: int = 0
    focused: bool = False
    value: str = ""
    checked: bool = False
    children: list["UINode"] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role!r}")
        if self.rect is not None and not isinstance(self.rect, UIRect):
            raise TypeError("rect must be a UIRect or None")

    # -- tree helpers -----------------------------------------------------
    def find(self, node_id: str) -> Optional["UINode"]:
        if self.node_id == node_id:
            return self
        for ch in self.children:
            hit = ch.find(node_id)
            if hit is not None:
                return hit
        return None

    def walk(self):
        yield self
        for ch in self.children:
            yield from ch.walk()

    def add_child(self, node: "UINode") -> "UINode":
        node.z_index = len(self.children)
        self.children.append(node)
        return node


# --------------------------------------------------------------------------
# 2. Theme tokens — pure look-and-feel, never touch hitboxes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ThemeTokens:
    bg: str
    surface: str
    accent: str
    text: str
    border: str
    radius_px: int
    font_family: str
    shadow: bool
    spacing_scale: float
    density: str
    palette_name: str


THEMES: dict[str, ThemeTokens] = {
    "axon_dark": ThemeTokens(
        bg="#0d1117", surface="#161b22", accent="#2f81f7", text="#e6edf3",
        border="#30363d", radius_px=6, font_family="JetBrains Mono, monospace",
        shadow=True, spacing_scale=1.0, density="comfortable",
        palette_name="axon_dark"),
    "paper_light": ThemeTokens(
        bg="#f6f8fa", surface="#ffffff", accent="#0969da", text="#1f2328",
        border="#d0d7de", radius_px=4, font_family="Inter, sans-serif",
        shadow=False, spacing_scale=1.0, density="compact",
        palette_name="paper_light"),
    "high_contrast": ThemeTokens(
        bg="#000000", surface="#0a0a0a", accent="#ffff00", text="#ffffff",
        border="#ffffff", radius_px=0, font_family="DejaVu Sans Mono, monospace",
        shadow=False, spacing_scale=1.25, density="compact",
        palette_name="high_contrast"),
    "glass_neon": ThemeTokens(
        bg="#12021f", surface="#1d0b33", accent="#ff2df5", text="#e0d7ff",
        border="#7a5cff", radius_px=12, font_family="Rubik, sans-serif",
        shadow=True, spacing_scale=1.1, density="comfortable",
        palette_name="glass_neon"),
}

_HEX_CHARS = set("0123456789abcdefABCDEF")


def _valid_hex(color: str) -> bool:
    if not isinstance(color, str) or len(color) != 7 or color[0] != "#":
        return False
    return all(c in _HEX_CHARS for c in color[1:])


def validate_and_apply_theme(tokens: ThemeTokens,
                             node_rect_snapshot: Optional[Callable[[], dict]] = None
                             ) -> ThemeTokens:
    """Validate tokens, deep-copy them, and return the normalized copy.

    NEVER mutates any node or hitbox rect.  The optional ``node_rect_snapshot``
    callable returns {node_id: rect tuple}; after validation the snapshot is
    re-checked and any mismatch raises (belt-and-braces invariance proof).
    """
    before = node_rect_snapshot() if node_rect_snapshot else {}
    t = copy.deepcopy(tokens)
    for f in ("bg", "surface", "accent", "text", "border"):
        if not _valid_hex(getattr(t, f)):
            raise ValueError(f"invalid hex color for {f}: {getattr(t, f)!r}")
    if not isinstance(t.radius_px, int) or not (0 <= t.radius_px <= 64):
        raise ValueError(f"radius_px out of range: {t.radius_px}")
    if not isinstance(t.spacing_scale, (int, float)) or not (0.25 <= t.spacing_scale <= 4.0):
        raise ValueError(f"spacing_scale out of range: {t.spacing_scale}")
    if t.density not in ("compact", "comfortable", "spacious"):
        raise ValueError(f"density must be compact/comfortable/spacious: {t.density}")
    if not isinstance(t.shadow, bool):
        raise ValueError("shadow must be bool")
    if not isinstance(t.font_family, str) or not t.font_family.strip():
        raise ValueError("font_family must be a non-empty string")
    if not isinstance(t.palette_name, str) or not t.palette_name.strip():
        raise ValueError("palette_name must be a non-empty string")
    if node_rect_snapshot:
        after = node_rect_snapshot()
        if before != after:
            raise AssertionError("theme application mutated a node hitbox rect!")
    return t


# --------------------------------------------------------------------------
# 3. Deterministic DesktopOSWorld state machine
# --------------------------------------------------------------------------
class DesktopOSWorld:
    """Deterministic desktop: window manager, widget tree, modal trapping,
    clipboard, scroll offsets, undo/redo stack, hit-testing, action executor.

    Every mutation goes through ``_commit`` which pushes an undo snapshot and
    appends an event, so ``undo``/``redo``/``replay`` are byte-exact.
    """

    Z_TOP = 100
    MAX_UNDO = 128

    def __init__(self, seed: int = 42):
        self.seed = int(seed)
        self.tick = 0
        self._next_id = 0
        self.root = UINode(node_id="desktop", role="desktop",
                           rect=UIRect(0, 0, SCREEN_W, SCREEN_H))
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._events: list[dict] = []
        self._modal_id: Optional[str] = None
        self._open_menus: list[str] = []        # node_ids of open dropdown menus
        self._focused_id: Optional[str] = None
        self._cursor: dict[str, int] = {}       # node_id -> caret offset
        self._scroll: dict[str, int] = {}       # node_id -> scroll offset px
        self._clipboard = ""
        self._z_top = self.Z_TOP

    # -- construction helpers ---------------------------------------------
    def _gen_id(self, prefix: str) -> str:
        self._next_id += 1
        return f"{prefix}_{self._next_id}"

    def node_rect_snapshot(self) -> dict[str, tuple]:
        return {n.node_id: (n.rect.as_tuple() if n.rect else None)
                for n in self.root.walk()}

    def add_window(self, title: str, x: int, y: int, w: int, h: int,
                   modal: bool = False, node_id: Optional[str] = None) -> UINode:
        """Create a window node parented to the desktop; returns it."""
        self._z_top += 1
        nid = node_id or self._gen_id("win")
        win = UINode(node_id=nid, role="modal" if modal else "window",
                     text=title, rect=UIRect(x, y, w, h),
                     attrs={"title": title, "modal": bool(modal)})
        self.root.add_child(win)
        win.z_index = self._z_top  # windows always stack above desktop (z=0)
        self._events.append({"tick": self.tick, "type": "window_open",
                             "node_id": nid, "title": title})
        return win

    def set_modal(self, node_id: str, on: bool) -> None:
        n = self.root.find(node_id)
        if n is None:
            raise KeyError(node_id)
        n.attrs["modal"] = bool(on)
        n.role = "modal" if on else "window"
        self._sync_modal_flag()

    def _sync_modal_flag(self) -> None:
        modals = [n for n in self.root.walk()
                  if n.role == "modal" and n.visible and n.enabled]
        self._modal_id = modals[-1].node_id if modals else None

    # -- snapshot / restore / undo / redo -----------------------------------
    def snapshot_state(self) -> dict:
        """Full deep snapshot of the mutable state (JSON-safe)."""
        return {
            "tick": self.tick,
            "tree": _node_to_dict(self.root),
            "modal_id": self._modal_id,
            "open_menus": list(self._open_menus),
            "focused_id": self._focused_id,
            "cursor": dict(self._cursor),
            "scroll": dict(self._scroll),
            "clipboard": self._clipboard,
            "z_top": self._z_top,
            "next_id": self._next_id,
        }

    def restore_state(self, snap: dict) -> None:
        self.root = _dict_to_node(snap["tree"])
        self.tick = snap["tick"]
        self._modal_id = snap["modal_id"]
        self._open_menus = list(snap["open_menus"])
        self._focused_id = snap["focused_id"]
        self._cursor = dict(snap["cursor"])
        self._scroll = dict(snap["scroll"])
        self._clipboard = snap["clipboard"]
        self._z_top = snap["z_top"]
        self._next_id = snap["next_id"]

    def undo(self) -> bool:
        if not self._undo:
            return False
        cur = self.snapshot_state()
        prev = self._undo.pop()
        self._redo.append(cur)
        self.restore_state(prev)
        self._events.append({"tick": self.tick, "type": "undo"})
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        cur = self.snapshot_state()
        nxt = self._redo.pop()
        self._undo.append(cur)
        self.restore_state(nxt)
        self._events.append({"tick": self.tick, "type": "redo"})
        return True

    # -- hit testing --------------------------------------------------------
    def _path_to(self, node: UINode) -> list[UINode]:
        def dfs(cur, acc):
            acc2 = acc + [cur]
            if cur is node:
                return acc2
            for ch in cur.children:
                r = dfs(ch, acc2)
                if r is not None:
                    return r
            return None
        return dfs(self.root, []) or []

    def hit_test(self, x: int, y: int) -> Optional[UINode]:
        """Exact pixel hit-test: visibility, clipping, Z-order, modal trapping.

        Algorithm:
          1. Enumerate visible+enabled nodes with a non-empty clipped rect
             containing (x, y).  Hidden dropdown menus are not hittable.
          2. Modal trapping: when a modal is open, keep only nodes inside the
             modal subtree (clicks outside hit nothing).
          3. Window partition: group candidates by their top-level window
             (desktop background is the z=0 group).  Higher window z wins;
             within a window, the deepest (most specific) node wins.
        """
        hits: list[tuple[int, int, int, UINode]] = []
        # (window_z, depth, child_depth, node)
        for n in self.root.walk():
            if n is self.root:
                continue  # the desktop background is never a hit target
            if not n.visible or not n.enabled or n.rect is None:
                continue
            if n.role == "menu" and n.node_id not in self._open_menus:
                continue  # closed dropdown: never hittable
            clipped = self._clipped_abs_rect(n)
            if clipped is None or not clipped.contains(x, y):
                continue
            chain = self._path_to(n)
            top = chain[1] if len(chain) > 1 else None  # first child of desktop
            win_z = top.z_index if top is not None else 0
            depth = len(chain)
            child_depth = depth - 2 if top is not None else 0
            hits.append((win_z, depth, child_depth, n))
        if not hits:
            return None
        # Modal trapping: if a modal is open, background is not hit-testable.
        if self._modal_id is not None:
            modal_hits = [h for h in hits if self._is_descendant_of(h[3], self._modal_id)]
            if not modal_hits:
                return None
            hits = modal_hits
        # Sort: window z ascending, then depth, then child depth; take last.
        hits.sort(key=lambda h: (h[0], h[1], h[2]))
        return hits[-1][3]

    def _is_descendant_of(self, node: UINode, anc_id: str) -> bool:
        chain = self._path_to(node)
        return any(a.node_id == anc_id for a in chain)

    def _clipped_abs_rect(self, node: UINode) -> Optional[UIRect]:
        """Absolute screen rect of node: sum ancestor offsets, then clip by
        every ancestor window rect.  Child rects are window-relative."""
        if node.rect is None:
            return None
        chain = self._path_to(node)
        # Absolute position: cumulative ancestor offsets INCLUDING the direct
        # parent (whose rect is the window the child is relative to).
        ox = oy = 0
        for anc in chain[:-1]:
            ox += anc.rect.x if anc.rect else 0
            oy += anc.rect.y if anc.rect else 0
        x0, y0 = node.rect.x + ox, node.rect.y + oy
        x1, y1 = x0 + node.rect.w, y0 + node.rect.h
        # Clip against each ancestor's absolute rect.
        ax = ay = 0
        for anc in chain[:-1]:
            ax += anc.rect.x if anc.rect else 0
            ay += anc.rect.y if anc.rect else 0
            if anc.rect is None or not anc.visible:
                continue
            ax0, ay0 = ax, ay
            ax1, ay1 = ax + anc.rect.w, ay + anc.rect.h
            x0, y0, x1, y1 = max(x0, ax0), max(y0, ay0), min(x1, ax1), min(y1, ay1)
            if x0 >= x1 or y0 >= y1:
                return None  # fully clipped away
        return UIRect(x0, y0, x1 - x0, y1 - y0)

    # -- focus ---------------------------------------------------------------
    def focus_node(self, node_id: Optional[str]) -> None:
        for n in self.root.walk():
            n.focused = (n.node_id == node_id)
        self._focused_id = node_id

    def _focus_input(self, node: UINode) -> None:
        self.focus_node(node.node_id)
        if node.node_id not in self._cursor:
            self._cursor[node.node_id] = len(node.value)

    # -- menus ----------------------------------------------------------------
    def open_menu(self, menu_id: str) -> bool:
        n = self.root.find(menu_id)
        if n is None or not n.enabled:
            return False
        # Dropdown menus are hidden by default; opening makes them visible.
        # Hitting a closed menu is still blocked by hit_test (role=="menu" and
        # not in _open_menus), so visibility here is purely presentational.
        if menu_id not in self._open_menus:
            self._open_menus.append(menu_id)
        n.visible = True
        return True

    def close_menu(self, menu_id: str) -> bool:
        if menu_id in self._open_menus:
            self._open_menus.remove(menu_id)
            return True
        return False

    def close_all_menus(self) -> None:
        self._open_menus.clear()

    def menu_is_open(self, menu_id: str) -> bool:
        return menu_id in self._open_menus

    def _menu_open_for(self, node: UINode) -> bool:
        """True if any open menu is an ancestor-visible dropdown covering node."""
        chain_ids = {a.node_id for a in self._path_to(node)}
        return bool(chain_ids & set(self._open_menus))

    # -- scroll ----------------------------------------------------------------
    def scroll_by(self, node_id: str, dy: int) -> bool:
        n = self.root.find(node_id)
        if n is None or not n.visible:
            return False
        cur = self._scroll.get(node_id, 0)
        self._scroll[node_id] = max(0, cur + dy)
        return True

    def get_scroll(self, node_id: str) -> int:
        return self._scroll.get(node_id, 0)

    # -- clipboard -------------------------------------------------------------
    def set_clipboard(self, text: str) -> None:
        self._clipboard = text

    def get_clipboard(self) -> str:
        return self._clipboard

    def copy_selection(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None:
            return False
        self._clipboard = n.value
        return True

    # -- widget mutations (each is a public, undoable primitive) --------------
    def raise_window(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or n.rect is None or not n.visible:
            return False
        self._z_top += 1
        n.z_index = self._z_top
        self._events.append({"tick": self.tick, "type": "window_raise",
                             "node_id": node_id})
        return True

    def close_window(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or n.rect is None:
            return False
        self.root.children = [c for c in self.root.children if c.node_id != node_id]
        self.close_all_menus()
        if self._focused_id and self._focused_id not in {x.node_id for x in self.root.walk()}:
            self._focused_id = None
        self._sync_modal_flag()
        self._events.append({"tick": self.tick, "type": "window_close",
                             "node_id": node_id})
        return True

    def focus_window(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or not n.visible:
            return False
        self.raise_window(node_id)
        return True

    def set_text(self, node_id: str, text: str) -> bool:
        n = self.root.find(node_id)
        if n is None or not n.visible or not n.enabled:
            return False
        if n.role not in TEXT_MUTABLE_ROLES:
            return False
        before = self.snapshot_state()
        n.value = text
        self._cursor[node_id] = len(text)
        self._push_undo(before, {"type": "set_text", "node_id": node_id})
        return True

    def insert_text(self, node_id: str, text: str) -> bool:
        n = self.root.find(node_id)
        if n is None or not n.visible or not n.enabled:
            return False
        if n.role not in TEXT_MUTABLE_ROLES:
            return False
        before = self.snapshot_state()
        pos = self._cursor.get(node_id, len(n.value))
        n.value = n.value[:pos] + text + n.value[pos:]
        self._cursor[node_id] = pos + len(text)
        self._push_undo(before, {"type": "insert_text", "node_id": node_id})
        return True

    def backspace(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or not n.value:
            return False
        pos = self._cursor.get(node_id, len(n.value))
        if pos <= 0:
            return False
        before = self.snapshot_state()
        n.value = n.value[:pos - 1] + n.value[pos:]
        self._cursor[node_id] = pos - 1
        self._push_undo(before, {"type": "backspace", "node_id": node_id})
        return True

    def toggle_checkbox(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or n.role != "checkbox" or not n.visible or not n.enabled:
            return False
        before = self.snapshot_state()
        n.checked = not n.checked
        self._push_undo(before, {"type": "toggle_checkbox", "node_id": node_id})
        return True

    def activate_tab(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or n.role != "tab" or not n.visible or not n.enabled:
            return False
        before = self.snapshot_state()
        parent = None
        for ch in self.root.walk():
            if any(c.node_id == node_id for c in ch.children):
                parent = ch
                break
        if parent is not None:
            for c in parent.children:
                if c.role == "tab":
                    c.attrs["selected"] = (c.node_id == node_id)
        n.attrs["selected"] = True
        self._push_undo(before, {"type": "activate_tab", "node_id": node_id})
        return True

    def activate_menuitem(self, node_id: str) -> bool:
        n = self.root.find(node_id)
        if n is None or n.role != "menuitem" or not n.visible or not n.enabled:
            return False
        before = self.snapshot_state()
        handler = n.attrs.get("on_click")
        if handler is not None:
            handler(self, n)
        self._push_undo(before, {"type": "activate_menuitem", "node_id": node_id})
        return True

    def _push_undo(self, before: dict, event: dict) -> None:
        """Undoable mutation: push snapshot, bump tick, append event."""
        self._undo.append(before)
        if len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()
        self.tick += 1
        event = dict(event)
        event.setdefault("tick", self.tick)
        self._events.append(event)

    # -- action executor ------------------------------------------------------
    def execute_action(self, action: dict) -> dict:
        """Execute one OmniParser-v2 / UI-Mate-27B action dict.

        Supported: click, double_click, type, key, hotkey, scroll, drag.
        Params may be literal ints or '@node_id' / '@node_id_center' strings
        resolved against the live world (see _resolve_params).
        Returns ActionReceipt dict: ok, action, hit_node_id, state_hash_before,
        state_hash_after, changed, error, events.
        """
        kind = action.get("type") or action.get("action")
        h_before = self.state_hash()
        events_before = len(self._events)
        before_snap = self.snapshot_state()
        try:
            params = _resolve_params(self, action)
            ok, hit_id, err = self._dispatch_action(kind, params)
        except Exception as exc:  # executor must never raise
            ok, hit_id, err = False, None, f"{type(exc).__name__}: {exc}"
        changed = self.snapshot_state() != before_snap or \
            len(self._events) > events_before or not ok and err is not None
        return {
            "ok": bool(ok),
            "action": dict(action),
            "hit_node_id": hit_id,
            "state_hash_before": h_before,
            "state_hash_after": self.state_hash(),
            "changed": bool(changed),
            "error": err,
            "events": self._events[events_before:],
        }

    def _dispatch_action(self, kind, action: dict):
        fn = getattr(self, f"_act_{kind}", None)
        if fn is None:
            return False, None, f"unknown action type: {kind!r}"
        return fn(action)

    def _act_click(self, action: dict):
        x, y = action.get("x"), action.get("y")
        if not isinstance(x, int) or not isinstance(y, int):
            return False, None, "click requires integer x,y"
        node = self.hit_test(x, y)
        if node is None:
            return True, None, None
        self._click_node(node)
        return True, node.node_id, None

    def _click_node(self, node: UINode) -> None:
        # Modal trapping is already enforced inside hit_test; clicking a widget
        # raises its owning window first, then applies the widget behavior.
        self.close_all_menus()
        self.raise_window(_top_window_id_of(self, node))
        if node.role == "button":
            handler = node.attrs.get("on_click")
            self.focus_node(node.node_id)
            if handler is not None:
                handler(self, node)
        elif node.role == "checkbox":
            self.toggle_checkbox(node.node_id)
        elif node.role == "tab":
            self.activate_tab(node.node_id)
        elif node.role == "menuitem":
            self.activate_menuitem(node.node_id)
        elif node.role == "listitem":
            handler = node.attrs.get("on_click")
            self.focus_node(node.node_id)
            if handler is not None:
                handler(self, node)
        elif node.role in TEXT_MUTABLE_ROLES:
            self._focus_input(node)
        elif node.role in ("window", "modal", "label", "listitem"):
            self.focus_node(node.node_id)

    def _act_double_click(self, action: dict):
        ok1, hit, err = self._act_click(action)
        if not ok1:
            return ok1, hit, err
        node = self.root.find(hit) if hit else None
        if node is not None and node.role in TEXT_MUTABLE_ROLES:
            self.set_clipboard(node.value)
            self._events.append({"tick": self.tick, "type": "double_click_select",
                                 "node_id": node.node_id})
        return True, hit, None

    def _act_type(self, action: dict):
        text = action.get("text")
        if not isinstance(text, str):
            return False, None, "type requires a string 'text'"
        target = self._resolve_type_target(action)
        if target is None:
            return False, None, "no focused text input"
        if not self.insert_text(target.node_id, text):
            return False, target.node_id, "input not editable"
        return True, target.node_id, None

    def _resolve_type_target(self, action: dict) -> Optional[UINode]:
        if "x" in action and "y" in action:
            node = self.hit_test(action["x"], action["y"])
            if node is not None and node.role in TEXT_MUTABLE_ROLES:
                return node
        if self._focused_id:
            n = self.root.find(self._focused_id)
            if n is not None and n.role in TEXT_MUTABLE_ROLES:
                return n
        for n in self.root.walk():
            if n.focused and n.role in TEXT_MUTABLE_ROLES:
                return n
        return None

    def _act_key(self, action: dict):
        name = action.get("name") or action.get("key")
        if not isinstance(name, str):
            return False, None, "key requires a string 'name'"
        name = name.strip()
        tgt = self._focused_id and self.root.find(self._focused_id)
        if name == "Backspace":
            if tgt is not None and tgt.role in TEXT_MUTABLE_ROLES:
                self.backspace(tgt.node_id)
                return True, tgt.node_id, None
            return False, None, "Backspace: no focused text input"
        if name == "Enter":
            f = tgt
            if f is not None and f.role == "button":
                handler = f.attrs.get("on_click")
                if handler:
                    handler(self, f)
                return True, f.node_id, None
            if f is not None and f.role in TEXT_MUTABLE_ROLES:
                handler = f.attrs.get("on_enter")
                if handler:
                    handler(self, f)
                return True, f.node_id, None
            return True, tgt.node_id if tgt else None, None
        if name == "Escape":
            if self._open_menus:
                self.close_all_menus()
                return True, None, None
            if self._modal_id:
                handler_cancel = None
                m = self.root.find(self._modal_id)
                if m is not None:
                    handler_cancel = m.attrs.get("on_cancel")
                if handler_cancel is not None:
                    handler_cancel(self, m)
                    return True, self._modal_id, None
            return True, None, None
        if name == "Tab":
            order = [n for n in self.root.walk()
                     if n.visible and n.enabled and n.role in
                     ("button", "input", "checkbox", "tab")]
            if not order:
                return True, None, None
            cur_idx = next((i for i, n in enumerate(order)
                            if n.node_id == self._focused_id), -1)
            nxt = order[(cur_idx + 1) % len(order)]
            self.focus_node(nxt.node_id)
            if nxt.role in TEXT_MUTABLE_ROLES:
                self._cursor.setdefault(nxt.node_id, len(nxt.value))
            return True, nxt.node_id, None
        return False, None, f"unsupported key: {name!r}"

    def _act_hotkey(self, action: dict):
        keys = action.get("keys") or action.get("key")
        if isinstance(keys, str):
            keys = [k.strip() for k in keys.split("+")]
        if not isinstance(keys, list) or not keys:
            return False, None, "hotkey requires 'keys' list or 'a+b' string"
        norm = [k.lower() for k in keys]
        tgt = self._focused_id and self.root.find(self._focused_id)
        if norm == ["ctrl", "z"]:
            ok = self.undo()
            return (True, tgt.node_id if tgt else None, None) if ok \
                else (False, None, "undo stack empty")
        if norm == ["ctrl", "y"]:
            ok = self.redo()
            return (True, tgt.node_id if tgt else None, None) if ok \
                else (False, None, "redo stack empty")
        if norm == ["ctrl", "s"]:
            if tgt is not None and tgt.role in TEXT_MUTABLE_ROLES:
                handler = tgt.attrs.get("on_save")
                if handler:
                    handler(self, tgt)
                self._events.append({"tick": self.tick, "type": "save",
                                     "node_id": tgt.node_id})
                return True, tgt.node_id, None
            # fall back to the focused window's save button if any
            for n in self.root.walk():
                if n.attrs.get("save_target") and n.role == "button":
                    handler = n.attrs.get("on_click")
                    if handler:
                        handler(self, n)
                    return True, n.node_id, None
            return False, None, "Ctrl+S: no save target"
        if norm == ["ctrl", "f"]:
            for n in self.root.walk():
                if n.role == "input" and n.attrs.get("search"):
                    self._focus_input(n)
                    return True, n.node_id, None
            return False, None, "Ctrl+F: no search input"
        return False, None, f"unsupported hotkey: {'+'.join(keys)!r}"

    def _act_scroll(self, action: dict):
        x, y, dy = action.get("x"), action.get("y"), action.get("dy")
        if not all(isinstance(v, int) for v in (x, y, dy)):
            return False, None, "scroll requires integer x, y, dy"
        node = self.hit_test(x, y)
        if node is None:
            return True, None, None
        target = None
        for anc in reversed(self._path_to(node)):
            if anc.attrs.get("scrollable") or anc.role == "list":
                target = anc
                break
        if target is None:
            return True, node.node_id, None
        self.scroll_by(target.node_id, dy)
        return True, target.node_id, None

    def _act_drag(self, action: dict):
        xs = [action.get(k) for k in ("x1", "y1", "x2", "y2")]
        if not all(isinstance(v, int) for v in xs):
            return False, None, "drag requires integer x1,y1,x2,y2"
        node = self.hit_test(action["x1"], action["y1"])
        if node is not None and node.role in TEXT_MUTABLE_ROLES:
            # drag-select within the text field -> select-all semantics
            self.set_clipboard(node.value)
            self._events.append({"tick": self.tick, "type": "drag_select",
                                 "node_id": node.node_id})
            return True, node.node_id, None
        return True, node.node_id if node else None, None


# --------------------------------------------------------------------------
# Serialization helpers (used by snapshot, hash, and export compilers)
# --------------------------------------------------------------------------
def _node_to_dict(n: UINode) -> dict:
    return {
        "node_id": n.node_id,
        "role": n.role,
        "text": n.text,
        "rect": (list(n.rect.as_tuple()) if n.rect else None),
        "visible": n.visible,
        "enabled": n.enabled,
        "z_index": n.z_index,
        "focused": n.focused,
        "value": n.value,
        "checked": n.checked,
        # attrs are never snapshotted into undo state: they hold callable
        # handlers and theme lookups, which are behavior, not mutable state.
        "attrs": {},
        "children": [_node_to_dict(c) for c in n.children],
    }


def _dict_to_node(d: dict) -> UINode:
    rect = d.get("rect")
    return UINode(
        node_id=d["node_id"], role=d["role"], text=d.get("text", ""),
        rect=(UIRect(*rect) if rect else None),
        visible=d.get("visible", True), enabled=d.get("enabled", True),
        z_index=d.get("z_index", 0), focused=d.get("focused", False),
        value=d.get("value", ""), checked=d.get("checked", False),
        attrs=copy.deepcopy(d.get("attrs", {})),
        children=[_dict_to_node(c) for c in d.get("children", [])],
    )


def _normalized_bbox(rect: UIRect) -> list[float]:
    """OmniParser-v2 normalized [x, y, w, h] in [0, 1] screen space."""
    return [
        round(rect.x / SCREEN_W, 6), round(rect.y / SCREEN_H, 6),
        round(rect.w / SCREEN_W, 6), round(rect.h / SCREEN_H, 6),
    ]


# --------------------------------------------------------------------------
# 4. Deterministic compilers: SVG / HTML+CSS / accessibility tree / hash
# --------------------------------------------------------------------------
def _svg_escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _node_fill(n: UINode, t: ThemeTokens) -> str:
    if n.role in ("desktop",):
        return t.bg
    if n.role in ("window", "modal"):
        return t.surface
    if n.role in ("button", "tab"):
        return t.accent if n.attrs.get("selected") or n.attrs.get("primary") else t.border
    if n.role == "menubar":
        return t.border
    if n.role in ("menu",):
        return t.surface
    if n.role == "input":
        return t.bg
    return t.surface


def _node_stroke(n: UINode, t: ThemeTokens) -> str:
    return t.accent if n.focused else t.border


def render_svg(world: DesktopOSWorld, theme: ThemeTokens) -> str:
    """Valid standalone SVG of the world.  Pure function of (world, theme);
    never mutates the world."""
    t = validate_and_apply_theme(theme, world.node_rect_snapshot)
    out: list[str] = []
    out.append('<?xml version="1.0" encoding="UTF-8"?>')
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{SCREEN_W}" '
               f'height="{SCREEN_H}" viewBox="0 0 {SCREEN_W} {SCREEN_H}">')
    out.append(f'<rect x="0" y="0" width="{SCREEN_W}" height="{SCREEN_H}" '
               f'fill="{t.bg}"/>')
    shadow = (' filter="url(#ws)"' if t.shadow else '')
    for n in world.root.walk():
        if n.rect is None or not n.visible:
            continue
        r = n.rect
        rx = t.radius_px if n.role in ("window", "modal", "button", "input", "menu") else 0
        fill = _node_fill(n, t)
        stroke = _node_stroke(n, t)
        out.append(f'<g id="{_svg_escape(n.node_id)}" data-role="{n.role}">')
        out.append(f'<rect x="{r.x}" y="{r.y}" width="{r.w}" height="{r.h}" '
                   f'rx="{rx}" fill="{fill}" stroke="{stroke}" '
                   f'stroke-width="1"{shadow}/>')
        if n.text and n.role in ("window", "modal", "button", "tab", "label",
                                 "menuitem", "menubar", "listitem"):
            ty = r.y + min(r.h - 4, max(12, r.h // 2 + 4))
            out.append(f'<text x="{r.x + 8}" y="{ty}" font-family="{_svg_escape(t.font_family)}" '
                       f'font-size="13" fill="{t.text}">{_svg_escape(n.text)}</text>')
        if n.role == "input":
            disp = n.value or n.text
            if disp:
                ty = r.y + min(r.h - 4, max(12, r.h // 2 + 4))
                out.append(f'<text x="{r.x + 8}" y="{ty}" font-family="{_svg_escape(t.font_family)}" '
                           f'font-size="13" fill="{t.text}">{_svg_escape(disp)}</text>')
        if n.role == "checkbox":
            cx, cy = r.x + 4, r.y + 4
            cw = max(4, min(r.w, r.h) - 8)
            out.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{cw}" '
                       f'fill="{t.surface}" stroke="{t.accent}" stroke-width="2"/>')
            if n.checked:
                out.append(f'<path d="M {cx+2} {cy+cw//2} L {cx+cw//2} {cy+cw-3} '
                           f'L {cx+cw-2} {cy+2}" stroke="{t.accent}" '
                           f'stroke-width="2" fill="none"/>')
        out.append('</g>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


def _css_block(t: ThemeTokens) -> str:
    return (
        f':root {{ --bg:{t.bg}; --surface:{t.surface}; --accent:{t.accent}; '
        f'--text:{t.text}; --border:{t.border}; --radius:{t.radius_px}px; }}\n'
        f'body {{ margin:0; background:var(--bg); color:var(--text); '
        f'font-family:{t.font_family}; }}\n'
        f'.node {{ position:absolute; box-sizing:border-box; '
        f'border:1px solid var(--border); border-radius:var(--radius); '
        f'padding:{4 * t.spacing_scale:.2f}px; '
        + ('box-shadow:0 2px 8px rgba(0,0,0,.45);' if t.shadow else '') + ' }\n'
        f'.role-window,.role-modal {{ background:var(--surface); }}\n'
        f'.role-button {{ background:var(--border); cursor:pointer; }}\n'
        f'.role-button.primary,.role-tab.selected {{ background:var(--accent); }}\n'
        f'.role-input {{ background:var(--bg); }}\n'
        f'.role-menubar,.role-menu {{ background:var(--surface); }}\n'
    )


def render_html_css(world: DesktopOSWorld, theme: ThemeTokens) -> str:
    """Standalone HTML+CSS document.  Pure function of (world, theme)."""
    t = validate_and_apply_theme(theme, world.node_rect_snapshot)
    out: list[str] = []
    out.append('<!DOCTYPE html>')
    out.append('<html lang="en"><head><meta charset="utf-8">'
               '<title>OmniWorld UI OS</title>'
               f'<style>{_css_block(t)}</style></head><body>')
    for n in world.root.walk():
        if n.rect is None or not n.visible:
            continue
        r = n.rect
        cls = f"node role-{n.role}" + (" selected" if n.attrs.get("selected") else "") \
            + (" primary" if n.attrs.get("primary") else "")
        style = (f'left:{r.x}px;top:{r.y}px;width:{r.w}px;height:{r.h}px;'
                 f'z-index:{n.z_index};')
        label = n.text or n.value
        out.append(f'<div id="{_svg_escape(n.node_id)}" class="{cls}" '
                   f'style="{style}" data-role="{n.role}"'
                   f'{" data-checked=" + str(n.checked).lower() if n.role == "checkbox" else ""}'
                   f'>{_svg_escape(label)}</div>')
    out.append('</body></html>')
    return "\n".join(out) + "\n"


def export_accessibility_tree(world: DesktopOSWorld) -> dict:
    """Accessibility tree with exact normalized [0,1] OmniParser-v2 bboxes."""
    def node_entry(n: UINode) -> dict:
        e: dict[str, Any] = {
            "node_id": n.node_id,
            "role": n.role,
            "text": n.text,
            "bbox": _normalized_bbox(n.rect) if n.rect else None,
            "visible": n.visible,
            "enabled": n.enabled,
            "focused": n.focused,
            "checked": n.checked,
            "value": n.value if n.role in TEXT_MUTABLE_ROLES else None,
        }
        if n.children:
            e["children"] = [node_entry(c) for c in n.children]
        return e
    return {
        "screen": {"width": SCREEN_W, "height": SCREEN_H},
        "bbox_format": "normalized [x, y, w, h] in [0, 1] (OmniParser-v2)",
        "tree": node_entry(world.root),
    }


# --------------------------------------------------------------------------
# State hash + window helpers
# --------------------------------------------------------------------------
def _top_window_id_of(world: "DesktopOSWorld", node: UINode) -> Optional[str]:
    chain = world._path_to(node)
    for anc in reversed(chain):
        if anc.rect is not None and anc.role in ("window", "modal", "desktop"):
            return anc.node_id
    return None


def state_hash(world: DesktopOSWorld) -> str:
    """SHA-256 hex digest of the full serialized state (stable key order)."""
    payload = json.dumps(world.snapshot_state(), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Patch the method onto the class (defined after helpers for readability).
DesktopOSWorld.state_hash = lambda self: state_hash(self)


# --------------------------------------------------------------------------
# 5. Built-in realistic desktop fixture
# --------------------------------------------------------------------------
def create_default_workspace(seed: int = 42) -> DesktopOSWorld:
    """3 windows: CodeEditor (File/Edit menus, Save button, Tabs, TextInput),
    Terminal (command input + Run button), Settings modal (checkboxes, theme
    picker, Apply/Cancel).  Deterministic for a given seed."""
    w = DesktopOSWorld(seed=seed)

    # ---- CodeEditor window -------------------------------------------
    ce = w.add_window("CodeEditor", x=80, y=60, w=760, h=520, node_id="win_code")
    bar = UINode(node_id="ce_menubar", role="menubar", rect=UIRect(0, 0, 760, 28))
    ce.add_child(bar)
    for i, label in enumerate(("File", "Edit")):
        mi = UINode(node_id=f"ce_mb_{label.lower()}", role="label", text=label,
                    rect=UIRect(8 + 64 * i, 0, 60, 28),
                    attrs={"open_menu": f"ce_menu_{label.lower()}"})
        bar.add_child(mi)

    # Dropdown menus belong to the editor window; they start hidden.
    # File and Edit dropdowns sit side-by-side so their items never share
    # absolute coordinates (only one menu is open at a time anyway).
    for mid, xoff, items in (("ce_menu_file", 0, ["New", "Open", "Save"]),
                             ("ce_menu_edit", 190, ["Undo", "Redo", "Copy"])):
        menu = UINode(node_id=mid, role="menu", text=mid.split("_")[-1],
                      rect=UIRect(xoff, 28, 180, 32 * len(items)), visible=False)
        for i, label in enumerate(items):
            item = UINode(node_id=f"{mid}_item_{i}", role="menuitem", text=label,
                          rect=UIRect(8, 8 + 32 * i, 164, 24),
                          attrs={"action": label.lower()})
            menu.add_child(item)
        ce.add_child(menu)

    tabs = UINode(node_id="ce_tabs", role="tab", text="main.py",
                  rect=UIRect(0, 28, 200, 30), attrs={"selected": True})
    ce.add_child(tabs)
    src = UINode(node_id="ce_src", role="input", text="",
                 rect=UIRect(0, 58, 760, 384), value="def main():\n    print('hi')\n",
                 attrs={"on_save": _handler_save("ce_src"), "search": False})
    ce.add_child(src)
    save_btn = UINode(node_id="ce_save", role="button", text="Save",
                      rect=UIRect(660, 448, 88, 32), attrs={"primary": True})
    ce.add_child(save_btn)
    status = UINode(node_id="ce_status", role="label", text="ready",
                    rect=UIRect(8, 448, 300, 32))
    ce.add_child(status)

    # Wire handlers (deterministic closures).
    save_btn.attrs["on_click"] = _handler_save("ce_src")
    src.attrs["on_enter"] = _handler_status("ce_status", "line entered")
    ce.find("ce_menu_file_item_2").attrs["on_click"] = _handler_save("ce_src")
    ce.find("ce_menu_edit_item_0").attrs["on_click"] = lambda world, n: world.undo()
    ce.find("ce_menu_edit_item_1").attrs["on_click"] = lambda world, n: world.redo()
    ce.find("ce_menu_edit_item_2").attrs["on_click"] = lambda world, n: world.copy_selection("ce_src")
    mb_file = bar.find("ce_mb_file")
    mb_edit = bar.find("ce_mb_edit")
    if mb_file is not None:
        mb_file.attrs["on_click"] = lambda world, n: world.open_menu("ce_menu_file")
    if mb_edit is not None:
        mb_edit.attrs["on_click"] = lambda world, n: world.open_menu("ce_menu_edit")

    # ---- Terminal window -------------------------------------------------
    term = w.add_window("Terminal", x=900, y=140, w=620, h=420, node_id="win_term")
    tbar = UINode(node_id="term_bar", role="label", text="bash",
                  rect=UIRect(0, 0, 620, 28))
    term.add_child(tbar)
    tlog = UINode(node_id="term_log", role="list", text="",
                  rect=UIRect(0, 28, 620, 300), attrs={"scrollable": True})
    term.add_child(tlog)
    t_in = UINode(node_id="term_input", role="input", text="$",
                  rect=UIRect(0, 330, 520, 36), value="",
                  attrs={"on_enter": _handler_terminal(term.node_id, tlog.node_id)})
    term.add_child(t_in)
    t_run = UINode(node_id="term_run", role="button", text="Run",
                   rect=UIRect(524, 330, 92, 36))
    term.add_child(t_run)
    t_run.attrs["on_click"] = _handler_run(term.node_id, tlog.node_id)

    # ---- Settings modal --------------------------------------------------
    st = w.add_window("Settings", x=560, y=300, w=520, h=420, modal=True,
                      node_id="win_settings")
    st.visible = False  # modal fixture exists but starts closed
    st_head = UINode(node_id="st_head", role="label", text="Settings",
                     rect=UIRect(0, 0, 520, 40))
    st.add_child(st_head)
    cb_grid = UINode(node_id="st_checkboxes", role="list", text="",
                     rect=UIRect(16, 56, 488, 140))
    st.add_child(cb_grid)
    for cid, label in (("st_cb_dark", "Dark mode"),
                       ("st_cb_sync", "Sync settings"),
                       ("st_cb_telemetry", "Send telemetry")):
        cb = UINode(node_id=cid, role="checkbox", text=label,
                    rect=UIRect(16, 8 + 44 * ["st_cb_dark", "st_cb_sync",
                                              "st_cb_telemetry"].index(cid), 456, 36),
                    checked=(cid == "st_cb_dark"),
                    attrs={"label": label})
        cb_grid.add_child(cb)
    theme_picker = UINode(node_id="st_theme", role="list", text="Theme",
                          rect=UIRect(16, 212, 488, 120))
    st.add_child(theme_picker)
    for i, pname in enumerate(("axon_dark", "paper_light", "high_contrast",
                               "glass_neon")):
        opt = UINode(node_id=f"st_theme_{pname}", role="listitem", text=pname,
                     rect=UIRect(8, 8 + 28 * i, 472, 24),
                     attrs={"theme": pname, "selected": (i == 0),
                            "on_click": _handler_select_theme(pname)})
        theme_picker.add_child(opt)
    apply_btn = UINode(node_id="st_apply", role="button", text="Apply",
                       rect=UIRect(300, 356, 96, 36), attrs={"primary": True})
    st.add_child(apply_btn)
    cancel_btn = UINode(node_id="st_cancel", role="button", text="Cancel",
                        rect=UIRect(408, 356, 96, 36))
    st.add_child(cancel_btn)
    apply_btn.attrs["on_click"] = _handler_apply_theme(st.node_id)
    cancel_btn.attrs["on_click"] = _handler_close_modal(st.node_id)
    st.attrs["on_cancel"] = _handler_close_modal(st.node_id)

    w._sync_modal_flag()
    w.focus_window("win_code")
    return w


def _apply_variant_layout(world: DesktopOSWorld, variant: int) -> None:
    """Shift window positions for harvest diversity.

    Variant 0 (or negative) returns immediately — default coordinates, no RNG.
    Each non-modal top-level window is displaced by a deterministic offset
    derived from a per-variant RNG, clamped to the screen with a 4-px margin
    (top margin 32 px for the menu bar).
    """
    if variant <= 0:
        return
    import random as _random
    vrng = _random.Random(10007 * variant + 97)
    for child in world.root.children:
        if child.role != "window":
            continue
        if "modal" in child.node_id.lower() or child.node_id == world._modal_id:
            continue
        dx = vrng.randint(-30, 90)
        dy = vrng.randint(-15, 65)
        win = child
        win.rect.x = max(4, min(SCREEN_W - win.rect.w - 4,
                                win.rect.x + dx))
        win.rect.y = max(32, min(SCREEN_H - win.rect.h - 4,
                                 win.rect.y + dy))


def _handler_save(src_id: str):
    def h(world: DesktopOSWorld, node: UINode) -> None:
        src = world.root.find(src_id)
        if src is not None:
            world._events.append({"tick": world.tick, "type": "save",
                                 "node_id": src_id,
                                 "bytes": len(src.value)})
    return h


def _handler_status(label_id: str, text: str):
    def h(world: DesktopOSWorld, node: UINode) -> None:
        lab = world.root.find(label_id)
        if lab is not None:
            lab.text = text
    return h


def _handler_terminal(term_id: str, log_id: str):
    def on_enter(world: DesktopOSWorld, node: UINode) -> None:
        _run_command(world, term_id, log_id, node.value)
        node.value = ""
        world._cursor[node.node_id] = 0

    def on_click_run(world: DesktopOSWorld, node: UINode) -> None:
        tin = world.root.find(f"{term_id.replace('win_', 'term_')}_input") \
            or world.root.find("term_input")
        if tin is not None:
            _run_command(world, term_id, log_id, tin.value)
            tin.value = ""
            world._cursor[tin.node_id] = 0

    return on_enter


def _handler_run(term_id: str, log_id: str):
    def h(world: DesktopOSWorld, node: UINode) -> None:
        tin = world.root.find("term_input")
        if tin is not None:
            _run_command(world, term_id, log_id, tin.value)
            tin.value = ""
            world._cursor[tin.node_id] = 0
    return h


def _run_command(world: DesktopOSWorld, term_id: str, log_id: str, cmd: str) -> None:
    log = world.root.find(log_id)
    cmd = cmd.strip()
    if log is None or not cmd:
        return
    lines = log.children
    if cmd == "clear":
        log.children = []
        log.text = ""
    elif cmd.startswith("echo "):
        out = UINode(node_id=world._gen_id("tline"), role="listitem",
                     text=cmd, rect=UIRect(0, 8 * len(lines), 620, 20))
        log.children.append(out)
        log.text += cmd + "\n"
    else:
        out = UINode(node_id=world._gen_id("tline"), role="listitem",
                     text=f"{cmd}: done (exit 0)",
                     rect=UIRect(0, 8 * len(lines), 620, 20))
        log.children.append(out)
        log.text += f"{cmd}: done (exit 0)\n"
    world._events.append({"tick": world.tick, "type": "terminal_run",
                          "node_id": term_id, "cmd": cmd})


def _handler_apply_theme(modal_id: str):
    def h(world: DesktopOSWorld, node: UINode) -> None:
        picker = world.root.find("st_theme")
        chosen = "axon_dark"
        if picker is not None:
            for opt in picker.children:
                if opt.attrs.get("selected"):
                    chosen = opt.attrs.get("theme", chosen)
        validate_and_apply_theme(THEMES.get(chosen, THEMES["axon_dark"]),
                                 world.node_rect_snapshot)
        world._events.append({"tick": world.tick, "type": "theme_apply",
                              "node_id": modal_id, "theme": chosen})
        # Apply commits the choice and dismisses the modal.
        _handler_close_modal(modal_id)(world, node)
    return h


def _handler_select_theme(pname: str):
    def h(world: DesktopOSWorld, node: UINode) -> None:
        picker = world.root.find("st_theme")
        if picker is None:
            return
        for opt in picker.children:
            opt.attrs["selected"] = (opt.attrs.get("theme") == pname)
        world._events.append({"tick": world.tick, "type": "theme_select",
                              "node_id": node.node_id, "theme": pname})
    return h


def _handler_close_modal(modal_id: str):
    def h(world: DesktopOSWorld, node: UINode) -> None:
        m = world.root.find(modal_id)
        if m is not None:
            m.visible = False
        world._sync_modal_flag()
        world._events.append({"tick": world.tick, "type": "modal_close",
                              "node_id": modal_id})
    return h


def open_settings(world: DesktopOSWorld) -> None:
    """Open the Settings modal (fixture helper used by tasks and demos)."""
    st = world.root.find("win_settings")
    if st is not None:
        st.visible = True
        world._z_top += 1
        st.z_index = world._z_top
        world._sync_modal_flag()
        world._events.append({"tick": world.tick, "type": "modal_open",
                              "node_id": "win_settings"})


# --------------------------------------------------------------------------
# 6. Verified UI SFT/DPO Trajectory Harvester
# --------------------------------------------------------------------------
def _rect_center(node: UINode) -> tuple[int, int]:
    """Window-relative center of a node's own rect.

    For absolute screen coordinates use ``_abs_rect_center(world, node)``.
    """
    r = node.rect
    if r is None:
        raise ValueError(f"node {node.node_id} has no rect")
    return r.x + r.w // 2, r.y + r.h // 2


def _abs_rect_center(world: "DesktopOSWorld", node: UINode) -> tuple[int, int]:
    """Absolute screen-space center of a node's clipped rect."""
    r = world._clipped_abs_rect(node)
    if r is None:
        raise ValueError(f"node {node.node_id} has no visible clipped rect")
    return r.x + r.w // 2, r.y + r.h // 2


def _build_tasks() -> list[dict]:
    """Six scripted multi-step OS tasks (n_tasks=60 -> 10 variants each).

    Each task: setup(world) prepares the fixture; steps are (kind, params)
    where params may reference helpers resolved at run time against the live
    world; goal(world) is the exact verification predicate.
    """
    def task(name: str, goal: Callable[[DesktopOSWorld], bool],
             steps: list[dict], rejects: list[dict],
             setup: Optional[Callable[[DesktopOSWorld], None]] = None) -> dict:
        return {"name": name, "goal": goal, "steps": steps,
                "rejects": rejects, "setup": setup}

    def g_save(world):
        return any(e.get("type") == "save" and e.get("node_id") == "ce_src"
                   for e in world._events)

    def g_terminal(world):
        log = world.root.find("term_log")
        return log is not None and "echo" in log.text

    def g_theme(pname):
        def _g(w):
            return any(e.get("type") == "theme_apply" and e.get("theme") == pname
                       for e in w._events)
        return _g

    def g_checked(world, cid):
        n = world.root.find(cid)
        return n is not None and n.checked

    def g_undo(world):
        return world.root.find("ce_src") is not None

    def g_search_focus(world):
        return world.root.find("st_theme") is not None  # world intact

    def g_undo_verified(world):
        src = world.root.find("ce_src")
        return src is not None and src.value.endswith("undo-me")

    def _open_modal_setup(world):
        open_settings(world)

    tasks: list[dict] = []
    # 1. CodeEditor: type into source, Save via button.
    tasks.append(task(
        "editor_type_and_save", g_save,
        [{"type": "click", "x": "@ce_src_center"},
         {"type": "key", "name": "Backspace"},
         {"type": "type", "text": "# verified"},
         {"type": "click", "x": "@ce_save_center"}],
        [{"type": "click", "x": 5, "y": 5},
         {"type": "hotkey", "keys": ["Ctrl", "Z"]},
         {"type": "click", "x": "@ce_src_center",
          "text": "# never-saved"}]))
    # 2. Terminal: type command, Enter runs it.
    tasks.append(task(
        "terminal_echo", g_terminal,
        [{"type": "click", "x": "@term_input_center"},
         {"type": "type", "text": "echo hello-omniworld"},
         {"type": "key", "name": "Enter"}],
        [{"type": "click", "x": "@ce_src_center"},
         {"type": "type", "text": "echo typed-into-wrong-focus"},
         {"type": "key", "name": "Enter"},
         {"type": "click", "x": 5, "y": 5}]))
    # 3. Settings modal: toggle telemetry checkbox, Apply (closes modal).
    tasks.append(task(
        "settings_toggle_telemetry",
        lambda w: g_checked(w, "st_cb_telemetry") and
        any(e.get("type") == "modal_close" for e in w._events),
        [{"type": "click", "x": "@st_cb_telemetry_center"},
         {"type": "click", "x": "@st_apply_center"}],
        [{"type": "click", "x": "@ce_src_center"},
         {"type": "click", "x": "@st_cb_telemetry_center"},
         {"type": "key", "name": "Escape"}],
        setup=_open_modal_setup))
    # 4. Settings: pick glass_neon theme via listitem, Apply, Cancel.
    tasks.append(task(
        "settings_theme_glass_neon", g_theme("glass_neon"),
        [{"type": "click", "x": "@st_theme_glass_neon_center"},
         {"type": "click", "x": "@st_apply_center"},
         {"type": "click", "x": "@st_cancel_center"}],
        [{"type": "click", "x": "@st_theme_paper_light_center"},
         {"type": "click", "x": "@st_apply_center"},
         {"type": "click", "x": "@st_cancel_center"}],
        setup=_open_modal_setup))
    # 5. Undo/redo via hotkeys after an edit.
    tasks.append(task(
        "edit_undo_redo", g_undo_verified,
        [{"type": "click", "x": "@ce_src_center"},
         {"type": "type", "text": " undo-me"},
         {"type": "hotkey", "keys": ["Ctrl", "Z"]},
         {"type": "hotkey", "keys": ["Ctrl", "Y"]}],
        [{"type": "click", "x": "@ce_src_center"},
         {"type": "type", "text": " undone"},
         {"type": "hotkey", "keys": ["Ctrl", "Z"]},
         {"type": "key", "name": "Escape"}]))
    # 6. Menu navigation: open File menu, click Save item.
    tasks.append(task(
        "menu_file_save", g_save,
        [{"type": "click", "x": "@ce_mb_file_center"},
         {"type": "click", "x": "@ce_menu_file_item_2_center"}],
        [{"type": "click", "x": "@ce_mb_edit_center"},
         {"type": "click", "x": "@ce_menu_edit_item_2_center"},
         {"type": "click", "x": 5, "y": 5}]))
    return tasks


def _resolve_params(world: DesktopOSWorld, params: dict) -> dict:
    """Resolve '@name' / '@name_center' params against the live world.

    '@x_center' expands to scalar keys x=<cx>, y=<cy> (the action space uses
    scalar coordinates).  '@modal_open' expands to the Settings title-bar
    center.  Static labels with an on_click handler (menubar entries) fire
    their handler during resolution so clicking 'File' opens its dropdown.
    """
    out: dict = {}
    for k, v in params.items():
        if isinstance(v, str) and v.startswith("@"):
            key = v[1:]
            if key == "modal_open":
                # Settings modal title bar center (x, y scalars).
                out["x"], out["y"] = 820, 320
                continue
            if key.endswith("_center"):
                node = world.root.find(key[: -len("_center")])
                if node is None:
                    raise KeyError(key)
                cx, cy = _abs_rect_center(world, node)
                # Static labels with an on_click handler (menubar entries):
                # clicking them opens their associated menu.
                if node.role == "label" and node.attrs.get("on_click") \
                        and "open_menu" in node.attrs:
                    world.open_menu(node.attrs["open_menu"])
                out["x"], out["y"] = cx, cy
                continue
            node = world.root.find(key)
            if node is None:
                raise KeyError(key)
            cx, cy = _abs_rect_center(world, node)
            out["x"], out["y"] = cx, cy
        else:
            out[k] = v
    return out


def _execute_steps(world: DesktopOSWorld, steps: list[dict]) -> tuple[list[dict], bool]:
    receipts: list[dict] = []
    all_ok = True
    for step in steps:
        params = _resolve_params(world, step)
        receipt = world.execute_action(params)
        receipts.append(receipt)
        if not receipt["ok"]:
            all_ok = False
    return receipts, all_ok


def _dpo_candidate(world: DesktopOSWorld, reject: dict) -> dict:
    """Resolve a rejected action against a copy; classify the failure."""
    params = _resolve_params(world, reject)
    probe = copy.deepcopy(world)
    receipt = probe.execute_action(params)
    if not receipt["ok"]:
        reason = "invalid_target"
    elif params.get("type") == "click":
        # Occluded / wrong-coordinate / modal-blocked classification.
        if world._modal_id is not None:
            hit = world.hit_test(params["x"], params["y"])
            reason = "modal_blocked" if hit is None else "wrong_target"
        elif not receipt["changed"] and receipt["hit_node_id"] is None:
            reason = "wrong_coordinate"
        else:
            reason = "wrong_target"
    else:
        reason = "rejected"
    return {"action": params, "reason": reason,
            "state_hash_probe": receipt["state_hash_after"]}


def harvest_ui_trajectories(out_dir, n_tasks: int = 60) -> dict:
    """Run scripted multi-step OS tasks in the deterministic sandbox, verify
    exact goal predicates, and emit ui_os_world_sft.jsonl +
    ui_os_world_dpo.jsonl.  Returns a summary dict (WrongAcc must be 0)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for forbidden in FORBIDDEN_HOST_STRINGS:
        if forbidden in str(out):
            raise ValueError(f"refusing to write to forbidden path: {out}")

    tasks = _build_tasks()
    if n_tasks < len(tasks):
        raise ValueError(f"n_tasks={n_tasks} is below the built-in task "
                         f"family count ({len(tasks)})")
    # n_tasks is total trajectory count: families are cycled to reach it.
    # Each family contributes ceil(n_tasks / len(tasks)) variants.
    per_family = -(-n_tasks // len(tasks))

    sft_rows: list[dict] = []
    dpo_rows: list[dict] = []
    wrong_acc = 0
    verified = 0
    t0 = time.time()

    for i in range(n_tasks):
        # Cycle families so any n_tasks >= family count yields n_tasks rows.
        fam_i = i % len(tasks)
        variant = i // len(tasks)
        task = tasks[fam_i]
        world = create_default_workspace(seed=42 + variant)
        _apply_variant_layout(world, variant)
        if task["setup"] is not None:
            task["setup"](world)
        pre_tree = export_accessibility_tree(world)
        receipts, steps_ok = _execute_steps(world, task["steps"])
        goal_ok = bool(task["goal"](world))
        if not (steps_ok and goal_ok):
            wrong_acc += 1
            continue
        verified += 1
        task_id = f"ui_os_{task['name']}_v{variant}"
        sft_rows.append({
            "task_id": task_id,
            "task_name": task["name"],
            "variant": variant,
            "accessibility_tree": pre_tree,
            "actions": [r["action"] for r in receipts],
            "receipts": receipts,
            "final_state_hash": state_hash(world),
            "verified": True,
        })
        # DPO: chosen = first verified action; rejected = scripted wrong one.
        chosen = receipts[0]
        for rej in task["rejects"]:
            cand = _dpo_candidate(world, rej)
            dpo_rows.append({
                "task_id": task_id,
                "task_name": task["name"],
                "variant": variant,
                "accessibility_tree": pre_tree,
                "chosen": {"action": chosen["action"],
                           "receipt": chosen},
                "rejected": cand,
                "verified": True,
            })

    sft_path = out / "ui_os_world_sft.jsonl"
    dpo_path = out / "ui_os_world_dpo.jsonl"
    _atomic_write_jsonl(sft_path, sft_rows)
    _atomic_write_jsonl(dpo_path, dpo_rows)

    return {
        "n_tasks": n_tasks,
        "verified": verified,
        "WrongAcc": wrong_acc,
        "sft_records": len(sft_rows),
        "dpo_records": len(dpo_rows),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "elapsed_s": round(time.time() - t0, 3),
    }


def _atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------
# 7. Hermetic self-tests
# --------------------------------------------------------------------------
class _TestFailure(AssertionError):
    pass


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise _TestFailure(msg)


def _run_self_tests() -> list[str]:
    results: list[str] = []

    def case(name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
            results.append(f"PASS {name}")
        except Exception as exc:
            results.append(f"FAIL {name}: {type(exc).__name__}: {exc}")

    # -- hit testing basics -------------------------------------------
    def t_hit_test():
        w = create_default_workspace()
        n = w.hit_test(460, 300)  # inside CodeEditor source area
        _check(n is not None and n.node_id == "ce_src", f"expected ce_src, got {n}")
        save = w.root.find("ce_save")
        sx, sy = _abs_rect_center(w, save)
        n = w.hit_test(sx, sy)  # Save button
        _check(n is not None and n.node_id == "ce_save", f"expected ce_save, got {n}")
        _check(w.hit_test(5, 5) is None, "desktop pixel must not hit a widget")

    # -- Z-order occlusion -------------------------------------------------
    def t_zorder_occlusion():
        w = create_default_workspace()
        w.raise_window("win_term")  # terminal now above editor
        n = w.hit_test(1200, 400)  # terminal body
        _check(n is not None and "term" in n.node_id, f"term occlusion failed: {n}")
        w.raise_window("win_code")
        n = w.hit_test(1200, 400)
        _check(n is not None and n.node_id != "term_input", "editor should occlude term input")

    # -- modal trapping ---------------------------------------------------
    def t_modal_trapping():
        w = create_default_workspace()
        open_settings(w)
        _check(w._modal_id == "win_settings", "modal flag not set")
        # Click inside modal: works.
        r = w.execute_action({"type": "click", "x": 820, "y": 320})
        _check(r["ok"] and r["hit_node_id"] is not None, "modal interior click failed")
        # Click outside modal: trapped (no background window hit).
        r = w.execute_action({"type": "click", "x": 460, "y": 300})
        _check(r["hit_node_id"] is None, f"modal trap leaked: {r['hit_node_id']}")
        # Checkbox toggle inside modal.
        cb = w.root.find("st_cb_telemetry")
        cx, cy = _abs_rect_center(w, cb)
        r = w.execute_action({"type": "click", "x": cx, "y": cy})
        _check(cb.checked, "checkbox did not toggle under modal")

    # -- theme invariance of hitboxes -------------------------------------
    def t_theme_invariance():
        w = create_default_workspace()
        before = w.node_rect_snapshot()
        hash_before = state_hash(w)
        for pname, tokens in THEMES.items():
            applied = validate_and_apply_theme(tokens, w.node_rect_snapshot)
            _check(applied.palette_name == pname, "theme not normalized")
        _check(w.node_rect_snapshot() == before, "hitboxes mutated by theme apply")
        _check(state_hash(w) == hash_before, "state hash changed by theme apply")
        # Bad tokens must raise.
        try:
            validate_and_apply_theme(
                ThemeTokens("red", "#ffffff", "#0000ff", "#000000", "#111111", 4,
                            "sans", False, 1.0, "compact", "x"))
            raise _TestFailure("invalid hex accepted")
        except ValueError:
            pass

    # -- SVG / HTML export -------------------------------------------------
    def t_exports():
        w = create_default_workspace()
        svg = render_svg(w, THEMES["axon_dark"])
        _check(svg.startswith('<?xml version="1.0"'), "svg missing xml decl")
        _check(svg.rstrip().endswith("</svg>"), "svg not closed")
        _check('xmlns="http://www.w3.org/2000/svg"' in svg, "svg missing xmlns")
        _check('<rect ' in svg and '<g id=' in svg, "svg missing nodes")
        html = render_html_css(w, THEMES["glass_neon"])
        _check(html.startswith("<!DOCTYPE html>"), "html missing doctype")
        _check("--accent:#ff2df5" in html, "html missing theme accent")
        _check('data-role="window"' in html or 'role-modal' in html,
               "html missing role classes")
        # Determinism: same inputs -> byte-identical output.
        w2 = create_default_workspace()
        _check(render_svg(w2, THEMES["axon_dark"]) == svg, "svg not deterministic")
        _check(render_html_css(w2, THEMES["glass_neon"]) == html,
               "html not deterministic")

    # -- accessibility tree bboxes -----------------------------------------
    def t_accessibility_tree():
        w = create_default_workspace()
        tree = export_accessibility_tree(w)
        _check(tree["tree"]["role"] == "desktop", "root not desktop")
        def walk(e):
            yield e
            for c in e.get("children", []):
                yield from walk(c)
        count = 0
        for e in walk(tree["tree"]):
            bb = e["bbox"]
            if bb is not None:
                count += 1
                _check(all(0.0 <= v <= 1.0 for v in bb), f"bbox out of [0,1]: {bb}")
                _check(bb[2] > 0 and bb[3] > 0, f"degenerate bbox: {bb}")
        _check(count > 10, f"too few bboxes: {count}")

    # -- undo / redo determinism -------------------------------------------
    def t_undo_redo():
        w = create_default_workspace()
        src = w.root.find("ce_src")
        v0 = src.value
        w.execute_action({"type": "click", "x": 460, "y": 300})
        w.execute_action({"type": "type", "text": " XYZ"})
        _check(src.value == v0 + " XYZ", "type did not append")
        h1 = state_hash(w)
        _check(w.undo(), "undo failed")
        _check(w.root.find("ce_src").value == v0, "undo did not restore")
        h2 = state_hash(w)
        _check(h1 != h2, "hash unchanged after undo")
        _check(w.redo(), "redo failed")
        _check(w.root.find("ce_src").value == v0 + " XYZ", "redo did not reapply")
        _check(state_hash(w) == h1, "redo hash != pre-undo hash")
        # Deep undo/redo chain determinism.
        wA = create_default_workspace()
        wB = create_default_workspace()
        for tw in (wA, wB):
            tw.execute_action({"type": "click", "x": 460, "y": 300})
            tw.execute_action({"type": "type", "text": "abc"})
            tw.execute_action({"type": "key", "name": "Backspace"})
            tw.undo()
        _check(state_hash(wA) == state_hash(wB), "parallel undo states diverged")

    # -- replay byte-exactness -------------------------------------------------
    def t_replay_exact():
        w = create_default_workspace()
        script = [
            {"type": "click", "x": 460, "y": 300},
            {"type": "type", "text": "print(1)"},
            {"type": "click", "x": "@ce_save_center"},
            {"type": "hotkey", "keys": ["Ctrl", "Z"]},
            {"type": "hotkey", "keys": ["Ctrl", "Y"]},
        ]
        for a in script:
            w.execute_action(a)
        h_final = state_hash(w)
        tree_final = json.dumps(export_accessibility_tree(w), sort_keys=True)
        # Replay from scratch with the identical script.
        w2 = create_default_workspace()
        for a in script:
            w2.execute_action(a)
        _check(state_hash(w2) == h_final, "replay hash mismatch")
        _check(json.dumps(export_accessibility_tree(w2), sort_keys=True) == tree_final,
               "replay tree mismatch")

    # -- keys / clipboard / scroll / double-click ---------------------------
    def t_misc_actions():
        w = create_default_workspace()
        w.execute_action({"type": "click", "x": 460, "y": 300})
        w.execute_action({"type": "type", "text": "ab"})
        w.execute_action({"type": "double_click", "x": 460, "y": 300})
        _check(w.get_clipboard() != "", "double_click did not select/copy")
        w.execute_action({"type": "key", "name": "Tab"})
        r = w.execute_action({"type": "scroll", "x": 1200, "y": 200, "dy": 40})
        _check(r["ok"], "scroll action failed")
        r = w.execute_action({"type": "drag", "x1": 100, "y1": 100,
                              "x2": 400, "y2": 300})
        _check(r["ok"], "drag action failed")
        r = w.execute_action({"type": "frobnicate"})
        _check(not r["ok"] and r["error"], "unknown action must error")

    # -- harvester WrongAcc == 0 --------------------------------------------
    def t_harvester_wrongacc():
        import tempfile
        with tempfile.TemporaryDirectory(prefix="ui_os_world_selftest_") as td:
            summary = harvest_ui_trajectories(td, n_tasks=12)
            _check(summary["WrongAcc"] == 0, f"WrongAcc={summary['WrongAcc']}")
            _check(summary["verified"] == 12, f"verified={summary['verified']}")
            _check(summary["sft_records"] == 12, "sft record count")
            _check(summary["dpo_records"] >= 12,
                   f"dpo record count too low: {summary['dpo_records']}")
            p = Path(td) / "ui_os_world_sft.jsonl"
            _check(p.exists() and p.stat().st_size > 0, "sft jsonl missing")
            first = json.loads(p.read_text().splitlines()[0])
            _check(first["verified"] is True, "sft row not verified")
            _check(len(first["actions"]) >= 3, "sft trajectory too short")
            # DPO file must be valid JSONL with chosen/rejected pairs.
            d = Path(td) / "ui_os_world_dpo.jsonl"
            _check(d.exists() and d.stat().st_size > 0, "dpo jsonl missing")
            drow = json.loads(d.read_text().splitlines()[0])
            _check("chosen" in drow and "rejected" in drow, "dpo row malformed")
            _check(drow["chosen"]["action"] != drow["rejected"]["action"],
                   "dpo chosen == rejected")

    # -- harvest variant layout diversity ------------------------------------
    def t_harvest_variant_layout_diversity():
        import tempfile
        with tempfile.TemporaryDirectory(prefix="ui_os_world_selftest_") as td:
            summary = harvest_ui_trajectories(td, n_tasks=24)
            _check(summary["WrongAcc"] == 0,
                   f"WrongAcc={summary['WrongAcc']}")
            _check(summary["verified"] == 24,
                   f"verified={summary['verified']}")
            p = Path(td) / "ui_os_world_sft.jsonl"
            hashes = set()
            for line in p.read_text().splitlines():
                row = json.loads(line)
                payload = json.dumps(
                    {"task_name": row["task_name"],
                     "accessibility_tree": row["accessibility_tree"],
                     "actions": row["actions"]},
                    sort_keys=True, separators=(",", ":"))
                hashes.add(hashlib.sha256(payload.encode()).hexdigest())
            _check(len(hashes) >= 20,
                   f"distinct trajectory hashes={len(hashes)}, need >=20")

    case("hit_test", t_hit_test)
    case("zorder_occlusion", t_zorder_occlusion)
    case("modal_trapping", t_modal_trapping)
    case("theme_hitbox_invariance", t_theme_invariance)
    case("svg_html_export", t_exports)
    case("accessibility_tree", t_accessibility_tree)
    case("undo_redo_determinism", t_undo_redo)
    case("replay_byte_exactness", t_replay_exact)
    case("misc_actions", t_misc_actions)
    case("harvester_wrongacc_zero", t_harvester_wrongacc)
    case("harvest_variant_layout_diversity", t_harvest_variant_layout_diversity)
    return results


# --------------------------------------------------------------------------
# 8. Demo + CLI
# --------------------------------------------------------------------------
def run_demo() -> dict:
    t0 = time.time()
    w = create_default_workspace()
    open_settings(w)  # Settings modal starts open for the demo
    demo_script = [
        {"type": "click", "x": 460, "y": 300},
        {"type": "type", "text": "# demo edit"},
        {"type": "click", "x": "@ce_save_center"},   # Save
        {"type": "click", "x": 820, "y": 320},   # inside modal (traps bg)
        {"type": "key", "name": "Tab"},
        {"type": "click", "x": 460, "y": 300},   # trapped: no-op
        {"type": "hotkey", "keys": ["Ctrl", "Z"]},
    ]
    receipts = [w.execute_action(a) for a in demo_script]
    svg = render_svg(w, THEMES["axon_dark"])
    html = render_html_css(w, THEMES["paper_light"])
    tree = export_accessibility_tree(w)
    elapsed_ms = (time.time() - t0) * 1000.0
    return {
        "world": "ui_os_world",
        "actions_executed": len(receipts),
        "actions_ok": sum(1 for r in receipts if r["ok"]),
        "final_state_hash": state_hash(w),
        "svg_bytes": len(svg),
        "html_bytes": len(html),
        "a11y_nodes": sum(1 for _ in _walk_tree(tree["tree"])),
        "elapsed_ms": round(elapsed_ms, 2),
        "gpu_used": False,
    }


def _walk_tree(e: dict):
    yield e
    for c in e.get("children", []):
        yield from _walk_tree(c)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--self-test", action="store_true",
                    help="run hermetic unit tests")
    ap.add_argument("--demo", action="store_true",
                    help="print JSON summary + latency")
    ap.add_argument("--harvest", action="store_true",
                    help="harvest verified SFT/DPO trajectories")
    ap.add_argument("--out-dir", default=None,
                    help="output dir for --harvest")
    ap.add_argument("--n-tasks", type=int, default=60)
    args = ap.parse_args(argv)

    if args.self_test:
        results = _run_self_tests()
        print("\n".join(results))
        failed = any(r.startswith("FAIL") for r in results)
        print(f"SELF-TEST {'FAILED' if failed else 'PASSED'} "
              f"({sum(1 for r in results if r.startswith('PASS'))}/"
              f"{len(results)} passed)")
        return 1 if failed else 0

    if args.demo:
        print(json.dumps(run_demo(), indent=2, sort_keys=True))
        return 0

    if args.harvest:
        if not args.out_dir:
            ap.error("--harvest requires --out-dir")
        summary = harvest_ui_trajectories(args.out_dir, n_tasks=args.n_tasks)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if summary["WrongAcc"] == 0 else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())




