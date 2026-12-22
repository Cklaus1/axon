#!/usr/bin/env python3
"""Blockbuster Player Avatar Creator — stdlib + sqlite3 only."""
from __future__ import annotations
import base64, hashlib, json, random, re, sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("/var/lib/axon-forge/telemetry/cereworld_player_avatars.sqlite3")
MAX_SLOTS = 8
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

def _sl(key, label, lo, hi, default, step=1.0, kind="float"):
    return {"key": key, "label": label, "min": lo, "max": hi, "default": default, "step": step, "kind": kind}

BODY_SLIDERS = [
    _sl("body_type", "Body Type", 0, 4, 2, 1, "int"),
    _sl("height_cm", "Height (cm)", 150, 205, 175),
    _sl("muscle_mass", "Muscle Mass", 0, 100, 40),
    _sl("shoulder_width", "Shoulder Width", 0, 100, 50),
    _sl("posture", "Posture", 0, 100, 55),
    _sl("age_years", "Age (years)", 18, 75, 28, 1, "int"),
    _sl("skin_melanin", "Skin Melanin", 0, 100, 35),
    _sl("skin_undertone", "Skin Undertone", 0, 100, 50),
]
FACIAL_SLIDERS = [
    _sl("jaw_width", "Jaw Width", 0, 100, 50), _sl("chin_prominence", "Chin Prominence", 0, 100, 50),
    _sl("cheekbone_height", "Cheekbone Height", 0, 100, 50), _sl("nose_bridge", "Nose Bridge", 0, 100, 50),
    _sl("nose_width", "Nose Width", 0, 100, 50), _sl("brow_ridge", "Brow Ridge", 0, 100, 50),
    _sl("eye_size", "Eye Size", 0, 100, 50), _sl("eye_tilt", "Eye Tilt", -100, 100, 0),
    _sl("lip_fullness", "Lip Fullness", 0, 100, 50), _sl("freckles_density", "Freckles Density", 0, 100, 10),
    _sl("scars_tattoos", "Scars / Tattoos", 0, 100, 0),
]
# eye_color is 12th facial entry (enum, not slider)
EYE_COLORS = ["amber","blue","brown","crimson","emerald","gray","gold","green","heterochromia","hazel","violet","silver"]
HAIRSTYLES = ["buzz_cut","long_flow","twin_braids","mohawk","afro","ponytail","bob_cut","shaggy","bald","dreadlocks","top_knot","curly","straight","wavy","undercut","spiked"]
FACIAL_HAIR = ["clean_shaven","stubble","full_beard","goatee","mustache","handlebar","braided_beard","sideburns"]
HAIR_COLORS = ["black","dark_brown","brown","auburn","blonde","platinum","ginger","red","silver","white","blue","purple"]
WARDROBES = ["knight_plate","mage_robes","rogue_leather","paladin_armor","scout_field","cyber_suit","samurai","viking_fur","desert_robe","steampunk","neon_streetwear","royal_gown","gladiator","pirate","wizard_hat_robe","mech_suit"]
WEATHER_LAYERS = ["winter_cloak","rain_gear","festival_attire"]
HEADGEAR = ["none","helm","hood","crown","cap","circlet","horned_helm","beret"]
EYEWEAR = ["none","glasses","sunglasses","goggles","monocle"]
BACKPACKS = ["none","leather_pack","tech_pack","arcane_satchel","mountain_pack"]
FABRIC_FINISHES = ["matte","gloss","leather","velvet","metallic","iridescent","rough","silk"]
VOICES = [
    {"id":"heroic_baron","label":"Heroic Baron","pitch":0.9,"speed":0.95,"timbre":"warm"},
    {"id":"velvet_siren","label":"Velvet Siren","pitch":1.15,"speed":1.0,"timbre":"velvet"},
    {"id":"iron_warden","label":"Iron Warden","pitch":0.8,"speed":0.9,"timbre":"gruff"},
    {"id":"starling_scout","label":"Starling Scout","pitch":1.05,"speed":1.1,"timbre":"bright"},
    {"id":"elder_sage","label":"Elder Sage","pitch":0.85,"speed":0.85,"timbre":"aged"},
    {"id":"neon_idol","label":"Neon Idol","pitch":1.2,"speed":1.05,"timbre":"synth"},
    {"id":"deep_oracle","label":"Deep Oracle","pitch":0.75,"speed":0.8,"timbre":"resonant"},
    {"id":"swift_dagger","label":"Swift Dagger","pitch":1.1,"speed":1.15,"timbre":"sharp"},
    {"id":"gentle_healer","label":"Gentle Healer","pitch":1.0,"speed":0.95,"timbre":"soft"},
    {"id":"storm_caller","label":"Storm Caller","pitch":0.95,"speed":1.1,"timbre":"electric"},
    {"id":"royal_heir","label":"Royal Heir","pitch":1.0,"speed":0.9,"timbre":"clear"},
    {"id":"shadow_whisper","label":"Shadow Whisper","pitch":0.9,"speed":0.85,"timbre":"hushed"},
]
STANCES = ["heroic","stealth","scholarly","athletic","regal","mystic"]
ORIGINS = ["aethergate","emberfall","tidecaller","stonehold","starforge","verdant","frostpeak","voidborn"]
PETS = ["none","ember_fox","tide_turtle","sky_hawk","shadow_wolf","garden_sprite","mecha_pup","crystal_dragon"]
BODY_TYPES = ["slim","athletic","balanced","broad","heavy"]
EMOTES = ["heroic_idle","bow_salute","wave_greeting","battle_ready","hearty_laugh","inspect_relic","hearth_sit","victory_pose"]
SCAR_PATTERNS = ["none","cheek_scar","brow_slash","runic_ink","cyber_circuit","clan_crest","freckle_cluster"]
AVATAR_ART_MANIFEST = Path("/var/lib/axon-forge/media/player_avatar_assets/avatar_art_manifest.json")


def _load_avatar_art_assets() -> dict[str, Any]:
    if AVATAR_ART_MANIFEST.is_file():
        try:
            doc = json.loads(AVATAR_ART_MANIFEST.read_text(encoding="utf-8"))
            if isinstance(doc.get("assets"), dict):
                return doc["assets"]
        except Exception:
            pass
    return {}


def resolve_avatar_art_assets(spec: dict[str, Any]) -> dict[str, Any]:
    """Resolve 1-to-1 physical forged art URLs for every player-configured avatar choice."""
    norm = validate_and_normalize_avatar(spec)
    base = "/v1/media/files/player_avatar_assets"
    w = norm["wardrobe"]
    return {
        "hair_glb": f"{base}/hair/hair_{norm['hairstyle']}.glb",
        "facial_hair_glb": f"{base}/facial_hair/facial_hair_{norm['facial_hair']}.glb",
        "wardrobe_glb": f"{base}/wardrobe/outfit_{w}.glb",
        "wardrobe_dye_mask_png": f"{base}/wardrobe/outfit_{w}_dye_mask.png",
        "wardrobe_dye_mask_ktx2": f"{base}/wardrobe/outfit_{w}_dye_mask.ktx2",
        "weather_layer_glbs": [f"{base}/wardrobe/weather_{wl}.glb" for wl in norm["weather_layers"]],
        "headgear_glb": None if norm["headgear"] == "none" else f"{base}/accessories/headgear_{norm['headgear']}.glb",
        "eyewear_glb": None if norm["eyewear"] == "none" else f"{base}/accessories/eyewear_{norm['eyewear']}.glb",
        "backpack_glb": None if norm["backpack"] == "none" else f"{base}/accessories/backpacks_{norm['backpack']}.glb",
        "iris_png": f"{base}/face_overlays/iris_{norm['eye_color']}.png",
        "iris_ktx2": f"{base}/face_overlays/iris_{norm['eye_color']}.ktx2",
        "scar_overlay_png": None if norm["scar_pattern"] == "none" else f"{base}/face_overlays/overlay_{norm['scar_pattern']}.png",
        "skin_maps": {
            "micro_pore_normal": f"{base}/skin_maps/skin_micro_pore_normal.ktx2",
            "sss_thickness_mask": f"{base}/skin_maps/skin_sss_thickness_mask.ktx2",
            "melanin_undertone_lut": f"{base}/skin_maps/skin_melanin_undertone_lut.ktx2",
            "age_wrinkle_blend": f"{base}/skin_maps/skin_age_wrinkle_blend.ktx2",
        },
        "emote_bvh": f"{base}/emotes/emote_{norm['preview_emote']}.bvh",
    }


def get_avatar_creator_catalog() -> dict[str, Any]:
    return {
        "schema": "cereworld.avatar_creator/1", "body_sliders": BODY_SLIDERS, "facial_sliders": FACIAL_SLIDERS,
        "eye_colors": EYE_COLORS, "hairstyles": HAIRSTYLES, "facial_hair": FACIAL_HAIR, "hair_colors": HAIR_COLORS,
        "wardrobes": WARDROBES, "weather_layers": WEATHER_LAYERS, "headgear": HEADGEAR, "eyewear": EYEWEAR,
        "backpacks": BACKPACKS, "fabric_finishes": FABRIC_FINISHES, "voices": VOICES, "stances": STANCES,
        "origins": ORIGINS, "companion_pets": PETS, "body_types": BODY_TYPES,
        "emotes": EMOTES, "scar_patterns": SCAR_PATTERNS,
        "dye_wheel": {"primary": "#3b82f6", "secondary": "#f59e0b", "accent": "#ef4444"},
        "max_slots_per_player": MAX_SLOTS,
        "art_assets": _load_avatar_art_assets(),
    }

def _defaults() -> dict[str, Any]:
    d: dict[str, Any] = {}
    for s in BODY_SLIDERS + FACIAL_SLIDERS: d[s["key"]] = s["default"]
    d.update({"eye_color":"brown","hairstyle":"long_flow","facial_hair":"clean_shaven","hair_color":"dark_brown",
        "wardrobe":"knight_plate","primary_dye":"#3b82f6","secondary_dye":"#f59e0b","accent_dye":"#ef4444",
        "fabric_finish":"matte","weather_layers":[],"headgear":"none","eyewear":"none","backpack":"none",
        "voice_id":"heroic_baron","stance":"heroic","origin":"aethergate","companion_pet":"none",
        "scar_pattern":"none","preview_emote":"heroic_idle",
        "world_id":"aethergate_frontier","name":"Hero","player_id":"player_1"})
    return d

def _clamp(v, lo, hi, kind):
    try: n = int(v) if kind=="int" else float(v)
    except Exception: return None
    return max(lo, min(hi, n))

def validate_and_normalize_avatar(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    out = _defaults()
    if isinstance(spec, dict):
        for k, v in spec.items():
            if k in out: out[k] = v
    for s in BODY_SLIDERS + FACIAL_SLIDERS:
        c = _clamp(out.get(s["key"]), s["min"], s["max"], s["kind"])
        out[s["key"]] = c if c is not None else s["default"]
    # body_type int -> also keep label
    out["body_type_label"] = BODY_TYPES[int(out["body_type"])] if 0 <= int(out["body_type"]) < len(BODY_TYPES) else "balanced"
    for key, allowed in [("eye_color",EYE_COLORS),("hairstyle",HAIRSTYLES),("facial_hair",FACIAL_HAIR),
        ("hair_color",HAIR_COLORS),("wardrobe",WARDROBES),("fabric_finish",FABRIC_FINISHES),
        ("headgear",HEADGEAR),("eyewear",EYEWEAR),("backpack",BACKPACKS),("stance",STANCES),
        ("origin",ORIGINS),("companion_pet",PETS),("scar_pattern",SCAR_PATTERNS),("preview_emote",EMOTES)]:
        if out.get(key) not in allowed: out[key] = _defaults()[key]
    if out.get("voice_id") not in {v["id"] for v in VOICES}: out["voice_id"] = "heroic_baron"
    for k in ("primary_dye","secondary_dye","accent_dye"):
        if not isinstance(out.get(k), str) or not _HEX_RE.match(out[k]): out[k] = _defaults()[k]
        else: out[k] = out[k].lower()
    wl = out.get("weather_layers")
    out["weather_layers"] = [x for x in wl if x in WEATHER_LAYERS] if isinstance(wl, list) else []
    out["world_id"] = re.sub(r"[^a-z0-9_]+","",str(out.get("world_id") or "aethergate_frontier").lower())[:48] or "aethergate_frontier"
    out["name"] = str(out.get("name") or "Hero")[:48] or "Hero"
    out["player_id"] = str(out.get("player_id") or "player_1")[:48] or "player_1"
    return out

def randomize_avatar(world_id: str = "aethergate_frontier", seed: int | None = None) -> dict[str, Any]:
    rng = random.Random(seed)
    spec: dict[str, Any] = {"world_id": world_id}
    for s in BODY_SLIDERS + FACIAL_SLIDERS:
        spec[s["key"]] = rng.randint(int(s["min"]), int(s["max"])) if s["kind"]=="int" else round(rng.uniform(float(s["min"]), float(s["max"])), 1)
    spec.update({"eye_color": rng.choice(EYE_COLORS), "hairstyle": rng.choice(HAIRSTYLES),
        "facial_hair": rng.choice(FACIAL_HAIR), "hair_color": rng.choice(HAIR_COLORS),
        "wardrobe": rng.choice(WARDROBES), "fabric_finish": rng.choice(FABRIC_FINISHES),
        "headgear": rng.choice(HEADGEAR), "eyewear": rng.choice(EYEWEAR), "backpack": rng.choice(BACKPACKS),
        "voice_id": rng.choice(VOICES)["id"], "stance": rng.choice(STANCES), "origin": rng.choice(ORIGINS),
        "companion_pet": rng.choice(PETS),
        "primary_dye": "#%02x%02x%02x" % tuple(rng.randint(0,255) for _ in range(3)),
        "secondary_dye": "#%02x%02x%02x" % tuple(rng.randint(0,255) for _ in range(3)),
        "accent_dye": "#%02x%02x%02x" % tuple(rng.randint(0,255) for _ in range(3)),
        "weather_layers": rng.sample(WEATHER_LAYERS, rng.randint(0, len(WEATHER_LAYERS)))})
    return validate_and_normalize_avatar(spec)

def generate_from_prompt(prompt_text: str, world_id: str = "aethergate_frontier", seed: int | None = None) -> dict[str, Any]:
    t = str(prompt_text or "").lower()
    spec = randomize_avatar(world_id=world_id, seed=seed) if seed is not None else _defaults()
    # age / height
    m = re.search(r"(\d{1,2})\s*(?:years?|yo|old)", t)
    if m: spec["age_years"] = int(m.group(1))
    m = re.search(r"(\d{3})\s*cm", t)
    if m: spec["height_cm"] = int(m.group(1))
    for key, words in [("hair_color", HAIR_COLORS), ("eye_color", EYE_COLORS), ("hairstyle", HAIRSTYLES),
        ("facial_hair", FACIAL_HAIR), ("wardrobe", WARDROBES), ("stance", STANCES), ("origin", ORIGINS), ("companion_pet", PETS)]:
        for w in words:
            pat = rf"\b(?:{re.escape(w.replace('_', ' '))}|{re.escape(w)})\b"
            if re.search(pat, t): spec[key] = w; break
    for v in VOICES:
        if v["id"].replace("_"," ") in t or v["label"].lower() in t: spec["voice_id"] = v["id"]; break
    if "scar" in t or "tattoo" in t: spec["scars_tattoos"] = 70; spec["scar_pattern"] = "cheek_scar"
    if "cyber" in t: spec["scar_pattern"] = "cyber_circuit"
    if "rune" in t or "runic" in t: spec["scar_pattern"] = "runic_ink"
    if "freckle" in t: spec["freckles_density"] = 80
    if any(w in t for w in ("muscular","athletic","strong","buff")): spec["muscle_mass"] = 85; spec["body_type"] = 1
    if any(w in t for w in ("slim","lean","thin")): spec["muscle_mass"] = 25; spec["body_type"] = 0
    if any(w in t for w in ("broad","heavy","stocky")): spec["body_type"] = 4; spec["shoulder_width"] = 85
    if "tall" in t: spec["height_cm"] = max(spec.get("height_cm",175), 190)
    if "short" in t: spec["height_cm"] = min(spec.get("height_cm",175), 160)
    if "winter" in t: spec["weather_layers"] = ["winter_cloak"]
    if "rain" in t: spec["weather_layers"] = ["rain_gear"]
    if "festival" in t: spec["weather_layers"] = ["festival_attire"]
    return validate_and_normalize_avatar({**spec, "world_id": world_id})

def _checksum(payload: str) -> str:
    return hashlib.sha256(payload.encode()).hexdigest()[:8]

def encode_dna_code(spec: dict[str, Any]) -> str:
    norm = validate_and_normalize_avatar(spec)
    payload = base64.urlsafe_b64encode(json.dumps(norm, sort_keys=True, separators=(",",":")).encode()).decode().rstrip("=")
    return f"CERE-DNA-{payload}-{_checksum(payload)}"

def decode_dna_code(code: str) -> dict[str, Any]:
    if not isinstance(code, str) or not code.startswith("CERE-DNA-"): raise ValueError("invalid DNA code prefix")
    parts = code[len("CERE-DNA-"):].rsplit("-", 1)
    if len(parts) != 2: raise ValueError("invalid DNA code format")
    payload, chk = parts
    if _checksum(payload) != chk: raise ValueError("DNA code checksum mismatch")
    try: data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except Exception as e: raise ValueError(f"invalid DNA payload: {e}") from e
    if not isinstance(data, dict): raise ValueError("invalid DNA payload")
    return validate_and_normalize_avatar(data)

class PlayerAvatarStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB):
        self.db_path = Path(db_path); self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path)); self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE IF NOT EXISTS avatars(player_id TEXT, slot INTEGER, name TEXT, world_id TEXT, spec TEXT, active INTEGER DEFAULT 0, PRIMARY KEY(player_id, slot))")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_avatars_player ON avatars(player_id)")
        self.conn.commit()
    def save(self, player_id: str, spec: dict[str, Any], slot: int | None = None, *, make_active: bool = True) -> dict[str, Any]:
        norm = validate_and_normalize_avatar({**spec, "player_id": player_id})
        pid = str(player_id or "player_1")[:48]
        if slot is None:
            row = self.conn.execute("SELECT COALESCE(MAX(slot),-1) m FROM avatars WHERE player_id=?", (pid,)).fetchone()
            slot = int(row["m"]) + 1
            if slot >= MAX_SLOTS: raise ValueError(f"max {MAX_SLOTS} slots per player")
        if not (0 <= int(slot) < MAX_SLOTS): raise ValueError("slot out of range 0-7")
        if make_active: self.conn.execute("UPDATE avatars SET active=0 WHERE player_id=?", (pid,))
        self.conn.execute("INSERT INTO avatars(player_id,slot,name,world_id,spec,active) VALUES(?,?,?,?,?,?) ON CONFLICT(player_id,slot) DO UPDATE SET name=excluded.name,world_id=excluded.world_id,spec=excluded.spec,active=excluded.active",
            (pid, int(slot), norm["name"], norm["world_id"], json.dumps(norm, sort_keys=True), 1 if make_active else 0))
        self.conn.commit()
        return {"player_id": pid, "slot": int(slot), "active": make_active, "avatar": norm}
    def load(self, player_id: str, slot: int | None = None, world_id: str | None = None) -> dict[str, Any] | None:
        q, args = "SELECT * FROM avatars WHERE player_id=?", (str(player_id),)
        if slot is not None: q += " AND slot=?"; args += (int(slot),)
        if world_id: q += " AND world_id=?"; args += (world_id,)
        q += " ORDER BY active DESC, slot ASC LIMIT 1"
        row = self.conn.execute(q, args).fetchone()
        return json.loads(row["spec"]) if row else None
    def list_slots(self, player_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT slot,name,world_id,active FROM avatars WHERE player_id=? ORDER BY slot", (str(player_id),)).fetchall()
        return [{"slot": r["slot"], "name": r["name"], "world_id": r["world_id"], "active": bool(r["active"])} for r in rows]
    def set_active(self, player_id: str, slot: int) -> bool:
        cur = self.conn.execute("UPDATE avatars SET active=0 WHERE player_id=?", (str(player_id),))
        cur2 = self.conn.execute("UPDATE avatars SET active=1 WHERE player_id=? AND slot=?", (str(player_id), int(slot)))
        self.conn.commit(); return cur2.rowcount > 0
    def active(self, player_id: str) -> dict[str, Any] | None: return self.load(player_id)
    def close(self): self.conn.close()

def compile_runtime_avatar(spec: dict[str, Any]) -> dict[str, Any]:
    norm = validate_and_normalize_avatar(spec)
    voice = next((v for v in VOICES if v["id"] == norm["voice_id"]), VOICES[0])
    scale = round(norm["height_cm"] / 175.0, 4)
    morphs = {k: round(v / 100.0, 4) for k, v in norm.items() if isinstance(v, (int, float)) and k in {s["key"] for s in BODY_SLIDERS + FACIAL_SLIDERS}}
    return {
        "schema": "cereworld.runtime_avatar/1", "avatar": norm,
        "art_assets": resolve_avatar_art_assets(norm),
        "playerRig": {"scale": scale, "morphTargets": morphs, "dye": {"primary": norm["primary_dye"], "secondary": norm["secondary_dye"], "accent": norm["accent_dye"]},
            "wardrobe": norm["wardrobe"], "hairstyle": norm["hairstyle"], "hairColor": norm["hair_color"], "eyeColor": norm["eye_color"],
            "fabricFinish": norm["fabric_finish"], "weatherLayers": norm["weather_layers"], "headgear": norm["headgear"], "eyewear": norm["eyewear"], "backpack": norm["backpack"],
            "scarPattern": norm["scar_pattern"], "previewEmote": norm["preview_emote"]},
        "sensory_v6": {"identity_lock_anchor": {"avatar_id": hashlib.sha256(json.dumps(norm, sort_keys=True).encode()).hexdigest()[:16],
            "name": norm["name"], "origin": norm["origin"], "voice_id": norm["voice_id"], "eye_color": norm["eye_color"], "hair_color": norm["hair_color"]},
            "arkit52_baseline": {f"blendshape_{i:02d}": round(norm.get(["jaw_width","chin_prominence","cheekbone_height","nose_bridge","nose_width","brow_ridge","eye_size","eye_tilt","lip_fullness","freckles_density"][i % 10], 50) / 100.0, 4) for i in range(52)},
            "voice": voice},
    }

def _self_test() -> None:
    assert len(get_avatar_creator_catalog()["hairstyles"]) >= 16
    assert validate_and_normalize_avatar({"height_cm": 999, "age_years": 5})["height_cm"] == 205
    assert decode_dna_code(encode_dna_code(randomize_avatar(seed=1)))["world_id"] == "aethergate_frontier"
    assert generate_from_prompt("red hair, blue eyes, scarred knight, 30 years old")["hair_color"] == "red"
    print("cereworld_avatar_creator self-test OK")

if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv: _self_test()
    else: print(json.dumps(get_avatar_creator_catalog(), indent=2))
