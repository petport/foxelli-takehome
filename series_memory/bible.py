"""Series bible parser for <Series>/series.json.

Parses structured narrative bibles, non-negotiables, visual style rules,
character definitions (wardrobe/prop motifs, speaking-tone rules, forbidden
traits), and declared reference_images mappings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Optional


_ROLE_SPLIT_RE = re.compile(r"\s+(?:—|--|–|-)\s+")
_BULLET_SPLIT_RE = re.compile(r"(?:^|\n)\s*[-•*]\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")

_WARDROBE_KEYWORDS = (
    "hoodie",
    "suit",
    "coat",
    "dress",
    "shirt",
    "jeans",
    "workwear",
    "boots",
    "veil",
    "collar",
    "sleeves",
    "skirt",
    "lipstick",
    "tactical",
    "wardrobe",
    "clothing",
    "earth/stone/olive",
    "rust/burgundy",
    "camel/cream/plum",
    "indigo",
    "lab coat",
    "robe",
    "uniform",
    "vest",
)

_PROP_KEYWORDS = (
    "obsidian ring",
    "ring",
    "slave mark",
    "mark on his throat",
    "throat mark",
    "phone",
    "ear defenders",
    "portable monitor",
    "monitor",
    "handheld camera",
    "camera",
    "sealed letter",
    "envelope",
    "letter",
    "archival box",
    "servant-bell",
    "bell flag",
    "flag",
    "watch",
    "salt lines",
    "compass",
    "observation glass",
)


def normalize_name_token(text: str) -> str:
    """Lowercase alphanumeric normalization preserving spaces."""
    cleaned = re.sub(r"[_\-/]+", " ", text.lower())
    cleaned = re.sub(r"[^a-z0-9#\s()]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def split_character_header(raw_name: str) -> tuple[str, str]:
    """Split 'Elias Vale — field lead / host' into ('Elias Vale', 'field lead / host')."""
    parts = _ROLE_SPLIT_RE.split(raw_name.strip(), maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return raw_name.strip(), ""


def is_plural_group_character(canonical_name: str) -> bool:
    """Detect group character definitions such as 'Containment officers (non-speaking)'."""
    base = re.sub(r"\([^)]*\)", "", canonical_name).strip().lower()
    words = [w for w in re.split(r"\s+", base) if w]
    if not words:
        return False
    head = words[-1]
    if head in {"officers", "hunters", "guards", "creatures", "soldiers", "students"}:
        return True
    if "(non-speaking)" in canonical_name.lower() and head.endswith("s"):
        return True
    return False


def build_character_aliases(canonical_name: str, raw_name: str) -> list[str]:
    """Generate deterministic lookup aliases for a canonical character name."""
    aliases: list[str] = []

    def _add(val: str) -> None:
        v = val.strip()
        if v and v not in aliases:
            aliases.append(v)

    _add(canonical_name)
    _add(raw_name)

    no_parens = re.sub(r"\s*\([^)]*\)\s*", " ", canonical_name).strip()
    _add(no_parens)

    lower = no_parens.lower()
    if lower.startswith("the "):
        without_the = no_parens[4:].strip()
        _add(without_the)
        # Also add distinctive head noun for titled roles like 'The Containment Chief' -> 'chief'
        tokens = [t for t in re.split(r"\s+", without_the) if t]
        if len(tokens) >= 2:
            _add(tokens[-1])

    # Strip trailing '#2' / numbering for matching 'Patient #2' <-> 'patient'
    no_hash = re.sub(r"\s*#\d+\b", "", no_parens).strip()
    if no_hash and no_hash != no_parens:
        _add(no_hash)

    # First name alias for multi-word personal names (e.g. 'Noah Calloway' -> 'Noah')
    if not lower.startswith("the ") and not is_plural_group_character(canonical_name):
        words = [w for w in re.split(r"\s+", no_hash) if re.match(r"^[A-Za-z]+$", w)]
        if len(words) >= 2:
            _add(words[0])

    # Singular form for plural group roles ('Containment officers' -> 'officer', 'containment officer')
    if is_plural_group_character(canonical_name):
        words = [w for w in re.split(r"\s+", no_parens) if w]
        if words and words[-1].lower().endswith("s"):
            singular_head = words[-1][:-1]
            _add(singular_head)
            _add(" ".join(words[:-1] + [singular_head]))

    return aliases


@dataclass
class NonNegotiableRule:
    """A single structured rule parsed from bible.non_negotiables or visual_style."""

    rule_id: str
    text: str
    rule_type: str  # "character" | "visual" | "continuity" | "audio" | "story" | "production"
    severity: str = "critical"  # "critical" | "minor"
    character_names: list[str] = field(default_factory=list)
    forbidden_terms: list[str] = field(default_factory=list)
    episode_constraint: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NonNegotiableRule":
        return cls(**data)


@dataclass
class VisualStyleSpec:
    """Structured representation of bible.visual_style."""

    raw_text: str
    color_cues: list[str] = field(default_factory=list)
    camera_rules: list[str] = field(default_factory=list)
    prop_and_mark_rules: list[str] = field(default_factory=list)
    forbidden_visuals: list[str] = field(default_factory=list)
    wardrobe_lanes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VisualStyleSpec":
        return cls(**data)


@dataclass
class BibleCharacter:
    """Canonical character definition parsed from series.json['characters']."""

    canonical_name: str
    raw_name: str
    role: str = ""
    description: str = ""
    visual_tells: list[str] = field(default_factory=list)
    wardrobe_motifs: list[str] = field(default_factory=list)
    prop_motifs: list[str] = field(default_factory=list)
    speaking_tone_rules: list[str] = field(default_factory=list)
    forbidden_traits: list[str] = field(default_factory=list)
    is_group: bool = False
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BibleCharacter":
        return cls(**data)


@dataclass
class ReferenceImageEntry:
    """Declared reference_images entry in series.json."""

    character: str
    image: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceImageEntry":
        return cls(character=str(data.get("character", "")), image=str(data.get("image", "")))


@dataclass
class SeriesBible:
    """Parsed representation of <Series>/series.json."""

    series_name: str
    series_dir: Optional[str] = None
    logline: str = ""
    concept: str = ""
    genre: str = ""
    comparables: str = ""
    audience: str = ""
    tropes: str = ""
    world: str = ""
    tone: str = ""
    heat_level: str = ""
    darkness_level: str = ""
    season_arc: str = ""
    central_question: str = ""
    visual_style: VisualStyleSpec = field(default_factory=lambda: VisualStyleSpec(raw_text=""))
    non_negotiables_raw: str = ""
    non_negotiables: list[NonNegotiableRule] = field(default_factory=list)
    characters: list[BibleCharacter] = field(default_factory=list)
    reference_images: list[ReferenceImageEntry] = field(default_factory=list)
    raw_bible: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path_or_dir: str | Path) -> "SeriesBible":
        p = Path(path_or_dir)
        series_json = p / "series.json" if p.is_dir() else p
        if not series_json.is_file():
            raise FileNotFoundError(f"series.json not found at {series_json}")
        data = json.loads(series_json.read_text(encoding="utf-8"))
        return cls.from_dict(data, series_dir=series_json.parent)

    @classmethod
    def from_persisted_dict(cls, data: dict[str, Any]) -> "SeriesBible":
        vs_raw = data.get("visual_style")
        if isinstance(vs_raw, dict):
            visual_style = VisualStyleSpec.from_dict(vs_raw)
        else:
            visual_style = VisualStyleSpec(raw_text=str(vs_raw or ""))
        return cls(
            series_name=str(data.get("series_name") or ""),
            series_dir=data.get("series_dir"),
            logline=str(data.get("logline") or ""),
            concept=str(data.get("concept") or ""),
            genre=str(data.get("genre") or ""),
            comparables=str(data.get("comparables") or ""),
            audience=str(data.get("audience") or ""),
            tropes=str(data.get("tropes") or ""),
            world=str(data.get("world") or ""),
            tone=str(data.get("tone") or ""),
            heat_level=str(data.get("heat_level") or ""),
            darkness_level=str(data.get("darkness_level") or ""),
            season_arc=str(data.get("season_arc") or ""),
            central_question=str(data.get("central_question") or ""),
            visual_style=visual_style,
            non_negotiables_raw=str(data.get("non_negotiables_raw") or ""),
            non_negotiables=[NonNegotiableRule.from_dict(r) for r in (data.get("non_negotiables") or [])],
            characters=[BibleCharacter.from_dict(c) for c in (data.get("characters") or [])],
            reference_images=[ReferenceImageEntry.from_dict(ri) for ri in (data.get("reference_images") or [])],
            raw_bible=dict(data.get("raw_bible") or {}),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], series_dir: Optional[str | Path] = None) -> "SeriesBible":
        if "series_name" in data and isinstance(data.get("non_negotiables"), list):
            return cls.from_persisted_dict(data)
        series_name = str(data.get("series") or "").strip()
        if not series_name and series_dir is not None:
            series_name = Path(series_dir).name

        bible_block = data.get("bible") or {}
        if not isinstance(bible_block, dict):
            bible_block = {}

        raw_chars = data.get("characters") or []
        characters: list[BibleCharacter] = []
        for entry in raw_chars:
            if isinstance(entry, dict) and entry.get("name"):
                characters.append(_parse_bible_character(entry))

        visual_style_raw = str(bible_block.get("visual_style") or "")
        visual_style = _parse_visual_style(visual_style_raw, characters)

        non_neg_raw = str(bible_block.get("non_negotiables") or "")
        non_negotiables = _parse_non_negotiables(non_neg_raw, visual_style_raw, characters)

        # Enrich character speaking_tone_rules / wardrobe_motifs / forbidden_traits from bible rules
        _enrich_characters_from_bible(characters, visual_style, non_negotiables)

        ref_entries: list[ReferenceImageEntry] = []
        for item in data.get("reference_images") or []:
            if isinstance(item, dict) and item.get("image"):
                ref_entries.append(
                    ReferenceImageEntry(
                        character=str(item.get("character") or "").strip(),
                        image=str(item.get("image") or "").strip(),
                    )
                )

        return cls(
            series_name=series_name,
            series_dir=str(Path(series_dir).resolve()) if series_dir is not None else None,
            logline=str(bible_block.get("logline") or ""),
            concept=str(bible_block.get("concept") or ""),
            genre=str(bible_block.get("genre") or ""),
            comparables=str(bible_block.get("comparables") or ""),
            audience=str(bible_block.get("audience") or ""),
            tropes=str(bible_block.get("tropes") or ""),
            world=str(bible_block.get("world") or ""),
            tone=str(bible_block.get("tone") or ""),
            heat_level=str(bible_block.get("heat_level") or ""),
            darkness_level=str(bible_block.get("darkness_level") or ""),
            season_arc=str(bible_block.get("season_arc") or ""),
            central_question=str(bible_block.get("central_question") or ""),
            visual_style=visual_style,
            non_negotiables_raw=non_neg_raw,
            non_negotiables=non_negotiables,
            characters=characters,
            reference_images=ref_entries,
            raw_bible=dict(bible_block),
        )

    def get_character(self, query: str) -> Optional[BibleCharacter]:
        q_norm = normalize_name_token(query)
        if not q_norm:
            return None
        for ch in self.characters:
            if normalize_name_token(ch.canonical_name) == q_norm:
                return ch
        for ch in self.characters:
            for alias in ch.aliases:
                if normalize_name_token(alias) == q_norm:
                    return ch
        return None

    def rules_for_character(self, canonical_name: str) -> list[NonNegotiableRule]:
        target = normalize_name_token(canonical_name)
        return [
            r
            for r in self.non_negotiables
            if any(normalize_name_token(c) == target for c in r.character_names)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_name": self.series_name,
            "series_dir": self.series_dir,
            "logline": self.logline,
            "concept": self.concept,
            "genre": self.genre,
            "comparables": self.comparables,
            "audience": self.audience,
            "tropes": self.tropes,
            "world": self.world,
            "tone": self.tone,
            "heat_level": self.heat_level,
            "darkness_level": self.darkness_level,
            "season_arc": self.season_arc,
            "central_question": self.central_question,
            "visual_style": self.visual_style.to_dict(),
            "non_negotiables_raw": self.non_negotiables_raw,
            "non_negotiables": [r.to_dict() for r in self.non_negotiables],
            "characters": [c.to_dict() for c in self.characters],
            "reference_images": [ri.to_dict() for ri in self.reference_images],
            "raw_bible": self.raw_bible,
        }


def _append_unique(items: list[str], value: str) -> None:
    cleaned = re.sub(r"\s+", " ", value).strip(" .;-—")
    if cleaned and cleaned not in items:
        items.append(cleaned)


def _extract_keyword_phrases(text: str, keywords: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    sentences = re.split(r"[\n.;]+", text)
    for sent in sentences:
        s_clean = sent.strip()
        if not s_clean:
            continue
        s_low = s_clean.lower()
        for kw in keywords:
            if re.search(r"\b" + re.escape(kw) + r"\b", s_low):
                _append_unique(found, s_clean)
                break
    return found


def _parse_bible_character(entry: dict[str, Any]) -> BibleCharacter:
    raw_name = str(entry.get("name") or "").strip()
    desc = str(entry.get("description") or "").strip()
    canonical_name, header_role = split_character_header(raw_name)

    role = header_role
    if not role and desc:
        lead_match = re.match(r"^([A-Z][A-Z0-9\s\-'#]{2,35})\s*(?:—|--|–|-)\s*", desc)
        if lead_match:
            role = lead_match.group(1).strip()

    visual_tells: list[str] = []
    speaking_rules: list[str] = []
    forbidden: list[str] = []

    for paragraph in re.split(r"\n+", desc):
        p = paragraph.strip()
        if not p:
            continue
        p_low = p.lower()
        if p_low.startswith("visual tell:"):
            _append_unique(visual_tells, p.split(":", 1)[1])
        if p_low.startswith("voice:"):
            _append_unique(speaking_rules, p.split(":", 1)[1])
        for m in re.finditer(r"(?:never play|never read as|must never|forbidden)\s*:?\s*([^.\n]+)", p, re.I):
            _append_unique(forbidden, m.group(1))
        for m in re.finditer(r"calls (?:her|him)\s+'([^']+)'", p, re.I):
            _append_unique(speaking_rules, f"Uses signature address '{m.group(1)}'")

    wardrobe_motifs = _extract_keyword_phrases(desc, _WARDROBE_KEYWORDS)
    prop_motifs = _extract_keyword_phrases(desc, _PROP_KEYWORDS)
    is_group = is_plural_group_character(canonical_name)
    aliases = build_character_aliases(canonical_name, raw_name)

    return BibleCharacter(
        canonical_name=canonical_name,
        raw_name=raw_name,
        role=role,
        description=desc,
        visual_tells=visual_tells,
        wardrobe_motifs=wardrobe_motifs,
        prop_motifs=prop_motifs,
        speaking_tone_rules=speaking_rules,
        forbidden_traits=forbidden,
        is_group=is_group,
        aliases=aliases,
    )


def _parse_visual_style(raw_text: str, characters: list[BibleCharacter]) -> VisualStyleSpec:
    color_cues: list[str] = []
    camera_rules: list[str] = []
    prop_rules: list[str] = []
    forbidden_visuals: list[str] = []
    wardrobe_lanes: dict[str, str] = {}

    if not raw_text.strip():
        return VisualStyleSpec(raw_text="")

    for m in re.finditer(r"FORBIDDEN\s*:\s*([^.\n]+)", raw_text, re.I):
        for item in m.group(1).split(","):
            _append_unique(forbidden_visuals, item)

    # Parse explicit wardrobe lanes (e.g. 'Wardrobe lanes: Elias warm earth/stone/olive, ...')
    lane_match = re.search(r"Wardrobe lanes\s*:\s*([^.\n]+)", raw_text, re.I)
    if lane_match:
        lane_body = lane_match.group(1).split("—")[0]
        for clause in lane_body.split(","):
            clause_s = clause.strip()
            for ch in characters:
                first_tok = ch.canonical_name.split()[0].lower()
                if clause_s.lower().startswith(first_tok + " "):
                    wardrobe_lanes[ch.canonical_name] = clause_s[len(first_tok) :].strip()

    for block in re.split(r"\n+", raw_text):
        for sent in _SENTENCE_SPLIT_RE.split(block.strip()):
            s = sent.strip()
            if not s:
                continue
            low = s.lower()
            if any(k in low for k in ("color", "desaturated", "black", "ember", "warm", "light", "palette", "glow")):
                _append_unique(color_cues, s)
            if any(k in low for k in ("camera", "shot", "frame", "fixed", "handheld", "wide", "close")):
                _append_unique(camera_rules, s)
            if any(k in low for k in _PROP_KEYWORDS):
                _append_unique(prop_rules, s)
            if any(k in low for k in ("avoid ", "never ", "forbidden", "nobody in generic")):
                _append_unique(forbidden_visuals, s)

    return VisualStyleSpec(
        raw_text=raw_text,
        color_cues=color_cues,
        camera_rules=camera_rules,
        prop_and_mark_rules=prop_rules,
        forbidden_visuals=forbidden_visuals,
        wardrobe_lanes=wardrobe_lanes,
    )


def _match_characters_in_text(text: str, characters: list[BibleCharacter]) -> list[str]:
    matched: list[str] = []
    low = text.lower()
    for ch in characters:
        for alias in ch.aliases:
            a_low = alias.lower().strip()
            if len(a_low) < 3:
                continue
            if re.search(r"\b" + re.escape(a_low) + r"(?:'s)?\b", low):
                if ch.canonical_name not in matched:
                    matched.append(ch.canonical_name)
                break
    return matched


def _classify_rule_type(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("voice", "v.o.", "dialogue", "speak", "sound", "harmonic", "scream", "whisper", "exclamations")):
        return "audio"
    if any(k in low for k in ("ring", "mark", "throat", "lipstick", "phone", "ear defenders", "camera", "nursery fixed", "continuity", "wardrobe", "hoodie", "suit")):
        return "continuity"
    if any(k in low for k in ("glowing eyes", "vfx", "energy waves", "distortion", "flash", "darkness")):
        return "visual"
    if any(k in low for k in ("max 2:30", "3 seconds", "cold open", "locations", "consecutive episodes", "retention")):
        return "production"
    if any(k in low for k in ("never show", "never let", "never make", "defeated", "pathetic", "cruel", "stillness", "immune")):
        return "character"
    return "story"


def _extract_episode_constraint(text: str, matched_chars: list[str]) -> Optional[dict[str, Any]]:
    low = text.lower()
    # e.g. "Seraphina's V.O. only in episodes 1–5 as establishment, then retired."
    vo_m = re.search(r"v\.?o\.?\s+only\s+in\s+episodes?\s+(\d+)\s*[–\-to]+\s*(\d+)", low)
    if vo_m:
        return {
            "type": "vo_only_episodes",
            "character": matched_chars[0] if matched_chars else "",
            "min_episode": int(vo_m.group(1)),
            "max_episode": int(vo_m.group(2)),
        }
    # e.g. "max 2:30/episode"
    dur_m = re.search(r"max\s+(\d+):(\d{2})\s*/?\s*episode", low)
    if dur_m:
        return {
            "type": "max_duration_sec",
            "max_sec": int(dur_m.group(1)) * 60 + int(dur_m.group(2)),
        }
    # e.g. "No cold opens longer than 5 seconds"
    co_m = re.search(r"no\s+cold\s+opens?\s+longer\s+than\s+(\d+)\s+seconds?", low)
    if co_m:
        return {
            "type": "max_cold_open_sec",
            "max_sec": int(co_m.group(1)),
        }
    # e.g. "2 affected non-speaking officers"
    off_m = re.search(r"(\d+)\s+affected\s+non-speaking\s+officers", low)
    if off_m:
        return {
            "type": "max_officers",
            "max_count": int(off_m.group(1)),
        }
    return None


def _extract_forbidden_terms(text: str) -> list[str]:
    terms: list[str] = []
    for m in re.finditer(
        r"(?:FORBIDDEN(?:\s+for\s+\w+)?|DO NOT INVENT|THE HAUNTING CANNOT|NEVER)\s*:\s*([^.\n]+)",
        text,
        re.I,
    ):
        for chunk in re.split(r"[,;]", m.group(1)):
            _append_unique(terms, chunk)
    if not terms and re.search(r"\b(?:never|cannot|forbidden)\b", text, re.I):
        for m in re.finditer(r"\b(?:never|cannot)\s+([^.;,\n]+)", text, re.I):
            _append_unique(terms, m.group(1))
    return terms


def _parse_non_negotiables(
    non_neg_raw: str,
    visual_style_raw: str,
    characters: list[BibleCharacter],
) -> list[NonNegotiableRule]:
    rules: list[NonNegotiableRule] = []
    raw = non_neg_raw.strip()
    if raw:
        if _BULLET_SPLIT_RE.search(raw):
            chunks = [c.strip() for c in _BULLET_SPLIT_RE.split(raw) if c.strip()]
        else:
            # Dense paragraph non_negotiables (e.g. The Haunted Crew, The Villain's Therapist)
            chunks = [s.strip() for s in _SENTENCE_SPLIT_RE.split(raw) if s.strip()]

        for idx, chunk in enumerate(chunks, start=1):
            chars = _match_characters_in_text(chunk, characters)
            r_type = _classify_rule_type(chunk)
            forbidden = _extract_forbidden_terms(chunk)
            constraint = _extract_episode_constraint(chunk, chars)
            rules.append(
                NonNegotiableRule(
                    rule_id=f"NN-{idx:02d}",
                    text=chunk,
                    rule_type=r_type,
                    severity="critical",
                    character_names=chars,
                    forbidden_terms=forbidden,
                    episode_constraint=constraint,
                )
            )

    # Also capture explicit FORBIDDEN clauses in visual_style if not already represented
    for m in re.finditer(r"FORBIDDEN\s*:\s*([^.\n]+)", visual_style_raw, re.I):
        clause = f"FORBIDDEN visual elements: {m.group(1).strip()}"
        chars = _match_characters_in_text(visual_style_raw, characters)
        rules.append(
            NonNegotiableRule(
                rule_id=f"VS-FORBIDDEN-{len(rules) + 1:02d}",
                text=clause,
                rule_type="visual",
                severity="critical",
                character_names=chars,
                forbidden_terms=[x.strip() for x in m.group(1).split(",") if x.strip()],
                episode_constraint=None,
            )
        )

    return rules


def _enrich_characters_from_bible(
    characters: list[BibleCharacter],
    visual_style: VisualStyleSpec,
    non_negotiables: list[NonNegotiableRule],
) -> None:
    by_name = {c.canonical_name: c for c in characters}
    for cname, lane in visual_style.wardrobe_lanes.items():
        if cname in by_name:
            _append_unique(by_name[cname].wardrobe_motifs, lane)

    for rule in non_negotiables:
        low = rule.text.lower()
        for cname in rule.character_names:
            ch = by_name.get(cname)
            if ch is None:
                continue
            if rule.rule_type == "audio" or any(
                k in low for k in ("voice", "dialogue", "statements only", "tone", "v.o.", "humor", "deadpan")
            ):
                _append_unique(ch.speaking_tone_rules, rule.text)
            for kw in _WARDROBE_KEYWORDS:
                if kw in low:
                    _append_unique(ch.wardrobe_motifs, rule.text)
                    break
            for kw in _PROP_KEYWORDS:
                if kw in low:
                    _append_unique(ch.prop_motifs, rule.text)
                    break
            for ft in rule.forbidden_terms:
                _append_unique(ch.forbidden_traits, ft)
