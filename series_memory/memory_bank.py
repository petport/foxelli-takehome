"""Persistent cross-episode SeriesMemoryBank and zero-metadata series auto-matcher.

Stores and updates per-series narrative bibles, canonical cast visual descriptors,
observed cross-episode character appearances, wardrobe/prop motifs, and
speaking-tone rules learned from reviewed episodes (e.g. Bound to the Demon King
Episode 04 -> Episode 06). Supports both SQLite (.db/.sqlite) and JSON (.json)
persistence backends, plus zero-metadata series identification from bare .mp4
keyframes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional, Sequence

from PIL import Image

from .bible import SeriesBible, normalize_name_token
from .cast_matcher import (
    CanonicalCharacterRecord,
    CastCatalog,
    CastMatcher,
    ImageDescriptor,
    compute_image_descriptor,
    descriptor_similarity,
    extract_frame_regions,
    score_regions_against_look,
)


_SPEAKING_NOTE_KEYWORDS = (
    "manner of speaking",
    "manner",
    "speaking",
    "speaks",
    "voice",
    "v.o.",
    "v.o",
    "vo",
    "intonation",
    "delivery",
    "tone",
    "accent",
    "robotic",
    "playful",
    "teasing",
    "dialogue",
    "phrase",
    "phrases",
    "sound",
    "louder",
    "whisper",
)

_VISUAL_DEMEANOR_KEYWORDS = (
    "looks different",
    "different character",
    "looks like a different",
    "gaze",
    "smirk",
    "eyes",
    "face",
    "soft",
    "alfa",
    "alpha",
    "mysterious",
    "bad guy",
    "regular person",
    "dark bags",
    "wet face",
    "emotion",
    "vibe",
    "attractive",
    "scared animal",
)

_PROP_AND_WARDROBE_PATTERNS: tuple[tuple[str, str, str], ...] = (
    # (regex_pattern, canonical_motif_label, kind: "prop" | "wardrobe")
    (r"\bsalt\s+lines?\b", "salt lines at threshold/door", "prop"),
    (r"\b(?:obsidian\s+)?ring\b", "obsidian ring (glow/pulse state)", "prop"),
    (r"\bslave\s+mark\b|\bthroat\s+mark\b", "throat mark progression/pulse", "prop"),
    (r"\bcompass\b", "supernatural tracking compass", "prop"),
    (r"\bcicrle\b|\bcircle\b", "summoning/ritual circle", "prop"),
    (r"\bwet\s+face\b", "wet-face shot-to-shot state continuity", "wardrobe"),
    (r"\bdark\s+bags\b", "under-eye dark bags continuity", "wardrobe"),
    (r"\bhoodie\b", "oversized hoodie worn as armor", "wardrobe"),
    (r"\bblack\s+suit\b|\bsuit\b", "pristine jet-black suit", "wardrobe"),
    (r"\bred\s+lipstick\b|\blipstick\b", "immaculate red lipstick state", "wardrobe"),
    (r"\bear\s+defenders?\b", "protective ear defenders", "prop"),
    (r"\bmonitor\b", "portable two-feed monitor", "prop"),
    (r"\benvelope\b|\bletter\b", "sealed letter/envelope", "prop"),
    (r"\bflag\b|\bservant[\-\s]bell\b", "nursery servant-bell flag", "prop"),
    (r"\bphone\b", "phone in hand", "prop"),
)


def parse_episode_number(label: str) -> Optional[int]:
    """Extract integer episode number from labels like 'Episode 04', 'Episode_04_clean.mp4', 'ep6', 'E12_v2.mp4'."""
    if not label:
        return None
    for pat in (
        r"(?<![A-Za-z0-9])episode[\s_\-]*0*(\d{1,3})(?![0-9])",
        r"(?:^|[\s_\-/])ep[\s_\-]*0*(\d{1,3})(?![0-9])",
        r"(?:^|[\s_\-/])e0*(\d{1,3})(?:[\s_\-.]|$)",
    ):
        m = re.search(pat, label, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def _append_unique_str(target: list[str], item: str) -> bool:
    cleaned = re.sub(r"\s+", " ", item).strip()
    if cleaned and cleaned not in target:
        target.append(cleaned)
        return True
    return False


@dataclass
class ObservedVisualMemory:
    """Persisted visual appearance exemplar of a character from a reviewed episode."""

    episode_id: str
    timestamp: float
    face_descriptor: ImageDescriptor
    wardrobe_descriptor: ImageDescriptor
    full_descriptor: ImageDescriptor
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "timestamp": round(self.timestamp, 2),
            "face_descriptor": self.face_descriptor.to_dict(),
            "wardrobe_descriptor": self.wardrobe_descriptor.to_dict(),
            "full_descriptor": self.full_descriptor.to_dict(),
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ObservedVisualMemory":
        return cls(
            episode_id=str(data["episode_id"]),
            timestamp=float(data.get("timestamp", 0.0)),
            face_descriptor=ImageDescriptor.from_dict(data["face_descriptor"]),
            wardrobe_descriptor=ImageDescriptor.from_dict(data["wardrobe_descriptor"]),
            full_descriptor=ImageDescriptor.from_dict(data["full_descriptor"]),
            confidence=float(data.get("confidence", 0.0)),
        )


@dataclass
class CharacterMemoryRecord:
    """Cross-episode accumulated memory for a single canonical character."""

    canonical_name: str
    in_bible: bool
    role: str = ""
    aliases: list[str] = field(default_factory=list)
    wardrobe_motifs: list[str] = field(default_factory=list)
    prop_motifs: list[str] = field(default_factory=list)
    speaking_tone_rules: list[str] = field(default_factory=list)
    visual_expectations: list[str] = field(default_factory=list)
    forbidden_traits: list[str] = field(default_factory=list)
    observed_visuals: list[ObservedVisualMemory] = field(default_factory=list)
    episodes_seen: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_name": self.canonical_name,
            "in_bible": self.in_bible,
            "role": self.role,
            "aliases": list(self.aliases),
            "wardrobe_motifs": list(self.wardrobe_motifs),
            "prop_motifs": list(self.prop_motifs),
            "speaking_tone_rules": list(self.speaking_tone_rules),
            "visual_expectations": list(self.visual_expectations),
            "forbidden_traits": list(self.forbidden_traits),
            "observed_visuals": [ov.to_dict() for ov in self.observed_visuals],
            "episodes_seen": list(self.episodes_seen),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CharacterMemoryRecord":
        return cls(
            canonical_name=str(data["canonical_name"]),
            in_bible=bool(data.get("in_bible", False)),
            role=str(data.get("role", "")),
            aliases=[str(x) for x in data.get("aliases", [])],
            wardrobe_motifs=[str(x) for x in data.get("wardrobe_motifs", [])],
            prop_motifs=[str(x) for x in data.get("prop_motifs", [])],
            speaking_tone_rules=[str(x) for x in data.get("speaking_tone_rules", [])],
            visual_expectations=[str(x) for x in data.get("visual_expectations", [])],
            forbidden_traits=[str(x) for x in data.get("forbidden_traits", [])],
            observed_visuals=[
                ObservedVisualMemory.from_dict(ov) for ov in data.get("observed_visuals", [])
            ],
            episodes_seen=[str(x) for x in data.get("episodes_seen", [])],
        )


@dataclass
class EpisodeMemoryRecord:
    """Summary of what was learned and stored from a reviewed episode."""

    episode_id: str
    episode_number: Optional[int]
    source_label: str
    notes_ingested: int = 0
    learned_character_updates: dict[str, list[str]] = field(default_factory=dict)
    key_props_mentioned: list[str] = field(default_factory=list)
    episode_palette_descriptor: Optional[ImageDescriptor] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "episode_number": self.episode_number,
            "source_label": self.source_label,
            "notes_ingested": self.notes_ingested,
            "learned_character_updates": {
                k: list(v) for k, v in self.learned_character_updates.items()
            },
            "key_props_mentioned": list(self.key_props_mentioned),
            "episode_palette_descriptor": (
                self.episode_palette_descriptor.to_dict()
                if self.episode_palette_descriptor is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeMemoryRecord":
        ep_desc_raw = data.get("episode_palette_descriptor")
        return cls(
            episode_id=str(data["episode_id"]),
            episode_number=data.get("episode_number"),
            source_label=str(data.get("source_label", "")),
            notes_ingested=int(data.get("notes_ingested", 0)),
            learned_character_updates={
                str(k): [str(i) for i in v]
                for k, v in (data.get("learned_character_updates") or {}).items()
            },
            key_props_mentioned=[str(x) for x in data.get("key_props_mentioned", [])],
            episode_palette_descriptor=(
                ImageDescriptor.from_dict(ep_desc_raw) if isinstance(ep_desc_raw, dict) else None
            ),
        )


@dataclass
class SeriesMemoryRecord:
    """Complete persisted memory state for a single series."""

    series_name: str
    series_dir: Optional[str]
    bible: SeriesBible
    cast_catalog: CastCatalog
    character_memories: dict[str, CharacterMemoryRecord] = field(default_factory=dict)
    episodes: dict[str, EpisodeMemoryRecord] = field(default_factory=dict)

    def get_matcher(self) -> CastMatcher:
        return CastMatcher(bible=self.bible, catalog=self.cast_catalog)

    def get_character_memory(self, query: str) -> Optional[CharacterMemoryRecord]:
        if query in self.character_memories:
            return self.character_memories[query]
        rec = self.cast_catalog.resolve(query)
        if rec is not None and rec.canonical_name in self.character_memories:
            return self.character_memories[rec.canonical_name]
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_name": self.series_name,
            "series_dir": self.series_dir,
            "bible": self.bible.to_dict(),
            "cast_catalog": self.cast_catalog.to_dict(),
            "character_memories": {k: v.to_dict() for k, v in self.character_memories.items()},
            "episodes": {k: v.to_dict() for k, v in self.episodes.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SeriesMemoryRecord":
        return cls(
            series_name=str(data["series_name"]),
            series_dir=data.get("series_dir"),
            bible=SeriesBible.from_persisted_dict(data["bible"]),
            cast_catalog=CastCatalog.from_dict(data["cast_catalog"]),
            character_memories={
                str(k): CharacterMemoryRecord.from_dict(v)
                for k, v in (data.get("character_memories") or {}).items()
            },
            episodes={
                str(k): EpisodeMemoryRecord.from_dict(v)
                for k, v in (data.get("episodes") or {}).items()
            },
        )


@dataclass
class SeriesAutoMatchResult:
    """Zero-metadata series identification result for a bare .mp4."""

    series_name: str
    confidence: float
    match_source: str
    matched_characters: list[str] = field(default_factory=list)
    runner_up_series: Optional[str] = None
    runner_up_score: float = 0.0
    all_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_gender_leads(bible: SeriesBible) -> tuple[Optional[str], Optional[str]]:
    """Infer primary female and male leads from bible character descriptions for pronoun linking."""
    female_lead: Optional[str] = None
    male_lead: Optional[str] = None
    for bch in bible.characters:
        if bch.is_group:
            continue
        low = bch.description.lower()
        f_count = len(re.findall(r"\b(?:she|her|hers|woman|girl|mother|mum)\b", low))
        m_count = len(re.findall(r"\b(?:he|his|him|man|boy|king)\b", low))
        if female_lead is None and f_count >= m_count + 2 and f_count >= 2:
            female_lead = bch.canonical_name
        elif male_lead is None and m_count >= f_count + 2 and m_count >= 2:
            male_lead = bch.canonical_name
        if female_lead and male_lead:
            break
    return female_lead, male_lead


def _resolve_note_characters(
    text: str,
    catalog: CastCatalog,
    female_lead: Optional[str],
    male_lead: Optional[str],
) -> list[str]:
    """Resolve character(s) referenced explicitly or by lead pronouns in a strategist note."""
    found: list[str] = []

    # 1. Check explicit multi-word or single-word aliases first
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9#']{2,}", text)
    stop_words = {
        "the",
        "this",
        "that",
        "there",
        "these",
        "those",
        "then",
        "than",
        "they",
        "them",
        "their",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "from",
        "into",
        "here",
        "have",
        "has",
        "had",
        "should",
        "shouldnt",
        "would",
        "could",
        "make",
        "lets",
        "frame",
        "frames",
        "shot",
        "shots",
        "scene",
        "scenes",
        "episode",
        "episodes",
        "previous",
        "next",
        "part",
        "very",
        "more",
        "clear",
        "same",
        "looks",
        "look",
        "person",
        "character",
        "regular",
        "story",
        "voice",
        "phrase",
        "phrases",
        "camera",
        "window",
        "door",
        "room",
        "hall",
        "wall",
        "water",
        "line",
        "lines",
        "manner",
        "speaking",
        "emotion",
        "emotions",
        "continuity",
        "unnecessary",
        "unecessary",
        "boring",
        "slow",
        "fast",
        "start",
        "remove",
        "change",
        "insert",
        "filler",
        "close",
        "wide",
        "first",
        "second",
        "last",
        "before",
        "after",
        "still",
        "also",
        "just",
        "only",
        "need",
        "needs",
        "must",
        "does",
        "doesnt",
        "dont",
        "not",
        "and",
        "but",
        "for",
        "are",
        "was",
        "were",
        "his",
        "her",
        "him",
        "she",
        "who",
        "whoes",
        "whos",
        "somehow",
        "something",
        "nothing",
        "everything",
        "someone",
        "someones",
        "anyone",
        "people",
        "viewer",
        "audience",
        "dancing",
        "dance",
        "walking",
        "standing",
        "sitting",
        "looking",
        "watching",
        "observing",
        "observe",
        "friend",
        "mother",
        "mothers",
        "ghost",
        "demon",
        "demons",
        "guards",
        "officers",
    }

    # Direct exact/case-insensitive scan of canonical names & declared aliases
    low = text.lower()
    for rec in catalog.characters:
        for cand in [rec.canonical_name] + rec.aliases:
            c_clean = cand.strip().lower()
            if len(c_clean) < 3 or c_clean in stop_words:
                continue
            if re.search(r"\b" + re.escape(c_clean) + r"(?:'?s)?\b", low):
                if rec.canonical_name not in found:
                    found.append(rec.canonical_name)
                break

    # Token-level fuzzy scan for informal spellings like 'Sara', 'Sera', 'Malafis', 'Elie', 'Maras'
    for tok in tokens:
        t_low = tok.lower().rstrip("'s")
        if len(t_low) < 4 or t_low in stop_words:
            continue
        # Only attempt fuzzy token lookup on capitalized words or strong matches
        rec = catalog.resolve(tok)
        if rec is not None and rec.canonical_name not in found:
            # Verify similarity is strong enough for free-text extraction
            if tok[0].isupper() or any(
                normalize_name_token(tok) == normalize_name_token(a)
                for a in [rec.canonical_name] + rec.aliases
            ):
                found.append(rec.canonical_name)

    if found:
        return found

    # 2. Pronoun fallback to primary leads (ordered by earliest occurrence in text)
    m_female = re.search(r"\b(?:she|her|hers)\b", low)
    m_male = re.search(r"\b(?:he|his|him)\b", low)
    pronoun_hits: list[tuple[int, str]] = []
    if m_female and female_lead:
        pronoun_hits.append((m_female.start(), female_lead))
    if m_male and male_lead:
        pronoun_hits.append((m_male.start(), male_lead))
    pronoun_hits.sort(key=lambda pair: pair[0])
    for _, lead_name in pronoun_hits:
        if lead_name not in found:
            found.append(lead_name)
    return found


def _score_regions_against_observed(
    frame_regions: dict[str, ImageDescriptor],
    obs: ObservedVisualMemory,
) -> tuple[float, float, float, float]:
    """Score frame regions against a persisted cross-episode ObservedVisualMemory."""
    face_s = max(
        descriptor_similarity(frame_regions["face"], obs.face_descriptor),
        descriptor_similarity(frame_regions.get("center", frame_regions["face"]), obs.face_descriptor)
        * 0.96,
    )
    ward_s = descriptor_similarity(
        frame_regions["wardrobe"],
        obs.wardrobe_descriptor,
        hash_weight=0.25,
        color_weight=0.65,
        stats_weight=0.10,
    )
    full_s = descriptor_similarity(frame_regions["full"], obs.full_descriptor)
    overall = 0.50 * face_s + 0.30 * ward_s + 0.20 * full_s
    return overall, face_s, ward_s, full_s


class SeriesMemoryBank:
    """Persistent cross-episode memory bank backed by SQLite (.db/.sqlite) or JSON (.json)."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path: Optional[Path] = Path(db_path).resolve() if db_path is not None else None
        self._series: dict[str, SeriesMemoryRecord] = {}
        if self.db_path is not None and self.db_path.exists() and self.db_path.stat().st_size > 0:
            self.load()

    def __enter__(self) -> "SeriesMemoryBank":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and self.db_path is not None:
            self.save()

    @property
    def series_names(self) -> list[str]:
        return sorted(self._series.keys())

    def get_series(self, series_name: str) -> Optional[SeriesMemoryRecord]:
        if series_name in self._series:
            return self._series[series_name]
        q_norm = normalize_name_token(series_name)
        for name, rec in self._series.items():
            if normalize_name_token(name) == q_norm:
                return rec
        return None

    def all_series(self) -> list[SeriesMemoryRecord]:
        return [self._series[k] for k in self.series_names]

    # ------------------------------------------------------------------
    # Ingestion of Series Bible, Cast References, and Episode Reviews
    # ------------------------------------------------------------------

    def ingest_series(
        self,
        series_dir: str | Path,
        compute_descriptors: bool = True,
    ) -> SeriesMemoryRecord:
        """Parse <Series>/series.json + <Series>/cast/*.jpg and register or merge into memory."""
        s_dir = Path(series_dir).resolve()
        matcher = CastMatcher.from_series_dir(s_dir, compute_descriptors=compute_descriptors)
        bible = matcher.bible
        catalog = matcher.catalog

        existing = self.get_series(bible.series_name)
        char_memories: dict[str, CharacterMemoryRecord] = (
            dict(existing.character_memories) if existing is not None else {}
        )
        episodes: dict[str, EpisodeMemoryRecord] = (
            dict(existing.episodes) if existing is not None else {}
        )

        for crec in catalog.characters:
            cmem = char_memories.get(crec.canonical_name)
            if cmem is None:
                cmem = CharacterMemoryRecord(
                    canonical_name=crec.canonical_name,
                    in_bible=crec.in_bible,
                    role=crec.role,
                    aliases=list(crec.aliases),
                    wardrobe_motifs=list(crec.wardrobe_motifs),
                    prop_motifs=list(crec.prop_motifs),
                    speaking_tone_rules=list(crec.speaking_tone_rules),
                    visual_expectations=[],
                    forbidden_traits=list(crec.forbidden_traits),
                    observed_visuals=[],
                    episodes_seen=[],
                )
                char_memories[crec.canonical_name] = cmem
            else:
                cmem.in_bible = crec.in_bible
                cmem.role = crec.role or cmem.role
                for al in crec.aliases:
                    _append_unique_str(cmem.aliases, al)
                for wm in crec.wardrobe_motifs:
                    _append_unique_str(cmem.wardrobe_motifs, wm)
                for pm in crec.prop_motifs:
                    _append_unique_str(cmem.prop_motifs, pm)
                for sr in crec.speaking_tone_rules:
                    _append_unique_str(cmem.speaking_tone_rules, sr)
                for ft in crec.forbidden_traits:
                    _append_unique_str(cmem.forbidden_traits, ft)

            # Seed visual_tells from bible character if present
            bch = bible.get_character(crec.canonical_name)
            if bch is not None:
                for vt in bch.visual_tells:
                    _append_unique_str(cmem.visual_expectations, vt)

        record = SeriesMemoryRecord(
            series_name=bible.series_name,
            series_dir=str(s_dir),
            bible=bible,
            cast_catalog=catalog,
            character_memories=char_memories,
            episodes=episodes,
        )
        self._series[bible.series_name] = record
        return record

    def ingest_all_series(
        self,
        examples_root: str | Path,
        compute_descriptors: bool = True,
    ) -> list[SeriesMemoryRecord]:
        """Discover and ingest every <Series>/series.json under a root folder."""
        root = Path(examples_root).resolve()
        ingested: list[SeriesMemoryRecord] = []
        if (root / "series.json").is_file():
            ingested.append(self.ingest_series(root, compute_descriptors=compute_descriptors))
            return ingested
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and (child / "series.json").is_file():
                ingested.append(self.ingest_series(child, compute_descriptors=compute_descriptors))
        return ingested

    def ingest_episode_notes(
        self,
        notes_path_or_data: str | Path | dict[str, Any],
        series_name: Optional[str] = None,
    ) -> EpisodeMemoryRecord:
        """Learn character speaking-tone rules, visual demeanor expectations, and prop/wardrobe motifs
        from a reviewed episode's notes.json (or strategist review dict).
        """
        if isinstance(notes_path_or_data, (str, Path)):
            p = Path(notes_path_or_data).resolve()
            data = json.loads(p.read_text(encoding="utf-8"))
            source_label = p.name
            # Auto-ingest parent series directory if not yet registered
            if (p.parent.parent / "series.json").is_file():
                s_name_cand = str(data.get("series") or p.parent.parent.name)
                if self.get_series(s_name_cand) is None:
                    self.ingest_series(p.parent.parent)
        else:
            data = notes_path_or_data
            source_label = "inline_notes"

        resolved_series_name = series_name or str(data.get("series") or "").strip()
        srec = self.get_series(resolved_series_name)
        if srec is None:
            raise ValueError(
                f"Series {resolved_series_name!r} is not registered in SeriesMemoryBank; call ingest_series() first."
            )

        episode_id = str(data.get("episode") or "Episode Unknown").strip()
        ep_num = parse_episode_number(episode_id)
        female_lead, male_lead = _infer_gender_leads(srec.bible)

        all_note_items: list[tuple[str, str, str]] = []
        if isinstance(data.get("versions"), list):
            for ver_obj in data["versions"]:
                v_num = ver_obj.get("version", "?")
                for note in ver_obj.get("notes") or []:
                    tc = str(note.get("timecode") or "0:00.0")
                    txt = str(note.get("text") or "").strip()
                    replies = " ".join(str(r) for r in (note.get("replies") or []))
                    combined = f"{txt} {replies}".strip()
                    if combined:
                        all_note_items.append((f"v{v_num} @ {tc}", tc, combined))
        elif isinstance(data.get("issues"), list):
            for iss in data["issues"]:
                tc = str(iss.get("timecode") or "0:00.0")
                desc = str(iss.get("description") or iss.get("text") or "").strip()
                if desc:
                    all_note_items.append((f"review @ {tc}", tc, desc))

        learned_updates: dict[str, list[str]] = {}
        key_props: list[str] = []

        for tag, _tc, note_text in all_note_items:
            low = note_text.lower()
            matched_chars = _resolve_note_characters(
                note_text, srec.cast_catalog, female_lead, male_lead
            )

            # Extract prop & wardrobe motifs mentioned in note
            note_props: list[tuple[str, str]] = []
            for pat, motif_label, kind in _PROP_AND_WARDROBE_PATTERNS:
                if re.search(pat, low):
                    note_props.append((motif_label, kind))
                    _append_unique_str(key_props, motif_label)

            is_speaking = any(
                re.search(r"\b" + re.escape(kw) + r"\b", low) for kw in _SPEAKING_NOTE_KEYWORDS
            )
            is_visual = any(kw in low for kw in _VISUAL_DEMEANOR_KEYWORDS)

            if not matched_chars:
                continue

            compact_note = re.sub(r"\s+", " ", note_text).strip()
            entry_line = f"[{episode_id} {tag}] {compact_note}"

            for cname in matched_chars:
                cmem = srec.character_memories.get(cname)
                if cmem is None:
                    continue
                _append_unique_str(cmem.episodes_seen, episode_id)

                if is_speaking:
                    if _append_unique_str(cmem.speaking_tone_rules, entry_line):
                        learned_updates.setdefault(cname, []).append(f"speaking_tone: {entry_line}")

                if is_visual:
                    if _append_unique_str(cmem.visual_expectations, entry_line):
                        learned_updates.setdefault(cname, []).append(
                            f"visual_expectation: {entry_line}"
                        )

                for motif_label, kind in note_props:
                    motif_entry = f"{motif_label} (observed in {episode_id})"
                    if kind == "wardrobe":
                        if _append_unique_str(cmem.wardrobe_motifs, motif_entry):
                            learned_updates.setdefault(cname, []).append(f"wardrobe: {motif_entry}")
                    else:
                        if _append_unique_str(cmem.prop_motifs, motif_entry):
                            learned_updates.setdefault(cname, []).append(f"prop: {motif_entry}")

        existing_ep = srec.episodes.get(episode_id)
        ep_record = EpisodeMemoryRecord(
            episode_id=episode_id,
            episode_number=ep_num,
            source_label=source_label,
            notes_ingested=len(all_note_items),
            learned_character_updates=learned_updates,
            key_props_mentioned=key_props,
            episode_palette_descriptor=(
                existing_ep.episode_palette_descriptor if existing_ep is not None else None
            ),
        )
        srec.episodes[episode_id] = ep_record
        return ep_record

    def record_episode_frames(
        self,
        series_name: str,
        episode_id: str,
        timed_frames: Sequence[tuple[float, Image.Image]],
        min_match_confidence: float = 0.68,
        max_exemplars_per_character: int = 3,
    ) -> dict[str, int]:
        """Record observed character visual descriptors from decoded episode keyframes."""
        srec = self.get_series(series_name)
        if srec is None:
            raise ValueError(f"Unknown series {series_name!r}")

        matcher = srec.get_matcher()
        candidates_by_char: dict[str, list[ObservedVisualMemory]] = {}
        mid_frame_for_palette: Optional[Image.Image] = None

        non_black: list[tuple[float, Image.Image, dict[str, ImageDescriptor]]] = []
        for ts, img in timed_frames:
            regs = extract_frame_regions(img)
            if regs["full"].mean_brightness < 14.0:
                continue
            non_black.append((ts, img, regs))

        if non_black:
            mid_frame_for_palette = non_black[len(non_black) // 2][1]

        for ts, _img, regs in non_black:
            top_matches = matcher.match_frame_regions(regs, top_k=2)
            if not top_matches:
                continue
            best = top_matches[0]
            if (
                best.overall_score < min_match_confidence
                or best.face_score < 0.68
                or best.wardrobe_score < 0.58
            ):
                continue
            # Require separation from 2nd character unless high confidence or bible lead over cast-only extra
            if len(top_matches) > 1 and (best.overall_score - top_matches[1].overall_score) < 0.03:
                best_rec = srec.cast_catalog.resolve(best.character_name)
                sec_rec = srec.cast_catalog.resolve(top_matches[1].character_name)
                lead_over_extra = bool(
                    best_rec and best_rec.in_bible and sec_rec and not sec_rec.in_bible
                )
                if best.overall_score < 0.75 and not lead_over_extra:
                    continue

            candidates_by_char.setdefault(best.character_name, []).append(
                ObservedVisualMemory(
                    episode_id=episode_id,
                    timestamp=ts,
                    face_descriptor=regs["face"],
                    wardrobe_descriptor=regs["wardrobe"],
                    full_descriptor=regs["full"],
                    confidence=best.overall_score,
                )
            )

        counts: dict[str, int] = {}
        for cname, obs_list in candidates_by_char.items():
            cmem = srec.character_memories.get(cname)
            if cmem is None:
                continue
            _append_unique_str(cmem.episodes_seen, episode_id)
            # Replace prior exemplars from the same episode_id so re-runs are deterministic/idempotent
            retained = [ov for ov in cmem.observed_visuals if ov.episode_id != episode_id]
            obs_list.sort(key=lambda o: (-o.confidence, o.timestamp))
            selected = obs_list[:max_exemplars_per_character]
            cmem.observed_visuals = retained + selected
            counts[cname] = len(selected)

        ep_rec = srec.episodes.get(episode_id)
        palette_desc = (
            compute_image_descriptor(mid_frame_for_palette)
            if mid_frame_for_palette is not None
            else None
        )
        if ep_rec is None:
            srec.episodes[episode_id] = EpisodeMemoryRecord(
                episode_id=episode_id,
                episode_number=parse_episode_number(episode_id),
                source_label="video_frames",
                notes_ingested=0,
                learned_character_updates={},
                key_props_mentioned=[],
                episode_palette_descriptor=palette_desc,
            )
        elif palette_desc is not None:
            ep_rec.episode_palette_descriptor = palette_desc

        return counts

    # ------------------------------------------------------------------
    # Zero-Metadata Series Auto-Matching from Bare .mp4 Keyframes
    # ------------------------------------------------------------------

    def auto_match_series(
        self,
        frames: Sequence[Image.Image],
        text_hints: Sequence[str] = (),
    ) -> Optional[SeriesAutoMatchResult]:
        """Identify which registered series a bare .mp4 belongs to using only decoded keyframes
        (and optional text hints when available), without relying on file path metadata.
        """
        if not self._series:
            return None

        frame_region_list: list[dict[str, ImageDescriptor]] = []
        for im in frames:
            regs = extract_frame_regions(im)
            if regs["full"].mean_brightness >= 12.0:
                frame_region_list.append(regs)
        if not frame_region_list and frames:
            frame_region_list.append(extract_frame_regions(frames[0]))

        combined_text = " ".join(text_hints).lower().strip()
        series_scores: dict[str, float] = {}
        series_matched_chars: dict[str, list[str]] = {}

        for sname in self.series_names:
            srec = self._series[sname]
            per_frame_best: list[float] = []
            strong_chars: set[str] = set()

            for regs in frame_region_list:
                best_frame_score = 0.0
                best_char_for_frame = ""

                # Score against static cast reference sheets
                for crec in srec.cast_catalog.characters:
                    char_best = 0.0
                    for lk in crec.looks:
                        ov, _, _, _ = score_regions_against_look(regs, lk)
                        if ov > char_best:
                            char_best = ov

                    # Also score against cross-episode observed visual descriptors in memory!
                    cmem = srec.character_memories.get(crec.canonical_name)
                    if cmem is not None:
                        for obs in cmem.observed_visuals:
                            ov_mem, _, _, _ = _score_regions_against_observed(regs, obs)
                            # Slight boost when matching an actual rendered episode frame from the same series
                            if ov_mem * 1.02 > char_best:
                                char_best = min(1.0, ov_mem * 1.02)

                    if char_best > best_frame_score:
                        best_frame_score = char_best
                        best_char_for_frame = crec.canonical_name

                per_frame_best.append(best_frame_score)
                if best_frame_score >= 0.72 and best_char_for_frame:
                    strong_chars.add(best_char_for_frame)

            if per_frame_best:
                sorted_scores = sorted(per_frame_best, reverse=True)
                top_k = max(1, int(round(len(sorted_scores) * 0.45)))
                top_mean = sum(sorted_scores[:top_k]) / top_k
                peak = sorted_scores[0]
                visual_score = 0.70 * top_mean + 0.30 * peak
            else:
                visual_score = 0.0

            # Multi-character diversity bonus when >=2 distinct characters from the same series appear
            diversity_bonus = min(0.05, max(0, len(strong_chars) - 1) * 0.025)

            # Prior-episode palette affinity bonus
            palette_bonus = 0.0
            ep_palettes = [
                ep.episode_palette_descriptor
                for ep in srec.episodes.values()
                if ep.episode_palette_descriptor is not None
            ]
            if ep_palettes and frame_region_list:
                mid_full = frame_region_list[len(frame_region_list) // 2]["full"]
                best_pal = max(descriptor_similarity(mid_full, ep_p) for ep_p in ep_palettes)
                palette_bonus = 0.04 * best_pal

            # Optional text cue bonus (0.0 when bare .mp4 has no text hints)
            text_bonus = 0.0
            if combined_text:
                hits = 0
                if sname.lower() in combined_text:
                    hits += 3
                for crec in srec.cast_catalog.characters:
                    if not crec.in_bible:
                        continue
                    cname_low = crec.canonical_name.lower()
                    if len(cname_low) >= 4 and re.search(r"\b" + re.escape(cname_low) + r"\b", combined_text):
                        hits += 1
                text_bonus = min(0.12, hits * 0.04)

            total = min(1.0, visual_score + diversity_bonus + palette_bonus + text_bonus)
            series_scores[sname] = round(total, 4)
            series_matched_chars[sname] = sorted(strong_chars)

        ranked = sorted(series_scores.items(), key=lambda kv: kv[1], reverse=True)
        winner_name, winner_score = ranked[0]
        runner_up_name = ranked[1][0] if len(ranked) > 1 else None
        runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

        source = (
            "visual_and_text_grounding" if combined_text else "visual_cast_grounding"
        )
        return SeriesAutoMatchResult(
            series_name=winner_name,
            confidence=winner_score,
            match_source=source,
            matched_characters=series_matched_chars.get(winner_name, []),
            runner_up_series=runner_up_name,
            runner_up_score=runner_up_score,
            all_scores=series_scores,
        )

    def build_checker_context(self, series_name: str) -> dict[str, Any]:
        """Export structured cross-episode memory summary for SeriesConsistencyChecker / VLM prompts."""
        srec = self.get_series(series_name)
        if srec is None:
            return {}
        return {
            "series_name": srec.series_name,
            "reviewed_episodes": sorted(srec.episodes.keys()),
            "characters": {
                cname: {
                    "role": cmem.role,
                    "in_bible": cmem.in_bible,
                    "wardrobe_motifs": list(cmem.wardrobe_motifs),
                    "prop_motifs": list(cmem.prop_motifs),
                    "speaking_tone_rules": list(cmem.speaking_tone_rules),
                    "visual_expectations": list(cmem.visual_expectations),
                    "forbidden_traits": list(cmem.forbidden_traits),
                    "observed_exemplar_count": len(cmem.observed_visuals),
                    "episodes_seen": list(cmem.episodes_seen),
                }
                for cname, cmem in srec.character_memories.items()
            },
        }

    # ------------------------------------------------------------------
    # Persistence (SQLite & JSON)
    # ------------------------------------------------------------------

    def save(self, path: Optional[str | Path] = None) -> Path:
        """Persist the entire memory bank to SQLite (.db/.sqlite) or JSON (.json)."""
        target = Path(path).resolve() if path is not None else self.db_path
        if target is None:
            raise ValueError("No db_path configured on SeriesMemoryBank.")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = target

        if target.suffix.lower() == ".json":
            payload = {
                "schema_version": 1,
                "series": {k: v.to_dict() for k, v in sorted(self._series.items())},
            }
            tmp_path = target.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_path, target)
            return target

        with sqlite3.connect(str(target)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS series_records (
                    series_name TEXT PRIMARY KEY,
                    series_dir TEXT,
                    bible_json TEXT NOT NULL,
                    cast_catalog_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS character_memories (
                    series_name TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (series_name, canonical_name)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episode_memories (
                    series_name TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (series_name, episode_id)
                )
                """
            )
            for sname, srec in sorted(self._series.items()):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO series_records
                    (series_name, series_dir, bible_json, cast_catalog_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        sname,
                        srec.series_dir,
                        json.dumps(srec.bible.to_dict()),
                        json.dumps(srec.cast_catalog.to_dict()),
                    ),
                )
                conn.execute("DELETE FROM character_memories WHERE series_name = ?", (sname,))
                for cname, cmem in sorted(srec.character_memories.items()):
                    conn.execute(
                        """
                        INSERT INTO character_memories (series_name, canonical_name, payload_json)
                        VALUES (?, ?, ?)
                        """,
                        (sname, cname, json.dumps(cmem.to_dict())),
                    )
                conn.execute("DELETE FROM episode_memories WHERE series_name = ?", (sname,))
                for ep_id, eprec in sorted(srec.episodes.items()):
                    conn.execute(
                        """
                        INSERT INTO episode_memories (series_name, episode_id, payload_json)
                        VALUES (?, ?, ?)
                        """,
                        (sname, ep_id, json.dumps(eprec.to_dict())),
                    )
            conn.commit()
        return target

    def load(self, path: Optional[str | Path] = None) -> "SeriesMemoryBank":
        """Load persisted series records, character memories, and episode histories."""
        target = Path(path).resolve() if path is not None else self.db_path
        if target is None or not target.exists():
            raise FileNotFoundError(f"Memory database not found: {target}")
        self.db_path = target
        self._series.clear()

        if target.suffix.lower() == ".json":
            raw = json.loads(target.read_text(encoding="utf-8"))
            for sname, sdict in (raw.get("series") or {}).items():
                self._series[sname] = SeriesMemoryRecord.from_dict(sdict)
            return self

        with sqlite3.connect(str(target)) as conn:
            s_rows = conn.execute(
                "SELECT series_name, series_dir, bible_json, cast_catalog_json FROM series_records"
            ).fetchall()
            for sname, sdir, b_json, c_json in s_rows:
                bible = SeriesBible.from_persisted_dict(json.loads(b_json))
                catalog = CastCatalog.from_dict(json.loads(c_json))
                cmems: dict[str, CharacterMemoryRecord] = {}
                c_rows = conn.execute(
                    "SELECT canonical_name, payload_json FROM character_memories WHERE series_name = ?",
                    (sname,),
                ).fetchall()
                for cname, p_json in c_rows:
                    cmems[cname] = CharacterMemoryRecord.from_dict(json.loads(p_json))

                eps: dict[str, EpisodeMemoryRecord] = {}
                e_rows = conn.execute(
                    "SELECT episode_id, payload_json FROM episode_memories WHERE series_name = ?",
                    (sname,),
                ).fetchall()
                for ep_id, p_json in e_rows:
                    eps[ep_id] = EpisodeMemoryRecord.from_dict(json.loads(p_json))

                self._series[sname] = SeriesMemoryRecord(
                    series_name=sname,
                    series_dir=sdir,
                    bible=bible,
                    cast_catalog=catalog,
                    character_memories=cmems,
                    episodes=eps,
                )
        return self
