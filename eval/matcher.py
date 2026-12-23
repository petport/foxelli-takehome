"""Bipartite timecode-window + semantic/LLM-judge matcher and PDF rubric scorer."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Any, Callable, Iterable, Mapping, Sequence
import urllib.request

from eval.dataset import (
    ALL_CATEGORIES,
    CATEGORY_LABELS,
    CutPrediction,
    CutVersion,
    PredictedIssue,
    StrategistNote,
    is_core_category,
)

# Rubric weights from AI_Episode_Reviewer_Test_Task.pdf (Page 2)
WEIGHT_ISSUES_FOUND = 40.0
WEIGHT_FALSE_POSITIVES = 25.0
WEIGHT_APPROACH = 15.0
WEIGHT_TIMECODES = 10.0
WEIGHT_COST_SPEED = 10.0
AUTOMATED_RUBRIC_MAX_POINTS = (
    WEIGHT_ISSUES_FOUND + WEIGHT_FALSE_POSITIVES + WEIGHT_TIMECODES + WEIGHT_COST_SPEED
)
BASELINE_RECALL = 0.20

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "bit",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "for",
        "from",
        "form",
        "get",
        "gets",
        "got",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "let",
        "lets",
        "make",
        "maybe",
        "me",
        "more",
        "much",
        "must",
        "my",
        "need",
        "needs",
        "of",
        "on",
        "one",
        "or",
        "our",
        "out",
        "please",
        "reply",
        "s",
        "she",
        "should",
        "so",
        "some",
        "somehow",
        "something",
        "t",
        "teh",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "this",
        "to",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "wit",
        "with",
        "would",
        "you",
    }
)

# Common strategist typos normalized prior to tokenization
_TYPO_MAP: dict[str, str] = {
    "cicrle": "circle",
    "comared": "compared",
    "commnication": "communication",
    "comunicate": "communicate",
    "elies": "ellies",
    "everyhting": "everything",
    "gere": "here",
    "happeing": "happening",
    "instistant": "insistent",
    "intalled": "installed",
    "lookiing": "looking",
    "nt": "not",
    "postive": "positive",
    "prveious": "previous",
    "reffer": "refer",
    "sentance": "sentence",
    "silentrly": "silently",
    "stonger": "stronger",
    "storry": "story",
    "thta": "that",
    "uecessary": "unnecessary",
    "unconcious": "unconscious",
    "unecessary": "unnecessary",
    "uninvitid": "uninvited",
    "vide": "wide",
    "vocie": "voice",
    "whoes": "whose",
    "whos": "whose",
}

# Domain concept clusters connecting informal strategist notes with structured AI descriptions
_CONCEPT_CLUSTERS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "@wetness",
        frozenset({"wet", "dry", "water", "moisture", "damp", "soaked"}),
    ),
    (
        "@face_appearance",
        frozenset(
            {
                "face",
                "facial",
                "appearance",
                "look",
                "looks",
                "gaze",
                "eye",
                "eyes",
                "bag",
                "bags",
                "hair",
                "outfit",
                "cloth",
                "clothes",
                "smirk",
                "character",
            }
        ),
    ),
    (
        "@inconsistency",
        frozenset(
            {
                "different",
                "change",
                "changed",
                "changes",
                "inconsistent",
                "consistency",
                "continuity",
                "mismatch",
                "previous",
                "anymore",
                "suddenly",
            }
        ),
    ),
    (
        "@text_legibility",
        frozenset(
            {
                "illegible",
                "unreadable",
                "readable",
                "visible",
                "written",
                "write",
                "typing",
                "type",
                "text",
                "caption",
                "captions",
                "sentence",
                "title",
                "name",
                "role",
                "envelope",
                "letter",
                "read",
            }
        ),
    ),
    (
        "@transition_cut",
        frozenset(
            {
                "transition",
                "transitions",
                "cut",
                "cuts",
                "choppy",
                "abrupt",
                "rough",
                "jump",
                "jumps",
                "flow",
                "flows",
                "sequence",
                "merge",
            }
        ),
    ),
    (
        "@pacing_length",
        frozenset(
            {
                "slow",
                "long",
                "elongated",
                "boring",
                "linger",
                "lingers",
                "pacing",
                "pace",
                "unnecessary",
                "remove",
                "stationary",
                "fast",
                "short",
                "pause",
                "pauses",
                "beat",
            }
        ),
    ),
    (
        "@voice_audio",
        frozenset(
            {
                "vo",
                "voice",
                "voiceover",
                "audio",
                "sound",
                "sounds",
                "volume",
                "loud",
                "louder",
                "quiet",
                "hear",
                "heard",
                "robotic",
                "synthetic",
                "intonation",
                "delivery",
                "accent",
                "siren",
                "bang",
                "noise",
                "speak",
                "speaks",
                "speaking",
                "sing",
                "harmonic",
            }
        ),
    ),
    (
        "@visual_glitch",
        frozenset(
            {
                "ai",
                "generated",
                "gen",
                "glitch",
                "glitches",
                "artifact",
                "artifacts",
                "distorted",
                "distortion",
                "deformed",
                "hand",
                "hands",
                "finger",
                "fingers",
                "realistic",
                "natural",
                "cinematic",
                "sharp",
                "rendering",
                "lipsync",
            }
        ),
    ),
    (
        "@camera_framing",
        frozenset(
            {
                "wide",
                "close",
                "closeup",
                "zoom",
                "angle",
                "camera",
                "center",
                "centered",
                "framing",
                "pov",
            }
        ),
    ),
    (
        "@lighting_exposure",
        frozenset({"dark", "light", "lighting", "bright", "glow", "glowy", "flashing"}),
    ),
    (
        "@emotion_acting",
        frozenset(
            {
                "emotion",
                "emotions",
                "emotional",
                "casual",
                "angry",
                "annoyed",
                "calm",
                "soft",
                "firm",
                "concerned",
                "mood",
                "vibe",
                "reaction",
                "scared",
                "fear",
            }
        ),
    ),
    (
        "@narrative_clarity",
        frozenset(
            {
                "unclear",
                "clear",
                "confusing",
                "understand",
                "communicate",
                "communicates",
                "communication",
                "purpose",
                "explain",
                "established",
                "logic",
                "hook",
                "opening",
                "ending",
                "cliffhanger",
                "weak",
            }
        ),
    ),
)

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ShotSpan:
    """Time interval [start, end) for a single video shot."""

    shot_id: int | str
    start: float
    end: float

    def contains(self, timestamp: float, boundary_grace: float = 0.0) -> bool:
        return (self.start - boundary_grace) <= timestamp <= (self.end + boundary_grace)


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured verdict returned by an LLM judge callable."""

    score: float
    match: bool
    reason: str = ""


LLMJudgeFn = Callable[
    [StrategistNote, PredictedIssue], float | JudgeVerdict | Mapping[str, Any]
]


@dataclass(frozen=True)
class RubricTargets:
    """Target cost and latency thresholds used for the 10% Cost & Speed rubric score."""

    ideal_cost_usd: float = 0.10
    max_cost_usd: float = 1.00
    ideal_duration_seconds: float = 30.0
    max_duration_seconds: float = 300.0


@dataclass(frozen=True)
class MatchConfig:
    """Configuration for bipartite temporal + semantic/LLM-judge matching."""

    time_tolerance_seconds: float = 3.0
    tight_time_tolerance_seconds: float = 1.0
    enable_same_shot: bool = True
    shot_boundary_grace_seconds: float = 0.08
    min_similarity: float = 0.24
    llm_judge: LLMJudgeFn | None = None
    judge_weight: float = 0.75
    rubric_targets: RubricTargets = field(default_factory=RubricTargets)


@dataclass(frozen=True)
class MatchedPair:
    """A 1-to-1 matched ground-truth strategist note and predicted issue."""

    note: StrategistNote
    prediction: PredictedIssue
    time_error: float
    signed_time_error: float
    within_time_window: bool
    same_shot: bool
    semantic_score: float
    judge_score: float | None
    combined_score: float
    judge_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "note_id": self.note.note_id,
            "issue_id": self.prediction.issue_id,
            "note_time": self.note.time,
            "note_timecode": self.note.timecode,
            "pred_time": self.prediction.time,
            "pred_timecode": self.prediction.timecode,
            "time_error": round(self.time_error, 4),
            "signed_time_error": round(self.signed_time_error, 4),
            "within_time_window": self.within_time_window,
            "same_shot": self.same_shot,
            "note_category": self.note.category,
            "pred_category": self.prediction.category,
            "semantic_score": round(self.semantic_score, 4),
            "judge_score": round(self.judge_score, 4) if self.judge_score is not None else None,
            "combined_score": round(self.combined_score, 4),
            "judge_reason": self.judge_reason,
            "note_text": self.note.combined_text,
            "pred_description": self.prediction.description,
        }


@dataclass(frozen=True)
class CutMatchResult:
    """Matching outcome for a single versioned cut."""

    series: str
    episode: str
    version: int
    video: str
    matches: tuple[MatchedPair, ...]
    unmatched_notes: tuple[StrategistNote, ...]
    unmatched_predictions: tuple[PredictedIssue, ...]
    cost_usd: float | None = None
    duration_seconds: float | None = None
    shots_used: bool = False

    @property
    def cut_id(self) -> str:
        return f"{self.series}/{self.episode}/v{self.version}"

    @property
    def gt_count(self) -> int:
        return len(self.matches) + len(self.unmatched_notes)

    @property
    def pred_count(self) -> int:
        return len(self.matches) + len(self.unmatched_predictions)

    @property
    def is_annotated(self) -> bool:
        return self.gt_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "episode": self.episode,
            "version": self.version,
            "video": self.video,
            "gt_count": self.gt_count,
            "pred_count": self.pred_count,
            "tp": len(self.matches),
            "fp": len(self.unmatched_predictions),
            "fn": len(self.unmatched_notes),
            "cost_usd": self.cost_usd,
            "duration_seconds": self.duration_seconds,
            "shots_used": self.shots_used,
            "matches": [m.to_dict() for m in self.matches],
            "unmatched_notes": [n.to_dict() for n in self.unmatched_notes],
            "unmatched_predictions": [p.to_dict() for p in self.unmatched_predictions],
        }


@dataclass(frozen=True)
class RubricMetrics:
    """Computed rubric metrics and weighted points per AI_Episode_Reviewer_Test_Task.pdf."""

    cuts_evaluated: int
    gt_notes: int
    predicted_issues: int
    issues_found: int
    false_positives: int
    missed_notes: int
    has_ground_truth: bool
    recall: float
    recall_vs_baseline_delta: float
    false_positive_rate: float
    precision: float
    f1: float
    timecode_mae: float | None
    timecode_median_ae: float | None
    timecode_hit_rate: float | None
    timecode_tight_hit_rate: float | None
    total_cost_usd: float | None
    mean_cost_usd: float | None
    total_duration_seconds: float | None
    mean_duration_seconds: float | None
    recall_points: float
    false_positive_points: float
    timecode_points: float
    cost_speed_points: float | None
    available_automated_weight: float
    total_automated_points: float
    normalized_automated_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cuts_evaluated": self.cuts_evaluated,
            "gt_notes": self.gt_notes,
            "predicted_issues": self.predicted_issues,
            "issues_found": self.issues_found,
            "false_positives": self.false_positives,
            "missed_notes": self.missed_notes,
            "has_ground_truth": self.has_ground_truth,
            "recall": round(self.recall, 4),
            "recall_vs_baseline_delta": round(self.recall_vs_baseline_delta, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
            "precision": round(self.precision, 4),
            "f1": round(self.f1, 4),
            "timecode_mae": round(self.timecode_mae, 4) if self.timecode_mae is not None else None,
            "timecode_median_ae": (
                round(self.timecode_median_ae, 4) if self.timecode_median_ae is not None else None
            ),
            "timecode_hit_rate": (
                round(self.timecode_hit_rate, 4) if self.timecode_hit_rate is not None else None
            ),
            "timecode_tight_hit_rate": (
                round(self.timecode_tight_hit_rate, 4)
                if self.timecode_tight_hit_rate is not None
                else None
            ),
            "total_cost_usd": (
                round(self.total_cost_usd, 6) if self.total_cost_usd is not None else None
            ),
            "mean_cost_usd": (
                round(self.mean_cost_usd, 6) if self.mean_cost_usd is not None else None
            ),
            "total_duration_seconds": (
                round(self.total_duration_seconds, 3)
                if self.total_duration_seconds is not None
                else None
            ),
            "mean_duration_seconds": (
                round(self.mean_duration_seconds, 3)
                if self.mean_duration_seconds is not None
                else None
            ),
            "weights": {
                "issues_found": WEIGHT_ISSUES_FOUND,
                "false_positives": WEIGHT_FALSE_POSITIVES,
                "approach_manual": WEIGHT_APPROACH,
                "timecodes": WEIGHT_TIMECODES,
                "cost_speed": WEIGHT_COST_SPEED,
            },
            "points": {
                "recall_points": round(self.recall_points, 2),
                "false_positive_points": round(self.false_positive_points, 2),
                "timecode_points": round(self.timecode_points, 2),
                "cost_speed_points": (
                    round(self.cost_speed_points, 2)
                    if self.cost_speed_points is not None
                    else None
                ),
                "available_automated_weight": self.available_automated_weight,
                "total_automated_points": round(self.total_automated_points, 2),
                "normalized_automated_score": round(self.normalized_automated_score, 4),
            },
        }


@dataclass(frozen=True)
class CategoryMetrics:
    """Per-category recall, false-positive rate, and timecode accuracy breakdown."""

    category: str
    label: str
    is_core: bool
    gt_notes: int
    issues_found: int
    missed_notes: int
    has_ground_truth: bool
    recall: float
    predicted_issues: int
    matched_predictions: int
    false_positives: int
    false_positive_rate: float
    timecode_mae: float | None
    timecode_hit_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "label": self.label,
            "tier": "core" if self.is_core else "additional",
            "gt_notes": self.gt_notes,
            "issues_found": self.issues_found,
            "missed_notes": self.missed_notes,
            "has_ground_truth": self.has_ground_truth,
            "recall": round(self.recall, 4),
            "predicted_issues": self.predicted_issues,
            "matched_predictions": self.matched_predictions,
            "false_positives": self.false_positives,
            "false_positive_rate": round(self.false_positive_rate, 4),
            "timecode_mae": round(self.timecode_mae, 4) if self.timecode_mae is not None else None,
            "timecode_hit_rate": (
                round(self.timecode_hit_rate, 4) if self.timecode_hit_rate is not None else None
            ),
        }


@dataclass(frozen=True)
class EpisodeEvaluation:
    """Aggregated evaluation across evaluated cuts of a single episode."""

    series: str
    episode: str
    cut_results: tuple[CutMatchResult, ...]
    metrics: RubricMetrics
    by_category: Mapping[str, CategoryMetrics]

    @property
    def episode_id(self) -> str:
        return f"{self.series}/{self.episode}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "series": self.series,
            "episode": self.episode,
            "metrics": self.metrics.to_dict(),
            "by_category": {k: v.to_dict() for k, v in self.by_category.items()},
            "cuts": [c.to_dict() for c in self.cut_results],
        }


def _stem_token(word: str) -> str:
    """Lightweight deterministic suffix stemmer for English review notes."""
    w = _TYPO_MAP.get(word, word)
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    for suffix in ("ingly", "edly", "ment", "tion", "sion", "ness"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    for suffix in ("ing", "ers", "est"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            base = w[: -len(suffix)]
            if len(base) >= 3 and base[-1] == base[-2]:
                base = base[:-1]
            return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("ly") and len(w) > 4:
        return w[:-2]
    if w.endswith("es") and len(w) > 4 and not w.endswith(("ses", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith("ss"):
        return w[:-1]
    return w


def _extract_feature_counts(text: str) -> tuple[Counter[str], Counter[str]]:
    """Extract (word+concept token counts, character 3/4-gram counts)."""
    lowered = text.lower().replace("v.o.", " vo ").replace("v.o", " vo ").replace("lip-sync", "lipsync")
    raw_tokens = [_TYPO_MAP.get(tok, tok) for tok in _WORD_RE.findall(lowered)]

    content_raw = [tok for tok in raw_tokens if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())]
    if not content_raw:
        content_raw = [tok for tok in raw_tokens if tok] or [lowered.strip()]
    stemmed_counts: Counter[str] = Counter()
    for tok in content_raw:
        stemmed_counts[_stem_token(tok)] += 1.0

    raw_and_stemmed = set(content_raw) | set(stemmed_counts.keys())
    for concept_tag, members in _CONCEPT_CLUSTERS:
        overlap = raw_and_stemmed & members
        if overlap:
            # Concept features receive moderate weight to bridge synonym paraphrases
            stemmed_counts[concept_tag] += 0.85 * min(2, len(overlap))

    # Phrase-level cues for informal strategist negations
    if "not visible" in lowered or "do not see" in lowered or "cannot read" in lowered:
        stemmed_counts["@text_legibility"] += 1.0
        stemmed_counts["illegibl"] += 0.8
    if (
        "not clear" in lowered
        or "nothing is clear" in lowered
        or "what s this" in lowered
        or "what is this" in lowered
        or "??" in lowered
    ):
        stemmed_counts["@narrative_clarity"] += 1.0
    if "too long" in lowered or "too slow" in lowered:
        stemmed_counts["@pacing_length"] += 1.0
    if "different character" in lowered or "looks different" in lowered:
        stemmed_counts["@face_appearance"] += 1.0
        stemmed_counts["@inconsistency"] += 1.0

    norm_compact = " ".join(content_raw)
    ngram_counts: Counter[str] = Counter()
    if norm_compact:
        padded = f" {norm_compact} "
        for n in (3, 4):
            if len(padded) >= n:
                for idx in range(len(padded) - n + 1):
                    ngram_counts[padded[idx : idx + n]] += 1.0

    return stemmed_counts, ngram_counts


def _cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(val * b[key] for key, val in a.items() if key in b)
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return min(1.0, dot / (norm_a * norm_b))


def compute_semantic_similarity(
    note_text: str,
    pred_text: str,
    *,
    note_category: str | None = None,
    pred_category: str | None = None,
) -> float:
    """Compute deterministic [0.0, 1.0] semantic similarity between a strategist note and prediction."""
    if not note_text.strip() or not pred_text.strip():
        return 0.0

    words_a, ngrams_a = _extract_feature_counts(note_text)
    words_b, ngrams_b = _extract_feature_counts(pred_text)

    word_sim = _cosine_counter(words_a, words_b)
    char_sim = _cosine_counter(ngrams_a, ngrams_b)

    # Blend stemmed/concept token similarity with typo-tolerant character n-gram similarity
    raw_sim = 0.72 * word_sim + 0.28 * char_sim

    # Only grant a small category agreement nudge when lexical/conceptual evidence already exists
    if (
        note_category
        and pred_category
        and note_category == pred_category
        and raw_sim >= 0.14
    ):
        raw_sim = min(1.0, raw_sim + 0.06)

    return max(0.0, min(1.0, raw_sim))


class OpenAICompatibleLLMJudge:
    """Optional HTTP JSON LLM judge compatible with OpenAI/Gemini OpenAI-compatible chat endpoints."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-4o-mini",
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds

    def __call__(self, note: StrategistNote, pred: PredictedIssue) -> JudgeVerdict:
        prompt = (
            "You are grading whether an AI video review issue identifies the same underlying "
            "video defect or editorial problem as a human strategist's timecoded note.\n\n"
            f"Strategist note ({note.timecode}, category={note.category}): {note.combined_text}\n"
            f"AI predicted issue ({pred.timecode}, category={pred.category}, severity={pred.severity}): "
            f"{pred.description}\n\n"
            'Respond ONLY with JSON: {"score": <float 0.0..1.0>, "match": <true|false>, "reason": "<brief>"}'
        )
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        match = bool(parsed.get("match", score >= 0.5))
        reason = str(parsed.get("reason", ""))
        return JudgeVerdict(score=score, match=match, reason=reason)


class GeminiLLMJudge:
    """Fast, low-cost Google Gemini semantic matcher for informal strategist notes vs AI issues.

    Uses ``gemini-3.5-flash-lite`` by default with zero thinking budget and an optional
    in-memory/disk cache so repeated evaluation runs avoid duplicate API calls.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 25.0,
        cache_path: str | Path | None = None,
    ) -> None:
        import os

        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiLLMJudge")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        self.calls_made: int = 0
        self.cache_hits: int = 0
        if self.cache_path and self.cache_path.is_file():
            try:
                loaded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._cache = loaded
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")
        except OSError:
            pass

    def __call__(self, note: StrategistNote, pred: PredictedIssue) -> JudgeVerdict:
        cache_key = f"{note.timecode}|{note.combined_text.strip()}||{pred.timecode}|{pred.description.strip()}"
        if cache_key in self._cache:
            self.cache_hits += 1
            cached = self._cache[cache_key]
            return JudgeVerdict(
                score=float(cached["score"]),
                match=bool(cached["match"]),
                reason=str(cached.get("reason", "")),
            )

        prompt = (
            "You are grading whether an AI video review issue catches the SAME underlying "
            "video/audio/editorial problem as a human content strategist's quick informal note "
            "(strategists write fast with typos or shorthand like 'uninvitid?', 'speaks like AI', "
            "'this frame does nothing', 'wet face now dry').\n\n"
            f"Strategist note ({note.timecode}, category={note.category}): {note.combined_text}\n"
            f"AI issue ({pred.timecode}, category={pred.category}, severity={pred.severity}): {pred.description}\n\n"
            "Rules:\n"
            "- Note that human strategists write fast shorthand: a 2-4 word note may be a direct correction of a flaw "
            "(e.g. writing 'opened the box' to fix an audio/script error 'opened box', or 'uninvitid?' for a misspelled/mispronounced word, "
            "or 'english accent' for an unexpected British accent shift).\n"
            "- match=true (score 0.70..1.00) if both flag essentially the same defect, moment, or editorial problem.\n"
            "- match=true (score 0.50..0.69) if the AI clearly identifies the same core issue even with slightly different phrasing or broader scope.\n"
            "- match=false (score 0.00..0.45) if they point to different issues (even if near the same timestamp).\n"
            'Respond ONLY with JSON: {"score": <float 0.0..1.0>, "match": <true|false>, "reason": "<brief 1-clause reason>"}'
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = json.dumps(
            {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "maxOutputTokens": 160,
                    "responseMimeType": "application/json",
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.calls_made += 1

        text_parts = [
            str(p.get("text", ""))
            for cand in data.get("candidates", [])
            for p in cand.get("content", {}).get("parts", [])
            if "text" in p
        ]
        raw = "\n".join(text_parts).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{[\s\S]*\}", raw)
            parsed = json.loads(m.group(0)) if m else {"score": 0.0, "match": False, "reason": "parse_error"}

        score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
        match = bool(parsed.get("match", score >= 0.5))
        reason = str(parsed.get("reason", ""))
        self._cache[cache_key] = {"score": score, "match": match, "reason": reason}
        self._save_cache()
        return JudgeVerdict(score=score, match=match, reason=reason)


def detect_video_shots(
    video_path: str | Path,
    *,
    scene_threshold: float = 0.30,
) -> tuple[ShotSpan, ...] | None:
    """Detect shot boundaries using ffmpeg/ffprobe if available; returns None when unavailable."""
    v_path = Path(video_path)
    if not v_path.is_file():
        return None
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        return None

    try:
        probe = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(v_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        duration = float(probe.stdout.strip())
        if not math.isfinite(duration) or duration <= 0.0:
            return None

        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(v_path),
                "-vf",
                f"select='gt(scene,{scene_threshold:.2f})',showinfo",
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        pts_matches = re.findall(r"pts_time:(\d+(?:\.\d+)?)", proc.stderr)
        cut_times = sorted({float(t) for t in pts_matches if 0.05 < float(t) < duration - 0.05})
    except (OSError, ValueError, subprocess.SubprocessError):
        return None

    boundaries = [0.0, *cut_times, duration]
    return tuple(
        ShotSpan(shot_id=idx, start=boundaries[idx], end=boundaries[idx + 1])
        for idx in range(len(boundaries) - 1)
    )


def are_same_shot(
    note: StrategistNote,
    pred: PredictedIssue,
    shots: Sequence[ShotSpan] | None = None,
    *,
    boundary_grace: float = 0.08,
) -> bool:
    """Return True if note and prediction fall within the same video shot interval."""
    if not shots:
        return False

    note_shot_ids = {
        shot.shot_id for shot in shots if shot.contains(note.time, boundary_grace=boundary_grace)
    }
    if not note_shot_ids:
        return False

    if pred.shot_id is not None and pred.shot_id in note_shot_ids:
        return True

    pred_shot_ids = {
        shot.shot_id for shot in shots if shot.contains(pred.time, boundary_grace=boundary_grace)
    }
    return bool(note_shot_ids & pred_shot_ids)


def hungarian_max_weight_matching(weights: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Exact Kuhn-Munkres (Hungarian) maximum-weight bipartite matching for non-negative edge weights.

    Edges with weight <= 0.0 are treated as disallowed and are never returned in the matching.
    Runs in O(N^3) time where N = max(num_rows, num_cols).
    """
    num_rows = len(weights)
    if num_rows == 0:
        return []
    num_cols = len(weights[0]) if weights[0] else 0
    if num_cols == 0:
        return []

    n = max(num_rows, num_cols)
    # Pad to square n x n with 0.0; negative/zero weights clamp to 0.0 so dummy assignments cost nothing
    cost = [[0.0] * (n + 1) for _ in range(n + 1)]
    max_val = 0.0
    for i in range(num_rows):
        row = weights[i]
        for j in range(num_cols):
            w = float(row[j])
            if w > 0.0:
                if w > max_val:
                    max_val = w

    if max_val <= 0.0:
        return []

    # Convert max-weight matching on [0, max_val] to min-cost assignment on [-w]
    for i in range(num_rows):
        row = weights[i]
        for j in range(num_cols):
            w = float(row[j])
            if w > 0.0:
                cost[i + 1][j + 1] = -w

    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            cost_i0 = cost[i0]
            u_i0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost_i0[j] - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, num_cols + 1):
        i = p[j]
        if 1 <= i <= num_rows:
            if weights[i - 1][j - 1] > 0.0:
                pairs.append((i - 1, j - 1))

    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return pairs


def _coerce_judge_verdict(
    raw: float | JudgeVerdict | Mapping[str, Any],
    min_similarity: float,
) -> JudgeVerdict:
    if isinstance(raw, JudgeVerdict):
        return JudgeVerdict(
            score=max(0.0, min(1.0, float(raw.score))),
            match=bool(raw.match),
            reason=raw.reason,
        )
    if isinstance(raw, Mapping):
        score = max(0.0, min(1.0, float(raw.get("score", 0.0))))
        match = bool(raw.get("match", score >= min_similarity))
        reason = str(raw.get("reason", ""))
        return JudgeVerdict(score=score, match=match, reason=reason)
    score = max(0.0, min(1.0, float(raw)))
    return JudgeVerdict(score=score, match=score >= min_similarity, reason="")


def match_cut_predictions(
    cut: CutVersion,
    prediction: CutPrediction | Sequence[PredictedIssue],
    *,
    config: MatchConfig | None = None,
    shots: Sequence[ShotSpan] | None = None,
) -> CutMatchResult:
    """Match predicted issues for a single cut against ground-truth strategist notes."""
    cfg = config or MatchConfig()
    if isinstance(prediction, CutPrediction):
        issues = prediction.issues
        cost_usd = prediction.cost_usd
        duration_seconds = prediction.duration_seconds
    else:
        issues = tuple(prediction)
        cost_usd = None
        duration_seconds = None

    notes = cut.notes
    resolved_shots = shots
    if resolved_shots is None and cfg.enable_same_shot and cut.video_exists:
        resolved_shots = detect_video_shots(cut.video_path)

    num_notes = len(notes)
    num_preds = len(issues)

    weight_matrix = [[0.0] * num_preds for _ in range(num_notes)]
    pair_details: dict[tuple[int, int], tuple[float, bool, bool, float, float | None, float, str]] = {}

    tol = cfg.time_tolerance_seconds
    eps = 1e-9

    for i, note in enumerate(notes):
        for j, pred in enumerate(issues):
            time_err = abs(pred.time - note.time)
            within_win = time_err <= (tol + eps)
            in_same_shot = (
                are_same_shot(
                    note,
                    pred,
                    resolved_shots,
                    boundary_grace=cfg.shot_boundary_grace_seconds,
                )
                if cfg.enable_same_shot
                else False
            )
            if not (within_win or in_same_shot):
                continue

            sem_score = compute_semantic_similarity(
                note.combined_text,
                pred.description,
                note_category=note.category,
                pred_category=pred.category,
            )

            judge_score: float | None = None
            judge_reason = ""
            if cfg.llm_judge is not None:
                verdict = _coerce_judge_verdict(cfg.llm_judge(note, pred), cfg.min_similarity)
                judge_score = verdict.score
                judge_reason = verdict.reason
                if not verdict.match:
                    continue
                w_j = max(0.0, min(1.0, cfg.judge_weight))
                combined = w_j * judge_score + (1.0 - w_j) * sem_score
            else:
                combined = sem_score

            if combined + eps < cfg.min_similarity:
                continue

            if within_win and tol > 0.0:
                temporal_bonus = max(0.0, 1.0 - (time_err / tol))
            else:
                temporal_bonus = 0.35

            # Add +1.0 cardinality priority so maximum valid match count wins first,
            # breaking ties by semantic/LLM score and temporal proximity.
            edge_weight = 1.0 + combined + 0.15 * temporal_bonus
            weight_matrix[i][j] = edge_weight
            pair_details[(i, j)] = (
                time_err,
                within_win,
                in_same_shot,
                sem_score,
                judge_score,
                combined,
                judge_reason,
            )

    chosen_indices = hungarian_max_weight_matching(weight_matrix)
    matched_note_idx = {i for i, _ in chosen_indices}
    matched_pred_idx = {j for _, j in chosen_indices}

    matched_pairs: list[MatchedPair] = []
    for i, j in chosen_indices:
        time_err, within_win, in_same_shot, sem_score, judge_score, combined, reason = pair_details[
            (i, j)
        ]
        matched_pairs.append(
            MatchedPair(
                note=notes[i],
                prediction=issues[j],
                time_error=time_err,
                signed_time_error=issues[j].time - notes[i].time,
                within_time_window=within_win,
                same_shot=in_same_shot,
                semantic_score=sem_score,
                judge_score=judge_score,
                combined_score=combined,
                judge_reason=reason,
            )
        )

    matched_pairs.sort(key=lambda m: (m.note.time, m.prediction.time))
    unmatched_notes = tuple(notes[i] for i in range(num_notes) if i not in matched_note_idx)
    unmatched_preds = tuple(issues[j] for j in range(num_preds) if j not in matched_pred_idx)

    return CutMatchResult(
        series=cut.series,
        episode=cut.episode,
        version=cut.version,
        video=cut.video,
        matches=tuple(matched_pairs),
        unmatched_notes=unmatched_notes,
        unmatched_predictions=unmatched_preds,
        cost_usd=cost_usd,
        duration_seconds=duration_seconds,
        shots_used=bool(resolved_shots),
    )


def _linear_budget_score(value: float, ideal: float, maximum: float) -> float:
    if value <= ideal:
        return 1.0
    if value >= maximum or maximum <= ideal:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (value - ideal) / (maximum - ideal)))


def compute_rubric_metrics(
    cut_results: Sequence[CutMatchResult],
    *,
    config: MatchConfig | None = None,
) -> RubricMetrics:
    """Compute PDF rubric metrics (Recall 40%, FPR 25%, Timecodes 10%, Cost/Speed 10%) over cuts."""
    cfg = config or MatchConfig()
    all_matches = [m for res in cut_results for m in res.matches]
    tp = len(all_matches)
    fp = sum(len(res.unmatched_predictions) for res in cut_results)
    fn = sum(len(res.unmatched_notes) for res in cut_results)

    gt_total = tp + fn
    pred_total = tp + fp
    has_gt = gt_total > 0

    recall = (tp / gt_total) if gt_total > 0 else 0.0
    precision = (tp / pred_total) if pred_total > 0 else 0.0
    fpr = (fp / pred_total) if pred_total > 0 else 0.0
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    tol = cfg.time_tolerance_seconds
    tight_tol = cfg.tight_time_tolerance_seconds
    eps = 1e-9

    if tp > 0:
        errors = [m.time_error for m in all_matches]
        mae: float | None = sum(errors) / tp
        median_ae: float | None = statistics.median(errors)
        hit_rate: float | None = sum(1 for e in errors if e <= tol + eps) / tp
        tight_hit_rate: float | None = sum(1 for e in errors if e <= tight_tol + eps) / tp
    else:
        mae = None
        median_ae = None
        hit_rate = None
        tight_hit_rate = None

    costs = [res.cost_usd for res in cut_results if res.cost_usd is not None]
    durations = [res.duration_seconds for res in cut_results if res.duration_seconds is not None]

    total_cost = sum(costs) if costs else None
    mean_cost = (total_cost / len(costs)) if (total_cost is not None and costs) else None
    total_duration = sum(durations) if durations else None
    mean_duration = (
        (total_duration / len(durations)) if (total_duration is not None and durations) else None
    )

    # Weighted rubric points per AI_Episode_Reviewer_Test_Task.pdf
    recall_points = WEIGHT_ISSUES_FOUND * recall
    # Precision == (1 - FPR) whenever pred_total > 0, and 0.0 when pred_total == 0 (preventing 0-output gaming)
    fp_points = WEIGHT_FALSE_POSITIVES * precision

    if tp > 0 and mae is not None and hit_rate is not None:
        mae_factor = max(0.0, 1.0 - (mae / max(tol, 1e-6)))
        tc_quality = 0.5 * hit_rate + 0.5 * mae_factor
        timecode_points = WEIGHT_TIMECODES * tc_quality
    else:
        timecode_points = 0.0

    targets = cfg.rubric_targets
    efficiency_components: list[float] = []
    if mean_cost is not None:
        efficiency_components.append(
            _linear_budget_score(mean_cost, targets.ideal_cost_usd, targets.max_cost_usd)
        )
    if mean_duration is not None:
        efficiency_components.append(
            _linear_budget_score(
                mean_duration, targets.ideal_duration_seconds, targets.max_duration_seconds
            )
        )

    if efficiency_components:
        cost_speed_points: float | None = WEIGHT_COST_SPEED * (
            sum(efficiency_components) / len(efficiency_components)
        )
        avail_weight = AUTOMATED_RUBRIC_MAX_POINTS
        total_auto = recall_points + fp_points + timecode_points + cost_speed_points
    else:
        cost_speed_points = None
        avail_weight = WEIGHT_ISSUES_FOUND + WEIGHT_FALSE_POSITIVES + WEIGHT_TIMECODES
        total_auto = recall_points + fp_points + timecode_points

    norm_score = (total_auto / avail_weight) if avail_weight > 0.0 else 0.0

    return RubricMetrics(
        cuts_evaluated=len(cut_results),
        gt_notes=gt_total,
        predicted_issues=pred_total,
        issues_found=tp,
        false_positives=fp,
        missed_notes=fn,
        has_ground_truth=has_gt,
        recall=recall,
        recall_vs_baseline_delta=recall - BASELINE_RECALL,
        false_positive_rate=fpr,
        precision=precision,
        f1=f1,
        timecode_mae=mae,
        timecode_median_ae=median_ae,
        timecode_hit_rate=hit_rate,
        timecode_tight_hit_rate=tight_hit_rate,
        total_cost_usd=total_cost,
        mean_cost_usd=mean_cost,
        total_duration_seconds=total_duration,
        mean_duration_seconds=mean_duration,
        recall_points=recall_points,
        false_positive_points=fp_points,
        timecode_points=timecode_points,
        cost_speed_points=cost_speed_points,
        available_automated_weight=avail_weight,
        total_automated_points=total_auto,
        normalized_automated_score=norm_score,
    )


def compute_category_breakdown(
    cut_results: Sequence[CutMatchResult],
    *,
    config: MatchConfig | None = None,
) -> dict[str, CategoryMetrics]:
    """Compute Recall, FPR, and Timecode accuracy broken down by each rubric category."""
    cfg = config or MatchConfig()
    tol = cfg.time_tolerance_seconds
    eps = 1e-9

    observed_cats: list[str] = list(ALL_CATEGORIES)
    for res in cut_results:
        for m in res.matches:
            if m.note.category not in observed_cats:
                observed_cats.append(m.note.category)
            if m.prediction.category not in observed_cats:
                observed_cats.append(m.prediction.category)
        for n in res.unmatched_notes:
            if n.category not in observed_cats:
                observed_cats.append(n.category)
        for p in res.unmatched_predictions:
            if p.category not in observed_cats:
                observed_cats.append(p.category)

    gt_found_by_cat: Counter[str] = Counter()
    gt_missed_by_cat: Counter[str] = Counter()
    pred_matched_by_cat: Counter[str] = Counter()
    pred_fp_by_cat: Counter[str] = Counter()
    errors_by_gt_cat: dict[str, list[float]] = {cat: [] for cat in observed_cats}

    for res in cut_results:
        for m in res.matches:
            gt_found_by_cat[m.note.category] += 1
            pred_matched_by_cat[m.prediction.category] += 1
            errors_by_gt_cat[m.note.category].append(m.time_error)
        for n in res.unmatched_notes:
            gt_missed_by_cat[n.category] += 1
        for p in res.unmatched_predictions:
            pred_fp_by_cat[p.category] += 1

    breakdown: dict[str, CategoryMetrics] = {}
    for cat in observed_cats:
        found = gt_found_by_cat[cat]
        missed = gt_missed_by_cat[cat]
        gt_tot = found + missed
        has_gt = gt_tot > 0
        recall = (found / gt_tot) if has_gt else 0.0

        p_matched = pred_matched_by_cat[cat]
        p_fp = pred_fp_by_cat[cat]
        p_tot = p_matched + p_fp
        fpr = (p_fp / p_tot) if p_tot > 0 else 0.0

        errs = errors_by_gt_cat[cat]
        if errs:
            mae: float | None = sum(errs) / len(errs)
            hit_rate: float | None = sum(1 for e in errs if e <= tol + eps) / len(errs)
        else:
            mae = None
            hit_rate = None

        breakdown[cat] = CategoryMetrics(
            category=cat,
            label=CATEGORY_LABELS.get(cat, cat.replace("_", " ").title()),
            is_core=is_core_category(cat),
            gt_notes=gt_tot,
            issues_found=found,
            missed_notes=missed,
            has_ground_truth=has_gt,
            recall=recall,
            predicted_issues=p_tot,
            matched_predictions=p_matched,
            false_positives=p_fp,
            false_positive_rate=fpr,
            timecode_mae=mae,
            timecode_hit_rate=hit_rate,
        )

    return breakdown
