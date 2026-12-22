"""Cast reference matcher and Pillow perceptual/color/crop descriptor extractor.

Scans <Series>/cast/*.jpg, reconciles editor filename variations (case changes,
first-name/role abbreviations, multi-look numbered files like 'siren 2.jpg',
'officer1 2.jpg', group/auxiliary cast files like 'creature1..5.jpg',
'HALLORAN.jpg', 'WOMAN C.jpg') to canonical character records, and extracts
deterministic Pillow visual descriptors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import difflib
import math
from pathlib import Path
import re
from typing import Any, Optional

from PIL import Image, ImageFilter, ImageStat

from .bible import (
    BibleCharacter,
    SeriesBible,
    build_character_aliases,
    normalize_name_token,
)


_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Matches trailing multi-look suffixes separated by space/underscore/hyphen/parens:
# e.g. "siren 2" -> ("siren", 2), "officer1 2" -> ("officer1", 2), "Maya_v3" -> ("Maya", 3)
_SEPARATED_LOOK_RE = re.compile(
    r"^(?P<base>.+?)(?:[\s_\-]+v?|\s*\()(?P<look>\d+)\)?$",
    re.IGNORECASE,
)

# Matches attached entity numbers like "creature1", "officer2"
_ATTACHED_INDEX_RE = re.compile(r"^(?P<alpha>[a-zA-Z\s]+?)(?P<idx>\d+)$")


@dataclass
class ImageDescriptor:
    """Deterministic Pillow perceptual, color, and texture descriptor for an image region."""

    bbox_norm: tuple[float, float, float, float]
    ahash: str
    dhash: str
    vhash: str
    color_histogram: list[float]
    dominant_colors: list[str]
    mean_rgb: tuple[float, float, float]
    mean_brightness: float
    mean_saturation: float
    contrast: float
    edge_density: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_norm": list(self.bbox_norm),
            "ahash": self.ahash,
            "dhash": self.dhash,
            "vhash": self.vhash,
            "color_histogram": [round(v, 5) for v in self.color_histogram],
            "dominant_colors": list(self.dominant_colors),
            "mean_rgb": [round(v, 2) for v in self.mean_rgb],
            "mean_brightness": round(self.mean_brightness, 2),
            "mean_saturation": round(self.mean_saturation, 2),
            "contrast": round(self.contrast, 2),
            "edge_density": round(self.edge_density, 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageDescriptor":
        bbox = tuple(float(x) for x in data.get("bbox_norm", [0.0, 0.0, 1.0, 1.0]))
        mrgb = tuple(float(x) for x in data.get("mean_rgb", [0.0, 0.0, 0.0]))
        return cls(
            bbox_norm=(bbox[0], bbox[1], bbox[2], bbox[3]),
            ahash=str(data["ahash"]),
            dhash=str(data["dhash"]),
            vhash=str(data["vhash"]),
            color_histogram=[float(x) for x in data["color_histogram"]],
            dominant_colors=[str(x) for x in data.get("dominant_colors", [])],
            mean_rgb=(mrgb[0], mrgb[1], mrgb[2]),
            mean_brightness=float(data.get("mean_brightness", 0.0)),
            mean_saturation=float(data.get("mean_saturation", 0.0)),
            contrast=float(data.get("contrast", 0.0)),
            edge_density=float(data.get("edge_density", 0.0)),
        )


@dataclass
class CastLook:
    """A single reference sheet / look image belonging to a canonical character."""

    image_path: str
    rel_path: str
    filename: str
    look_index: int
    source_label: str
    width: int
    height: int
    layout_type: str
    full_descriptor: ImageDescriptor
    face_descriptor: ImageDescriptor
    wardrobe_descriptor: ImageDescriptor
    panel_descriptors: dict[str, ImageDescriptor] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": self.image_path,
            "rel_path": self.rel_path,
            "filename": self.filename,
            "look_index": self.look_index,
            "source_label": self.source_label,
            "width": self.width,
            "height": self.height,
            "layout_type": self.layout_type,
            "full_descriptor": self.full_descriptor.to_dict(),
            "face_descriptor": self.face_descriptor.to_dict(),
            "wardrobe_descriptor": self.wardrobe_descriptor.to_dict(),
            "panel_descriptors": {k: v.to_dict() for k, v in self.panel_descriptors.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CastLook":
        return cls(
            image_path=str(data["image_path"]),
            rel_path=str(data["rel_path"]),
            filename=str(data["filename"]),
            look_index=int(data.get("look_index", 1)),
            source_label=str(data.get("source_label", "")),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            layout_type=str(data.get("layout_type", "single_portrait")),
            full_descriptor=ImageDescriptor.from_dict(data["full_descriptor"]),
            face_descriptor=ImageDescriptor.from_dict(data["face_descriptor"]),
            wardrobe_descriptor=ImageDescriptor.from_dict(data["wardrobe_descriptor"]),
            panel_descriptors={
                k: ImageDescriptor.from_dict(v)
                for k, v in (data.get("panel_descriptors") or {}).items()
            },
        )


@dataclass
class CanonicalCharacterRecord:
    """Reconciled canonical character record combining bible traits and cast looks."""

    canonical_name: str
    in_bible: bool
    bible_character_name: Optional[str] = None
    parent_group_name: Optional[str] = None
    role: str = ""
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    wardrobe_motifs: list[str] = field(default_factory=list)
    prop_motifs: list[str] = field(default_factory=list)
    speaking_tone_rules: list[str] = field(default_factory=list)
    forbidden_traits: list[str] = field(default_factory=list)
    looks: list[CastLook] = field(default_factory=list)
    match_method: str = "exact"

    def add_alias(self, alias: str) -> None:
        cleaned = alias.strip()
        if cleaned and cleaned not in self.aliases:
            self.aliases.append(cleaned)

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_name": self.canonical_name,
            "in_bible": self.in_bible,
            "bible_character_name": self.bible_character_name,
            "parent_group_name": self.parent_group_name,
            "role": self.role,
            "description": self.description,
            "aliases": list(self.aliases),
            "wardrobe_motifs": list(self.wardrobe_motifs),
            "prop_motifs": list(self.prop_motifs),
            "speaking_tone_rules": list(self.speaking_tone_rules),
            "forbidden_traits": list(self.forbidden_traits),
            "looks": [lk.to_dict() for lk in self.looks],
            "match_method": self.match_method,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CanonicalCharacterRecord":
        return cls(
            canonical_name=str(data["canonical_name"]),
            in_bible=bool(data.get("in_bible", False)),
            bible_character_name=data.get("bible_character_name"),
            parent_group_name=data.get("parent_group_name"),
            role=str(data.get("role", "")),
            description=str(data.get("description", "")),
            aliases=[str(a) for a in data.get("aliases", [])],
            wardrobe_motifs=[str(w) for w in data.get("wardrobe_motifs", [])],
            prop_motifs=[str(p) for p in data.get("prop_motifs", [])],
            speaking_tone_rules=[str(s) for s in data.get("speaking_tone_rules", [])],
            forbidden_traits=[str(f) for f in data.get("forbidden_traits", [])],
            looks=[CastLook.from_dict(lk) for lk in data.get("looks", [])],
            match_method=str(data.get("match_method", "exact")),
        )


@dataclass
class CastMatchScore:
    """Visual grounding score between a video frame/region and a canonical character."""

    character_name: str
    best_look_rel_path: str
    look_index: int
    overall_score: float
    face_score: float
    wardrobe_score: float
    full_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_filename_stem(filename_or_label: str) -> tuple[str, int]:
    """Split a cast filename or label into (base_stem, look_index).

    Examples:
      'siren 2.jpg'    -> ('siren', 2)
      'officer1 2.jpg' -> ('officer1', 2)
      'officer1.jpg'   -> ('officer1', 1)
      'HALLORAN.jpg'   -> ('HALLORAN', 1)
      'WOMAN C.jpg'    -> ('WOMAN C', 1)
    """
    p = Path(filename_or_label)
    stem = p.stem if p.suffix.lower() in _IMAGE_EXTENSIONS else filename_or_label.strip()
    m = _SEPARATED_LOOK_RE.match(stem)
    if m:
        base = m.group("base").strip()
        look = int(m.group("look"))
        if base and look >= 1:
            return base, look
    return stem.strip(), 1


def _humanize_cast_only_name(raw_label: str) -> str:
    """Convert raw cast-only labels like 'HALLORAN', 'creature1', 'WOMAN (C)' to clean canonical names."""
    s = raw_label.strip()
    m = _ATTACHED_INDEX_RE.match(s)
    if m:
        alpha = m.group("alpha").strip()
        idx = int(m.group("idx"))
        return f"{alpha.title()} {idx}"
    if "(" in s and ")" in s:
        # e.g. 'WOMAN (C)' -> 'Woman (C)'
        prefix, rest = s.split("(", 1)
        return f"{prefix.strip().title()} ({rest.upper()}"
    if s.isupper() or s.islower():
        return s.title()
    return s


# ---------------------------------------------------------------------------
# Pillow Perceptual / Color / Crop Descriptor Extraction
# ---------------------------------------------------------------------------


def _bits_to_hex64(bits: list[int]) -> str:
    val = 0
    for b in bits[:64]:
        val = (val << 1) | (1 if b else 0)
    return f"{val:016x}"


def compute_perceptual_hashes(img: Image.Image) -> tuple[str, str, str]:
    """Compute 64-bit (ahash, dhash, vhash) hex strings using Pillow."""
    gray_8x8 = img.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    px_a = list(gray_8x8.getdata())
    mean_a = sum(px_a) / 64.0
    ahash = _bits_to_hex64([1 if p >= mean_a else 0 for p in px_a])

    gray_9x8 = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px_d = list(gray_9x8.getdata())
    d_bits: list[int] = []
    for r in range(8):
        row_off = r * 9
        for c in range(8):
            d_bits.append(1 if px_d[row_off + c + 1] > px_d[row_off + c] else 0)
    dhash = _bits_to_hex64(d_bits)

    gray_8x9 = img.convert("L").resize((8, 9), Image.Resampling.BILINEAR)
    px_v = list(gray_8x9.getdata())
    v_bits: list[int] = []
    for r in range(8):
        for c in range(8):
            v_bits.append(1 if px_v[(r + 1) * 8 + c] > px_v[r * 8 + c] else 0)
    vhash = _bits_to_hex64(v_bits)

    return ahash, dhash, vhash


def _estimate_backdrop_rgb(rgb_small: Image.Image) -> Optional[tuple[float, float, float]]:
    """Estimate uniform studio background color from border corner samples."""
    w, h = rgb_small.size
    if w < 8 or h < 8:
        return None
    px = rgb_small.load()
    samples: list[tuple[int, int, int]] = []
    coords = [
        (1, 1),
        (2, 2),
        (w - 2, 1),
        (w - 3, 2),
        (1, h - 2),
        (w - 2, h - 2),
        (1, h // 2),
        (w - 2, h // 2),
    ]
    for x, y in coords:
        samples.append(px[x, y])

    # Cluster around median corner pixel to resist localized artifacts
    rs = sorted(c[0] for c in samples)
    gs = sorted(c[1] for c in samples)
    bs = sorted(c[2] for c in samples)
    med = (float(rs[len(rs) // 2]), float(gs[len(gs) // 2]), float(bs[len(bs) // 2]))
    close = [
        c
        for c in samples
        if abs(c[0] - med[0]) + abs(c[1] - med[1]) + abs(c[2] - med[2]) < 45.0
    ]
    if len(close) >= 4:
        return (
            sum(c[0] for c in close) / len(close),
            sum(c[1] for c in close) / len(close),
            sum(c[2] for c in close) / len(close),
        )
    return None


def compute_image_descriptor(
    img: Image.Image,
    bbox_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> ImageDescriptor:
    """Extract perceptual hashes, foreground-weighted HSV/RGB histogram, palette, and edge stats."""
    rgb = img.convert("RGB")
    small = rgb.resize((64, 64), Image.Resampling.BILINEAR)
    ahash, dhash, vhash = compute_perceptual_hashes(small)

    backdrop = _estimate_backdrop_rgb(small)
    hsv_small = small.convert("HSV")

    rgb_pixels = list(small.getdata())
    hsv_pixels = list(hsv_small.getdata())

    # 12 hue bins (chromatic) + 6 saturation bins + 6 value bins + 12 coarse RGB (4 bins x 3 ch) = 36 dims
    hist = [0.0] * 36
    fg_r_sum = 0.0
    fg_g_sum = 0.0
    fg_b_sum = 0.0
    fg_sat_sum = 0.0
    fg_val_sum = 0.0
    fg_weight_total = 0.0
    color_buckets: dict[tuple[int, int, int], float] = {}

    for (r, g, b), (h_val, s_val, v_val) in zip(rgb_pixels, hsv_pixels):
        w = 1.0
        if backdrop is not None:
            dist_bg = abs(r - backdrop[0]) + abs(g - backdrop[1]) + abs(b - backdrop[2])
            if dist_bg < 28.0:
                w = 0.08
        fg_weight_total += w
        fg_r_sum += r * w
        fg_g_sum += g * w
        fg_b_sum += b * w
        fg_sat_sum += s_val * w
        fg_val_sum += v_val * w

        if s_val >= 28 and v_val >= 24:
            h_bin = min(11, (h_val * 12) // 256)
            hist[h_bin] += w
        s_bin = min(5, (s_val * 6) // 256)
        v_bin = min(5, (v_val * 6) // 256)
        hist[12 + s_bin] += w
        hist[18 + v_bin] += w

        hist[24 + min(3, r // 64)] += w * 0.333
        hist[28 + min(3, g // 64)] += w * 0.333
        hist[32 + min(3, b // 64)] += w * 0.333

        if w >= 0.5:
            q_key = ((r // 32) * 32 + 16, (g // 32) * 32 + 16, (b // 32) * 32 + 16)
            color_buckets[q_key] = color_buckets.get(q_key, 0.0) + w

    norm_denom = sum(hist) or 1.0
    hist = [v / norm_denom for v in hist]

    fg_weight_total = max(fg_weight_total, 1e-6)
    mean_rgb = (
        fg_r_sum / fg_weight_total,
        fg_g_sum / fg_weight_total,
        fg_b_sum / fg_weight_total,
    )
    mean_sat = fg_sat_sum / fg_weight_total
    mean_bright = fg_val_sum / fg_weight_total

    gray = small.convert("L")
    contrast = float(ImageStat.Stat(gray).stddev[0])
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_density = float(ImageStat.Stat(edges).mean[0]) / 255.0

    top_buckets = sorted(color_buckets.items(), key=lambda kv: kv[1], reverse=True)[:3]
    dominant_colors = [f"#{rk:02x}{gk:02x}{bk:02x}" for (rk, gk, bk), _ in top_buckets]
    if not dominant_colors:
        dominant_colors = [f"#{int(mean_rgb[0]):02x}{int(mean_rgb[1]):02x}{int(mean_rgb[2]):02x}"]

    return ImageDescriptor(
        bbox_norm=bbox_norm,
        ahash=ahash,
        dhash=dhash,
        vhash=vhash,
        color_histogram=hist,
        dominant_colors=dominant_colors,
        mean_rgb=mean_rgb,
        mean_brightness=mean_bright,
        mean_saturation=mean_sat,
        contrast=contrast,
        edge_density=edge_density,
    )


def _crop_norm(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(w - 1, int(round(box[0] * w))))
    y0 = max(0, min(h - 1, int(round(box[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(box[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(box[3] * h))))
    return img.crop((x0, y0, x1, y1))


def _trim_sheet_banners(small_rgb: Image.Image) -> tuple[float, float]:
    """Detect solid production header/footer banners (e.g. red/black text strips in siren 2.jpg)."""
    w, h = small_rgb.size
    px = small_rgb.load()
    y_top = 0.0
    y_bot = 1.0

    # Check top 12% for vivid red or near-black horizontal banner bars
    for y in range(int(h * 0.12)):
        reds = 0
        blacks = 0
        sampled = 0
        for x in range(0, w, 4):
            r, g, b = px[x, y]
            sampled += 1
            if r > 150 and g < 55 and b < 55:
                reds += 1
            elif r < 28 and g < 28 and b < 28:
                blacks += 1
        if reds > sampled * 0.65 or blacks > sampled * 0.85:
            y_top = (y + 1) / h

    # Check bottom 10% for solid dark/red production footer
    for y in range(h - 1, int(h * 0.88), -1):
        reds = 0
        blacks = 0
        sampled = 0
        for x in range(0, w, 4):
            r, g, b = px[x, y]
            sampled += 1
            if r > 150 and g < 55 and b < 55:
                reds += 1
            elif r < 35 and g < 35 and b < 35:
                blacks += 1
        if reds > sampled * 0.65 or blacks > sampled * 0.80:
            y_bot = y / h

    if y_bot - y_top < 0.6:
        return 0.0, 1.0
    return round(y_top, 3), round(y_bot, 3)


def detect_sheet_layout_and_crops(
    img: Image.Image,
) -> tuple[
    str,
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    dict[str, tuple[float, float, float, float]],
]:
    """Detect character reference sheet layout and return normalized crop boxes:
    (layout_type, full_box, face_box, wardrobe_box, extra_panel_boxes).
    """
    w, h = img.size
    aspect = w / max(h, 1)
    small = img.convert("RGB").resize((192, 108), Image.Resampling.BILINEAR)

    if aspect <= 1.15:
        full_box = (0.02, 0.02, 0.98, 0.98)
        face_box = (0.18, 0.06, 0.82, 0.44)
        wardrobe_box = (0.14, 0.42, 0.86, 0.88)
        panels = {
            "face_primary": face_box,
            "wardrobe_primary": wardrobe_box,
            "center_bust": (0.15, 0.10, 0.85, 0.68),
        }
        return "single_portrait", full_box, face_box, wardrobe_box, panels

    y_top, y_bot = _trim_sheet_banners(small)
    full_box = (0.0, y_top, 1.0, y_bot)

    sw, sh = small.size
    px = small.load()

    # 1. Check for 2x4 multi-character grid (e.g. Hunters.jpg: dark horizontal AND vertical dividers at center)
    mid_y = sh // 2
    mid_row_dark = sum(1 for x in range(sw) if sum(px[x, mid_y]) < 55) / sw
    mid_col_dark = sum(1 for y in range(sh) if sum(px[sw // 2, y]) < 55) / sh
    if mid_row_dark > 0.85 and mid_col_dark > 0.85:
        face_box = (0.19, 0.03, 0.49, 0.48)
        wardrobe_box = (0.02, 0.06, 0.17, 0.48)
        panels = {
            "face_primary": face_box,
            "face_alt": (0.69, 0.03, 0.98, 0.48),
            "wardrobe_primary": wardrobe_box,
        }
        return "grid_sheet", full_box, face_box, wardrobe_box, panels

    # 2. Check for crisp full-width horizontal split seam in y = 0.34..0.55 (2-row horizontal character sheet)
    gray256 = img.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
    gpx = gray256.load()
    mid_diffs: list[tuple[float, int]] = []
    for y in range(int(256 * 0.34), int(256 * 0.56)):
        d = sum(abs(gpx[x, y] - gpx[x, y + 1]) for x in range(0, 256, 2)) / 128.0
        mid_diffs.append((d, y))
    best_d, best_y = max(mid_diffs)
    med_d = sorted(d for d, _ in mid_diffs)[len(mid_diffs) // 2]
    seam_ratio = best_d / max(med_d, 0.5)
    if seam_ratio >= 6.5 and best_d >= 18.0:
        y_mid = max(y_top + 0.25, min(y_bot - 0.25, best_y / 256.0))
        face_box = (0.02, y_top + 0.02, 0.24, y_mid - 0.015)
        wardrobe_box = (0.06, y_mid + 0.03, 0.26, y_bot - 0.03)
        panels = {
            "face_primary": face_box,
            "face_alt": (0.25, y_top + 0.02, 0.49, y_mid - 0.015),
            "face_three_quarter": (0.50, y_top + 0.02, 0.74, y_mid - 0.015),
            "wardrobe_primary": wardrobe_box,
        }
        return "two_row_sheet", full_box, face_box, wardrobe_box, panels

    # 3. Check for 5-panel vertical divider line near x = 0.77..0.82 (Bound to the Demon King dark studio sheets)
    has_divider_79 = False
    for x_cand in range(int(sw * 0.77), int(sw * 0.82)):
        dark_count = 0
        total_rows = 0
        for y in range(int(sh * (y_top + 0.05)), int(sh * (y_bot - 0.05)), 2):
            r, g, b = px[x_cand, y]
            total_rows += 1
            if r < 30 and g < 30 and b < 30:
                dark_count += 1
        if total_rows > 0 and dark_count / total_rows > 0.88:
            has_divider_79 = True
            break

    if has_divider_79:
        face_box = (0.58, max(0.03, y_top + 0.02), 0.78, min(0.62, y_bot - 0.05))
        wardrobe_box = (0.02, max(0.20, y_top + 0.18), 0.19, min(0.84, y_bot - 0.08))
        panels = {
            "face_primary": face_box,
            "face_alt": (0.80, max(0.03, y_top + 0.02), 0.99, min(0.65, y_bot - 0.05)),
            "prop_portrait": (0.58, max(0.03, y_top + 0.02), 0.99, min(0.94, y_bot - 0.02)),
            "wardrobe_primary": wardrobe_box,
        }
        return "five_panel_sheet", full_box, face_box, wardrobe_box, panels

    # 4. Side-by-side sheet (Everyone But Her / The Haunted Crew): check if bottom-right has eye-macro split around y=0.68
    has_right_split = False
    for y_cand in range(int(sh * 0.64), int(sh * 0.72)):
        white_line = sum(
            1
            for x in range(int(sw * 0.53), sw - 2, 2)
            if px[x, y_cand][0] > 235 and px[x, y_cand][1] > 235 and px[x, y_cand][2] > 235
        )
        total_x = max(1, (sw - 2 - int(sw * 0.53)) // 2)
        if white_line / total_x > 0.85:
            has_right_split = True
            break

    if has_right_split:
        face_box = (0.54, max(0.02, y_top + 0.01), 0.98, 0.56)
    else:
        face_box = (0.57, max(0.03, y_top + 0.02), 0.98, 0.68)

    wardrobe_box = (0.04, max(0.18, y_top + 0.16), 0.25, min(0.86, y_bot - 0.06))
    panels = {
        "face_primary": face_box,
        "right_bust": (0.55, max(0.02, y_top + 0.01), 0.98, min(0.95, y_bot - 0.02)),
        "wardrobe_primary": wardrobe_box,
    }
    return "side_by_side_sheet", full_box, face_box, wardrobe_box, panels


def extract_cast_look(
    image_path: str | Path,
    series_dir: Optional[str | Path] = None,
    look_index: int = 1,
    source_label: str = "",
) -> CastLook:
    """Open a cast reference image and compute full, face, wardrobe, and panel Pillow descriptors."""
    p = Path(image_path).resolve()
    if series_dir is not None:
        try:
            rel_path = p.relative_to(Path(series_dir).resolve()).as_posix()
        except ValueError:
            rel_path = p.name
    else:
        rel_path = p.name

    with Image.open(p) as raw_im:
        orig_w, orig_h = raw_im.size
        # Downsample once to working resolution for fast, deterministic region extraction
        scale = min(1.0, 384.0 / max(orig_w, orig_h, 1))
        work_w = max(32, int(round(orig_w * scale)))
        work_h = max(32, int(round(orig_h * scale)))
        work_im = raw_im.convert("RGB").resize((work_w, work_h), Image.Resampling.BILINEAR)

    layout_type, full_box, face_box, wardrobe_box, panel_boxes = detect_sheet_layout_and_crops(work_im)
    full_desc = compute_image_descriptor(_crop_norm(work_im, full_box), bbox_norm=full_box)
    face_desc = compute_image_descriptor(_crop_norm(work_im, face_box), bbox_norm=face_box)
    wardrobe_desc = compute_image_descriptor(_crop_norm(work_im, wardrobe_box), bbox_norm=wardrobe_box)

    panel_descs: dict[str, ImageDescriptor] = {}
    for pname, pbox in panel_boxes.items():
        if pbox == face_box:
            panel_descs[pname] = face_desc
        elif pbox == wardrobe_box:
            panel_descs[pname] = wardrobe_desc
        else:
            panel_descs[pname] = compute_image_descriptor(_crop_norm(work_im, pbox), bbox_norm=pbox)

    return CastLook(
        image_path=str(p),
        rel_path=rel_path,
        filename=p.name,
        look_index=look_index,
        source_label=source_label or p.stem,
        width=orig_w,
        height=orig_h,
        layout_type=layout_type,
        full_descriptor=full_desc,
        face_descriptor=face_desc,
        wardrobe_descriptor=wardrobe_desc,
        panel_descriptors=panel_descs,
    )


def extract_frame_regions(frame: Image.Image) -> dict[str, ImageDescriptor]:
    """Extract normalized descriptors for a video keyframe (full, face zone, wardrobe zone, center)."""
    w, h = frame.size
    scale = min(1.0, 320.0 / max(w, h, 1))
    work = frame.convert("RGB").resize(
        (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
        Image.Resampling.BILINEAR,
    )
    aspect = w / max(h, 1)
    if aspect <= 0.85:
        # Vertical 9:16 microdrama frame
        face_box = (0.16, 0.07, 0.84, 0.43)
        wardrobe_box = (0.12, 0.42, 0.88, 0.86)
        center_box = (0.10, 0.12, 0.90, 0.78)
    else:
        face_box = (0.25, 0.06, 0.75, 0.48)
        wardrobe_box = (0.22, 0.46, 0.78, 0.90)
        center_box = (0.18, 0.10, 0.82, 0.85)

    return {
        "full": compute_image_descriptor(work, (0.0, 0.0, 1.0, 1.0)),
        "face": compute_image_descriptor(_crop_norm(work, face_box), face_box),
        "wardrobe": compute_image_descriptor(_crop_norm(work, wardrobe_box), wardrobe_box),
        "center": compute_image_descriptor(_crop_norm(work, center_box), center_box),
    }


# ---------------------------------------------------------------------------
# Visual Similarity Metrics
# ---------------------------------------------------------------------------


def hamming_similarity(hex_a: str, hex_b: str) -> float:
    """Normalized 64-bit Hamming similarity in [0.0, 1.0]."""
    xor_val = int(hex_a, 16) ^ int(hex_b, 16)
    dist = xor_val.bit_count()
    return 1.0 - (dist / 64.0)


def histogram_similarity(hist_a: list[float], hist_b: list[float]) -> float:
    """Normalized histogram intersection similarity in [0.0, 1.0]."""
    if not hist_a or not hist_b or len(hist_a) != len(hist_b):
        return 0.0
    l1 = sum(abs(a - b) for a, b in zip(hist_a, hist_b))
    return max(0.0, min(1.0, 1.0 - 0.5 * l1))


def descriptor_similarity(
    desc_a: ImageDescriptor,
    desc_b: ImageDescriptor,
    hash_weight: float = 0.45,
    color_weight: float = 0.45,
    stats_weight: float = 0.10,
) -> float:
    """Combined perceptual hash + foreground HSV/RGB histogram + tone similarity in [0.0, 1.0]."""
    h_sim = (
        0.25 * hamming_similarity(desc_a.ahash, desc_b.ahash)
        + 0.45 * hamming_similarity(desc_a.dhash, desc_b.dhash)
        + 0.30 * hamming_similarity(desc_a.vhash, desc_b.vhash)
    )
    c_sim = histogram_similarity(desc_a.color_histogram, desc_b.color_histogram)

    rgb_dist = (
        abs(desc_a.mean_rgb[0] - desc_b.mean_rgb[0])
        + abs(desc_a.mean_rgb[1] - desc_b.mean_rgb[1])
        + abs(desc_a.mean_rgb[2] - desc_b.mean_rgb[2])
    ) / (255.0 * 3.0)
    edge_diff = min(1.0, abs(desc_a.edge_density - desc_b.edge_density) * 2.5)
    s_sim = max(0.0, 1.0 - (0.65 * rgb_dist + 0.35 * edge_diff))

    return max(0.0, min(1.0, hash_weight * h_sim + color_weight * c_sim + stats_weight * s_sim))


def score_regions_against_look(
    frame_regions: dict[str, ImageDescriptor],
    look: CastLook,
) -> tuple[float, float, float, float]:
    """Return (overall_score, face_score, wardrobe_score, full_score) against a single CastLook."""
    face_candidates = [look.face_descriptor]
    for k, pdesc in look.panel_descriptors.items():
        if k.startswith("face") or k in {"right_bust", "prop_portrait"}:
            face_candidates.append(pdesc)

    f_face = frame_regions["face"]
    f_center = frame_regions.get("center", f_face)
    f_full = frame_regions["full"]
    f_ward = frame_regions["wardrobe"]

    face_score = max(
        max(descriptor_similarity(f_face, cand) for cand in face_candidates),
        max(descriptor_similarity(f_center, cand) for cand in face_candidates) * 0.97,
        max(descriptor_similarity(f_full, cand) for cand in face_candidates) * 0.95,
    )

    wardrobe_candidates = [look.wardrobe_descriptor]
    if "right_bust" in look.panel_descriptors:
        wardrobe_candidates.append(look.panel_descriptors["right_bust"])
    if "prop_portrait" in look.panel_descriptors:
        wardrobe_candidates.append(look.panel_descriptors["prop_portrait"])

    wardrobe_score = max(
        max(
            descriptor_similarity(f_ward, wc, hash_weight=0.25, color_weight=0.65, stats_weight=0.10)
            for wc in wardrobe_candidates
        ),
        descriptor_similarity(
            f_full,
            look.wardrobe_descriptor,
            hash_weight=0.25,
            color_weight=0.65,
            stats_weight=0.10,
        )
        * 0.94,
    )

    full_score = max(
        descriptor_similarity(f_full, look.full_descriptor),
        max(descriptor_similarity(f_full, pdesc) for pdesc in look.panel_descriptors.values())
        if look.panel_descriptors
        else 0.0,
    )

    overall = 0.50 * face_score + 0.30 * wardrobe_score + 0.20 * full_score
    return overall, face_score, wardrobe_score, full_score


# ---------------------------------------------------------------------------
# Fuzzy Cast Catalog & Filename Reconciliation
# ---------------------------------------------------------------------------


@dataclass
class CastCatalog:
    """Reconciled cast catalog for a series."""

    series_name: str
    series_dir: Optional[str]
    characters: list[CanonicalCharacterRecord] = field(default_factory=list)
    group_members: dict[str, list[str]] = field(default_factory=dict)
    unmatched_bible_characters: list[str] = field(default_factory=list)

    def resolve(self, query: str) -> Optional[CanonicalCharacterRecord]:
        """Resolve a character name, alias, or cast filename (e.g. 'siren 2.jpg', 'HALLORAN.jpg') to its canonical record."""
        if not query or not query.strip():
            return None
        raw_q = query.strip()
        base_stem, _ = parse_filename_stem(raw_q)

        for candidate in (raw_q, Path(raw_q).name, Path(raw_q).stem, base_stem):
            c_norm = normalize_name_token(candidate)
            c_compact = _compact_alnum(candidate)
            if not c_compact:
                continue

            # 1. Exact canonical name or alias match
            for rec in self.characters:
                if normalize_name_token(rec.canonical_name) == c_norm or _compact_alnum(rec.canonical_name) == c_compact:
                    return rec
                for alias in rec.aliases:
                    if normalize_name_token(alias) == c_norm or _compact_alnum(alias) == c_compact:
                        return rec
                for lk in rec.looks:
                    if lk.filename.lower() == candidate.lower() or lk.rel_path.lower() == candidate.lower():
                        return rec

        # 2. Check plural group parent name -> return first group member or matching fuzzy record
        q_norm = normalize_name_token(base_stem)
        for group_name, member_names in self.group_members.items():
            if normalize_name_token(group_name) == q_norm and member_names:
                return self.resolve(member_names[0])

        # 3. Fuzzy match against canonical names & aliases
        best_rec: Optional[CanonicalCharacterRecord] = None
        best_score = 0.0
        for rec in self.characters:
            for target in [rec.canonical_name] + rec.aliases:
                score = _fuzzy_name_similarity(base_stem, target)
                if score > best_score:
                    best_score = score
                    best_rec = rec
        if best_score >= 0.78:
            return best_rec
        return None

    def get_looks_for_bible_character(self, bible_char_name: str) -> list[CastLook]:
        """Return all CastLooks for a bible character, including members of plural group roles."""
        b_norm = normalize_name_token(bible_char_name)
        looks: list[CastLook] = []
        for rec in self.characters:
            if (
                normalize_name_token(rec.canonical_name) == b_norm
                or (rec.bible_character_name and normalize_name_token(rec.bible_character_name) == b_norm)
                or (rec.parent_group_name and normalize_name_token(rec.parent_group_name) == b_norm)
            ):
                looks.extend(rec.looks)
        return looks

    def all_looks(self) -> list[tuple[CanonicalCharacterRecord, CastLook]]:
        pairs: list[tuple[CanonicalCharacterRecord, CastLook]] = []
        for rec in self.characters:
            for lk in rec.looks:
                pairs.append((rec, lk))
        return pairs

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_name": self.series_name,
            "series_dir": self.series_dir,
            "characters": [c.to_dict() for c in self.characters],
            "group_members": dict(self.group_members),
            "unmatched_bible_characters": list(self.unmatched_bible_characters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CastCatalog":
        return cls(
            series_name=str(data.get("series_name", "")),
            series_dir=data.get("series_dir"),
            characters=[CanonicalCharacterRecord.from_dict(c) for c in data.get("characters", [])],
            group_members={k: list(v) for k, v in (data.get("group_members") or {}).items()},
            unmatched_bible_characters=[str(u) for u in data.get("unmatched_bible_characters", [])],
        )


def _phonetic_compact(text: str) -> str:
    """Phonetic-tolerant lowercase alphanumeric key (e.g. 'Malafis' <-> 'Malphas', 'Elie' <-> 'Ellie')."""
    s = _compact_alnum(text)
    s = s.replace("ph", "f").replace("ck", "k")
    s = re.sub(r"([a-z])\1+", r"\1", s)
    return s


def _trailing_number(compact: str) -> Optional[str]:
    m = re.search(r"(\d+)$", compact)
    return m.group(1) if m else None


def _fuzzy_name_similarity(label: str, target: str) -> float:
    """Deterministic fuzzy similarity between an editor label/stem and a bible alias."""
    a = _compact_alnum(label)
    b = _compact_alnum(target)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    # Prevent distinct numbered entities ('creature1' vs 'creature2', 'officer1' vs 'officer3') from fuzzy-colliding
    num_a = _trailing_number(a)
    num_b = _trailing_number(b)
    if num_a is not None and num_b is not None and num_a != num_b:
        return 0.0
    if (num_a is not None) != (num_b is not None):
        return 0.0

    # Strip leading 'the'
    a_nothe = a[3:] if a.startswith("the") and len(a) > 4 else a
    b_nothe = b[3:] if b.startswith("the") and len(b) > 4 else b
    if a_nothe == b_nothe:
        return 0.97

    # Possessive strip ('maras' -> 'mara', 'elies' -> 'elie', 'noahs' -> 'noah')
    if len(a_nothe) >= 5 and a_nothe.endswith("s") and a_nothe[:-1] == b_nothe:
        return 0.95

    # Token-level comparison
    a_toks = [t for t in re.split(r"[^a-z0-9]+", label.lower()) if t and t != "the"]
    b_toks = [t for t in re.split(r"[^a-z0-9]+", target.lower()) if t and t != "the"]
    if a_toks and b_toks:
        # First-name exact match (e.g. 'noah' == 'noah' in 'noah calloway')
        if len(a_toks) == 1 and a_toks[0] == b_toks[0] and len(a_toks[0]) >= 3:
            return 0.94
        # Head-noun exact match (e.g. 'chief' == 'chief' in 'containment chief')
        if len(a_toks) == 1 and a_toks[0] == b_toks[-1] and len(a_toks[0]) >= 4:
            return 0.92
        # Token subset match
        if set(a_toks).issubset(set(b_toks)):
            return 0.90

    # Short nickname prefix match (e.g. 'Sera' -> 'Seraphina', 'Sara' -> 'Seraphina')
    if 4 <= len(a_nothe) <= 5 and len(b_nothe) >= 7:
        if b_nothe.startswith(a_nothe):
            return 0.86
        prefix_ratio = difflib.SequenceMatcher(None, a_nothe, b_nothe[: len(a_nothe)]).ratio()
        if prefix_ratio >= 0.75 and a_nothe[0] == b_nothe[0] and a_nothe[-1] == b_nothe[len(a_nothe) - 1]:
            return 0.81

    raw_ratio = difflib.SequenceMatcher(None, a_nothe, b_nothe).ratio()
    pa = _phonetic_compact(a_nothe)
    pb = _phonetic_compact(b_nothe)
    if pa and pb:
        if pa == pb:
            return max(raw_ratio, 0.93)
        if len(pa) >= 4 and pa.endswith("s") and pa[:-1] == pb:
            return max(raw_ratio, 0.91)
        cons_a = re.sub(r"[aeiou]", "", pa)
        cons_b = re.sub(r"[aeiou]", "", pb)
        if len(cons_a) >= 4 and cons_a == cons_b and pa[0] == pb[0]:
            return max(raw_ratio, 0.86)
        phon_ratio = difflib.SequenceMatcher(None, pa, pb).ratio() * 0.97
        return max(raw_ratio, phon_ratio)
    return raw_ratio


def _match_stem_to_bible_character(
    base_stem: str,
    all_distinct_stems: set[str],
    bible_characters: list[BibleCharacter],
) -> tuple[Optional[BibleCharacter], bool, Optional[int], str]:
    """Match a base filename stem against bible characters.

    Returns:
      (matched_bible_char, is_numbered_group_member, attached_look_override, match_method)
    """
    m_attached = _ATTACHED_INDEX_RE.match(base_stem)
    if m_attached:
        alpha = m_attached.group("alpha").strip()
        idx = int(m_attached.group("idx"))
        alpha_low = alpha.lower()

        # Check if multiple numbered siblings exist (e.g. creature1 + creature2, officer1 + officer2)
        sibling_count = sum(
            1
            for s in all_distinct_stems
            if _ATTACHED_INDEX_RE.match(s)
            and _ATTACHED_INDEX_RE.match(s).group("alpha").strip().lower() == alpha_low  # type: ignore[union-attr]
        )

        # Check against plural group bible characters first (e.g. 'officer' -> 'Containment officers (non-speaking)')
        for bch in bible_characters:
            if bch.is_group:
                for alias in bch.aliases:
                    if _fuzzy_name_similarity(alpha, alias) >= 0.86:
                        return bch, True, None, "plural_group_member"

        # If singular bible character explicitly has '#N' (e.g. 'Patient #2')
        for bch in bible_characters:
            if f"#{idx}" in bch.canonical_name.lower():
                if _fuzzy_name_similarity(alpha, bch.canonical_name) >= 0.80 or any(
                    _fuzzy_name_similarity(alpha, al) >= 0.88 for al in bch.aliases
                ):
                    return bch, False, None, "numbered_bible_character"

        # If no numbered siblings exist and alpha matches a singular bible character (e.g. 'siren2.jpg' when only 'siren.jpg' exists)
        if sibling_count <= 1:
            for bch in bible_characters:
                if not bch.is_group:
                    best = max(_fuzzy_name_similarity(alpha, al) for al in [bch.canonical_name] + bch.aliases)
                    if best >= 0.88:
                        return bch, False, idx, "attached_look_variant"

        # Otherwise it's a distinct numbered cast-only entity (e.g. creature1..5)
        return None, False, None, "cast_only_numbered"

    # Non-attached stem: match against singular bible characters
    best_char: Optional[BibleCharacter] = None
    best_score = 0.0
    best_method = "fuzzy"
    for bch in bible_characters:
        if bch.is_group:
            continue
        if _compact_alnum(base_stem) == _compact_alnum(bch.canonical_name):
            return bch, False, None, "exact_case_insensitive"
        for alias in bch.aliases:
            if _compact_alnum(base_stem) == _compact_alnum(alias):
                score = 0.96
                if score > best_score:
                    best_score = score
                    best_char = bch
                    best_method = "alias_reconciled"
            else:
                score = _fuzzy_name_similarity(base_stem, alias)
                if score > best_score:
                    best_score = score
                    best_char = bch
                    best_method = "fuzzy_reconciled"

    if best_char is not None and best_score >= 0.82:
        return best_char, False, None, best_method

    return None, False, None, "cast_only"


class CastMatcher:
    """Reconciles <Series>/cast/*.jpg with <Series>/series.json and performs visual cast grounding."""

    def __init__(self, bible: SeriesBible, catalog: CastCatalog) -> None:
        self.bible = bible
        self.catalog = catalog

    @classmethod
    def from_series_dir(
        cls,
        series_dir: str | Path,
        compute_descriptors: bool = True,
    ) -> "CastMatcher":
        s_dir = Path(series_dir).resolve()
        bible = SeriesBible.from_file(s_dir)
        catalog = reconcile_series_cast(bible, s_dir, compute_descriptors=compute_descriptors)
        return cls(bible=bible, catalog=catalog)

    def resolve_character(self, query: str) -> Optional[CanonicalCharacterRecord]:
        return self.catalog.resolve(query)

    def match_frame(self, frame: Image.Image, top_k: int = 5) -> list[CastMatchScore]:
        """Rank canonical characters in this series against a video keyframe or crop."""
        regions = extract_frame_regions(frame)
        return self.match_frame_regions(regions, top_k=top_k)

    def match_frame_regions(
        self,
        frame_regions: dict[str, ImageDescriptor],
        top_k: int = 5,
    ) -> list[CastMatchScore]:
        scores: list[CastMatchScore] = []
        for rec in self.catalog.characters:
            if not rec.looks:
                continue
            best_for_char: Optional[CastMatchScore] = None
            for lk in rec.looks:
                overall, face_s, ward_s, full_s = score_regions_against_look(frame_regions, lk)
                if best_for_char is None or overall > best_for_char.overall_score:
                    best_for_char = CastMatchScore(
                        character_name=rec.canonical_name,
                        best_look_rel_path=lk.rel_path,
                        look_index=lk.look_index,
                        overall_score=round(overall, 4),
                        face_score=round(face_s, 4),
                        wardrobe_score=round(ward_s, 4),
                        full_score=round(full_s, 4),
                    )
            if best_for_char is not None:
                scores.append(best_for_char)
        scores.sort(key=lambda s: s.overall_score, reverse=True)
        return scores[:top_k]


def _placeholder_descriptor() -> ImageDescriptor:
    return ImageDescriptor(
        bbox_norm=(0.0, 0.0, 1.0, 1.0),
        ahash="0000000000000000",
        dhash="0000000000000000",
        vhash="0000000000000000",
        color_histogram=[0.0] * 36,
        dominant_colors=["#000000"],
        mean_rgb=(0.0, 0.0, 0.0),
        mean_brightness=0.0,
        mean_saturation=0.0,
        contrast=0.0,
        edge_density=0.0,
    )


def reconcile_series_cast(
    bible: SeriesBible,
    series_dir: str | Path,
    compute_descriptors: bool = True,
) -> CastCatalog:
    """Scan <Series>/cast/* and reconcile every file + reference_images entry to canonical records."""
    s_dir = Path(series_dir).resolve()
    cast_dir = s_dir / "cast"

    # Map relative image path (lowercased) -> declared character label from series.json["reference_images"]
    declared_labels_by_rel: dict[str, str] = {}
    for ref in bible.reference_images:
        norm_rel = Path(ref.image).as_posix().lower()
        declared_labels_by_rel[norm_rel] = ref.character
        declared_labels_by_rel[Path(ref.image).name.lower()] = ref.character

    image_files: list[Path] = []
    if cast_dir.is_dir():
        for entry in sorted(cast_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS:
                image_files.append(entry)

    # Pre-collect distinct base stems across cast files for sibling disambiguation
    all_distinct_stems: set[str] = set()
    parsed_files: list[tuple[Path, str, int, str]] = []
    for img_path in image_files:
        rel_posix = img_path.relative_to(s_dir).as_posix()
        declared = declared_labels_by_rel.get(rel_posix.lower()) or declared_labels_by_rel.get(
            img_path.name.lower(), ""
        )
        file_stem, file_look_idx = parse_filename_stem(img_path.name)
        if declared:
            decl_stem, decl_look_idx = parse_filename_stem(declared)
            # Prefer declared base character label, while preserving file's multi-look number (e.g. siren 2.jpg -> declared 'siren', look 2)
            base_stem = decl_stem
            look_idx = file_look_idx if file_look_idx > 1 else decl_look_idx
        else:
            base_stem = file_stem
            look_idx = file_look_idx
        all_distinct_stems.add(base_stem)
        parsed_files.append((img_path, base_stem, look_idx, declared))

    records_by_key: dict[str, CanonicalCharacterRecord] = {}
    ordered_keys: list[str] = []
    group_members: dict[str, list[str]] = {}

    def _get_or_create_from_bible(bch: BibleCharacter, method: str) -> CanonicalCharacterRecord:
        key = _compact_alnum(bch.canonical_name)
        if key not in records_by_key:
            rec = CanonicalCharacterRecord(
                canonical_name=bch.canonical_name,
                in_bible=True,
                bible_character_name=bch.canonical_name,
                parent_group_name=None,
                role=bch.role,
                description=bch.description,
                aliases=list(bch.aliases),
                wardrobe_motifs=list(bch.wardrobe_motifs),
                prop_motifs=list(bch.prop_motifs),
                speaking_tone_rules=list(bch.speaking_tone_rules),
                forbidden_traits=list(bch.forbidden_traits),
                looks=[],
                match_method=method,
            )
            records_by_key[key] = rec
            ordered_keys.append(key)
        return records_by_key[key]

    # Seed singular bible characters first so canonical order starts with bible protagonists
    for bch in bible.characters:
        if not bch.is_group:
            _get_or_create_from_bible(bch, method="bible_seed")

    for img_path, base_stem, look_idx, declared in parsed_files:
        bch, is_group_member, look_override, method = _match_stem_to_bible_character(
            base_stem,
            all_distinct_stems,
            bible.characters,
        )
        effective_look_idx = look_override if look_override is not None else look_idx

        if bch is not None and not is_group_member:
            rec = _get_or_create_from_bible(bch, method=method)
            if rec.match_method == "bible_seed":
                rec.match_method = method
        elif bch is not None and is_group_member:
            # e.g. officer1, officer1 2 -> canonical 'Officer 1' linked to 'Containment officers (non-speaking)'
            member_canon = _humanize_cast_only_name(base_stem)
            key = _compact_alnum(member_canon)
            if key not in records_by_key:
                rec = CanonicalCharacterRecord(
                    canonical_name=member_canon,
                    in_bible=True,
                    bible_character_name=bch.canonical_name,
                    parent_group_name=bch.canonical_name,
                    role=bch.role or bch.canonical_name,
                    description=bch.description,
                    aliases=build_character_aliases(member_canon, member_canon),
                    wardrobe_motifs=list(bch.wardrobe_motifs),
                    prop_motifs=list(bch.prop_motifs),
                    speaking_tone_rules=list(bch.speaking_tone_rules),
                    forbidden_traits=list(bch.forbidden_traits),
                    looks=[],
                    match_method=method,
                )
                records_by_key[key] = rec
                ordered_keys.append(key)
                group_members.setdefault(bch.canonical_name, []).append(member_canon)
            rec = records_by_key[key]
        else:
            # Cast-only character (e.g. HALLORAN.jpg, WOMAN C.jpg, creature1..5.jpg, Hunters.jpg, Adrian.jpg)
            canon_name = _humanize_cast_only_name(declared or base_stem)
            key = _compact_alnum(canon_name)
            if key not in records_by_key:
                rec = CanonicalCharacterRecord(
                    canonical_name=canon_name,
                    in_bible=False,
                    bible_character_name=None,
                    parent_group_name=None,
                    role="cast_reference_only",
                    description="",
                    aliases=build_character_aliases(canon_name, declared or base_stem),
                    looks=[],
                    match_method=method,
                )
                records_by_key[key] = rec
                ordered_keys.append(key)
            rec = records_by_key[key]

        rec.add_alias(base_stem)
        rec.add_alias(img_path.stem)
        if declared:
            rec.add_alias(declared)

        if compute_descriptors:
            look_obj = extract_cast_look(
                img_path,
                series_dir=s_dir,
                look_index=effective_look_idx,
                source_label=declared or img_path.stem,
            )
        else:
            rel_path = img_path.relative_to(s_dir).as_posix()
            ph = _placeholder_descriptor()
            look_obj = CastLook(
                image_path=str(img_path),
                rel_path=rel_path,
                filename=img_path.name,
                look_index=effective_look_idx,
                source_label=declared or img_path.stem,
                width=0,
                height=0,
                layout_type="uncomputed",
                full_descriptor=ph,
                face_descriptor=ph,
                wardrobe_descriptor=ph,
                panel_descriptors={},
            )

        rec.looks.append(look_obj)

    # Sort multi-look arrays deterministically by (look_index, filename)
    for key in ordered_keys:
        records_by_key[key].looks.sort(key=lambda lk: (lk.look_index, lk.filename.lower()))

    unmatched_bible: list[str] = []
    for bch in bible.characters:
        if bch.is_group:
            if not group_members.get(bch.canonical_name):
                unmatched_bible.append(bch.canonical_name)
        else:
            rec = records_by_key.get(_compact_alnum(bch.canonical_name))
            if rec is None or not rec.looks:
                unmatched_bible.append(bch.canonical_name)

    return CastCatalog(
        series_name=bible.series_name,
        series_dir=str(s_dir),
        characters=[records_by_key[k] for k in ordered_keys],
        group_members=group_members,
        unmatched_bible_characters=unmatched_bible,
    )
