"""Tests for series_memory.bible and series_memory.cast_matcher across all 4 example series."""

from __future__ import annotations

from pathlib import Path
import unittest

from PIL import Image

from series_memory.bible import SeriesBible
from series_memory.cast_matcher import (
    CastMatcher,
    compute_image_descriptor,
    descriptor_similarity,
    parse_filename_stem,
)


EXAMPLES_ROOT = Path(__file__).resolve().parents[2] / "microdrama-review-examples"


class TestSeriesBibleParsing(unittest.TestCase):
    def test_parse_all_four_series_bibles(self) -> None:
        expected_names = {
            "Bound to the Demon King",
            "Everyone But Her",
            "The Haunted Crew",
            "The Villain's Therapist",
        }
        parsed: dict[str, SeriesBible] = {}
        for child in sorted(EXAMPLES_ROOT.iterdir()):
            if child.is_dir() and (child / "series.json").is_file():
                bible = SeriesBible.from_file(child)
                parsed[bible.series_name] = bible

        self.assertEqual(set(parsed.keys()), expected_names)

        # 1. Bound to the Demon King: bullet non-negotiables, retired VO rule, ring/mark props
        bdk = parsed["Bound to the Demon King"]
        self.assertTrue(len(bdk.non_negotiables) >= 10)
        vo_rules = [
            r
            for r in bdk.non_negotiables
            if r.episode_constraint and r.episode_constraint.get("type") == "vo_only_episodes"
        ]
        self.assertEqual(len(vo_rules), 1)
        self.assertEqual(vo_rules[0].episode_constraint["max_episode"], 5)  # type: ignore[index]
        self.assertEqual(vo_rules[0].episode_constraint["character"], "Seraphina")  # type: ignore[index]

        sera = bdk.get_character("Seraphina")
        self.assertIsNotNone(sera)
        assert sera is not None
        self.assertTrue(any("hoodie" in w.lower() for w in sera.wardrobe_motifs))
        self.assertTrue(any("ring" in p.lower() for p in sera.prop_motifs))

        malphas = bdk.get_character("Malphas")
        self.assertIsNotNone(malphas)
        assert malphas is not None
        self.assertTrue(any("suit" in w.lower() for w in malphas.wardrobe_motifs))
        self.assertTrue(any("Little Master" in s for s in malphas.speaking_tone_rules))

        # 2. The Haunted Crew: em-dash character headers & wardrobe lanes
        hc = parsed["The Haunted Crew"]
        elias = hc.get_character("Elias Vale")
        self.assertIsNotNone(elias)
        assert elias is not None
        self.assertEqual(elias.role, "field lead / host")
        self.assertIn("Elias Vale", hc.visual_style.wardrobe_lanes)
        self.assertIn("earth/stone/olive", hc.visual_style.wardrobe_lanes["Elias Vale"])

        # 3. The Villain's Therapist: FORBIDDEN visual style & max 2:30 episode limit
        vt = parsed["The Villain's Therapist"]
        self.assertTrue(any("glowing eyes" in f.lower() for f in vt.visual_style.forbidden_visuals))
        dur_rules = [
            r
            for r in vt.non_negotiables
            if r.episode_constraint and r.episode_constraint.get("type") == "max_duration_sec"
        ]
        self.assertEqual(len(dur_rules), 1)
        self.assertEqual(dur_rules[0].episode_constraint["max_sec"], 150)  # type: ignore[index]

        # 4. Persistence round-trip via to_dict / from_dict
        for bible in parsed.values():
            restored = SeriesBible.from_dict(bible.to_dict())
            self.assertEqual(restored.series_name, bible.series_name)
            self.assertEqual(len(restored.non_negotiables), len(bible.non_negotiables))
            self.assertEqual(
                [c.canonical_name for c in restored.characters],
                [c.canonical_name for c in bible.characters],
            )


class TestCastMatcherReconciliation(unittest.TestCase):
    def test_filename_stem_multi_look_parsing(self) -> None:
        self.assertEqual(parse_filename_stem("siren.jpg"), ("siren", 1))
        self.assertEqual(parse_filename_stem("siren 2.jpg"), ("siren", 2))
        self.assertEqual(parse_filename_stem("siren 3.jpg"), ("siren", 3))
        self.assertEqual(parse_filename_stem("officer1.jpg"), ("officer1", 1))
        self.assertEqual(parse_filename_stem("officer1 2.jpg"), ("officer1", 2))
        self.assertEqual(parse_filename_stem("HALLORAN.jpg"), ("HALLORAN", 1))
        self.assertEqual(parse_filename_stem("WOMAN C.jpg"), ("WOMAN C", 1))
        self.assertEqual(parse_filename_stem("creature4.jpg"), ("creature4", 1))

    def test_villains_therapist_multi_look_and_numbered_cast(self) -> None:
        cm = CastMatcher.from_series_dir(EXAMPLES_ROOT / "The Villain's Therapist")
        cat = cm.catalog

        # 'siren.jpg', 'siren 2.jpg', 'siren 3.jpg' -> canonical 'The Siren' with 3 sorted looks
        siren = cm.resolve_character("siren 2.jpg")
        self.assertIsNotNone(siren)
        assert siren is not None
        self.assertEqual(siren.canonical_name, "The Siren")
        self.assertTrue(siren.in_bible)
        self.assertEqual([lk.look_index for lk in siren.looks], [1, 2, 3])
        self.assertEqual(
            [lk.filename for lk in siren.looks],
            ["siren.jpg", "siren 2.jpg", "siren 3.jpg"],
        )

        # 'officer1.jpg' + 'officer1 2.jpg' -> 'Officer 1' linked to 'Containment officers (non-speaking)'
        off1 = cm.resolve_character("officer1 2.jpg")
        self.assertIsNotNone(off1)
        assert off1 is not None
        self.assertEqual(off1.canonical_name, "Officer 1")
        self.assertTrue(off1.in_bible)
        self.assertEqual(off1.parent_group_name, "Containment officers (non-speaking)")
        self.assertEqual([lk.look_index for lk in off1.looks], [1, 2])

        off2 = cm.resolve_character("officer2 2.jpg")
        self.assertIsNotNone(off2)
        assert off2 is not None
        self.assertEqual(off2.canonical_name, "Officer 2")
        self.assertEqual([lk.look_index for lk in off2.looks], [1, 2])

        off3 = cm.resolve_character("officer3.jpg")
        self.assertIsNotNone(off3)
        assert off3 is not None
        self.assertEqual(off3.canonical_name, "Officer 3")
        self.assertEqual(len(off3.looks), 1)

        group_looks = cat.get_looks_for_bible_character("Containment officers (non-speaking)")
        self.assertEqual(len(group_looks), 5)

        # 'creature1..5.jpg' -> 5 distinct cast-only records
        for idx in range(1, 6):
            crec = cm.resolve_character(f"creature{idx}.jpg")
            self.assertIsNotNone(crec)
            assert crec is not None
            self.assertEqual(crec.canonical_name, f"Creature {idx}")
            self.assertFalse(crec.in_bible)
            self.assertEqual(len(crec.looks), 1)

        # Role & numbered character aliases
        chief = cm.resolve_character("chief.jpg")
        self.assertIsNotNone(chief)
        assert chief is not None
        self.assertEqual(chief.canonical_name, "The Containment Chief")

        patient = cm.resolve_character("patient.jpg")
        self.assertIsNotNone(patient)
        assert patient is not None
        self.assertEqual(patient.canonical_name, "Patient #2")

        self.assertEqual(cat.unmatched_bible_characters, [])

    def test_everyone_but_her_case_and_auxiliary_cast(self) -> None:
        cm = CastMatcher.from_series_dir(EXAMPLES_ROOT / "Everyone But Her")
        self.assertEqual(cm.resolve_character("HALLORAN.jpg").canonical_name, "Halloran")  # type: ignore[union-attr]
        self.assertFalse(cm.resolve_character("HALLORAN.jpg").in_bible)  # type: ignore[union-attr]
        self.assertEqual(cm.resolve_character("RENNICK.jpg").canonical_name, "Rennick")  # type: ignore[union-attr]
        self.assertEqual(cm.resolve_character("WOMAN C.jpg").canonical_name, "Woman (C)")  # type: ignore[union-attr]
        self.assertEqual(cm.resolve_character("PATTY.jpg").canonical_name, "Patty Calloway")  # type: ignore[union-attr]
        self.assertTrue(cm.resolve_character("PATTY.jpg").in_bible)  # type: ignore[union-attr]
        self.assertEqual(cm.resolve_character("Noah.jpg").canonical_name, "Noah Calloway")  # type: ignore[union-attr]
        self.assertEqual(cm.resolve_character("Elie").canonical_name, "Ellie Marsh")  # type: ignore[union-attr]
        self.assertEqual(cm.resolve_character("Marcus.jpg").canonical_name, "Marcus Vane")  # type: ignore[union-attr]
        self.assertEqual(cm.catalog.unmatched_bible_characters, ["Dana"])

    def test_haunted_crew_and_bound_to_demon_king_reconciliation(self) -> None:
        hc = CastMatcher.from_series_dir(EXAMPLES_ROOT / "The Haunted Crew")
        self.assertEqual(hc.catalog.unmatched_bible_characters, [])
        self.assertEqual(hc.resolve_character("ELIAS VALE.jpg").canonical_name, "Elias Vale")  # type: ignore[union-attr]
        self.assertEqual(hc.resolve_character("MARA CHEN.jpg").canonical_name, "Mara Chen")  # type: ignore[union-attr]
        self.assertEqual(hc.resolve_character("NAOMI BROOKS.jpg").canonical_name, "Naomi Brooks")  # type: ignore[union-attr]
        self.assertEqual(
            hc.resolve_character("The Veiled Woman.jpg").canonical_name, "The Veiled Woman"  # type: ignore[union-attr]
        )

        bdk = CastMatcher.from_series_dir(EXAMPLES_ROOT / "Bound to the Demon King")
        self.assertEqual(bdk.resolve_character("Sera").canonical_name, "Seraphina")  # type: ignore[union-attr]
        self.assertEqual(bdk.resolve_character("Sara").canonical_name, "Seraphina")  # type: ignore[union-attr]
        self.assertEqual(bdk.resolve_character("Malafis").canonical_name, "Malphas")  # type: ignore[union-attr]
        self.assertEqual(bdk.resolve_character("Hunters.jpg").canonical_name, "Hunters")  # type: ignore[union-attr]
        self.assertFalse(bdk.resolve_character("Adrian.jpg").in_bible)  # type: ignore[union-attr]
        self.assertEqual(
            set(bdk.catalog.unmatched_bible_characters),
            {"Vael", "The Occult Professor"},
        )

    def test_pillow_descriptors_and_visual_frame_matching(self) -> None:
        cm = CastMatcher.from_series_dir(EXAMPLES_ROOT / "Bound to the Demon King")
        sera = cm.resolve_character("Seraphina")
        assert sera is not None
        lk = sera.looks[0]

        self.assertEqual(len(lk.face_descriptor.ahash), 16)
        self.assertEqual(len(lk.face_descriptor.dhash), 16)
        self.assertEqual(len(lk.face_descriptor.vhash), 16)
        self.assertEqual(len(lk.face_descriptor.color_histogram), 36)
        self.assertAlmostEqual(sum(lk.face_descriptor.color_histogram), 1.0, places=3)
        self.assertTrue(len(lk.face_descriptor.dominant_colors) >= 1)

        # Self-similarity is 1.0; similarity against unrelated bright solid image is much lower
        self.assertAlmostEqual(
            descriptor_similarity(lk.face_descriptor, lk.face_descriptor), 1.0, places=4
        )
        solid_desc = compute_image_descriptor(Image.new("RGB", (128, 128), (20, 240, 200)))
        self.assertLess(descriptor_similarity(lk.face_descriptor, solid_desc), 0.55)

        # Simulated 9:16 portrait shot of Seraphina ranks Seraphina #1 in series cast
        with Image.open(lk.image_path) as im:
            w, h = im.size
            fb = lk.face_descriptor.bbox_norm
            wb = lk.wardrobe_descriptor.bbox_norm
            shot = Image.new("RGB", (360, 640), (20, 20, 24))
            shot.paste(
                im.crop((int(fb[0] * w), int(fb[1] * h), int(fb[2] * w), int(fb[3] * h))).resize(
                    (360, 290)
                ),
                (0, 0),
            )
            shot.paste(
                im.crop((int(wb[0] * w), int(wb[1] * h), int(wb[2] * w), int(wb[3] * h))).resize(
                    (360, 350)
                ),
                (0, 290),
            )

        matches = cm.match_frame(shot, top_k=3)
        self.assertGreaterEqual(len(matches), 2)
        self.assertEqual(matches[0].character_name, "Seraphina")
        self.assertGreater(matches[0].overall_score, 0.74)
        self.assertGreater(matches[0].overall_score, matches[1].overall_score + 0.05)


if __name__ == "__main__":
    unittest.main()
