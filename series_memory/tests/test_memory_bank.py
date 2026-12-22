"""Tests for SeriesMemoryBank: Ep 04 -> Ep 06 cross-episode persistence and zero-metadata .mp4 auto-matching."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from series_memory.cast_matcher import CastLook
from series_memory.checker import decode_video_keyframes, encode_frames_to_mp4
from series_memory.memory_bank import SeriesMemoryBank


EXAMPLES_ROOT = Path(__file__).resolve().parents[2] / "microdrama-review-examples"


def build_synthetic_shot(look: CastLook) -> Image.Image:
    """Compose a 360x640 vertical 9:16 shot from a character's reference face and wardrobe panels."""
    with Image.open(look.image_path) as im:
        w, h = im.size
        fb = look.face_descriptor.bbox_norm
        wb = look.wardrobe_descriptor.bbox_norm
        face_crop = im.crop(
            (int(fb[0] * w), int(fb[1] * h), int(fb[2] * w), int(fb[3] * h))
        ).resize((360, 280))
        ward_crop = im.crop(
            (int(wb[0] * w), int(wb[1] * h), int(wb[2] * w), int(wb[3] * h))
        ).resize((360, 360))
    frame = Image.new("RGB", (360, 640), (22, 22, 26))
    frame.paste(face_crop, (0, 0))
    frame.paste(ward_crop, (0, 280))
    return frame


class TestSeriesMemoryBankPersistenceAndAutoMatch(unittest.TestCase):
    def test_bound_to_demon_king_ep04_to_ep06_persistence_sqlite_and_json(self) -> None:
        bdk_dir = EXAMPLES_ROOT / "Bound to the Demon King"
        ep4_notes = bdk_dir / "Episode 04" / "notes.json"
        ep6_notes = bdk_dir / "Episode 06" / "notes.json"

        for filename in ("memory.db", "memory.json"):
            with self.subTest(backend=filename), tempfile.TemporaryDirectory() as td:
                db_path = Path(td) / filename
                bank = SeriesMemoryBank(db_path)
                srec = bank.ingest_series(bdk_dir)

                sera_look = srec.cast_catalog.resolve("Seraphina").looks[0]  # type: ignore[union-attr]
                mal_look = srec.cast_catalog.resolve("Malphas").looks[0]  # type: ignore[union-attr]

                # Ingest Episode 04 strategist notes + simulated Episode 04 keyframes
                ep4_entry = bank.ingest_episode_notes(ep4_notes)
                self.assertEqual(ep4_entry.episode_id, "Episode 04")
                self.assertEqual(ep4_entry.episode_number, 4)
                self.assertEqual(ep4_entry.notes_ingested, 24)

                recorded_counts = bank.record_episode_frames(
                    series_name="Bound to the Demon King",
                    episode_id="Episode 04",
                    timed_frames=[
                        (1.0, build_synthetic_shot(sera_look)),
                        (48.0, build_synthetic_shot(mal_look)),
                    ],
                )
                self.assertEqual(recorded_counts.get("Seraphina"), 1)
                self.assertEqual(recorded_counts.get("Malphas"), 1)
                bank.save()

                # Reload into a brand-new instance to verify full disk persistence
                reloaded = SeriesMemoryBank(db_path)
                bdk_reloaded = reloaded.get_series("Bound to the Demon King")
                self.assertIsNotNone(bdk_reloaded)
                assert bdk_reloaded is not None
                self.assertIn("Episode 04", bdk_reloaded.episodes)

                mal_mem = bdk_reloaded.get_character_memory("Malafis")
                self.assertIsNotNone(mal_mem)
                assert mal_mem is not None
                self.assertIn("Episode 04", mal_mem.episodes_seen)
                self.assertEqual(len(mal_mem.observed_visuals), 1)
                # Ep 04 learned Malphas speaking-tone rule ("manner" of speaking / playful teasing)
                self.assertTrue(
                    any("manner" in r.lower() or "playful" in r.lower() for r in mal_mem.speaking_tone_rules)
                )
                # Ep 04 learned Malphas visual demeanor rule ("mysterious" / "soft" / "gaze")
                self.assertTrue(
                    any("mysterious" in v.lower() or "soft" in v.lower() for v in mal_mem.visual_expectations)
                )

                sera_mem = bdk_reloaded.get_character_memory("Sera")
                self.assertIsNotNone(sera_mem)
                assert sera_mem is not None
                self.assertEqual(len(sera_mem.observed_visuals), 1)
                self.assertTrue(any("hoodie" in w.lower() for w in sera_mem.wardrobe_motifs))
                self.assertTrue(any("salt lines" in p.lower() for p in sera_mem.prop_motifs))
                self.assertTrue(any("ring" in p.lower() for p in sera_mem.prop_motifs))

                # Now ingest Episode 06 notes on top of Episode 04 memory and verify cumulative accumulation
                ep6_entry = reloaded.ingest_episode_notes(ep6_notes)
                self.assertEqual(ep6_entry.episode_id, "Episode 06")
                self.assertEqual(ep6_entry.notes_ingested, 20)
                reloaded.save()

                final_bank = SeriesMemoryBank(db_path)
                final_bdk = final_bank.get_series("Bound to the Demon King")
                assert final_bdk is not None
                self.assertEqual(
                    sorted(final_bdk.episodes.keys()),
                    ["Episode 04", "Episode 06"],
                )
                final_sera = final_bdk.get_character_memory("Sara")
                assert final_sera is not None
                self.assertIn("Episode 04", final_sera.episodes_seen)
                self.assertIn("Episode 06", final_sera.episodes_seen)
                self.assertTrue(
                    any("different character" in v.lower() for v in final_sera.visual_expectations)
                )

    def test_zero_metadata_bare_mp4_series_auto_matching_all_four_series(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            db_path = td_path / "all_series.db"

            bank = SeriesMemoryBank(db_path)
            bank.ingest_all_series(EXAMPLES_ROOT)
            bank.save()

            # Reload from SQLite without touching series directories again
            inference_bank = SeriesMemoryBank(db_path)
            self.assertEqual(len(inference_bank.series_names), 4)

            for idx, srec in enumerate(inference_bank.all_series()):
                chars_with_looks = [c for c in srec.cast_catalog.characters if c.looks][:2]
                segments = [(build_synthetic_shot(ch.looks[0]), 1.0) for ch in chars_with_looks]
                # Bare filename with zero series/character metadata
                bare_mp4 = td_path / f"anonymous_upload_{idx}.mp4"
                encode_frames_to_mp4(segments, bare_mp4, fps=2)

                decoded_frames, dur = decode_video_keyframes(bare_mp4, sample_fps=1.0)
                self.assertGreaterEqual(len(decoded_frames), 2)
                self.assertGreaterEqual(dur, 1.5)

                match = inference_bank.auto_match_series([f.image for f in decoded_frames])
                self.assertIsNotNone(match)
                assert match is not None
                self.assertEqual(
                    match.series_name,
                    srec.series_name,
                    f"Bare MP4 for {srec.series_name} misidentified as {match.series_name}: {match.all_scores}",
                )
                self.assertEqual(match.match_source, "visual_cast_grounding")
                self.assertGreater(match.confidence, match.runner_up_score + 0.08)


if __name__ == "__main__":
    unittest.main()
