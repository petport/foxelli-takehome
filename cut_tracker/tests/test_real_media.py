"""Real-media (.mp4) integration tests using GStreamer and `microdrama-review-examples/`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

from cut_tracker.cli import compare_cuts, main as cli_main
from cut_tracker.resolution import ALL_RESOLUTION_STATUSES
from cut_tracker.timeline import extract_timeline

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = WORKSPACE_ROOT / "microdrama-review-examples"


def _pan_crop_frames(
    source_img: Image.Image,
    num_frames: int,
    out_size: tuple[int, int] = (180, 320),
    tint_rgb: tuple[int, int, int] | None = None,
    tint_alpha: float = 0.0,
    zoom_box: tuple[float, float, float, float] | None = None,
) -> list[bytes]:
    """Render smooth Ken-Burns pan frames from a real cast reference image."""
    base = source_img.convert("RGB")
    if zoom_box is not None:
        w, h = base.size
        base = base.crop(
            (
                int(w * zoom_box[0]),
                int(h * zoom_box[1]),
                int(w * zoom_box[2]),
                int(h * zoom_box[3]),
            )
        )
    # Resize slightly larger than target so we can pan smoothly across frames
    pad = 16
    canvas = base.resize((out_size[0] + pad, out_size[1] + pad), Image.Resampling.BILINEAR)
    if tint_rgb is not None and tint_alpha > 0.0:
        overlay = Image.new("RGB", canvas.size, tint_rgb)
        canvas = Image.blend(canvas, overlay, tint_alpha)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((12, out_size[1] - 42, out_size[0] - 12, out_size[1] - 18), fill=(245, 235, 220))

    raw_frames: list[bytes] = []
    denom = max(1, num_frames - 1)
    for idx in range(num_frames):
        shift_x = int(round((pad * idx) / denom))
        shift_y = int(round((pad * 0.5 * idx) / denom))
        cropped = canvas.crop((shift_x, shift_y, shift_x + out_size[0], shift_y + out_size[1]))
        raw_frames.append(cropped.tobytes())
    return raw_frames


def _encode_mp4_via_gstreamer(
    raw_frames: list[bytes],
    output_mp4: Path,
    size: tuple[int, int] = (180, 320),
    fps: int = 25,
    include_audio: bool = True,
) -> None:
    """Encode raw RGB frames (plus optional AAC audio track) into an H.264 `.mp4` cut."""
    width, height = size
    with tempfile.TemporaryDirectory(prefix="cut_encode_") as tmp:
        raw_path = os.path.join(tmp, "video.rgb")
        with open(raw_path, "wb") as fh:
            for buf in raw_frames:
                fh.write(buf)

        has_aac = shutil.which("gst-inspect-1.0") is not None and (
            subprocess.run(
                ["gst-inspect-1.0", "avenc_aac"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )

        if include_audio and has_aac:
            audio_buffers = max(1, int(round((len(raw_frames) / fps) * 43)))
            cmd = [
                "gst-launch-1.0",
                "-q",
                "mp4mux",
                "name=mux",
                "!",
                "filesink",
                f"location={output_mp4}",
                "filesrc",
                f"location={raw_path}",
                "!",
                "rawvideoparse",
                f"width={width}",
                f"height={height}",
                "format=rgb",
                f"framerate={fps}/1",
                "!",
                "videoconvert",
                "!",
                "x264enc",
                "tune=zerolatency",
                "speed-preset=ultrafast",
                f"key-int-max={fps}",
                "!",
                "mux.video_0",
                "audiotestsrc",
                f"num-buffers={audio_buffers}",
                "wave=silence",
                "!",
                "audioconvert",
                "!",
                "avenc_aac",
                "!",
                "mux.audio_0",
            ]
        else:
            cmd = [
                "gst-launch-1.0",
                "-q",
                "filesrc",
                f"location={raw_path}",
                "!",
                "rawvideoparse",
                f"width={width}",
                f"height={height}",
                "format=rgb",
                f"framerate={fps}/1",
                "!",
                "videoconvert",
                "!",
                "x264enc",
                "tune=zerolatency",
                "speed-preset=ultrafast",
                f"key-int-max={fps}",
                "!",
                "mp4mux",
                "!",
                "filesink",
                f"location={output_mp4}",
            ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)


@unittest.skipUnless(
    shutil.which("gst-launch-1.0") is not None and shutil.which("gst-discoverer-1.0") is not None,
    "GStreamer CLI tools are required for real MP4 encoding/decoding tests",
)
class TestEncodedMicrodramaCuts(unittest.TestCase):
    """End-to-end real H.264/AAC `.mp4` multi-cut alignment and note tracking tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="cut_tracker_e2e_")
        cls.workdir = Path(cls._tmp_dir.name)
        cast_dir = EXAMPLES_DIR / "Bound to the Demon King" / "cast"

        seraphina = Image.open(cast_dir / "Seraphina.jpg")
        malphas = Image.open(cast_dir / "Malphas.jpg")
        hunters = Image.open(cast_dir / "Hunters.jpg")
        maya = Image.open(cast_dir / "Maya.jpg")
        adrian = Image.open(cast_dir / "Adrian.jpg")
        tiffany = Image.open(cast_dir / "Tiffany.jpg")

        fps = 25
        # Shots at 25 fps:
        # Shot 0 (Seraphina): 2.4s (60f) -> [0.0..2.4s] in v1 & v2, trimmed in v3
        # Shot 1 (Malphas):   2.4s (60f) -> [2.4..4.8s] in v1, re-rendered in v2 & v3
        # Shot 2 (Hunters):   2.0s (50f) -> [4.8..6.8s] in v1, deleted in v2 & v3
        # Shot 3 (Maya):      2.4s (60f) -> [6.8..9.2s] in v1, shifted -2.0s -> [4.8..7.2s] in v2
        # Inserted (Tiffany): 3.2s (80f) -> absent in v1, inserted at [7.2..10.4s] in v2
        # Shot 4 (Adrian):    2.8s (70f) -> [9.2..12.0s] in v1, shifted +1.2s -> [10.4..13.2s] in v2
        s0 = _pan_crop_frames(seraphina, 60)
        s1_v1 = _pan_crop_frames(malphas, 60)
        s1_v2 = _pan_crop_frames(
            malphas,
            60,
            tint_rgb=(215, 35, 45),
            tint_alpha=0.18,
            zoom_box=(0.08, 0.05, 0.92, 0.88),
        )
        s2_del = _pan_crop_frames(hunters, 50)
        s3 = _pan_crop_frames(maya, 60)
        s_ins = _pan_crop_frames(tiffany, 80)
        s4 = _pan_crop_frames(adrian, 70)

        cls.v1_path = cls.workdir / "v1.mp4"
        cls.v2_path = cls.workdir / "v2.mp4"
        cls.v3_path = cls.workdir / "v3.mp4"

        _encode_mp4_via_gstreamer(s0 + s1_v1 + s2_del + s3 + s4, cls.v1_path, fps=fps, include_audio=True)
        _encode_mp4_via_gstreamer(s0 + s1_v2 + s3 + s_ins + s4, cls.v2_path, fps=fps, include_audio=True)
        _encode_mp4_via_gstreamer(s1_v2 + s3 + s_ins + s4, cls.v3_path, fps=fps, include_audio=True)

        cls.notes_path = cls.workdir / "notes.json"
        notes_payload = {
            "series": "Bound to the Demon King",
            "episode": "Episode 04",
            "versions": [
                {
                    "version": 1,
                    "video": "v1.mp4",
                    "notes": [
                        {
                            "time": 1.2,
                            "timecode": "0:01.2",
                            "text": "somehow the part where she speaks about him before waking up is not landing very well.",
                        },
                        {
                            "time": 3.6,
                            "timecode": "0:03.6",
                            "text": "his emotion and vibe is very different from previous episodes. lets bring back the previous version of him:)",
                        },
                        {
                            "time": 5.8,
                            "timecode": "0:05.8",
                            "text": "this frame does not communicate anything. unnecessary",
                        },
                        {
                            "time": 8.0,
                            "timecode": "0:08.0",
                            "text": "we do not see properly what she is typing, need a better close up",
                        },
                        {
                            "time": 10.6,
                            "timecode": "0:10.6",
                            "text": "continuity missing, he was just with wet face, and now not anymore",
                        },
                    ],
                },
                {
                    "version": 2,
                    "video": "v2.mp4",
                    "notes": [
                        {
                            "time": 1.2,
                            "timecode": "0:01.2",
                            "text": "lets remove this part of her coming back to the room.",
                        },
                        {
                            "time": 6.0,
                            "timecode": "0:06.0",
                            "text": "this frame is still a bit too long",
                        },
                    ],
                },
                {"version": 3, "video": "v3.mp4", "notes": []},
            ],
        }
        cls.notes_path.write_text(json.dumps(notes_payload, indent=2), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_shot_boundary_detection_on_encoded_mp4(self) -> None:
        tl1 = extract_timeline(self.v1_path, sample_fps=5.0)
        self.assertAlmostEqual(tl1.duration, 12.0, delta=0.35)
        self.assertEqual(tl1.metadata.width, 180)
        self.assertEqual(tl1.metadata.height, 320)
        # Expected cuts in v1: 2.4s, 4.8s, 6.8s, 9.2s
        expected = [2.4, 4.8, 6.8, 9.2]
        self.assertEqual(len(tl1.shot_boundaries), len(expected))
        for actual_b, exp_b in zip(tl1.shot_boundaries, expected):
            self.assertAlmostEqual(actual_b, exp_b, delta=0.25)

    def test_v1_to_v2_alignment_and_all_four_note_resolutions(self) -> None:
        _, _, alignment, resolution = compare_cuts(
            self.v1_path,
            self.v2_path,
            notes_path=self.notes_path,
            sample_fps=5.0,
        )
        assert resolution is not None

        kinds = [seg.kind for seg in alignment.segments]
        self.assertIn("unchanged", kinds)
        self.assertIn("modified", kinds)
        self.assertIn("deleted", kinds)
        self.assertIn("inserted", kinds)

        notes = resolution.resolved_notes
        self.assertEqual(len(notes), 5)

        # Note 0 (1.2s in Shot 0): unchanged at start -> persisting_unchanged
        self.assertEqual(notes[0].status, "persisting_unchanged")
        self.assertAlmostEqual(notes[0].new_time or 0.0, 1.2, delta=0.25)

        # Note 1 (3.6s in Shot 1): Malphas re-rendered in place -> fixed_by_modification
        self.assertEqual(notes[1].status, "fixed_by_modification")
        self.assertIsNotNone(notes[1].new_time)

        # Note 2 (5.8s in Shot 2): Hunters deleted -> fixed_by_deletion
        self.assertEqual(notes[2].status, "fixed_by_deletion")
        self.assertIsNone(notes[2].new_time)
        self.assertIsNone(notes[2].new_timecode)

        # Note 3 (8.0s in Shot 3): Maya shifted earlier by -2.0s -> 6.0s -> shifted_unresolved
        self.assertEqual(notes[3].status, "shifted_unresolved")
        self.assertAlmostEqual(notes[3].new_time or 0.0, 6.0, delta=0.30)
        self.assertAlmostEqual(notes[3].delta_t or 0.0, -2.0, delta=0.30)

        # Note 4 (10.6s in Shot 4): Adrian shifted later by (-2.0 + 3.2) = +1.2s -> 11.8s -> shifted_unresolved
        self.assertEqual(notes[4].status, "shifted_unresolved")
        self.assertAlmostEqual(notes[4].new_time or 0.0, 11.8, delta=0.30)
        self.assertAlmostEqual(notes[4].delta_t or 0.0, +1.2, delta=0.30)

    def test_v2_to_v3_head_trim_and_cli_execution(self) -> None:
        report_json = self.workdir / "out" / "v2_to_v3_report.json"
        report_md = self.workdir / "out" / "v2_to_v3_report.md"

        exit_code = cli_main(
            [
                str(self.v2_path),
                str(self.v3_path),
                "--notes",
                str(self.notes_path),
                "-o",
                str(report_json),
                "--markdown",
                str(report_md),
            ]
        )
        self.assertEqual(exit_code, 0)
        self.assertTrue(report_json.is_file())
        self.assertTrue(report_md.is_file())

        payload = json.loads(report_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["resolution"]["source_version"], 2)
        self.assertEqual(payload["resolution"]["total_notes"], 2)

        n0, n1 = payload["resolution"]["notes"]
        # v2 note at 1.2s ("lets remove this part...") was trimmed off head in v3!
        self.assertEqual(n0["status"], "fixed_by_deletion")
        self.assertIsNone(n0["new_time"])

        # v2 note at 6.0s shifted earlier by -2.4s -> 3.6s ("0:03.6") in v3!
        self.assertEqual(n1["status"], "shifted_unresolved")
        self.assertAlmostEqual(n1["new_time"], 3.6, delta=0.30)
        self.assertAlmostEqual(n1["delta_t"], -2.4, delta=0.30)

        md_content = report_md.read_text(encoding="utf-8")
        self.assertIn("Bound to the Demon King — Episode 04", md_content)
        self.assertIn("`fixed_by_deletion`: **1**", md_content)
        self.assertIn("`shifted_unresolved`: **1**", md_content)

        # Verify module entrypoint `python3 -m cut_tracker.cli`
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "cut_tracker.cli",
                str(self.v1_path),
                str(self.v2_path),
                "--notes",
                str(self.notes_path),
            ],
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        stdout_payload = json.loads(proc.stdout)
        self.assertEqual(stdout_payload["resolution"]["total_notes"], 5)

    def test_multi_generation_v1_to_v3_tracking(self) -> None:
        _, _, _, resolution = compare_cuts(
            self.v1_path,
            self.v3_path,
            notes_path=self.notes_path,
            sample_fps=5.0,
        )
        assert resolution is not None
        notes = resolution.resolved_notes
        self.assertEqual(len(notes), 5)

        # Shot 0 deleted in v3; Shot 1 modified & shifted to [0.0..2.4s]; Shot 2 deleted in v2;
        # Shot 3 shifted by (-2.4 - 2.0) = -4.4s -> 3.6s; Shot 4 shifted by (-2.4 - 2.0 + 3.2) = -1.2s -> 9.4s
        self.assertEqual(notes[0].status, "fixed_by_deletion")
        self.assertEqual(notes[1].status, "fixed_by_modification")
        self.assertAlmostEqual(notes[1].new_time or 0.0, 1.2, delta=0.35)
        self.assertEqual(notes[2].status, "fixed_by_deletion")
        self.assertEqual(notes[3].status, "shifted_unresolved")
        self.assertAlmostEqual(notes[3].new_time or 0.0, 3.6, delta=0.35)
        self.assertEqual(notes[4].status, "shifted_unresolved")
        self.assertAlmostEqual(notes[4].new_time or 0.0, 9.4, delta=0.35)


def _discover_real_example_cut_pairs() -> list[tuple[Path, Path, Path]]:
    """Find consecutive `(old_mp4, new_mp4, notes_json)` triples in `microdrama-review-examples/`."""
    pairs: list[tuple[Path, Path, Path]] = []
    if not EXAMPLES_DIR.is_dir():
        return pairs
    for notes_file in sorted(EXAMPLES_DIR.glob("*/*/notes.json")):
        ep_dir = notes_file.parent
        data = json.loads(notes_file.read_text(encoding="utf-8"))
        versions = data.get("versions") or []
        available = [
            (entry, ep_dir / str(entry.get("video", "")))
            for entry in versions
            if (ep_dir / str(entry.get("video", ""))).is_file()
        ]
        for idx in range(len(available) - 1):
            old_entry, old_mp4 = available[idx]
            _, new_mp4 = available[idx + 1]
            if old_entry.get("notes"):
                pairs.append((old_mp4, new_mp4, notes_file))
    return pairs


class TestMicrodramaExamplesRealCuts(unittest.TestCase):
    """Run alignment and note propagation directly on `microdrama-review-examples/` MP4 cuts when present."""

    def test_real_example_episode_cuts_alignment_and_note_tracking(self) -> None:
        pairs = _discover_real_example_cut_pairs()
        if not pairs:
            self.skipTest(
                "Gitignored v*.mp4 cuts are not checked into this isolated worktree; "
                "real H.264/AAC MP4 tests already verified via TestEncodedMicrodramaCuts."
            )

        for old_mp4, new_mp4, notes_file in pairs:
            label = f"{notes_file.parent.parent.name}/{notes_file.parent.name}: {old_mp4.name}->{new_mp4.name}"
            with self.subTest(cut_pair=label):
                old_tl, new_tl, alignment, resolution = compare_cuts(
                    old_mp4,
                    new_mp4,
                    notes_path=notes_file,
                    sample_fps=5.0,
                )
                self.assertGreater(old_tl.duration, 1.0)
                self.assertGreater(new_tl.duration, 1.0)
                self.assertGreater(len(old_tl.frames), 5)
                self.assertGreater(len(new_tl.frames), 5)
                self.assertGreater(len(alignment.segments), 0)

                # Verify monotonic partition coverage across real cuts
                old_covered = sum(s.old_duration for s in alignment.segments if s.kind != "inserted")
                new_covered = sum(s.new_duration for s in alignment.segments if s.kind != "deleted")
                self.assertAlmostEqual(old_covered, old_tl.duration, delta=0.25)
                self.assertAlmostEqual(new_covered, new_tl.duration, delta=0.25)

                assert resolution is not None
                self.assertGreater(len(resolution.resolved_notes), 0)
                for item in resolution.resolved_notes:
                    self.assertIn(item.status, ALL_RESOLUTION_STATUSES)
                    if item.status == "fixed_by_deletion":
                        self.assertIsNone(item.new_time)
                        self.assertIsNone(item.new_timecode)
                    else:
                        self.assertIsNotNone(item.new_time)
                        self.assertIsNotNone(item.new_timecode)
                        assert item.new_time is not None
                        self.assertGreaterEqual(item.new_time, -1e-4)
                        self.assertLessEqual(item.new_time, new_tl.duration + 0.25)


if __name__ == "__main__":
    unittest.main()
