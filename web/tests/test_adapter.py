"""Unit tests for `web.adapter` (`ReviewEngineAdapter`, normalizers, MP4 duration probe)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import types

import pytest
from pydantic import ValidationError

from web.adapter import (
    FixtureReviewBackend,
    ReviewEngineAdapter,
    ReviewEngineUnavailableError,
    ReviewIssue,
    format_timecode,
    normalize_category,
    normalize_one_sentence,
    normalize_severity,
    parse_timecode_to_seconds,
    probe_mp4_duration_sec,
)
from web.tests.helpers import build_minimal_mp4_bytes


def test_timecode_formatting_and_parsing_roundtrip() -> None:
    assert format_timecode(0.0) == "0:00.0"
    assert format_timecode(16.32) == "0:16.3"
    assert format_timecode(59.96) == "1:00.0"  # Never "0:60.0"
    assert format_timecode(67.07) == "1:07.1"
    assert format_timecode(3661.24) == "1:01:01.2"

    assert parse_timecode_to_seconds("0:16.3") == pytest.approx(16.3)
    assert parse_timecode_to_seconds("1:07.1") == pytest.approx(67.1)
    assert parse_timecode_to_seconds("1:01:01.2") == pytest.approx(3661.2)
    assert parse_timecode_to_seconds("42.5") == pytest.approx(42.5)


def test_normalize_one_sentence_enforces_single_sentence() -> None:
    raw = "- character outfit changes from leather jacket to blazer. Lets fix this in v3!"
    normalized = normalize_one_sentence(raw)
    assert normalized == "character outfit changes from leather jacket to blazer."

    lowercase_multi = "two wide shots in a row. not very interesting to watch."
    assert normalize_one_sentence(lowercase_multi) == "two wide shots in a row."

    abbrev = "Prop vanishes, e.g. the coffee mug on the desk."
    assert normalize_one_sentence(abbrev) == "Prop vanishes, e.g. the coffee mug on the desk."

    no_punct = "continuity missing on wet hair\nacross cut"
    assert normalize_one_sentence(no_punct) == "continuity missing on wet hair across cut."


def test_category_and_severity_normalization() -> None:
    assert normalize_category("character_consistency") == "Character consistency"
    assert normalize_category("VISUAL DEFECTS") == "Visual defects"
    assert normalize_category("continuity") == "Continuity"
    assert normalize_category("voice") == "Audio"
    assert normalize_category("pacing") == "Story"

    assert normalize_severity("critical") == "critical"
    assert normalize_severity("HIGH") == "critical"
    assert normalize_severity("minor") == "minor"
    assert normalize_severity("warning") == "minor"


def test_review_issue_schema_validation() -> None:
    issue = ReviewIssue(
        id="issue-1",
        timestamp_sec=12.4,
        timecode="0:12.4",
        category="Continuity",
        severity="critical",
        description="Coffee cup disappears from table between reverse shots.",
    )
    assert issue.severity == "critical"

    with pytest.raises(ValidationError):
        ReviewIssue(
            id="issue-bad-sev",
            timestamp_sec=5.0,
            timecode="0:05.0",
            category="Audio",
            severity="moderate",  # type: ignore[arg-type]
            description="Audio pops at cut.",
        )

    with pytest.raises(ValidationError):
        ReviewIssue(
            id="issue-two-sentences",
            timestamp_sec=5.0,
            timecode="0:05.0",
            category="Story",
            severity="minor",
            description="First sentence here. Second sentence is not allowed.",
        )


def test_probe_mp4_duration_sec_v0_and_v1(tmp_path: Path) -> None:
    mp4_v0 = tmp_path / "ep_v0.mp4"
    mp4_v0.write_bytes(build_minimal_mp4_bytes(duration_sec=92.5, version=0))
    assert probe_mp4_duration_sec(mp4_v0) == pytest.approx(92.5, abs=0.01)

    mp4_v1 = tmp_path / "ep_v1.mp4"
    mp4_v1.write_bytes(build_minimal_mp4_bytes(duration_sec=118.4, version=1))
    assert probe_mp4_duration_sec(mp4_v1) == pytest.approx(118.4, abs=0.01)

    non_mp4 = tmp_path / "broken.mp4"
    non_mp4.write_bytes(b"not-an-mp4-atom-stream")
    assert probe_mp4_duration_sec(non_mp4) is None


def test_fixture_backend_is_deterministic_and_valid(tmp_path: Path) -> None:
    video_path = tmp_path / "episode.mp4"
    video_path.write_bytes(build_minimal_mp4_bytes(duration_sec=90.0))

    adapter = ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0)
    progress_events: list[tuple[int, str]] = []

    res1 = asyncio.run(
        adapter.analyze(
            video_path,
            on_progress=lambda pct, stage: progress_events.append((pct, stage)),
        )
    )
    res2 = asyncio.run(adapter.analyze(video_path))

    assert res1.engine == "fixture"
    assert res1.duration_sec == pytest.approx(90.0)
    assert len(res1.issues) >= 4
    assert [i.model_dump() for i in res1.issues] == [i.model_dump() for i in res2.issues]
    assert progress_events and progress_events[-1][0] == 100

    timestamps = [i.timestamp_sec for i in res1.issues]
    assert timestamps == sorted(timestamps)
    for issue in res1.issues:
        assert 0.0 <= issue.timestamp_sec <= 90.0
        assert issue.severity in ("critical", "minor")
        assert issue.description.endswith((".", "!", "?"))


def test_fixture_backend_loads_json_fixture_file(tmp_path: Path) -> None:
    video_path = tmp_path / "episode.mp4"
    video_path.write_bytes(build_minimal_mp4_bytes(duration_sec=60.0))

    fixture_json = tmp_path / "custom_fixture.json"
    fixture_json.write_text(
        json.dumps(
            {
                "issues": [
                    {
                        "time": 34.2,
                        "category": "visual_defects",
                        "severity": "critical",
                        "text": "Distorted fingers on the left hand holding the phone. Extra comment.",
                    },
                    {
                        "timecode": "0:08.5",
                        "category": "audio",
                        "severity": "minor",
                        "description": "Dialogue line clips slightly on entry",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    adapter = ReviewEngineAdapter(
        mode="fixture",
        fixture_path=fixture_json,
        step_delay_sec=0.0,
    )
    result = asyncio.run(adapter.analyze(video_path))

    assert len(result.issues) == 2
    assert result.issues[0].timecode == "0:08.5"
    assert result.issues[0].category == "Audio"
    assert result.issues[0].severity == "minor"
    assert result.issues[0].description == "Dialogue line clips slightly on entry."

    assert result.issues[1].timecode == "0:34.2"
    assert result.issues[1].category == "Visual defects"
    assert result.issues[1].severity == "critical"
    assert result.issues[1].description == "Distorted fingers on the left hand holding the phone."


def test_dynamic_pipeline_discovery_when_reviewer_pipeline_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pkg = types.ModuleType("fake_reviewer")
    fake_pkg.__path__ = []  # type: ignore[attr-defined]
    fake_pipeline = types.ModuleType("fake_reviewer.pipeline")
    fake_pipeline.__spec__ = types.SimpleNamespace(name="fake_reviewer.pipeline")  # type: ignore[attr-defined]

    def review_episode(video_path: Path) -> dict[str, object]:
        assert Path(video_path).name == "cut.mp4"
        return {
            "issues": [
                {
                    "timestamp_sec": 21.4,
                    "category": "Character consistency",
                    "severity": "critical",
                    "description": "Antagonist's scar switches from left cheek to right cheek.",
                }
            ]
        }

    fake_pipeline.review_episode = review_episode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_reviewer", fake_pkg)
    monkeypatch.setitem(sys.modules, "fake_reviewer.pipeline", fake_pipeline)

    video_path = tmp_path / "cut.mp4"
    video_path.write_bytes(build_minimal_mp4_bytes(duration_sec=50.0))

    adapter = ReviewEngineAdapter(
        mode="auto",
        pipeline_module="fake_reviewer.pipeline",
        cli_module="nonexistent_reviewer.cli",
    )
    result = asyncio.run(adapter.analyze(video_path))
    assert result.engine == "fake_reviewer.pipeline"
    assert len(result.issues) == 1
    assert result.issues[0].timecode == "0:21.4"
    assert result.issues[0].severity == "critical"


def test_dynamic_cli_subprocess_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg_dir = tmp_path / "temp_cli_pkg" / "reviewer_stub"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "cli.py").write_text(
        """
import json
import sys

if __name__ == "__main__":
    args = sys.argv[1:]
    payload = {
        "issues": [
            {
                "timestamp_sec": 14.0,
                "category": "Continuity",
                "severity": "minor",
                "description": "Wall clock jumps back two hours between medium shots."
            }
        ]
    }
    if "--output" in args:
        idx = args.index("--output")
        with open(args[idx + 1], "w", encoding="utf-8") as fp:
            json.dump(payload, fp)
    else:
        print(json.dumps(payload))
""",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path / "temp_cli_pkg"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "temp_cli_pkg"))

    video_path = tmp_path / "cli_test.mp4"
    video_path.write_bytes(build_minimal_mp4_bytes(duration_sec=45.0))

    adapter = ReviewEngineAdapter(
        mode="cli",
        cli_module="reviewer_stub.cli",
    )
    result = asyncio.run(adapter.analyze(video_path))
    assert result.engine == "reviewer_stub.cli"
    assert len(result.issues) == 1
    assert result.issues[0].category == "Continuity"
    assert result.issues[0].timecode == "0:14.0"


def test_explicit_missing_pipeline_raises_unavailable() -> None:
    adapter = ReviewEngineAdapter(
        mode="pipeline",
        pipeline_module="definitely_missing_reviewer_pkg.pipeline",
    )
    with pytest.raises(ReviewEngineUnavailableError):
        adapter.resolve_backend()


def test_custom_injected_backend_object(tmp_path: Path) -> None:
    video_path = tmp_path / "injected.mp4"
    video_path.write_bytes(build_minimal_mp4_bytes(duration_sec=30.0))

    custom_backend = FixtureReviewBackend(
        issues=[
            {
                "timestamp_sec": 9.5,
                "category": "Story",
                "severity": "minor",
                "description": "Reaction shot lingers slightly too long before cut.",
            }
        ],
        step_delay_sec=0.0,
    )
    adapter = ReviewEngineAdapter(backend=custom_backend)
    result = asyncio.run(adapter.analyze(video_path))
    assert len(result.issues) == 1
    assert result.issues[0].timecode == "0:09.5"


def test_real_strategist_notes_json_fixture_compatibility(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sample_notes = (
        repo_root
        / "microdrama-review-examples"
        / "Bound to the Demon King"
        / "Episode 04"
        / "notes.json"
    )
    if not sample_notes.is_file():
        pytest.skip("Example dataset notes.json not present")

    video_path = tmp_path / "ep04.mp4"
    video_path.write_bytes(build_minimal_mp4_bytes(duration_sec=140.0))

    adapter = ReviewEngineAdapter(
        mode="fixture",
        fixture_path=sample_notes,
        step_delay_sec=0.0,
    )
    result = asyncio.run(adapter.analyze(video_path))
    assert len(result.issues) == 12
    for issue in result.issues:
        assert issue.severity in ("critical", "minor")
        assert 0.0 <= issue.timestamp_sec <= 140.0
        assert len(issue.description) > 0
