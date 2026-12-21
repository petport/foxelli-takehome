"""Tests for schema serialization, timecode formatting, and strict JSON validation."""

from __future__ import annotations

import json
import unittest

import jsonschema

from reviewer.schema import (
    REVIEW_JSON_SCHEMA,
    IssueCategory,
    IssueSeverity,
    ReviewIssue,
    ReviewResult,
    format_timecode,
    parse_timecode,
    validate_review_payload,
)


class TestSchemaAndTimecodes(unittest.TestCase):
    def test_format_timecode_standard_and_rollover(self) -> None:
        self.assertEqual(format_timecode(0.0), "0:00.0")
        self.assertEqual(format_timecode(4.39), "0:04.4")
        self.assertEqual(format_timecode(59.94), "0:59.9")
        # Must roll over cleanly rather than emitting 0:60.0
        self.assertEqual(format_timecode(59.96), "1:00.0")
        self.assertEqual(format_timecode(98.65), "1:38.7")
        self.assertEqual(format_timecode(-3.2), "0:00.0")

    def test_parse_timecode(self) -> None:
        self.assertAlmostEqual(parse_timecode("0:04.4"), 4.4, places=3)
        self.assertAlmostEqual(parse_timecode("1:38.7"), 98.7, places=3)
        self.assertAlmostEqual(parse_timecode("01:02:03.5"), 3723.5, places=3)

    def test_review_result_matches_strict_json_schema(self) -> None:
        result = ReviewResult(
            duration=64.25,
            cost_usd=0.0142,
            elapsed_seconds=8.412,
            issues=[
                ReviewIssue(
                    time=4.4,
                    timecode="0:04.4",
                    category=IssueCategory.CONTINUITY.value,
                    severity=IssueSeverity.CRITICAL.value,
                    description="Character's wet face abruptly becomes completely dry after the cut.",
                ),
                ReviewIssue(
                    time=18.9,
                    timecode="0:18.9",
                    category=IssueCategory.STORY.value,
                    severity=IssueSeverity.MINOR.value,
                    description="Two consecutive wide shots slow the emotional momentum.",
                ),
            ],
        )
        payload = json.loads(result.to_json())
        self.assertEqual(validate_review_payload(payload), [])
        # Also validate with jsonschema library
        jsonschema.validate(instance=payload, schema=REVIEW_JSON_SCHEMA)
        self.assertEqual(set(payload.keys()), {"duration", "cost_usd", "elapsed_seconds", "issues"})
        self.assertEqual(
            set(payload["issues"][0].keys()),
            {"time", "timecode", "category", "severity", "description"},
        )

    def test_validate_review_payload_rejects_invalid_shapes(self) -> None:
        bad_payload = {
            "duration": 30.0,
            "cost_usd": 0.01,
            "elapsed_seconds": 1.2,
            "extra_key": True,
            "issues": [
                {
                    "time": 45.0,  # exceeds duration
                    "timecode": "bad",
                    "category": "not_a_category",
                    "severity": "extreme",
                    "description": "",
                }
            ],
        }
        errors = validate_review_payload(bad_payload)
        self.assertGreaterEqual(len(errors), 5)


if __name__ == "__main__":
    unittest.main()
