"""Static-contract tests verifying the 9:16 Episode Inspector HTML, CSS, and JS assets."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess

from fastapi.testclient import TestClient

from web.adapter import ReviewEngineAdapter
from web.server import STATIC_DIR, create_app


class _DOMInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.tags_by_id: dict[str, str] = {}
        self.attrs_by_id: dict[str, dict[str, str]] = {}
        self.data_severities: set[str] = set()
        self.roles: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v if v is not None else "") for k, v in attrs}
        elem_id = attr_map.get("id")
        if elem_id:
            self.ids.add(elem_id)
            self.tags_by_id[elem_id] = tag
            self.attrs_by_id[elem_id] = attr_map
        if "data-severity" in attr_map:
            self.data_severities.add(attr_map["data-severity"])
        if "role" in attr_map:
            self.roles.add(attr_map["role"])


def test_static_routes_served_by_fastapi(tmp_path: Path) -> None:
    app = create_app(
        storage_dir=tmp_path / "uploads",
        adapter=ReviewEngineAdapter(mode="fixture", step_delay_sec=0.0),
    )
    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers["content-type"]
        assert "/static/app.js" in index_resp.text
        assert "/static/styles.css" in index_resp.text

        css_resp = client.get("/static/styles.css")
        assert css_resp.status_code == 200
        assert "text/css" in css_resp.headers["content-type"]

        js_resp = client.get("/static/app.js")
        assert js_resp.status_code == 200
        assert "javascript" in js_resp.headers["content-type"]


def test_html_dom_contract_for_upload_progress_and_inspector() -> None:
    html_text = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    inspector = _DOMInspector()
    inspector.feed(html_text)

    required_ids = {
        # Drag-and-drop upload & progress indicator
        "upload-section",
        "dropzone",
        "file-input",
        "progress-panel",
        "progress-bar",
        "progress-fill",
        "progress-percent",
        "progress-stage",
        # Side-by-side 9:16 video player & timeline markers
        "inspector-workspace",
        "player-column",
        "episode-video",
        "timeline-track",
        "timeline-markers",
        "timeline-progress",
        "play-pause-btn",
        "current-timecode",
        "total-duration",
        # Issue list & category/severity filters
        "issues-column",
        "severity-filters",
        "category-filters",
        "issue-list",
        "count-total",
        "count-critical",
        "count-minor",
    }
    missing = required_ids - inspector.ids
    assert not missing, f"Missing required DOM element IDs: {sorted(missing)}"

    assert inspector.tags_by_id["episode-video"] == "video"
    assert inspector.tags_by_id["file-input"] == "input"
    assert "mp4" in inspector.attrs_by_id["file-input"].get("accept", "").lower()
    assert "progressbar" in inspector.roles
    assert {"all", "critical", "minor"}.issubset(inspector.data_severities)


def test_css_contract_for_vertical_9_16_and_responsive_layout() -> None:
    css_text = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # 9:16 vertical microdrama framing
    assert "aspect-ratio: 9 / 16" in css_text
    # Side-by-side layout + responsive mobile/tablet breakpoint
    assert ".inspector-workspace" in css_text
    assert "grid-template-columns" in css_text
    assert "@media" in css_text
    # Visual markers & severity styling
    assert ".timeline-marker" in css_text
    assert 'data-severity="critical"' in css_text
    assert 'data-severity="minor"' in css_text
    assert ".issue-card" in css_text
    assert ".is-selected" in css_text


def test_js_contract_for_upload_filters_markers_and_seek_pause() -> None:
    js_path = STATIC_DIR / "app.js"
    js_text = js_path.read_text(encoding="utf-8")

    # API integration contracts
    assert "/api/reviews" in js_text
    # Drag-and-drop upload hooks
    for drag_evt in ("dragenter", "dragover", "dragleave", "drop"):
        assert drag_evt in js_text
    # Required issue attributes rendered
    for field_name in ("timecode", "category", "severity", "description", "timestamp_sec"):
        assert field_name in js_text
    # Filter & timeline marker logic
    assert "severityFilter" in js_text
    assert "categoryFilter" in js_text
    assert "timeline-marker" in js_text
    # Click-to-seek and pause at exact timestamp
    assert ".pause()" in js_text
    assert ".currentTime" in js_text

    node_bin = shutil.which("node")
    if node_bin:
        proc = subprocess.run(
            [node_bin, "--check", str(js_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"JavaScript syntax error: {proc.stderr}"
