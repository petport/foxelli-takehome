(() => {
  "use strict";

  const POLL_INTERVAL_MS = 300;

  const state = {
    reviewId: null,
    job: null,
    lastCompletedJob: null,
    recentJobs: [],
    issues: [],
    categories: [],
    durationSec: 0,
    selectedIssueId: null,
    severityFilter: "all",
    categoryFilter: "all",
    pollTimer: null,
    pendingSeekSec: null,
  };

  const els = {
    uploadSection: document.getElementById("upload-section"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("file-input"),
    progressPanel: document.getElementById("progress-panel"),
    progressFilename: document.getElementById("progress-filename"),
    progressPercent: document.getElementById("progress-percent"),
    progressBar: document.getElementById("progress-bar"),
    progressFill: document.getElementById("progress-fill"),
    progressStage: document.getElementById("progress-stage"),
    errorBanner: document.getElementById("error-banner"),
    errorMessage: document.getElementById("error-message"),
    dismissErrorBtn: document.getElementById("dismiss-error-btn"),
    episodeMetaPill: document.getElementById("episode-meta-pill"),
    backToReviewBtn: document.getElementById("back-to-review-btn"),
    newUploadBtn: document.getElementById("new-upload-btn"),
    recentReviewsPanel: document.getElementById("recent-reviews-panel"),
    recentReviewsList: document.getElementById("recent-reviews-list"),
    inspectorWorkspace: document.getElementById("inspector-workspace"),
    video: document.getElementById("episode-video"),
    playPauseBtn: document.getElementById("play-pause-btn"),
    currentTimecode: document.getElementById("current-timecode"),
    totalDuration: document.getElementById("total-duration"),
    activeIssueIndicator: document.getElementById("active-issue-indicator"),
    timelineTrack: document.getElementById("timeline-track"),
    timelineProgress: document.getElementById("timeline-progress"),
    timelinePlayhead: document.getElementById("timeline-playhead"),
    timelineMarkers: document.getElementById("timeline-markers"),
    countTotal: document.getElementById("count-total"),
    countCritical: document.getElementById("count-critical"),
    countMinor: document.getElementById("count-minor"),
    severityFilters: document.getElementById("severity-filters"),
    categoryFilters: document.getElementById("category-filters"),
    issueList: document.getElementById("issue-list"),
    issuesEmptyState: document.getElementById("issues-empty-state"),
    issuesEmptyText: document.getElementById("issues-empty-text"),
    resetFiltersBtn: document.getElementById("reset-filters-btn"),
  };

  function formatTimecode(seconds) {
    const clamped = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
    const totalTenths = Math.round(clamped * 10);
    const totalMinutes = Math.floor(totalTenths / 600);
    const remTenths = totalTenths % 600;
    const wholeSec = Math.floor(remTenths / 10);
    const tenth = remTenths % 10;
    const paddedSec = String(wholeSec).padStart(2, "0");
    if (totalMinutes >= 60) {
      const hours = Math.floor(totalMinutes / 60);
      const mins = String(totalMinutes % 60).padStart(2, "0");
      return `${hours}:${mins}:${paddedSec}.${tenth}`;
    }
    return `${totalMinutes}:${paddedSec}.${tenth}`;
  }

  function showError(message) {
    els.errorMessage.textContent = message;
    els.errorBanner.hidden = false;
  }

  function hideError() {
    els.errorBanner.hidden = true;
    els.errorMessage.textContent = "";
  }

  function stopPolling() {
    if (state.pollTimer !== null) {
      window.clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
  }

  function setProgress(percent, stageText) {
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    els.progressPercent.textContent = `${clamped}%`;
    els.progressFill.style.width = `${clamped}%`;
    els.progressBar.setAttribute("aria-valuenow", String(clamped));
    if (stageText) {
      els.progressStage.textContent = stageText;
    }
  }

  function setReviewUrlParam(reviewId) {
    try {
      const url = new URL(window.location.href);
      if (reviewId) {
        url.searchParams.set("review", reviewId);
      } else {
        url.searchParams.delete("review");
      }
      window.history.replaceState(null, "", url.toString());
    } catch (_err) {
      // Ignore history API errors in restricted environments
    }
  }

  function renderRecentReviews() {
    if (!els.recentReviewsPanel || !els.recentReviewsList) return;
    const items = (state.recentJobs || []).filter((j) => j.status === "completed" || j.status === "processing" || j.status === "queued");
    els.recentReviewsList.innerHTML = "";
    if (items.length === 0) {
      els.recentReviewsPanel.hidden = true;
      return;
    }

    els.recentReviewsPanel.hidden = false;
    for (const job of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "recent-review-item";
      btn.setAttribute("role", "listitem");

      const left = document.createElement("div");
      left.className = "recent-review-main";

      const nameEl = document.createElement("span");
      nameEl.className = "recent-review-name";
      nameEl.textContent = job.filename || "episode.mp4";

      const subEl = document.createElement("span");
      subEl.className = "recent-review-meta";
      if (job.status === "completed") {
        const total = job.summary ? job.summary.total : (job.issues || []).length;
        const crit = job.summary ? job.summary.critical : 0;
        const dur = job.duration_sec ? formatTimecode(job.duration_sec) : "";
        const cost = typeof job.cost_usd === "number" ? ` · $${job.cost_usd.toFixed(2)}` : "";
        subEl.textContent = `${total} notes (${crit} critical)${dur ? ` · ${dur}` : ""}${cost}`;
      } else {
        subEl.textContent = `${job.status} (${job.progress || 0}%)`;
      }

      left.append(nameEl, subEl);

      const actionEl = document.createElement("span");
      actionEl.className = "recent-review-action";
      actionEl.textContent = job.status === "completed" ? "Open" : "Resume";

      btn.append(left, actionEl);
      btn.addEventListener("click", () => loadReviewById(job.id));
      els.recentReviewsList.appendChild(btn);
    }
  }

  async function refreshRecentReviews() {
    try {
      const resp = await fetch("/api/reviews", { headers: { Accept: "application/json" } });
      if (!resp.ok) return;
      const jobs = await resp.json();
      if (Array.isArray(jobs)) {
        state.recentJobs = jobs;
        renderRecentReviews();
      }
    } catch (_err) {
      // Non-fatal
    }
  }

  async function loadReviewById(reviewId) {
    if (!reviewId) return;
    hideError();
    stopPolling();
    try {
      const resp = await fetch(`/api/reviews/${encodeURIComponent(reviewId)}`, {
        headers: { Accept: "application/json" },
      });
      if (!resp.ok) {
        setReviewUrlParam(null);
        return;
      }
      const job = await resp.json();
      state.reviewId = job.id;
      setReviewUrlParam(job.id);
      if (job.status === "completed") {
        openInspector(job);
      } else if (job.status === "queued" || job.status === "processing") {
        els.uploadSection.hidden = false;
        els.inspectorWorkspace.hidden = true;
        els.dropzone.hidden = true;
        els.progressPanel.hidden = false;
        els.progressFilename.textContent = job.filename || "episode.mp4";
        handleJobUpdate(job);
      } else {
        showError(job.error || "Previous review failed.");
      }
    } catch (_err) {
      // Ignore network hiccup
    }
  }

  function resetToUploadView() {
    stopPolling();
    hideError();
    if (state.job && state.job.status === "completed") {
      state.lastCompletedJob = state.job;
    }
    els.video.pause();
    els.video.removeAttribute("src");
    els.video.load();

    state.reviewId = null;
    state.job = null;
    state.issues = [];
    state.selectedIssueId = null;
    state.severityFilter = "all";
    state.categoryFilter = "all";
    state.pendingSeekSec = null;
    setReviewUrlParam(null);

    els.fileInput.value = "";
    els.dropzone.hidden = false;
    els.progressPanel.hidden = true;
    els.uploadSection.hidden = false;
    els.inspectorWorkspace.hidden = true;
    els.newUploadBtn.hidden = true;
    els.episodeMetaPill.hidden = true;
    if (els.backToReviewBtn) {
      els.backToReviewBtn.hidden = !state.lastCompletedJob;
    }
    refreshRecentReviews();
  }

  function isValidMp4File(file) {
    if (!file) return false;
    const name = (file.name || "").toLowerCase();
    const type = (file.type || "").toLowerCase();
    return name.endsWith(".mp4") || type === "video/mp4" || type === "application/mp4";
  }

  function uploadVideoFile(file) {
    hideError();
    if (!isValidMp4File(file)) {
      showError("Please upload an MP4 video file (.mp4).");
      return;
    }
    if (file.size === 0) {
      showError("The selected MP4 file is empty.");
      return;
    }

    stopPolling();
    els.dropzone.hidden = true;
    els.progressPanel.hidden = false;
    els.progressFilename.textContent = file.name;
    setProgress(2, "Uploading MP4 episode...");

    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/reviews", true);

    xhr.upload.addEventListener("progress", (evt) => {
      if (evt.lengthComputable && evt.total > 0) {
        const uploadRatio = evt.loaded / evt.total;
        const scaledPct = Math.max(2, Math.min(25, Math.round(uploadRatio * 25)));
        setProgress(scaledPct, "Uploading MP4 episode...");
      }
    });

    xhr.addEventListener("load", () => {
      let payload = null;
      try {
        payload = JSON.parse(xhr.responseText);
      } catch (_err) {
        payload = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && payload && payload.id) {
        state.reviewId = payload.id;
        setReviewUrlParam(payload.id);
        handleJobUpdate(payload);
      } else {
        const detail = (payload && payload.detail) || `Upload failed (HTTP ${xhr.status}).`;
        els.dropzone.hidden = false;
        els.progressPanel.hidden = true;
        showError(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
    });

    xhr.addEventListener("error", () => {
      els.dropzone.hidden = false;
      els.progressPanel.hidden = true;
      showError("Network error while uploading the episode.");
    });

    xhr.send(formData);
  }

  async function pollJobStatus(reviewId) {
    if (!reviewId || state.reviewId !== reviewId) return;
    try {
      const response = await fetch(`/api/reviews/${encodeURIComponent(reviewId)}`, {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error(`Status check failed (HTTP ${response.status})`);
      }
      const job = await response.json();
      if (state.reviewId !== reviewId) return;
      handleJobUpdate(job);
    } catch (err) {
      els.dropzone.hidden = false;
      els.progressPanel.hidden = true;
      showError(err instanceof Error ? err.message : "Failed to poll review status.");
    }
  }

  function handleJobUpdate(job) {
    state.job = job;

    if (job.status === "queued" || job.status === "processing") {
      const mappedPct = Math.max(25, Math.min(98, 25 + Math.round((job.progress || 0) * 0.73)));
      setProgress(mappedPct, job.stage || "Analyzing episode...");
      stopPolling();
      state.pollTimer = window.setTimeout(() => pollJobStatus(job.id), POLL_INTERVAL_MS);
      return;
    }

    if (job.status === "failed") {
      stopPolling();
      els.dropzone.hidden = false;
      els.progressPanel.hidden = true;
      showError(job.error || "Episode review failed.");
      return;
    }

    if (job.status === "completed") {
      stopPolling();
      setProgress(100, "Review complete");
      openInspector(job);
    }
  }

  function getEffectiveDuration() {
    const mediaDur = els.video.duration;
    if (Number.isFinite(mediaDur) && mediaDur > 0) {
      return mediaDur;
    }
    if (Number.isFinite(state.durationSec) && state.durationSec > 0) {
      return state.durationSec;
    }
    const maxIssueTs = state.issues.reduce(
      (acc, item) => Math.max(acc, Number(item.timestamp_sec) || 0),
      0
    );
    return Math.max(60, maxIssueTs + 5);
  }

  function openInspector(job) {
    state.reviewId = job.id;
    state.job = job;
    state.lastCompletedJob = job;
    setReviewUrlParam(job.id);
    state.issues = Array.isArray(job.issues) ? job.issues : [];
    state.durationSec = Number(job.duration_sec) || 0;
    state.selectedIssueId = null;
    state.severityFilter = "all";
    state.categoryFilter = "all";

    const standardCategories = Array.isArray(job.categories) && job.categories.length > 0
      ? job.categories
      : ["Character consistency", "Continuity", "Visual defects", "Audio", "Story"];
    const categorySet = new Set(standardCategories);
    for (const issue of state.issues) {
      if (issue.category) categorySet.add(issue.category);
    }
    state.categories = Array.from(categorySet);

    els.uploadSection.hidden = true;
    els.inspectorWorkspace.hidden = false;
    els.newUploadBtn.hidden = false;
    if (els.backToReviewBtn) {
      els.backToReviewBtn.hidden = true;
    }

    const engineBadge = job.engine ? ` · ${job.engine}` : "";
    els.episodeMetaPill.textContent = `${job.filename}${engineBadge}`;
    els.episodeMetaPill.hidden = false;

    const summary = job.summary || {};
    els.countTotal.textContent = String(summary.total ?? state.issues.length);
    els.countCritical.textContent = String(
      summary.critical ?? state.issues.filter((i) => i.severity === "critical").length
    );
    els.countMinor.textContent = String(
      summary.minor ?? state.issues.filter((i) => i.severity === "minor").length
    );

    els.video.src = job.video_url || `/api/reviews/${encodeURIComponent(job.id)}/video`;
    els.video.load();

    els.currentTimecode.textContent = "0:00.0";
    els.totalDuration.textContent = formatTimecode(getEffectiveDuration());
    els.activeIssueIndicator.textContent = "Click any note or pin to seek";

    renderSeverityFilters();
    renderCategoryFilters();
    renderIssuesAndMarkers();
  }

  function getFilteredIssues() {
    return state.issues.filter((issue) => {
      if (state.severityFilter !== "all" && issue.severity !== state.severityFilter) {
        return false;
      }
      if (state.categoryFilter !== "all" && issue.category !== state.categoryFilter) {
        return false;
      }
      return true;
    });
  }

  function renderSeverityFilters() {
    const buttons = els.severityFilters.querySelectorAll("[data-severity]");
    buttons.forEach((btn) => {
      const value = btn.getAttribute("data-severity");
      btn.classList.toggle("is-active", value === state.severityFilter);
    });
  }

  function renderCategoryFilters() {
    els.categoryFilters.innerHTML = "";

    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = `filter-pill${state.categoryFilter === "all" ? " is-active" : ""}`;
    allBtn.dataset.category = "all";
    allBtn.textContent = "All";
    allBtn.addEventListener("click", () => {
      state.categoryFilter = "all";
      renderCategoryFilters();
      renderIssuesAndMarkers();
    });
    els.categoryFilters.appendChild(allBtn);

    for (const cat of state.categories) {
      const count = state.issues.filter((i) => i.category === cat).length;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `filter-pill${state.categoryFilter === cat ? " is-active" : ""}`;
      btn.dataset.category = cat;
      btn.textContent = count > 0 ? `${cat} (${count})` : cat;
      btn.addEventListener("click", () => {
        state.categoryFilter = cat;
        renderCategoryFilters();
        renderIssuesAndMarkers();
      });
      els.categoryFilters.appendChild(btn);
    }
  }

  function renderIssuesAndMarkers() {
    const filtered = getFilteredIssues();
    renderIssueList(filtered);
    renderTimelineMarkers(filtered);
  }

  function renderIssueList(filteredIssues) {
    els.issueList.innerHTML = "";

    if (filteredIssues.length === 0) {
      els.issueList.hidden = true;
      els.issuesEmptyState.hidden = false;
      if (state.issues.length === 0) {
        els.issuesEmptyText.textContent = "No issues detected in this episode cut.";
        els.resetFiltersBtn.hidden = true;
      } else {
        els.issuesEmptyText.textContent = "No issues match the selected category/severity filters.";
        els.resetFiltersBtn.hidden = false;
      }
      return;
    }

    els.issueList.hidden = false;
    els.issuesEmptyState.hidden = true;

    for (const issue of filteredIssues) {
      const card = document.createElement("article");
      card.className = `issue-card${issue.id === state.selectedIssueId ? " is-selected" : ""}`;
      card.setAttribute("role", "listitem");
      card.tabIndex = 0;
      card.dataset.issueId = issue.id;
      card.dataset.timestamp = String(issue.timestamp_sec);
      card.dataset.category = issue.category;
      card.dataset.severity = issue.severity;

      const meta = document.createElement("div");
      meta.className = "issue-meta";

      const timecodeEl = document.createElement("span");
      timecodeEl.className = "issue-timecode";
      timecodeEl.textContent = issue.timecode;

      const categoryEl = document.createElement("span");
      categoryEl.className = "issue-category";
      categoryEl.textContent = issue.category;

      const severityEl = document.createElement("span");
      severityEl.className = `issue-severity severity-${issue.severity}`;
      severityEl.textContent = issue.severity;

      meta.append(timecodeEl, categoryEl, severityEl);

      const descEl = document.createElement("p");
      descEl.className = "issue-description";
      descEl.textContent = issue.description;

      card.append(meta, descEl);

      const activate = () => selectAndSeekIssue(issue, { scrollCard: false });
      card.addEventListener("click", activate);
      card.addEventListener("keydown", (evt) => {
        if (evt.key === "Enter" || evt.key === " ") {
          evt.preventDefault();
          activate();
        }
      });

      els.issueList.appendChild(card);
    }
  }

  function renderTimelineMarkers(filteredIssues) {
    els.timelineMarkers.innerHTML = "";
    const duration = getEffectiveDuration();
    if (duration <= 0) return;

    for (const issue of filteredIssues) {
      const ts = Math.max(0, Math.min(duration, Number(issue.timestamp_sec) || 0));
      const pct = (ts / duration) * 100;

      const pin = document.createElement("button");
      pin.type = "button";
      pin.className = `timeline-marker${issue.id === state.selectedIssueId ? " is-selected" : ""}`;
      pin.dataset.issueId = issue.id;
      pin.dataset.severity = issue.severity;
      pin.dataset.timestamp = String(issue.timestamp_sec);
      pin.style.left = `${pct.toFixed(3)}%`;
      pin.title = `${issue.timecode} [${issue.severity.toUpperCase()}] ${issue.category}: ${issue.description}`;
      pin.setAttribute(
        "aria-label",
        `Jump to ${issue.timecode} ${issue.category} (${issue.severity})`
      );

      pin.addEventListener("click", (evt) => {
        evt.stopPropagation();
        selectAndSeekIssue(issue, { scrollCard: true });
      });

      els.timelineMarkers.appendChild(pin);
    }
  }

  function seekAndPauseVideo(targetSeconds) {
    const clampedTarget = Math.max(0, Number(targetSeconds) || 0);
    els.video.pause();

    if (els.video.readyState >= 1) {
      const maxDur = Number.isFinite(els.video.duration) && els.video.duration > 0
        ? els.video.duration
        : clampedTarget;
      els.video.currentTime = Math.min(clampedTarget, maxDur);
      state.pendingSeekSec = null;
    } else {
      state.pendingSeekSec = clampedTarget;
    }

    updateTimelinePlayhead(clampedTarget);
  }

  function selectAndSeekIssue(issue, { scrollCard = false } = {}) {
    state.selectedIssueId = issue.id;
    seekAndPauseVideo(issue.timestamp_sec);

    els.activeIssueIndicator.textContent = `Pinned at ${issue.timecode} · ${issue.category}`;

    const cards = els.issueList.querySelectorAll(".issue-card");
    cards.forEach((card) => {
      const isMatch = card.dataset.issueId === issue.id;
      card.classList.toggle("is-selected", isMatch);
      if (isMatch && scrollCard) {
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });

    const markers = els.timelineMarkers.querySelectorAll(".timeline-marker");
    markers.forEach((marker) => {
      marker.classList.toggle("is-selected", marker.dataset.issueId === issue.id);
    });
  }

  function updateTimelinePlayhead(overrideTimeSec) {
    const duration = getEffectiveDuration();
    const current = overrideTimeSec !== undefined ? overrideTimeSec : (els.video.currentTime || 0);
    els.currentTimecode.textContent = formatTimecode(current);
    els.totalDuration.textContent = formatTimecode(duration);

    const pct = duration > 0 ? Math.max(0, Math.min(100, (current / duration) * 100)) : 0;
    els.timelineProgress.style.width = `${pct.toFixed(3)}%`;
    els.timelinePlayhead.style.left = `${pct.toFixed(3)}%`;
    els.timelineTrack.setAttribute("aria-valuenow", String(Math.round(pct)));
  }

  function bindEvents() {
    // Dropzone click & keyboard
    els.dropzone.addEventListener("click", () => els.fileInput.click());
    els.dropzone.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter" || evt.key === " ") {
        evt.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      if (file) uploadVideoFile(file);
    });

    // Drag and drop events
    ["dragenter", "dragover"].forEach((eventName) => {
      els.dropzone.addEventListener(eventName, (evt) => {
        evt.preventDefault();
        evt.stopPropagation();
        els.dropzone.classList.add("is-dragover");
      });
    });

    ["dragleave", "dragend", "drop"].forEach((eventName) => {
      els.dropzone.addEventListener(eventName, (evt) => {
        evt.preventDefault();
        evt.stopPropagation();
        els.dropzone.classList.remove("is-dragover");
      });
    });

    els.dropzone.addEventListener("drop", (evt) => {
      const files = evt.dataTransfer && evt.dataTransfer.files;
      if (files && files.length > 0) {
        uploadVideoFile(files[0]);
      }
    });

    els.dismissErrorBtn.addEventListener("click", hideError);
    els.newUploadBtn.addEventListener("click", resetToUploadView);
    if (els.backToReviewBtn) {
      els.backToReviewBtn.addEventListener("click", () => {
        if (state.lastCompletedJob) {
          openInspector(state.lastCompletedJob);
        }
      });
    }

    // Severity filter buttons
    els.severityFilters.addEventListener("click", (evt) => {
      const target = evt.target.closest("[data-severity]");
      if (!target) return;
      state.severityFilter = target.getAttribute("data-severity") || "all";
      renderSeverityFilters();
      renderIssuesAndMarkers();
    });

    els.resetFiltersBtn.addEventListener("click", () => {
      state.severityFilter = "all";
      state.categoryFilter = "all";
      renderSeverityFilters();
      renderCategoryFilters();
      renderIssuesAndMarkers();
    });

    // Video lifecycle & playback sync
    els.video.addEventListener("loadedmetadata", () => {
      if (Number.isFinite(els.video.duration) && els.video.duration > 0) {
        state.durationSec = els.video.duration;
      }
      renderTimelineMarkers(getFilteredIssues());
      if (state.pendingSeekSec !== null) {
        const target = Math.min(state.pendingSeekSec, getEffectiveDuration());
        state.pendingSeekSec = null;
        els.video.pause();
        els.video.currentTime = target;
        updateTimelinePlayhead(target);
      } else {
        updateTimelinePlayhead();
      }
    });

    els.video.addEventListener("timeupdate", () => updateTimelinePlayhead());
    els.video.addEventListener("play", () => {
      els.playPauseBtn.textContent = "Pause";
    });
    els.video.addEventListener("pause", () => {
      els.playPauseBtn.textContent = "Play";
    });

    els.playPauseBtn.addEventListener("click", () => {
      if (els.video.paused) {
        els.video.play().catch(() => {});
      } else {
        els.video.pause();
      }
    });

    // Clicking timeline track seeks video directly
    els.timelineTrack.addEventListener("click", (evt) => {
      if (evt.target.closest(".timeline-marker")) return;
      const rect = els.timelineTrack.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
      const targetSec = ratio * getEffectiveDuration();
      els.video.currentTime = targetSec;
      updateTimelinePlayhead(targetSec);
    });
  }

  bindEvents();
  const initialReviewId = new URLSearchParams(window.location.search).get("review");
  if (initialReviewId) {
    loadReviewById(initialReviewId);
  }
  refreshRecentReviews();
})();
