(function () {
  "use strict";

  var COMPETITIONS = [
    { key: "premier-league", name: "Premier League", aliases: ["premier league", "english premier league"], mark: "P" },
    { key: "la-liga", name: "La Liga", aliases: ["la liga", "laliga", "primera division"], mark: "L" },
    { key: "serie-a", name: "Serie A", aliases: ["serie a", "italian serie a"], mark: "S" },
    { key: "bundesliga", name: "Bundesliga", aliases: ["bundesliga", "german bundesliga"], mark: "B" },
    { key: "ligue-1", name: "Ligue 1", aliases: ["ligue 1", "ligue one"], mark: "1" },
    { key: "champions-league", name: "Champions League", aliases: ["champions league", "uefa champions league"], mark: "C" }
  ];
  var state = {
    fixtures: [],
    filter: "all",
    mode: "preview",
    checkedAt: null,
    sourceSyncAt: null,
    error: null,
    selectedId: null,
    selectionToken: 0,
    detail: null,
    apiBaseUrl: ""
  };

  var byId = function (id) { return document.getElementById(id); };
  var fixtureList = byId("fixture-list");
  var emptyState = byId("empty-state");

  function normalize(value) {
    return String(value || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  }

  function competitionFor(item) {
    var competition = item && item.competition;
    var name = typeof competition === "string" ? competition : (competition && competition.canonical_name);
    var normalized = normalize(name);
    return COMPETITIONS.find(function (entry) {
      return entry.aliases.some(function (alias) { return normalized === normalize(alias); });
    }) || null;
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (char) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[char];
    });
  }

  function apiUrl(path) {
    return state.apiBaseUrl.replace(/\/+$/, "") + path;
  }

  function formatDate(value, options) {
    var date = new Date(value);
    if (Number.isNaN(date.getTime())) return "—";
    return new Intl.DateTimeFormat(undefined, options).format(date);
  }

  function formatClock(value) {
    return formatDate(value, { hour: "2-digit", minute: "2-digit" });
  }

  function formatChecked(value) {
    if (!value) return "Not yet";
    return formatDate(value, { hour: "2-digit", minute: "2-digit" });
  }

  function dateAtOffset(days) {
    var date = new Date();
    date.setUTCDate(date.getUTCDate() + days);
    return date.toISOString();
  }

  function getTeam(item, side) {
    var team = item && item[side];
    if (typeof team === "string") return { name: team, team_id: null };
    return team || { name: "Unknown team", team_id: null };
  }

  function statusLabel(status) {
    var value = String(status || "scheduled").toLowerCase();
    var labels = { scheduled: "Upcoming", live: "Live", finished: "Full time", postponed: "Postponed", cancelled: "Cancelled", abandoned: "Abandoned" };
    return labels[value] || value.replace(/_/g, " ");
  }

  function statusClass(status) {
    var value = String(status || "").toLowerCase();
    if (value === "live") return " status-live";
    if (value === "postponed" || value === "cancelled" || value === "abandoned") return " status-postponed";
    return "";
  }

  function currentCompetitionName(item) {
    var comp = item && item.competition;
    if (typeof comp === "string") return comp;
    return (comp && comp.canonical_name) || "Competition not listed";
  }

  function filteredFixtures() {
    return state.fixtures.filter(function (fixture) {
      if (state.filter === "all") return true;
      var comp = competitionFor(fixture);
      return Boolean(comp && comp.key === state.filter);
    });
  }

  function setConnection(label, mode) {
    byId("connection-label").textContent = label;
    var pill = byId("connection-pill");
    pill.classList.toggle("is-online", mode === "online");
    pill.classList.toggle("is-error", mode === "error");
  }

  function setNotice(kind, title, copy) {
    var notice = byId("notice");
    notice.className = "notice notice-" + kind;
    byId("notice-title").textContent = title;
    byId("notice-copy").textContent = copy;
  }

  async function getJson(url, timeoutMs) {
    var controller = new AbortController();
    var timer = window.setTimeout(function () { controller.abort(); }, timeoutMs || 12000);
    try {
      var response = await fetch(url, { method: "GET", headers: { Accept: "application/json" }, signal: controller.signal });
      var payload = null;
      try { payload = await response.json(); } catch (_error) { payload = null; }
      if (!response.ok) {
        var detail = payload && payload.detail;
        var message = typeof detail === "string" ? detail : (response.status + " " + response.statusText);
        var error = new Error(message);
        error.status = response.status;
        throw error;
      }
      return payload;
    } finally {
      window.clearTimeout(timer);
    }
  }

  function renderCoverage() {
    var counts = COMPETITIONS.map(function (competition) {
      var count = state.fixtures.filter(function (fixture) {
        var found = competitionFor(fixture);
        return found && found.key === competition.key;
      }).length;
      return { competition: competition, count: count };
    });
    var represented = counts.filter(function (entry) { return entry.count > 0; }).length;
    byId("metric-comps").innerHTML = (state.mode === "ready" ? escapeHtml(String(represented)) : "—") + "<small>/ 6</small>";
    byId("coverage-list").innerHTML = counts.map(function (entry) {
      var competition = entry.competition;
      var coverageLabel = state.mode === "ready"
        ? (entry.count ? escapeHtml(String(entry.count)) + " fixtures" : "No fixtures")
        : (state.mode === "error" ? "Unavailable" : "Not checked");
      return '<div class="coverage-row"><span class="comp-emblem" aria-hidden="true">' + escapeHtml(competition.mark) + '</span>' +
        '<span class="coverage-name">' + escapeHtml(competition.name) + '</span>' +
        '<span class="coverage-count' + (state.mode === "ready" && entry.count ? " has-data" : "") + '">' +
        coverageLabel + "</span></div>";
    }).join("");
  }

  function renderMetrics() {
    var fixtures = state.fixtures;
    var upcoming = fixtures.filter(function (fixture) {
      return new Date(fixture.kickoff_at).getTime() >= Date.now() && String(fixture.status || "").toLowerCase() === "scheduled";
    }).length;
    byId("metric-fixtures").textContent = state.mode === "preview" ? "—" : String(fixtures.length);
    byId("metric-fixtures-caption").textContent = state.mode === "preview" ? "Waiting for data" : (upcoming + " upcoming");
    byId("metric-window").textContent = "Past 14 days · Next 120 days";
    var latest = fixtures.reduce(function (max, fixture) {
      var time = new Date(fixture.kickoff_at).getTime();
      return Number.isNaN(time) ? max : Math.max(max, time);
    }, 0);
    if (latest) {
      byId("metric-latest").textContent = formatDate(latest, { month: "short", day: "numeric" });
      byId("metric-latest-caption").textContent = formatClock(latest) + " local time";
    } else {
      byId("metric-latest").textContent = "—";
      byId("metric-latest-caption").textContent = "No fixture dates yet";
    }
    byId("last-checked").textContent = formatChecked(state.checkedAt);
    byId("dataset-freshness").textContent = state.sourceSyncAt
      ? "Source sync " + formatDate(state.sourceSyncAt, { dateStyle: "medium", timeStyle: "short" })
      : (state.mode === "ready" ? "Source sync time unavailable" : "Not reported by the API");
    renderCoverage();
  }

  function providerLabel(source) {
    return source === "api_football" ? "API-Football" : (source === "espn" ? "ESPN" : "");
  }

  function renderFixtures() {
    var items = filteredFixtures().slice().sort(function (a, b) {
      return new Date(a.kickoff_at).getTime() - new Date(b.kickoff_at).getTime();
    });
    byId("fixture-count").textContent = String(items.length);
    fixtureList.hidden = items.length === 0;
    emptyState.hidden = items.length > 0;
    byId("list-note").hidden = items.length === 0 || state.mode !== "ready";

    if (!items.length) {
      if (state.filter !== "all" && state.mode === "ready") {
        byId("empty-title").textContent = "No fixtures for this competition.";
        byId("empty-copy").textContent = "The public API returned no fixtures for this competition in the selected date window. Try another filter or widen the window after the feed is populated.";
      } else if (state.mode === "ready") {
        byId("empty-title").textContent = "No fixtures in this window yet.";
        byId("empty-copy").textContent = "The backend is connected, but the fixture response is empty. The window covers the past 14 days and next 120 days. No sample results or forecasts are shown as real data.";
      } else if (state.mode === "error") {
        byId("empty-title").textContent = "Fixtures are not available yet.";
        byId("empty-copy").textContent = "The dashboard could not read fixture data. Check the backend URL, CORS allowlist and database setup, then refresh. No sample results or forecasts are shown as real data.";
      } else if (state.mode === "loading") {
        byId("empty-title").textContent = "Opening the matchday…";
        byId("empty-copy").textContent = "Checking the public DFIS API and retrieving the fixture window.";
      } else {
        byId("empty-title").textContent = "Your matchday starts here.";
        byId("empty-copy").textContent = "Fixtures will appear as soon as the DFIS backend is connected. The preview below is a layout guide only; it contains no match or prediction data.";
      }
      return;
    }

    fixtureList.innerHTML = items.map(function (fixture) {
      var competition = competitionFor(fixture);
      var home = getTeam(fixture, "home");
      var away = getTeam(fixture, "away");
      var date = new Date(fixture.kickoff_at);
      var score = fixture.home_score != null && fixture.away_score != null;
      var isSelected = String(fixture.match_id) === String(state.selectedId);
      var source = providerLabel(fixture.source);
      return '<button class="fixture-card' + (isSelected ? " is-selected" : "") + '" type="button" data-match-id="' + escapeHtml(fixture.match_id) + '" aria-pressed="' + (isSelected ? "true" : "false") + '">' +
        '<span class="fixture-date"><b>' + (Number.isNaN(date.getTime()) ? "—" : escapeHtml(formatDate(date, { day: "2-digit" }))) + '</b><span>' + (Number.isNaN(date.getTime()) ? "TBD" : escapeHtml(formatDate(date, { weekday: "short", month: "short" }))) + '</span></span>' +
        '<span class="fixture-main"><span class="fixture-comp"><i class="competition-mark" aria-hidden="true"></i>' + escapeHtml(currentCompetitionName(fixture)) + " · " + escapeHtml(fixture.competition && fixture.competition.season || "") + (source ? " · " + escapeHtml(source) : "") + '</span>' +
        '<span class="fixture-teams"><span class="team-name">' + escapeHtml(home.canonical_name || home.name) + '</span><span aria-hidden="true">—</span><span class="team-name">' + escapeHtml(away.canonical_name || away.name) + '</span></span></span>' +
        '<span class="score-or-time">' + (score ? '<b class="fixture-score">' + escapeHtml(fixture.home_score) + ' : ' + escapeHtml(fixture.away_score) + '</b>' : '<b class="fixture-time">' + (Number.isNaN(date.getTime()) ? "TBC" : escapeHtml(formatClock(date))) + '</b>') +
        '<span class="status-badge' + statusClass(fixture.status) + '">' + escapeHtml(statusLabel(fixture.status)) + '</span></span></button>';
    }).join("");
  }

  function getPredictionProbabilities(prediction) {
    var home = Number(prediction.prob_home);
    var draw = Number(prediction.prob_draw);
    var away = Number(prediction.prob_away);
    if (![home, draw, away].every(Number.isFinite)) return null;
    return [home, draw, away];
  }

  function predictionMarkup(prediction) {
    if (!prediction) {
      return '<div class="no-forecast"><strong>No forecast published</strong>DFIS has not stored a prediction for this match yet. Forecasts are never generated in the browser.</div>';
    }
    var probabilities = getPredictionProbabilities(prediction);
    var markup = '<div class="detail-block"><div class="detail-block-title">1X2 probabilities<span>' + escapeHtml(prediction.model_version || "Model version unavailable") + '</span></div>';
    if (probabilities) {
      var labels = ["Home win", "Draw", "Away win"];
      markup += '<div class="probability-list">' + probabilities.map(function (probability, index) {
        var pct = Math.max(0, Math.min(100, probability * 100));
        return '<div class="probability-row"><span>' + labels[index] + '</span><span class="probability-bar"><i style="width:' + pct.toFixed(1) + '%"></i></span><b>' + pct.toFixed(1) + '%</b></div>';
      }).join("") + '</div>';
    } else {
      markup += '<div class="no-forecast">Probability fields are not present in this snapshot.</div>';
    }
    if (prediction.lambda_home != null || prediction.lambda_away != null) {
      markup += '<div class="forecast-footnote">Expected goals: home ' + escapeHtml(formatNumber(prediction.lambda_home)) + ' · away ' + escapeHtml(formatNumber(prediction.lambda_away)) + '</div>';
    }
    if (prediction.created_at) {
      markup += '<div class="forecast-footnote">Snapshot saved ' + escapeHtml(formatDate(prediction.created_at, { dateStyle: "medium", timeStyle: "short" })) + '</div>';
    }
    markup += '</div>' + renderMatrix(prediction.score_matrix);
    return markup;
  }

  function insightMarkup(result) {
    if (!result || result.error) {
      var detail = result && result.error && result.error.status === 503
        ? "AI commentary is waiting for the backend Gemini key."
        : "AI commentary is not available for this prediction yet.";
      return '<div class="detail-block"><div class="detail-block-title">AI match insight<span>Gemini</span></div><div class="no-forecast">' + escapeHtml(detail) + '</div></div>';
    }
    if (result.status !== "ready" || !result.insight) {
      return '<div class="detail-block"><div class="detail-block-title">AI match insight<span>Gemini</span></div><div class="no-forecast">Commentary is being prepared. Refresh shortly.</div></div>';
    }
    return '<div class="detail-block"><div class="detail-block-title">AI match insight<span>' + escapeHtml(result.model || "Gemini") + '</span></div><div class="ai-insight-copy">' + escapeHtml(result.insight) + '</div><div class="forecast-footnote">AI commentary explains stored DFIS numbers; it does not change the probabilities.</div></div>';
  }

  function matrixRows(value) {
    if (Array.isArray(value) && value.every(Array.isArray)) return value;
    if (value && Array.isArray(value.rows) && value.rows.every(Array.isArray)) return value.rows;
    return null;
  }

  function renderMatrix(value) {
    var rows = matrixRows(value);
    if (!rows || !rows.length) return "";
    rows = rows.slice(0, 5).map(function (row) { return row.slice(0, 5); });
    var max = rows.reduce(function (m, row) { return Math.max(m, ...row.map(Number)); }, 0) || 1;
    var html = '<div class="detail-block"><div class="detail-block-title">Score probability matrix<span>Home × away goals</span></div><div class="matrix-wrap"><table class="score-matrix"><thead><tr><th>H/A</th>';
    for (var col = 0; col < rows[0].length; col += 1) html += "<th>" + col + "</th>";
    html += "</tr></thead><tbody>";
    rows.forEach(function (row, rowIndex) {
      html += "<tr><th>" + rowIndex + "</th>";
      row.forEach(function (cell) {
        var valueNumber = Number(cell);
        var opacity = Number.isFinite(valueNumber) ? Math.min(.82, Math.max(.08, valueNumber / max)) : .08;
        html += '<td style="background:rgba(111,155,119,' + opacity.toFixed(2) + ')">' + (Number.isFinite(valueNumber) ? (valueNumber * 100).toFixed(1) + "%" : "—") + "</td>";
      });
      html += "</tr>";
    });
    return html + "</tbody></table></div></div>";
  }

  function strengthMarkup(fixture, strengths) {
    var home = getTeam(fixture, "home");
    var away = getTeam(fixture, "away");
    var teams = [home, away];
    var valid = strengths.filter(Boolean);
    if (!valid.length) {
      return '<div class="detail-block"><div class="detail-block-title">Team strength<span>Stored team states</span></div><div class="no-forecast">No team strength state is available for this fixture yet.</div></div>';
    }
    var markup = '<div class="detail-block"><div class="detail-block-title">Team strength<span>Stored team states</span></div><div class="strength-grid">';
    teams.forEach(function (team, index) {
      var strength = strengths[index];
      if (!team.team_id || !strength) return;
      markup += '<div class="strength-card"><strong>' + escapeHtml(team.canonical_name || team.name) + '</strong><div class="strength-pair"><span>Attack <b>' + escapeHtml(formatNumber(strength.attack_rating)) + '</b></span><span>Defence <b>' + escapeHtml(formatNumber(strength.defense_rating)) + '</b></span></div>' +
        (strength.matches_observed != null ? '<div class="forecast-footnote">' + escapeHtml(strength.matches_observed) + ' matches observed</div>' : "") + '</div>';
    });
    return markup + '</div></div>';
  }

  function formatNumber(value) {
    var number = Number(value);
    return value == null || value === "" || !Number.isFinite(number) ? "—" : number.toFixed(2);
  }

  function renderDetailLoading(fixture) {
    var home = getTeam(fixture, "home");
    var away = getTeam(fixture, "away");
    byId("detail-placeholder").hidden = true;
    var panel = byId("detail-content");
    panel.hidden = false;
    panel.innerHTML = '<div class="detail-selected-heading">' + escapeHtml(home.canonical_name || home.name) + '<br><span style="color:#bd8f42;font-style:italic">v</span> ' + escapeHtml(away.canonical_name || away.name) + '</div>' +
      '<div class="detail-comp">' + escapeHtml(currentCompetitionName(fixture)) + '</div>' +
      '<div class="detail-kickoff">' + escapeHtml(formatDate(fixture.kickoff_at, { dateStyle: "full", timeStyle: "short" })) + '</div>' +
      '<div class="detail-loading"><i class="loading-spin" aria-hidden="true"></i> Checking published match data…</div>';
  }

  function findSelectedFixture() {
    return state.fixtures.find(function (fixture) { return String(fixture.match_id) === String(state.selectedId); });
  }

  async function loadDetail(fixture) {
    var token = ++state.selectionToken;
    if (!fixture) return;
    state.detail = null;
    renderDetailLoading(fixture);
    var home = getTeam(fixture, "home");
    var away = getTeam(fixture, "away");
    var base = apiUrl("/api");
    var predictionPromise = getJson(base + "/matches/" + encodeURIComponent(fixture.match_id) + "/prediction")
      .then(function (value) { return { value: value, missing: false }; })
      .catch(function (error) { return { value: null, missing: error.status === 404, error: error.status === 404 ? null : error }; });
    var insightPromise = predictionPromise.then(function (result) {
      if (!result.value) return null;
      return getJson(base + "/matches/" + encodeURIComponent(fixture.match_id) + "/insight", 30000)
        .then(function (value) { return value; })
        .catch(function (error) { return { error: error }; });
    });
    var strengthPromises = [home, away].map(function (team) {
      if (!team.team_id) return Promise.resolve(null);
      return getJson(base + "/teams/" + encodeURIComponent(team.team_id) + "/strength")
        .catch(function () { return null; });
    });
    var results = await Promise.all([predictionPromise, Promise.all(strengthPromises), insightPromise]);
    if (token !== state.selectionToken || String(state.selectedId) !== String(fixture.match_id)) return;
    var predictionResult = results[0];
    var strengths = results[1];
    var prediction = predictionResult.value;
    var panel = byId("detail-content");
    panel.innerHTML = '<div class="detail-selected-heading">' + escapeHtml(home.canonical_name || home.name) + '<br><span style="color:#bd8f42;font-style:italic">v</span> ' + escapeHtml(away.canonical_name || away.name) + '</div>' +
      '<div class="detail-comp">' + escapeHtml(currentCompetitionName(fixture)) + '</div>' +
      '<div class="detail-kickoff">' + escapeHtml(formatDate(fixture.kickoff_at, { dateStyle: "full", timeStyle: "short" })) + '</div>' +
      (predictionResult.error
        ? '<div class="no-forecast"><strong>Forecast unavailable</strong>The prediction endpoint could not be read. Try again after checking the backend.</div>'
        : predictionMarkup(prediction)) + (prediction ? insightMarkup(results[2]) : "") + strengthMarkup(fixture, strengths) +
      '<div class="forecast-footnote">Values are read from the public DFIS API. Missing records mean the backend has not published that output.</div>';
    byId("model-state-label").textContent = prediction ? "Snapshot available for selected match" : (predictionResult.error ? "Forecast endpoint unavailable" : "No snapshot for selected match");
    state.detail = { prediction: prediction, strengths: strengths };
  }

  function showEmptyDetail() {
    byId("detail-placeholder").hidden = false;
    byId("detail-content").hidden = true;
  }

  async function refreshDashboard() {
    if (state.mode === "loading") return;
    if (!state.apiBaseUrl) {
      state.mode = "preview";
      state.error = null;
      setConnection("Preview mode", "");
      setNotice("info", "Preview mode", "Set the public DFIS API URL in frontend/config.js to load fixtures and coverage. No secret belongs in this file.");
      renderMetrics();
      renderFixtures();
      showEmptyDetail();
      return;
    }
    state.mode = "loading";
    state.error = null;
    setConnection("Connecting", "");
    setNotice("warning", "Connecting to DFIS", "Checking the public backend and fixture feed…");
    byId("refresh-button").disabled = true;
    byId("refresh-inline").disabled = true;
    renderMetrics();
    renderFixtures();

    var url = apiUrl("/api/fixtures") + "?from_date=" + encodeURIComponent(dateAtOffset(-14)) + "&to_date=" + encodeURIComponent(dateAtOffset(120)) + "&limit=200";
    var results = await Promise.allSettled([getJson(apiUrl("/health")), getJson(url)]);
    state.checkedAt = new Date().toISOString();
    var health = results[0];
    var fixtures = results[1];
    if (health.status === "fulfilled") setConnection("API online", "online");
    else setConnection("API unavailable", "error");

    if (fixtures.status === "fulfilled" && fixtures.value && Array.isArray(fixtures.value.items)) {
      state.fixtures = fixtures.value.items;
      state.sourceSyncAt = fixtures.value.last_source_sync_at || null;
      state.mode = "ready";
      state.error = null;
      setNotice("success", "Public fixture feed connected", state.sourceSyncAt
        ? "Stored from API-Football and ESPN sources. Latest source sync: " + formatDate(state.sourceSyncAt, { dateStyle: "medium", timeStyle: "short" })
        : "The API is connected. Source update time will appear after the first scheduled import.");
    } else {
      state.fixtures = [];
      state.sourceSyncAt = null;
      state.mode = "error";
      state.error = fixtures.status === "rejected" ? fixtures.reason : new Error("The fixture endpoint returned an unexpected response.");
      var message = state.error && state.error.message || "The fixture feed is not ready.";
      var title = state.error.status === 503 ? "Backend is online; data store is not ready" : (health.status === "rejected" ? "The backend could not be reached" : "Fixture feed unavailable");
      setNotice("error", title, message + " Check the backend URL and CORS settings, then try again.");
    }
    byId("refresh-button").disabled = false;
    byId("refresh-inline").disabled = false;
    renderMetrics();
    renderFixtures();
    if (state.selectedId) {
      var selected = findSelectedFixture();
      if (selected) loadDetail(selected);
      else { state.selectedId = null; showEmptyDetail(); byId("model-state-label").textContent = "Forecasts not published"; }
    } else {
      byId("model-state-label").textContent = "Forecasts not published";
    }
  }

  function onFilterClick(event) {
    var button = event.target.closest("[data-filter]");
    if (!button) return;
    state.filter = button.getAttribute("data-filter");
    document.querySelectorAll(".filter-chip").forEach(function (chip) {
      var active = chip === button;
      chip.classList.toggle("is-active", active);
      chip.setAttribute("aria-pressed", active ? "true" : "false");
    });
    renderFixtures();
  }

  function onFixtureClick(event) {
    var card = event.target.closest("[data-match-id]");
    if (!card) return;
    state.selectedId = card.getAttribute("data-match-id");
    renderFixtures();
    loadDetail(findSelectedFixture());
    byId("match-detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function init() {
    var config = window.DFIS_CONFIG || {};
    state.apiBaseUrl = String(config.apiBaseUrl || "").trim();
    if (state.apiBaseUrl && !/^https?:\/\//i.test(state.apiBaseUrl)) {
      state.apiBaseUrl = "";
      state.mode = "error";
      setNotice("error", "Invalid public API URL", "Use the backend's public HTTPS base URL in frontend/config.js.");
    }
    byId("filters").addEventListener("click", onFilterClick);
    fixtureList.addEventListener("click", onFixtureClick);
    byId("refresh-button").addEventListener("click", refreshDashboard);
    byId("refresh-inline").addEventListener("click", refreshDashboard);
    renderMetrics();
    renderCoverage();
    refreshDashboard();
    window.setInterval(refreshDashboard, 60000);
  }

  document.addEventListener("DOMContentLoaded", init);
}());
