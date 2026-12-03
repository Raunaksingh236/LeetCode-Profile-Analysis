"""Starlette JSON REST API and interactive dashboard for LeetCode Profile Analysis ML models."""

from __future__ import annotations

import json

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from config.config import (
    CATALOG_SUMMARY_REPORT,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    PROBLEM_CATALOG_CLEANED_FILE,
    REGRESSOR_MODEL_FILE,
)
from src.prediction import ReadinessPredictor

_predictor: ReadinessPredictor | None = None


def _get_predictor() -> ReadinessPredictor:
    global _predictor
    if _predictor is None:
        _predictor = ReadinessPredictor(
            classifier_path=MODEL_FILE,
            regressor_path=REGRESSOR_MODEL_FILE,
            catalog_path=PROBLEM_CATALOG_CLEANED_FILE,
        )
    return _predictor


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LeetCode Profile Analysis — ML Model Dashboard</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #131c31;
      --subcard: #0b1324;
      --border: #26334d;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1220px; margin: 0 auto; }
    .topbar { display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
    h1 { margin: 0 0 4px; font-size: 1.8rem; }
    .subtitle { color: var(--muted); font-size: 0.92rem; }
    .model-pill { background: #16223b; border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; font-size: 0.8rem; color: var(--muted); }
    .model-pill strong { color: var(--accent); }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }
    .search-bar { display: flex; gap: 10px; flex-wrap: wrap; }
    .search-bar input {
      flex: 1; min-width: 260px; padding: 12px 14px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--subcard); color: var(--text); font-size: 1rem;
    }
    button { cursor: pointer; border: none; border-radius: 10px; padding: 11px 18px; font-weight: 600; transition: opacity 0.15s; }
    button:hover { opacity: 0.9; }
    .btn-live { background: var(--green); color: #052e16; font-size: 0.95rem; }
    .btn-primary { background: var(--accent); color: #082f49; font-size: 0.9rem; width: 100%; margin-top: 12px; }
    .btn-chip { background: #1e293b; color: var(--text); border: 1px solid var(--border); padding: 6px 11px; font-size: 0.8rem; border-radius: 999px; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; align-items: center; }
    .grid { display: grid; grid-template-columns: 350px 1fr; gap: 18px; align-items: start; }
    @media (max-width: 940px) { .grid { grid-template-columns: 1fr; } }
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 4px; }
    .form-grid input { width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--subcard); color: var(--text); }
    .profile-header { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; margin-bottom: 14px; }
    .avatar { width: 64px; height: 64px; border-radius: 50%; border: 2px solid var(--accent); object-fit: cover; background: var(--subcard); }
    .badge-pill { display: inline-block; padding: 5px 12px; border-radius: 999px; background: rgba(56,189,248,0.16); color: var(--accent); font-weight: 700; font-size: 0.85rem; }
    .score-cards { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
    .score-hero { background: var(--subcard); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
    .score-hero .num { font-size: 1.9rem; font-weight: 800; margin-top: 4px; color: var(--accent); }
    .stats-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(112px, 1fr)); gap: 10px; margin: 14px 0; }
    .stat-box { background: var(--subcard); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
    .stat-label { font-size: 0.74rem; color: var(--muted); }
    .stat-val { font-size: 1.15rem; font-weight: 700; margin-top: 2px; }
    .easy { color: #22c55e; } .medium { color: #f59e0b; } .hard { color: #ef4444; }
    .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }
    @media (max-width: 720px) { .two-col, .score-cards { grid-template-columns: 1fr; } }
    .subbox { background: var(--subcard); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .subbox h3 { margin: 0 0 10px; font-size: 0.94rem; color: var(--accent); }
    .bar-wrap { margin: 7px 0; }
    .bar-label { display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 3px; }
    .bar-bg { height: 7px; background: #1e293b; border-radius: 6px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--accent); }
    .badges-wrap { display: flex; flex-wrap: wrap; gap: 10px; }
    .ach-card { display: flex; align-items: center; gap: 8px; background: #162036; border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; font-size: 0.82rem; }
    .ach-card img { width: 28px; height: 28px; object-fit: contain; }
    .tag-wrap { display: flex; flex-wrap: wrap; gap: 6px; }
    .tag { background: #1e293b; border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 0.78rem; }
    .tag-weak { border-color: rgba(245,158,11,0.5); color: #fcd34d; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 0.76rem; }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .status-msg { margin-top: 10px; font-size: 0.88rem; color: var(--accent); }
    .error-msg { margin-top: 10px; font-size: 0.88rem; color: #f87171; }
    ul { padding-left: 18px; margin: 6px 0; }
    li { margin-bottom: 6px; font-size: 0.86rem; }
  </style>
</head>
<body>
  <div class="container">
    <div class="topbar">
      <div>
        <h1>LeetCode Profile Analysis — ML Dashboard</h1>
        <div class="subtitle">AI Placement Management System &bull; Dual Classifier + Regressor Models + Live LeetCode Fetcher</div>
      </div>
      <div class="model-pill" id="model-pill">Loading model metadata...</div>
    </div>

    <div class="card">
      <div class="search-bar">
        <input id="live_input" placeholder="Enter LeetCode username or profile URL (e.g. lee215 or https://leetcode.com/u/lee215/)" />
        <button class="btn-live" onclick="fetchAndAnalyze()">Fetch Live LeetCode Profile</button>
      </div>
      <div class="chips">
        <span style="font-size:0.8rem;color:var(--muted);">Try live profiles:</span>
        <button class="btn-chip" onclick="quickLive('lee215')">lee215</button>
        <button class="btn-chip" onclick="quickLive('neal_wu')">neal_wu</button>
        <button class="btn-chip" onclick="quickLive('StefanPochmann')">StefanPochmann</button>
      </div>
      <div id="status" class="status-msg"></div>
      <div id="err" class="error-msg"></div>
    </div>

    <div class="grid">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <strong style="font-size:0.95rem;">Candidate Metrics</strong>
          <span style="font-size:0.75rem;color:var(--muted);">Auto-filled on live fetch</span>
        </div>
        <div class="form-grid">
          <div><label>Username</label><input id="username" value="candidate_1" /></div>
          <div><label>Easy Solved</label><input id="easy_solved" type="number" value="110" /></div>
          <div><label>Medium Solved</label><input id="medium_solved" type="number" value="145" /></div>
          <div><label>Hard Solved</label><input id="hard_solved" type="number" value="28" /></div>
          <div><label>Acceptance Rate (%)</label><input id="acceptance_rate" type="number" step="0.1" value="58.5" /></div>
          <div><label>Contest Rating</label><input id="contest_rating" type="number" step="1" value="1685" /></div>
          <div><label>Contests Attended</label><input id="contests_attended" type="number" value="12" /></div>
          <div><label>Streak Days</label><input id="streak_days" type="number" value="42" /></div>
          <div><label>Active Days (1Y)</label><input id="active_days_last_year" type="number" value="175" /></div>
          <div><label>Core Topics (0-15)</label><input id="topics_covered" type="number" min="0" max="15" value="12" /></div>
        </div>
        <button class="btn-primary" onclick="predictManual()">Run ML Model on Metrics</button>
      </div>

      <div class="card" id="analysis-panel">
        <div style="color:var(--muted);">Loading initial prediction...</div>
      </div>
    </div>
  </div>

  <script>
    async function loadModelInfo() {
      try {
        const res = await fetch('/model/info');
        if (!res.ok) return;
        const m = await res.json();
        const clsM = m.classifier_test_metrics[m.selected_classifier];
        const regM = m.regressor_test_metrics[m.selected_regressor];
        document.getElementById('model-pill').innerHTML =
          `Classifier: <strong>${m.selected_classifier}</strong> (${(clsM.accuracy * 100).toFixed(1)}% acc) &bull; ` +
          `Regressor: <strong>${m.selected_regressor}</strong> (R² ${regM.r2_score}, RMSE ${regM.rmse})`;
      } catch (_) {}
    }

    function quickLive(u) {
      document.getElementById('live_input').value = u;
      fetchAndAnalyze();
    }

    function fillStatsForm(username, stats) {
      document.getElementById('username').value = username || 'candidate';
      const fields = ['easy_solved', 'medium_solved', 'hard_solved', 'acceptance_rate', 'contest_rating', 'contests_attended', 'streak_days', 'active_days_last_year', 'topics_covered'];
      fields.forEach(f => {
        if (stats && stats[f] !== undefined) document.getElementById(f).value = stats[f];
      });
    }

    function renderAnalysis(data) {
      const panel = document.getElementById('analysis-panel');
      const details = data.profile_details || {};
      const stats = data.profile_stats || {};

      const avatarHtml = details.avatar
        ? `<img class="avatar" src="${details.avatar}" alt="avatar" />`
        : '';
      const metaParts = [
        details.country,
        details.company,
        details.school,
        stats.ranking ? `Global Rank #${stats.ranking.toLocaleString()}` : '',
        details.reputation ? `Reputation ${details.reputation.toLocaleString()}` : ''
      ].filter(Boolean).join(' &bull; ');

      const profileLink = details.profile_url
        ? `<a href="${details.profile_url}" target="_blank">View on LeetCode &nearr;</a>`
        : '';

      const breakdownHtml = Object.entries(data.score_breakdown || {}).map(([k, v]) => `
        <div class="bar-wrap">
          <div class="bar-label"><span>${k.replaceAll('_', ' ')}</span><span>${Number(v).toFixed(1)}%</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, Number(v))}%"></div></div>
        </div>
      `).join('');

      const probsHtml = Object.entries(data.class_probabilities || {}).map(([k, v]) => `
        <div class="bar-wrap">
          <div class="bar-label"><span>${k}</span><span>${(Number(v) * 100).toFixed(1)}%</span></div>
          <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, Number(v) * 100)}%;background:#22c55e;"></div></div>
        </div>
      `).join('');

      const badgesHtml = (data.badges && data.badges.length)
        ? data.badges.map(b => `
            <div class="ach-card">
              ${b.icon ? `<img src="${b.icon}" alt="" />` : ''}
              <div>
                <div><strong>${b.name}</strong></div>
                <div style="font-size:0.72rem;color:var(--muted);">${b.creation_date || ''}</div>
              </div>
            </div>
          `).join('')
        : '<span style="color:var(--muted);font-size:0.84rem;">No public badges (manual input or none earned).</span>';

      const langsHtml = (data.languages && data.languages.length)
        ? data.languages.map(l => `<span class="tag">${l.language}: <strong>${l.problems_solved}</strong></span>`).join('')
        : '<span style="color:var(--muted);font-size:0.84rem;">N/A</span>';

      const topTopicsHtml = (data.topic_breakdown && data.topic_breakdown.length)
        ? data.topic_breakdown.slice(0, 12).map(t => `<span class="tag">${t.topic}: <strong>${t.problems_solved}</strong></span>`).join('')
        : '<span style="color:var(--muted);font-size:0.84rem;">N/A</span>';

      const weakTopicsHtml = (data.weak_topics && data.weak_topics.length)
        ? data.weak_topics.map(t => `<span class="tag tag-weak">${t}</span>`).join('')
        : '<span style="color:var(--muted);font-size:0.84rem;">Fetch a live profile to detect weak core topics.</span>';

      const recentRows = (data.recent_submissions && data.recent_submissions.length)
        ? data.recent_submissions.map(s => `
            <tr>
              <td><a href="${s.url}" target="_blank">${s.title}</a></td>
              <td>${s.difficulty || '-'}</td>
              <td>${s.lang || '-'}</td>
              <td style="color:var(--muted);">${s.submitted_at || ''}</td>
            </tr>
          `).join('')
        : '<tr><td colspan="4" style="color:var(--muted);">No recent accepted submissions available.</td></tr>';

      const recTips = (data.recommendations || []).map(t => `<li>${t}</li>`).join('');
      const recProblems = (data.recommended_problems || []).map(p => `
        <li><a href="${p.url}" target="_blank">#${p.question_id} ${p.title}</a> — <strong>${p.difficulty}</strong> (${p.acceptance_rate}% acc) [${(p.topic_tags || []).slice(0, 3).join(', ')}]</li>
      `).join('');

      panel.innerHTML = `
        <div class="profile-header">
          ${avatarHtml}
          <div style="flex:1;">
            <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
              <h2 style="margin:0;font-size:1.35rem;">${details.real_name || data.username}</h2>
              <span class="badge-pill">${data.predicted_readiness_level}</span>
            </div>
            <div style="color:var(--muted);font-size:0.84rem;margin-top:4px;">@${data.username} ${metaParts ? '&bull; ' + metaParts : ''} ${profileLink ? '&bull; ' + profileLink : ''}</div>
          </div>
        </div>

        <div class="score-cards">
          <div class="score-hero">
            <div class="stat-label">ML Regressor Predicted Score (${data.regressor_model || 'Regressor'})</div>
            <div class="num">${data.predicted_readiness_score} / 100</div>
          </div>
          <div class="score-hero">
            <div class="stat-label">Deterministic Benchmark Score</div>
            <div class="num" style="color:var(--green);">${data.rule_based_readiness_score} / 100</div>
          </div>
        </div>

        <div class="stats-row">
          <div class="stat-box"><div class="stat-label">Total Solved</div><div class="stat-val">${stats.total_solved ?? 0}</div></div>
          <div class="stat-box"><div class="stat-label">Easy</div><div class="stat-val easy">${stats.easy_solved ?? 0}</div></div>
          <div class="stat-box"><div class="stat-label">Medium</div><div class="stat-val medium">${stats.medium_solved ?? 0}</div></div>
          <div class="stat-box"><div class="stat-label">Hard</div><div class="stat-val hard">${stats.hard_solved ?? 0}</div></div>
          <div class="stat-box"><div class="stat-label">Acceptance</div><div class="stat-val">${stats.acceptance_rate ?? 0}%</div></div>
          <div class="stat-box"><div class="stat-label">Contest Rating</div><div class="stat-val">${stats.contest_rating ?? 0}</div></div>
          <div class="stat-box"><div class="stat-label">Contests</div><div class="stat-val">${stats.contests_attended ?? 0}</div></div>
          <div class="stat-box"><div class="stat-label">Streak / 1Y Days</div><div class="stat-val">${stats.streak_days ?? 0} / ${stats.active_days_last_year ?? 0}</div></div>
        </div>

        <div class="two-col">
          <div class="subbox">
            <h3>Score Component Breakdown</h3>
            ${breakdownHtml}
          </div>
          <div class="subbox">
            <h3>Classifier Probabilities (${data.classifier_model || 'Classifier'})</h3>
            ${probsHtml}
          </div>
        </div>

        <div class="two-col">
          <div class="subbox">
            <h3>Achievements &amp; Badges</h3>
            <div class="badges-wrap">${badgesHtml}</div>
          </div>
          <div class="subbox">
            <h3>Languages &amp; Weakest Core Topics</h3>
            <div class="tag-wrap" style="margin-bottom:10px;">${langsHtml}</div>
            <div style="font-size:0.78rem;color:var(--muted);margin-bottom:6px;">Weakest Core Interview Topics:</div>
            <div class="tag-wrap">${weakTopicsHtml}</div>
          </div>
        </div>

        <div class="subbox" style="margin-top:14px;">
          <h3>Top Practiced DSA Topics</h3>
          <div class="tag-wrap">${topTopicsHtml}</div>
        </div>

        <div class="subbox" style="margin-top:14px;">
          <h3>Recent Accepted Questions Done</h3>
          <table>
            <thead><tr><th>Problem</th><th>Difficulty</th><th>Language</th><th>Submitted</th></tr></thead>
            <tbody>${recentRows}</tbody>
          </table>
        </div>

        <div class="two-col">
          <div class="subbox">
            <h3>Preparation Recommendations</h3>
            <ul>${recTips}</ul>
          </div>
          <div class="subbox">
            <h3>Recommended Next Problems (From Catalog)</h3>
            <ul>${recProblems || '<li>No catalog recommendations available.</li>'}</ul>
          </div>
        </div>
      `;
    }

    async function fetchAndAnalyze() {
      const raw = document.getElementById('live_input').value.trim();
      const err = document.getElementById('err');
      const status = document.getElementById('status');
      err.textContent = '';
      if (!raw) { err.textContent = 'Please enter a LeetCode username or profile URL.'; return; }

      status.textContent = 'Connecting live to LeetCode and running ML models...';
      try {
        const res = await fetch('/predict?username=' + encodeURIComponent(raw));
        const data = await res.json();
        status.textContent = '';
        if (!res.ok) { err.textContent = data.error || 'Could not fetch profile.'; return; }
        fillStatsForm(data.username, data.profile_stats);
        renderAnalysis(data);
      } catch (e) {
        status.textContent = '';
        err.textContent = 'Network error while fetching profile.';
      }
    }

    async function predictManual() {
      const err = document.getElementById('err');
      err.textContent = '';
      const payload = {
        username: document.getElementById('username').value,
        easy_solved: Number(document.getElementById('easy_solved').value),
        medium_solved: Number(document.getElementById('medium_solved').value),
        hard_solved: Number(document.getElementById('hard_solved').value),
        acceptance_rate: Number(document.getElementById('acceptance_rate').value),
        contest_rating: Number(document.getElementById('contest_rating').value),
        contests_attended: Number(document.getElementById('contests_attended').value),
        streak_days: Number(document.getElementById('streak_days').value),
        active_days_last_year: Number(document.getElementById('active_days_last_year').value),
        topics_covered: Number(document.getElementById('topics_covered').value)
      };
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      if (!res.ok) { err.textContent = data.error || 'Prediction failed'; return; }
      renderAnalysis(data);
    }

    document.getElementById('live_input').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') fetchAndAnalyze();
    });

    loadModelInfo();
    predictManual();
  </script>
</body>
</html>
"""


async def root(request: Request) -> HTMLResponse:
    """Serve the interactive dual-model dashboard."""
    return HTMLResponse(DASHBOARD_HTML)


async def api_overview(request: Request) -> JSONResponse:
    """Return service overview and available JSON endpoints."""
    return JSONResponse(
        {
            "service": "LeetCode Profile Analysis ML API",
            "module": "AI Placement Management System",
            "endpoints": {
                "GET /": "Interactive dual-model dashboard",
                "GET /api": "JSON API endpoint summary",
                "GET /health": "Check API, classifier, regressor, and catalog status",
                "GET /model/info": "Return trained classifier and regressor metrics and metadata",
                "GET /catalog/summary": "Return LeetCode problem catalog statistics",
                "GET /predict?username=<handle_or_url>": "Fetch live LeetCode profile and predict readiness",
                "GET /predict/{username}": "Fetch live LeetCode profile by username and predict readiness",
                "POST /predict": "Predict readiness score and level from profile JSON",
            },
        }
    )


async def health(request: Request) -> JSONResponse:
    """Return API health and trained model artifact availability."""
    classifier_ready = MODEL_FILE.exists()
    regressor_ready = REGRESSOR_MODEL_FILE.exists()
    catalog_ready = PROBLEM_CATALOG_CLEANED_FILE.exists()
    return JSONResponse(
        {
            "status": "ok" if (classifier_ready and regressor_ready) else "model_missing",
            "classifier_exists": classifier_ready,
            "regressor_exists": regressor_ready,
            "catalog_exists": catalog_ready,
            "classifier_path": str(MODEL_FILE),
            "regressor_path": str(REGRESSOR_MODEL_FILE),
        }
    )


async def model_info(request: Request) -> JSONResponse:
    """Return trained model comparison, cross-validation, and evaluation metadata."""
    if not MODEL_METADATA_FILE.exists():
        return JSONResponse(
            {"error": "Model metadata not found. Run training pipeline first."},
            status_code=404,
        )
    with open(MODEL_METADATA_FILE, "r", encoding="utf-8") as f:
        return JSONResponse(json.load(f))


async def catalog_summary(request: Request) -> JSONResponse:
    """Return summary statistics of the cleaned LeetCode problem catalog."""
    if not CATALOG_SUMMARY_REPORT.exists():
        return JSONResponse(
            {"error": "Catalog summary report not found. Run training pipeline first."},
            status_code=404,
        )
    with open(CATALOG_SUMMARY_REPORT, "r", encoding="utf-8") as f:
        return JSONResponse(json.load(f))


async def predict_from_payload(request: Request) -> JSONResponse:
    """Predict placement readiness from submitted profile JSON."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    if not isinstance(payload, dict):
        return JSONResponse({"error": "JSON body must be an object."}, status_code=400)

    try:
        predictor = _get_predictor()
        if payload.get("username") and "easy_solved" not in payload:
            result = predictor.predict_username(str(payload["username"]))
        else:
            result = predictor.predict_profile(payload)
        return JSONResponse(result)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def predict_from_username(request: Request) -> JSONResponse:
    """Fetch live public LeetCode profile by username or URL query param and predict."""
    username = (
        request.path_params.get("username")
        or request.query_params.get("username")
        or ""
    ).strip()
    if not username:
        return JSONResponse({"error": "Username or LeetCode profile URL is required."}, status_code=400)

    try:
        predictor = _get_predictor()
        result = predictor.predict_username(username)
        return JSONResponse(result)
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": f"Failed to analyze profile: {exc}"}, status_code=502)


app = Starlette(
    debug=False,
    routes=[
        Route("/", root, methods=["GET"]),
        Route("/api", api_overview, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/model/info", model_info, methods=["GET"]),
        Route("/catalog/summary", catalog_summary, methods=["GET"]),
        Route("/predict", predict_from_username, methods=["GET"]),
        Route("/predict", predict_from_payload, methods=["POST"]),
        Route("/predict/{username:str}", predict_from_username, methods=["GET"]),
    ],
)
