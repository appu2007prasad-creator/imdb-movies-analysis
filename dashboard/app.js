(function () {
  "use strict";

  const payload = window.IMDB_REPORT_DATA;
  if (!payload || !payload.movies || !payload.summary) {
    document.getElementById("datasetBadge").textContent = "Run Python pipeline to generate report_data.js";
    return;
  }

  const allMovies = payload.movies;
  const summary = payload.summary;

  const state = {
    search: "",
    genre: "ALL",
    yearFrom: summary.kpis.year_min,
    yearTo: summary.kpis.year_max,
    minVotes: 0,
    overallMode: "raw",
    comedyMode: "raw",
    sortCol: "rating",
    sortDir: "desc",
    page: 1,
    pageSize: 20,
  };

  const tooltip = document.getElementById("chartTooltip");

  function showTooltip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.style.opacity = "1";
    const x = Math.min(window.innerWidth - 290, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 120, evt.clientY + 14);
    tooltip.style.left = x + "px";
    tooltip.style.top = y + "px";
  }

  function hideTooltip() {
    tooltip.style.opacity = "0";
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtRev(v) {
    return v === null || v === undefined ? "N/A" : "$" + Number(v).toFixed(2) + "M";
  }

  function tierBadge(tier) {
    if (String(tier).startsWith("Excellent")) return '<span class="badge badge-excellent">Excellent</span>';
    if (String(tier).startsWith("Good")) return '<span class="badge badge-good">Good</span>';
    return '<span class="badge badge-average">Average</span>';
  }

  function median(nums) {
    if (!nums.length) return null;
    const s = [...nums].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  }

  function getFilteredMovies() {
    const q = state.search.trim().toLowerCase();
    return allMovies.filter((m) => {
      if (m.year < state.yearFrom || m.year > state.yearTo) return false;
      if (m.votes < state.minVotes) return false;
      if (state.genre !== "ALL" && !m.genres.includes(state.genre)) return false;
      if (q) {
        const hay = (m.title + " " + m.director + " " + m.actors + " " + m.genre).toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function populateControls() {
    const genres = summary.genre_summary.map((g) => g.Genre).sort();
    const genreSelect = document.getElementById("genreSelect");
    genres.forEach((g) => {
      const opt = document.createElement("option");
      opt.value = g;
      const count = summary.genre_summary.find((x) => x.Genre === g)?.movie_count ?? "";
      opt.textContent = `${g} (${count} films)`;
      genreSelect.appendChild(opt);
    });

    const yearFrom = document.getElementById("yearFrom");
    const yearTo = document.getElementById("yearTo");
    for (let y = summary.kpis.year_min; y <= summary.kpis.year_max; y++) {
      const o1 = new Option(String(y), String(y));
      const o2 = new Option(String(y), String(y));
      yearFrom.appendChild(o1);
      yearTo.appendChild(o2);
    }
    yearFrom.value = String(state.yearFrom);
    yearTo.value = String(state.yearTo);

    document.getElementById("datasetBadge").textContent =
      `${summary.kpis.total_movies.toLocaleString()} Films • ${summary.kpis.year_min}–${summary.kpis.year_max}`;
    const comedySub = document.getElementById("comedyCardSub");
    if (comedySub) {
      comedySub.textContent = `Multi-label match across ${summary.kpis.comedy_movie_count} Comedy films, sorted by Rating then Votes`;
    }
  }

  function renderDataQualityBanner() {
    const dq = summary.data_quality;
    const lost = dq.top_movies_lost_by_dropna
      .slice(0, 3)
      .map((m) => `${esc(m.Title)} (${m.Rating})`)
      .join(", ");
    document.getElementById("dataQualityBanner").innerHTML =
      `<strong>Missing-data note:</strong> Calling <code>dropna()</code> upfront drops <strong>${dq.naive_dropna_rows_lost} films (${dq.naive_dropna_loss_pct}%)</strong>, mostly from 2016, including <strong>${lost}</strong>. All 1,000 rows are kept here and filtered per metric; weighted scores use C = ${summary.kpis.bayesian_c_mean} and m = ${summary.kpis.bayesian_m_prior_votes.toLocaleString()} votes.`;
  }

  function renderKpis(filtered) {
    document.getElementById("kpiCount").textContent = filtered.length.toLocaleString();
    document.getElementById("kpiCountNote").textContent =
      `${((100 * filtered.length) / allMovies.length).toFixed(1)}% of dataset`;

    if (!filtered.length) {
      ["kpiRating", "kpiMedianRev", "kpiTotalRev", "kpiExcellent"].forEach(
        (id) => (document.getElementById(id).textContent = "—")
      );
      return;
    }

    const avgRating = filtered.reduce((s, m) => s + m.rating, 0) / filtered.length;
    const medRating = median(filtered.map((m) => m.rating));
    document.getElementById("kpiRating").textContent = avgRating.toFixed(2);
    document.getElementById("kpiRatingNote").textContent = `Median ${medRating.toFixed(1)} / 10`;

    const revs = filtered.map((m) => m.revenue).filter((r) => r !== null);
    const medRev = median(revs);
    const totRev = revs.reduce((s, r) => s + r, 0);
    document.getElementById("kpiMedianRev").textContent = medRev !== null ? "$" + medRev.toFixed(1) + "M" : "N/A";
    document.getElementById("kpiRevCoverage").textContent = `${revs.length} of ${filtered.length} reported`;
    document.getElementById("kpiTotalRev").textContent = revs.length ? "$" + (totRev / 1000).toFixed(2) + "B" : "N/A";

    const excCount = filtered.filter((m) => m.rating >= 7.0).length;
    const avgRt = filtered.reduce((s, m) => s + m.runtime, 0) / filtered.length;
    document.getElementById("kpiExcellent").textContent = ((100 * excCount) / filtered.length).toFixed(1) + "%";
    document.getElementById("kpiRuntimeNote").textContent = `Avg runtime ${avgRt.toFixed(0)} min`;
  }

  function renderRankTables() {
    const overallRows =
      state.overallMode === "weighted" ? summary.top_5_overall_bayesian : summary.top_5_overall;
    const tbody5 = document.querySelector("#top5OverallTable tbody");
    tbody5.innerHTML = overallRows
      .map(
        (r) => `<tr class="clickable" data-rank="${r.Rank}">
          <td class="num"><span class="badge badge-gold">#${r.Position}</span></td>
          <td><strong>${esc(r.Title)}</strong></td>
          <td class="num">${r.Year}</td>
          <td class="num"><strong>${Number(r.Rating).toFixed(1)}</strong></td>
          <td class="num">${Number(r.weighted_rating).toFixed(2)}</td>
          <td class="num">${Number(r.Votes).toLocaleString()}</td>
          <td class="num">${fmtRev(r["Revenue (Millions)"])}</td>
        </tr>`
      )
      .join("");

    const comedyRows =
      state.comedyMode === "weighted" ? summary.top_10_comedy_bayesian : summary.top_10_comedy;
    const tbody10 = document.querySelector("#top10ComedyTable tbody");
    tbody10.innerHTML = comedyRows
      .map(
        (r) => `<tr class="clickable" data-rank="${r.Rank}">
          <td class="num"><strong>#${r.Position}</strong></td>
          <td><strong>${esc(r.Title)}</strong></td>
          <td class="num">${r.Year}</td>
          <td>${esc(r.Director)}</td>
          <td>${esc(r.Genre)}</td>
          <td class="num"><strong>${Number(r.Rating).toFixed(1)}</strong></td>
          <td class="num">${Number(r.weighted_rating).toFixed(2)}</td>
          <td class="num">${Number(r.Votes).toLocaleString()}</td>
          <td class="num">${r.Metascore ?? "N/A"}</td>
          <td class="num">${fmtRev(r["Revenue (Millions)"])}</td>
        </tr>`
      )
      .join("");
  }

  function renderFilteredTopChart(filtered) {
    const container = document.getElementById("filteredTopChart");
    const top = [...filtered]
      .sort((a, b) => b.rating - a.rating || b.votes - a.votes)
      .slice(0, 8);
    document.getElementById("filteredTopSub").textContent =
      `Top ${top.length} rated films out of ${filtered.length} matching filters`;

    if (!top.length) {
      container.innerHTML = '<p class="card-sub">No films match the current filter selection.</p>';
      return;
    }

    const w = 560;
    const rowH = 34;
    const h = top.length * rowH + 30;
    const leftPad = 185;
    const rightPad = 78;
    const barW = w - leftPad - rightPad;

    const bars = top
      .map((m, i) => {
        const y = 14 + i * rowH;
        const bw = Math.max(4, (m.rating / 10) * barW);
        const wx = leftPad + (m.weighted_rating / 10) * barW;
        const label = m.unique_title.length > 24 ? m.unique_title.slice(0, 23) + "…" : m.unique_title;
        return `<g class="bar-item" data-rank="${m.rank}" style="cursor:pointer;">
          <text x="${leftPad - 8}" y="${y + 16}" text-anchor="end" font-size="11.5" fill="#0f172a" font-weight="600">${esc(label)}</text>
          <rect x="${leftPad}" y="${y + 3}" width="${barW}" height="18" rx="4" fill="#f1f5f9"></rect>
          <rect x="${leftPad}" y="${y + 3}" width="${bw}" height="18" rx="4" fill="#0d9488"></rect>
          <circle cx="${wx}" cy="${y + 12}" r="4.2" fill="#f5c518" stroke="#0f172a" stroke-width="1"></circle>
          <text x="${leftPad + bw + 8}" y="${y + 16}" font-size="11.5" fill="#0f172a" font-weight="700">${m.rating.toFixed(1)}</text>
        </g>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Dynamic top rated films chart">${bars}</svg>`;
    container.querySelectorAll(".bar-item").forEach((el) => {
      const m = allMovies.find((x) => x.rank === Number(el.dataset.rank));
      el.addEventListener("mousemove", (e) =>
        showTooltip(
          e,
          `<strong>${esc(m.unique_title)}</strong><br/>Rating: ${m.rating} | Bayesian WR: ${m.weighted_rating.toFixed(2)}<br/>Votes: ${m.votes.toLocaleString()} | Rev: ${fmtRev(m.revenue)}`
        )
      );
      el.addEventListener("mouseleave", hideTooltip);
      el.addEventListener("click", () => openModal(m));
    });
  }

  function renderYearlyChart() {
    const data = summary.yearly_metrics;
    const container = document.getElementById("yearlyTrendChart");
    const w = 580;
    const h = 300;
    const pad = { top: 22, right: 48, bottom: 38, left: 48 };
    const iw = w - pad.left - pad.right;
    const ih = h - pad.top - pad.bottom;

    const maxCount = Math.max(...data.map((d) => d.movie_count));
    const maxRev = Math.max(...data.map((d) => d.median_revenue));
    const step = iw / data.length;

    const bars = data
      .map((d, i) => {
        const bh = (d.movie_count / maxCount) * ih;
        const x = pad.left + i * step + step * 0.16;
        const bw = step * 0.68;
        const y = pad.top + ih - bh;
        const fill = d.Year === 2016 ? "#b45309" : "#1e293b";
        return `<rect class="yr-pt" data-year="${d.Year}" x="${x}" y="${y}" width="${bw}" height="${bh}" rx="3" fill="${fill}" opacity="0.88"></rect>
          <text x="${x + bw / 2}" y="${h - 14}" text-anchor="middle" font-size="10.5" fill="#475569">${d.Year}</text>`;
      })
      .join("");

    const pts = data.map((d, i) => {
      const x = pad.left + i * step + step * 0.5;
      const y = pad.top + ih - (d.median_revenue / (maxRev * 1.15)) * ih;
      return { x, y, d };
    });
    const pathD = pts.map((p, i) => (i === 0 ? `M${p.x},${p.y}` : `L${p.x},${p.y}`)).join(" ");
    const dots = pts
      .map(
        (p) =>
          `<circle class="yr-pt" data-year="${p.d.Year}" cx="${p.x}" cy="${p.y}" r="4.5" fill="#f5c518" stroke="#0f172a" stroke-width="1.3"></circle>`
      )
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}">
      <line x1="${pad.left}" y1="${pad.top + ih}" x2="${w - pad.right}" y2="${pad.top + ih}" stroke="#cbd5e1"></line>
      ${bars}
      <path d="${pathD}" fill="none" stroke="#f5c518" stroke-width="2.5"></path>
      ${dots}
      <text x="${pad.left}" y="13" font-size="10.5" fill="#1e293b" font-weight="700">Bars: Film Count</text>
      <text x="${w - pad.right}" y="13" text-anchor="end" font-size="10.5" fill="#b45309" font-weight="700">Line: Median Revenue ($M)</text>
    </svg>`;

    container.querySelectorAll(".yr-pt").forEach((el) => {
      const yr = Number(el.dataset.year);
      const d = data.find((x) => x.Year === yr);
      el.addEventListener("mousemove", (e) =>
        showTooltip(
          e,
          `<strong>${d.Year}</strong><br/>Films: ${d.movie_count}<br/>Median Rev: $${d.median_revenue.toFixed(1)}M<br/>Mean Rating: ${d.mean_rating.toFixed(2)}`
        )
      );
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderGenreChartsAndTable() {
    const major = summary.genre_summary.filter((g) => g.movie_count >= 15);
    const container = document.getElementById("genreScatterChart");
    const w = 580;
    const h = 300;
    const pad = { top: 22, right: 24, bottom: 38, left: 50 };
    const iw = w - pad.left - pad.right;
    const ih = h - pad.top - pad.bottom;

    const minR = Math.min(...major.map((g) => g.mean_rating)) - 0.1;
    const maxR = Math.max(...major.map((g) => g.mean_rating)) + 0.1;
    const maxRev = Math.max(...major.map((g) => g.median_revenue)) * 1.15;

    const labelOffsets = {
      Action: [-22, -14],
      Family: [0, -14],
      "Sci-Fi": [22, 12],
      Fantasy: [-30, -10],
      Comedy: [0, -13],
      Thriller: [-28, 12],
      Romance: [0, 14],
      Crime: [0, -12],
      Mystery: [6, -12],
      Sport: [0, -10],
      Music: [-10, 14],
      History: [10, -10],
      Drama: [0, 16],
      Biography: [0, -12],
      Adventure: [0, -14],
      Animation: [-12, 14],
      Horror: [0, -11],
    };
    const bubbles = major
      .map((g) => {
        const cx = pad.left + ((g.mean_rating - minR) / (maxR - minR)) * iw;
        const cy = pad.top + ih - (g.median_revenue / maxRev) * ih;
        const r = Math.max(6, Math.sqrt(g.movie_count) * 1.15);
        const active = state.genre === g.Genre;
        const [dx, dy] = labelOffsets[g.Genre] || [0, -11];
        return `<g class="genre-bub" data-genre="${esc(g.Genre)}" style="cursor:pointer;">
          <circle cx="${cx}" cy="${cy}" r="${r}" fill="${active ? "#f5c518" : "#0d9488"}" fill-opacity="0.78" stroke="#0f172a" stroke-width="1"></circle>
          <text x="${cx + dx}" y="${cy + dy + (dy < 0 ? -r * 0.55 : r * 0.55)}" text-anchor="middle" font-size="9.2" font-weight="700" fill="#0f172a">${esc(g.Genre)}</text>
        </g>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}">
      <line x1="${pad.left}" y1="${pad.top + ih}" x2="${w - pad.right}" y2="${pad.top + ih}" stroke="#cbd5e1"></line>
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ih}" stroke="#cbd5e1"></line>
      ${bubbles}
      <text x="${w / 2}" y="${h - 8}" text-anchor="middle" font-size="10.5" fill="#475569">Mean IMDb Rating →</text>
      <text x="14" y="${h / 2}" transform="rotate(-90 14 ${h / 2})" text-anchor="middle" font-size="10.5" fill="#475569">Median Revenue ($M) →</text>
    </svg>`;

    container.querySelectorAll(".genre-bub").forEach((el) => {
      const gName = el.dataset.genre;
      const g = summary.genre_summary.find((x) => x.Genre === gName);
      el.addEventListener("mousemove", (e) =>
        showTooltip(
          e,
          `<strong>${esc(g.Genre)}</strong> (${g.movie_count} films)<br/>Mean Rating: ${g.mean_rating.toFixed(2)}<br/>Median Rev: $${g.median_revenue.toFixed(1)}M<br/>Click to filter dashboard`
        )
      );
      el.addEventListener("mouseleave", hideTooltip);
      el.addEventListener("click", () => {
        document.getElementById("genreSelect").value = gName;
        state.genre = gName;
        state.page = 1;
        updateAll();
      });
    });

    const tbody = document.querySelector("#genreSummaryTable tbody");
    tbody.innerHTML = summary.genre_summary
      .map(
        (g) => `<tr class="clickable" data-genre="${esc(g.Genre)}">
          <td><strong>${esc(g.Genre)}</strong></td>
          <td class="num">${g.movie_count}</td>
          <td class="num">${g.share_pct.toFixed(1)}%</td>
          <td class="num">${g.mean_rating.toFixed(2)}</td>
          <td class="num">${g.mean_weighted_rating.toFixed(2)}</td>
          <td class="num">${g.excellent_pct.toFixed(1)}%</td>
          <td class="num">$${Number(g.median_revenue).toFixed(1)}M</td>
          <td class="num">$${Number(g.mean_revenue).toFixed(1)}M</td>
          <td class="num">${Math.round(g.mean_votes).toLocaleString()}</td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        document.getElementById("genreSelect").value = tr.dataset.genre;
        state.genre = tr.dataset.genre;
        state.page = 1;
        updateAll();
      });
    });
  }

  function renderCriticsTab(filtered) {
    const withMeta = filtered.filter((m) => m.metascore !== null);
    document.getElementById("criticStatsSub").textContent =
      `Showing ${withMeta.length} active films with Metascore (overall r = ${summary.critic_audience.pearson_r})`;

    const container = document.getElementById("criticScatterChart");
    const w = 560;
    const h = 320;
    const pad = { top: 20, right: 20, bottom: 38, left: 46 };
    const iw = w - pad.left - pad.right;
    const ih = h - pad.top - pad.bottom;

    const dots = withMeta
      .map((m) => {
        const cx = pad.left + (m.metascore / 100) * iw;
        const cy = pad.top + ih - ((m.rating - 1.5) / 8.0) * ih;
        const color =
          m.critic_gap >= 1.5 ? "#e11d48" : m.critic_gap <= -1.0 ? "#2563eb" : "#0d9488";
        return `<circle class="meta-pt" data-rank="${m.rank}" cx="${cx}" cy="${cy}" r="3.6" fill="${color}" fill-opacity="0.68"></circle>`;
      })
      .join("");

    const p1x = pad.left;
    const p1y = pad.top + ih - ((0 - 1.5) / 8.0) * ih;
    const p2x = pad.left + iw;
    const p2y = pad.top + ih - ((10 - 1.5) / 8.0) * ih;

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}">
      <line x1="${pad.left}" y1="${pad.top + ih}" x2="${w - pad.right}" y2="${pad.top + ih}" stroke="#cbd5e1"></line>
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + ih}" stroke="#cbd5e1"></line>
      <line x1="${p1x}" y1="${Math.min(pad.top + ih, p1y)}" x2="${p2x}" y2="${Math.max(pad.top, p2y)}" stroke="#94a3b8" stroke-dasharray="4 4"></line>
      ${dots}
      <text x="${w / 2}" y="${h - 8}" text-anchor="middle" font-size="10.5" fill="#475569">Metascore (0–100) →</text>
      <text x="14" y="${h / 2}" transform="rotate(-90 14 ${h / 2})" text-anchor="middle" font-size="10.5" fill="#475569">IMDb Rating (0–10) →</text>
    </svg>`;

    container.querySelectorAll(".meta-pt").forEach((el) => {
      const m = allMovies.find((x) => x.rank === Number(el.dataset.rank));
      el.addEventListener("mousemove", (e) =>
        showTooltip(
          e,
          `<strong>${esc(m.unique_title)}</strong><br/>IMDb: ${m.rating} | Metascore: ${m.metascore}<br/>Audience - Critic Gap: ${m.critic_gap >= 0 ? "+" : ""}${m.critic_gap}`
        )
      );
      el.addEventListener("mouseleave", hideTooltip);
      el.addEventListener("click", () => openModal(m));
    });

    // Statistical tests table
    const st = summary.statistical_tests;
    const rows = [
      ...st.correlations.map((c) => ({
        name: c.pair,
        n: c.n,
        metric: `r = ${c.pearson_r.toFixed(2)}, rho = ${c.spearman_rho.toFixed(2)}`,
        p: c.pearson_p < 0.001 ? "< 0.001" : c.pearson_p.toFixed(4),
        note: Math.abs(c.pearson_r) >= 0.5 ? "Strong driver" : Math.abs(c.pearson_r) >= 0.2 ? "Moderate link" : "Weak link",
      })),
      {
        name: "Runtime >= 120m vs < 120m Rating",
        n: st.mann_whitney_runtime_120.n_ge_120 + st.mann_whitney_runtime_120.n_lt_120,
        metric: `Med ${st.mann_whitney_runtime_120.median_ge_120} vs ${st.mann_whitney_runtime_120.median_lt_120}`,
        p: st.mann_whitney_runtime_120.p_value < 0.001 ? "< 0.001" : st.mann_whitney_runtime_120.p_value.toFixed(4),
        note: "Longer films score higher",
      },
      {
        name: "Excellent (>=7.0) vs <7.0 Revenue",
        n: st.mann_whitney_excellent_revenue.n_excellent + st.mann_whitney_excellent_revenue.n_other,
        metric: `Med $${st.mann_whitney_excellent_revenue.median_rev_excellent}M vs $${st.mann_whitney_excellent_revenue.median_rev_other}M`,
        p: st.mann_whitney_excellent_revenue.p_value < 0.001 ? "< 0.001" : st.mann_whitney_excellent_revenue.p_value.toFixed(4),
        note: "Quality commands box office premium",
      },
    ];
    document.querySelector("#statsTable tbody").innerHTML = rows
      .map(
        (r) => `<tr>
          <td><strong>${esc(r.name)}</strong></td>
          <td class="num">${r.n}</td>
          <td class="num">${esc(r.metric)}</td>
          <td class="num">${esc(r.p)}</td>
          <td>${esc(r.note)}</td>
        </tr>`
      )
      .join("");

    const fillGapTable = (id, list) => {
      document.querySelector(`#${id} tbody`).innerHTML = list
        .slice(0, 8)
        .map(
          (m) => `<tr>
            <td><strong>${esc(m.Title)}</strong></td>
            <td class="num">${m.Year}</td>
            <td class="num">${Number(m.Rating).toFixed(1)}</td>
            <td class="num">${m.Metascore}</td>
            <td class="num"><strong>${m.critic_audience_gap >= 0 ? "+" : ""}${Number(m.critic_audience_gap).toFixed(2)}</strong></td>
          </tr>`
        )
        .join("");
    };
    fillGapTable("audienceFavTable", summary.critic_audience.audience_favorites);
    fillGapTable("criticDarlingTable", summary.critic_audience.critic_darlings);
  }

  function renderTalentAndMlTab() {
    const ml = summary.predictive_models;
    const imps = ml.revenue_top_feature_importances.slice(0, 8);
    const container = document.getElementById("mlImportanceChart");

    const w = 560;
    const rowH = 30;
    const h = imps.length * rowH + 20;
    const leftPad = 165;
    const barW = w - leftPad - 60;
    const maxImp = Math.max(...imps.map((x) => x.importance));

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}">
      ${imps
        .map((item, i) => {
          const y = 10 + i * rowH;
          const bw = (item.importance / maxImp) * barW;
          const color = item.feature.includes("Votes") ? "#b45309" : "#1e293b";
          return `<text x="${leftPad - 8}" y="${y + 15}" text-anchor="end" font-size="11" fill="#0f172a" font-weight="600">${esc(item.feature)}</text>
            <rect x="${leftPad}" y="${y + 3}" width="${bw}" height="16" rx="4" fill="${color}"></rect>
            <text x="${leftPad + bw + 6}" y="${y + 15}" font-size="11" fill="#0f172a" font-weight="700">${item.importance.toFixed(3)}</text>`;
        })
        .join("")}
    </svg>`;

    const rm = ml.revenue_models;
    const cm = ml.classification_models;
    const mlRows = [
      ["Revenue (Ridge)", "Pre-release only", `CV R2 = ${rm.pre_release_ridge.cv_r2_mean.toFixed(3)}`, `MAE $${rm.pre_release_ridge.cv_mae_millions.toFixed(1)}M`],
      ["Revenue (Random Forest)", "Pre-release only", `CV R2 = ${rm.pre_release_random_forest.cv_r2_mean.toFixed(3)}`, `MAE $${rm.pre_release_random_forest.cv_mae_millions.toFixed(1)}M`],
      ["Revenue (Random Forest)", "+ Votes, Rating, Metascore", `CV R2 = ${rm.full_engagement_random_forest.cv_r2_mean.toFixed(3)}`, `MAE $${rm.full_engagement_random_forest.cv_mae_millions.toFixed(1)}M`],
      ["Excellent >= 7.0 (LogReg)", "Pre-release only", `ROC-AUC = ${cm.pre_release_logistic_regression.cv_roc_auc.toFixed(3)}`, `F1 = ${cm.pre_release_logistic_regression.cv_f1.toFixed(3)}`],
      ["Excellent >= 7.0 (RF)", "+ Votes & Metascore", `ROC-AUC = ${cm.critic_engagement_random_forest.cv_roc_auc.toFixed(3)}`, `F1 = ${cm.critic_engagement_random_forest.cv_f1.toFixed(3)}`],
    ];
    document.querySelector("#mlMetricsTable tbody").innerHTML = mlRows
      .map(
        (r) => `<tr><td><strong>${esc(r[0])}</strong></td><td>${esc(r[1])}</td><td class="num">${esc(r[2])}</td><td class="num">${esc(r[3])}</td></tr>`
      )
      .join("");

    const dtbody = document.querySelector("#directorsTable tbody");
    dtbody.innerHTML = summary.top_directors_min3
      .slice(0, 12)
      .map(
        (d) => `<tr class="clickable" data-director="${esc(d.Director)}">
          <td><strong>${esc(d.Director)}</strong></td>
          <td class="num">${d.movie_count}</td>
          <td class="num">${Number(d.mean_rating).toFixed(2)}</td>
          <td class="num"><strong>${Number(d.mean_weighted_rating).toFixed(2)}</strong></td>
          <td class="num">$${Number(d.total_revenue).toFixed(1)}M</td>
          <td>${esc(d.top_movie)}</td>
        </tr>`
      )
      .join("");

    dtbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        document.getElementById("searchInput").value = tr.dataset.director;
        state.search = tr.dataset.director;
        state.page = 1;
        switchTab("explorer");
        updateAll();
      });
    });
  }

  function renderExplorerTable(filtered) {
    const sorted = [...filtered].sort((a, b) => {
      const col = state.sortCol;
      let av = a[col];
      let bv = b[col];
      if (av === null || av === undefined) av = state.sortDir === "asc" ? Infinity : -Infinity;
      if (bv === null || bv === undefined) bv = state.sortDir === "asc" ? Infinity : -Infinity;
      if (typeof av === "string") {
        return state.sortDir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      return state.sortDir === "asc" ? av - bv : bv - av;
    });

    const totalPages = Math.max(1, Math.ceil(sorted.length / state.pageSize));
    state.page = Math.min(state.page, totalPages);
    const start = (state.page - 1) * state.pageSize;
    const slice = sorted.slice(start, start + state.pageSize);

    const tbody = document.querySelector("#explorerTable tbody");
    tbody.innerHTML = slice
      .map(
        (m) => `<tr class="clickable" data-rank="${m.rank}">
          <td class="num">${m.rank}</td>
          <td><strong>${esc(m.title)}</strong></td>
          <td class="num">${m.year}</td>
          <td>${esc(m.genre)}</td>
          <td>${esc(m.director)}</td>
          <td class="num">${m.runtime}m</td>
          <td class="num"><strong>${m.rating.toFixed(1)}</strong> ${tierBadge(m.rating_tier)}</td>
          <td class="num">${m.weighted_rating.toFixed(2)}</td>
          <td class="num">${m.votes.toLocaleString()}</td>
          <td class="num">${fmtRev(m.revenue)}</td>
          <td class="num">${m.metascore ?? "N/A"}</td>
        </tr>`
      )
      .join("");

    document.getElementById("pagerInfo").textContent =
      `Showing ${sorted.length ? start + 1 : 0}–${Math.min(start + state.pageSize, sorted.length)} of ${sorted.length} films (Page ${state.page} / ${totalPages})`;
    document.getElementById("prevPageBtn").disabled = state.page <= 1;
    document.getElementById("nextPageBtn").disabled = state.page >= totalPages;
  }

  function openModal(m) {
    if (!m) return;
    document.getElementById("modalTitle").textContent = `${m.title} (${m.year})`;
    document.getElementById("modalMeta").textContent =
      `Directed by ${m.director} • ${m.genre} • ${m.runtime} min`;
    const revMin = m.revenue !== null ? "$" + (m.revenue / m.runtime).toFixed(2) + "M/min" : "N/A";
    document.getElementById("modalMetrics").innerHTML = `
      <div class="modal-metric"><span>IMDb Rating</span><strong>${m.rating.toFixed(1)} / 10</strong></div>
      <div class="modal-metric"><span>Bayesian Weighted</span><strong>${m.weighted_rating.toFixed(2)}</strong></div>
      <div class="modal-metric"><span>Metascore</span><strong>${m.metascore ?? "N/A"}</strong></div>
      <div class="modal-metric"><span>Votes</span><strong>${m.votes.toLocaleString()}</strong></div>
      <div class="modal-metric"><span>Box Office</span><strong>${fmtRev(m.revenue)}</strong></div>
      <div class="modal-metric"><span>Rev Efficiency</span><strong>${revMin}</strong></div>
    `;
    document.getElementById("modalDesc").textContent = m.description || "";
    document.getElementById("modalCast").textContent = "Starring: " + m.actors;
    document.getElementById("movieModal").classList.add("open");
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  function updateAll() {
    const filtered = getFilteredMovies();
    renderKpis(filtered);
    renderFilteredTopChart(filtered);
    renderCriticsTab(filtered);
    renderExplorerTable(filtered);
  }

  // Event wiring
  document.querySelectorAll(".tab-btn").forEach((btn) =>
    btn.addEventListener("click", () => switchTab(btn.dataset.tab))
  );

  document.getElementById("searchInput").addEventListener("input", (e) => {
    state.search = e.target.value;
    state.page = 1;
    updateAll();
  });

  document.getElementById("genreSelect").addEventListener("change", (e) => {
    state.genre = e.target.value;
    state.page = 1;
    updateAll();
    renderGenreChartsAndTable();
  });

  document.getElementById("yearFrom").addEventListener("change", (e) => {
    state.yearFrom = Number(e.target.value);
    if (state.yearFrom > state.yearTo) {
      state.yearTo = state.yearFrom;
      document.getElementById("yearTo").value = String(state.yearTo);
    }
    state.page = 1;
    updateAll();
  });

  document.getElementById("yearTo").addEventListener("change", (e) => {
    state.yearTo = Number(e.target.value);
    if (state.yearTo < state.yearFrom) {
      state.yearFrom = state.yearTo;
      document.getElementById("yearFrom").value = String(state.yearFrom);
    }
    state.page = 1;
    updateAll();
  });

  document.getElementById("minVotesSelect").addEventListener("change", (e) => {
    state.minVotes = Number(e.target.value);
    state.page = 1;
    updateAll();
  });

  document.getElementById("resetFiltersBtn").addEventListener("click", () => {
    state.search = "";
    state.genre = "ALL";
    state.yearFrom = summary.kpis.year_min;
    state.yearTo = summary.kpis.year_max;
    state.minVotes = 0;
    state.page = 1;
    document.getElementById("searchInput").value = "";
    document.getElementById("genreSelect").value = "ALL";
    document.getElementById("yearFrom").value = String(state.yearFrom);
    document.getElementById("yearTo").value = String(state.yearTo);
    document.getElementById("minVotesSelect").value = "0";
    updateAll();
    renderGenreChartsAndTable();
  });

  document.querySelectorAll(".seg-toggle").forEach((group) => {
    group.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        group.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        if (group.dataset.rankTarget === "overall") state.overallMode = btn.dataset.mode;
        if (group.dataset.rankTarget === "comedy") state.comedyMode = btn.dataset.mode;
        renderRankTables();
      });
    });
  });

  document.querySelectorAll("#explorerTable th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (state.sortCol === col) {
        state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
      } else {
        state.sortCol = col;
        state.sortDir = col === "title" || col === "director" ? "asc" : "desc";
      }
      renderExplorerTable(getFilteredMovies());
    });
  });

  document.getElementById("prevPageBtn").addEventListener("click", () => {
    if (state.page > 1) {
      state.page--;
      renderExplorerTable(getFilteredMovies());
    }
  });

  document.getElementById("nextPageBtn").addEventListener("click", () => {
    state.page++;
    renderExplorerTable(getFilteredMovies());
  });

  document.body.addEventListener("click", (e) => {
    const tr = e.target.closest("tr.clickable[data-rank]");
    if (tr) {
      const movie = allMovies.find((m) => m.rank === Number(tr.dataset.rank));
      openModal(movie);
    }
  });

  document.getElementById("closeModalBtn").addEventListener("click", () => {
    document.getElementById("movieModal").classList.remove("open");
  });
  document.getElementById("movieModal").addEventListener("click", (e) => {
    if (e.target.id === "movieModal") {
      document.getElementById("movieModal").classList.remove("open");
    }
  });

  document.getElementById("exportCsvBtn").addEventListener("click", () => {
    const filtered = getFilteredMovies();
    const headers = ["Rank", "Title", "Year", "Genre", "Director", "Runtime", "Rating", "WeightedRating", "Votes", "RevenueMillions", "Metascore"];
    const lines = [headers.join(",")];
    filtered.forEach((m) => {
      const row = [
        m.rank,
        `"${String(m.title).replace(/"/g, '""')}"`,
        m.year,
        `"${String(m.genre).replace(/"/g, '""')}"`,
        `"${String(m.director).replace(/"/g, '""')}"`,
        m.runtime,
        m.rating,
        m.weighted_rating,
        m.votes,
        m.revenue ?? "",
        m.metascore ?? "",
      ];
      lines.push(row.join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "imdb_filtered_movies.csv";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Initial render
  populateControls();
  renderDataQualityBanner();
  renderRankTables();
  renderYearlyChart();
  renderGenreChartsAndTable();
  renderTalentAndMlTab();
  updateAll();
})();
