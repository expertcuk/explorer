import * as Plot from "https://cdn.jsdelivr.net/npm/@observablehq/plot@0.6/+esm";

const THESIS =
  "Residual gene expression adds predictive information beyond tissue lineage for some compounds, and little or none for others.";

const ARM_LABELS = {
  b3: "B3",
  lineage_only: "Lineage-only",
  elastic_net: "Elastic net",
  ridge_expression: "Expression ridge",
  two_stage_en: "2S-EN",
  two_stage_ridge: "2S-Ridge",
};

const ARM_COLORS = {
  b3: "#8a8178",
  lineage_only: "#4a453e",
  elastic_net: "#6b6560",
  ridge_expression: "#5c6b7a",
  two_stage_en: "#6d4c36",
  two_stage_ridge: "#8f4a2c",
};

const LINEAGE_PALETTE = [
  "#16382f",
  "#8f4a2c",
  "#3f5363",
  "#6d4c36",
  "#2a5c4e",
  "#7a5b2e",
  "#4d463c",
  "#5a6b5c",
  "#8a6a55",
  "#2f4450",
  "#5c4a3d",
  "#3d5a4c",
];

const SORTS = [
  { id: "lift_ci_lower", label: "Lift CI lower bound" },
  { id: "lift_2sridge_over_lineage", label: "Raw lift" },
  { id: "spearman_two_stage_ridge", label: "2S-Ridge Spearman" },
];

const state = {
  drugs: [],
  summary: null,
  sort: "lift_ci_lower",
  order: "desc",
  q: "",
  pathway: "",
  both: false,
};

const ARM_CHART_COLORS = {
  "GDSC2 development": "#16382f",
  "CTRPv2 development": "#8f4a2c",
};

const main = document.getElementById("main");
const thesisEl = document.getElementById("thesis");

function fmt(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const n = Number(value);
  const sign = n > 0 && digits >= 2 ? "+" : "";
  return sign + n.toFixed(digits);
}

function fmtPlain(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return Number(value).toFixed(digits);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} failed (${res.status})`);
  return res.json();
}

function route() {
  const hash = location.hash.replace(/^#/, "") || "/compounds";
  const parts = hash.split("/").filter(Boolean);
  if (parts[0] === "drug" && parts[1]) return { name: "drug", id: Number(parts[1]) };
  if (parts[0] === "summary" || parts[0] === "panel") return { name: "summary" };
  return { name: "compounds" };
}

function setNav(name) {
  document.querySelectorAll(".nav a").forEach((a) => {
    const on = a.dataset.nav === (name === "drug" ? "compounds" : name);
    a.setAttribute("aria-current", on ? "page" : "false");
  });
}

function scoreCell(rec) {
  if (!rec.reference_available) {
    return `<span class="badge">No reference</span>`;
  }
  const score = rec.reproducibility_adjusted_score;
  const over = score !== null && score > 1;
  return `<span class="num">${fmtPlain(score, 3)}</span>${
    over ? ` <span class="badge warn">Above 1.0</span>` : ""
  }`;
}

function liftCell(rec) {
  return `<span class="num">${fmt(rec.lift_2sridge_over_lineage)}</span>
    <span class="ci">rank lo ${fmt(rec.lift_ci_lower)}</span>`;
}

function filteredDrugs() {
  const needle = state.q.trim().toLowerCase();
  return state.drugs.filter((d) => {
    if (state.both && !d.in_both_screens) return false;
    if (state.pathway && d.target_pathway !== state.pathway) return false;
    if (!needle) return true;
    return (
      String(d.drug_name || "").toLowerCase().includes(needle) ||
      String(d.drug_id).includes(needle) ||
      String(d.target_pathway || "").toLowerCase().includes(needle)
    );
  });
}

function compare(a, b, field, descending) {
  const va = a[field];
  const vb = b[field];
  const aMissing = va === null || va === undefined;
  const bMissing = vb === null || vb === undefined;
  if (aMissing !== bMissing) return aMissing ? 1 : -1;
  if (typeof va === "string" || typeof vb === "string") {
    const cmp = String(va || "").localeCompare(String(vb || ""));
    return descending ? -cmp : cmp;
  }
  if (va === vb) return a.drug_id - b.drug_id;
  const cmp = va < vb ? -1 : 1;
  return descending ? -cmp : cmp;
}

function sortedDrugs(rows) {
  const copy = rows.slice();
  if (state.sort === "reproducibility_adjusted_score") {
    const withRef = copy.filter((d) => d.reference_available);
    const without = copy.filter((d) => !d.reference_available);
    withRef.sort((a, b) => compare(a, b, "reproducibility_adjusted_score", state.order === "desc"));
    without.sort((a, b) => compare(a, b, "lift_ci_lower", true));
    return { withRef, without, grouped: true };
  }
  copy.sort((a, b) => compare(a, b, state.sort, state.order === "desc"));
  return { withRef: copy, without: [], grouped: false };
}

function renderList() {
  setNav("compounds");
  const rows = filteredDrugs();
  const { withRef, without, grouped } = sortedDrugs(rows);
  const pathways = [...new Set(state.drugs.map((d) => d.target_pathway).filter(Boolean))].sort();
  const nRef = state.drugs.filter((d) => d.reference_available).length;
  const nBoth = state.drugs.filter((d) => d.in_both_screens).length;
  const panelLift = state.summary?.primary_lift_two_way;
  const rankingNote = state.summary?.ranking_note || state.summary?.default_sort_note || "";

  main.innerHTML = `
    <h1>Compounds</h1>
    <p class="lede">
      ${rows.length} of ${state.drugs.length} included drugs.
      ${rankingNote}
      ${nRef} of ${state.drugs.length} have a reproducibility-adjusted reference.
      ${nBoth} are in both included sets.
    </p>
    ${
      panelLift
        ? `<p class="note">Panel 2S-Ridge − lineage-only: ${fmt(panelLift.median)} two-way [${fmtPlain(panelLift.two_way?.ci_lo)}, ${fmtPlain(panelLift.two_way?.ci_hi)}].</p>`
        : ""
    }
    <div class="toolbar">
      <label class="field grow">
        <span>Search</span>
        <input type="search" id="q" placeholder="Name or identifier" value="${escapeHtml(state.q)}">
      </label>
      <label class="field">
        <span>Pathway</span>
        <select id="pathway">
          <option value="">All pathways</option>
          ${pathways
            .map(
              (p) =>
                `<option value="${escapeHtml(p)}"${p === state.pathway ? " selected" : ""}>${escapeHtml(p)}</option>`
            )
            .join("")}
        </select>
      </label>
      <div class="field">
        <span>Screens</span>
        <button type="button" class="chip" id="both" aria-pressed="${state.both}">In both screens</button>
      </div>
      <div class="field">
        <span>Rank by</span>
        <div class="sorts" id="sorts">
          ${SORTS.map(
            (s) =>
              `<button type="button" class="chip" data-sort="${s.id}" aria-pressed="${state.sort === s.id}">${s.label}</button>`
          ).join("")}
        </div>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-sort="drug_name">Drug</th>
            <th data-sort="target_pathway">Pathway</th>
            <th data-sort="n_cell_lines">#cell</th>
            <th data-sort="spearman_lineage_only">Lineage-only</th>
            <th data-sort="spearman_two_stage_ridge">2S-Ridge</th>
            <th data-sort="${state.sort === "lift_ci_lower" ? "lift_ci_lower" : "lift_2sridge_over_lineage"}">Lift (rank lo)</th>
            <th data-sort="reproducibility_adjusted_score">Adjusted score</th>
          </tr>
        </thead>
        <tbody id="tbody"></tbody>
      </table>
    </div>
    <p class="caption">
      Rows without a CTRPv2 reproducibility-adjusted reference are muted.
      Sorting by adjusted score keeps the ${nRef} referenced compounds together;
      the remaining ${state.drugs.length - nRef} do not interleave.
      ${escapeHtml(state.summary?.interval_note || "")}
    </p>
  `;

  const tbody = document.getElementById("tbody");
  const renderRows = (list) =>
    list
      .map(
        (d) => `
      <tr class="${d.reference_available ? "" : "no-ref"}" data-id="${d.drug_id}">
        <td><strong>${escapeHtml(d.drug_name)}</strong><div class="ci">${d.drug_id}${d.in_both_screens ? ` · <span class="badge ok">both screens</span>` : ""}</div></td>
        <td>${escapeHtml(d.target_pathway || "—")}</td>
        <td class="num">${d.n_cell_lines}</td>
        <td class="num">${fmt(d.spearman_lineage_only)}</td>
        <td class="num">${fmt(d.spearman_two_stage_ridge)}</td>
        <td>${liftCell(d)}</td>
        <td>${scoreCell(d)}</td>
      </tr>`
      )
      .join("");

  if (grouped) {
    tbody.innerHTML =
      `<tr class="group-rule"><td colspan="7">${withRef.length} with a reproducibility-adjusted reference</td></tr>` +
      renderRows(withRef) +
      `<tr class="group-rule"><td colspan="7">${without.length} without a reference — not ranked on the score</td></tr>` +
      renderRows(without);
  } else {
    tbody.innerHTML = renderRows(withRef);
  }

  document.querySelectorAll("th[data-sort]").forEach((th) => {
    if (th.dataset.sort === state.sort) th.setAttribute("aria-sort", state.order === "desc" ? "descending" : "ascending");
  });

  document.getElementById("q").addEventListener("input", (e) => {
    state.q = e.target.value;
    renderList();
    document.getElementById("q").focus();
    const el = document.getElementById("q");
    el.setSelectionRange(el.value.length, el.value.length);
  });
  document.getElementById("pathway").addEventListener("change", (e) => {
    state.pathway = e.target.value;
    renderList();
  });
  document.getElementById("both").addEventListener("click", () => {
    state.both = !state.both;
    renderList();
  });
  document.getElementById("sorts").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-sort]");
    if (!btn) return;
    state.sort = btn.dataset.sort;
    state.order = "desc";
    renderList();
  });
  document.querySelector("thead").addEventListener("click", (e) => {
    const th = e.target.closest("th[data-sort]");
    if (!th) return;
    if (state.sort === th.dataset.sort) state.order = state.order === "desc" ? "asc" : "desc";
    else {
      state.sort = th.dataset.sort;
      state.order = th.dataset.sort === "drug_name" || th.dataset.sort === "target_pathway" ? "asc" : "desc";
    }
    renderList();
  });
  tbody.addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-id]");
    if (tr) location.hash = `#/drug/${tr.dataset.id}`;
  });
}

function lineageColor(name, names) {
  const i = names.indexOf(name);
  return LINEAGE_PALETTE[((i % LINEAGE_PALETTE.length) + LINEAGE_PALETTE.length) % LINEAGE_PALETTE.length];
}

function drawScatter(el, points, showLineage) {
  const lineages = [...new Set(points.map((p) => p.collapsed_lineage || "Unknown"))].sort();
  const marks = [
    Plot.ruleY([0], { stroke: "transparent" }),
    Plot.gridX({ stroke: "#d8d0c3", strokeOpacity: 0.8 }),
    Plot.gridY({ stroke: "#d8d0c3", strokeOpacity: 0.8 }),
    Plot.line(
      [
        { x: 0, y: 0 },
        { x: 1, y: 1 },
      ],
      { x: "x", y: "y", stroke: "#c3b9a8", strokeWidth: 1 }
    ),
    Plot.dot(points, {
      x: "observed_auc",
      y: "pred_2s_ridge",
      fill: (d) => lineageColor(d.collapsed_lineage || "Unknown", lineages),
      r: 3.2,
      fillOpacity: 0.78,
      title: (d) =>
        `${d.cell_line_name}\n${d.collapsed_lineage || "Unknown"}\nobserved ${fmtPlain(d.observed_auc, 3)} · 2S-Ridge ${fmtPlain(d.pred_2s_ridge, 3)}`,
    }),
  ];
  if (showLineage) {
    marks.push(
      Plot.dot(points, {
        x: "observed_auc",
        y: "pred_lineage_only",
        stroke: "#1b1916",
        fill: "none",
        r: 3,
        strokeOpacity: 0.45,
        title: (d) => `${d.cell_line_name} · lineage-only ${fmtPlain(d.pred_lineage_only, 3)}`,
      })
    );
  }
  const width = Math.max(320, el.clientWidth || 640);
  const plot = Plot.plot({
    width,
    height: 420,
    marginLeft: 48,
    marginBottom: 44,
    style: { background: "transparent", fontFamily: "IBM Plex Sans, sans-serif" },
    x: { label: "Observed AUC →", domain: [0, 1] },
    y: { label: "Predicted AUC →", domain: [0, 1] },
    marks,
  });
  el.replaceChildren(plot);
}

function renderSanity(sanity) {
  if (!sanity) return "";
  const ridge = sanity.arms?.two_stage_ridge || {};
  const lin = sanity.arms?.lineage_only || {};
  const plx =
    sanity.test === "vemurafenib_melanoma"
      ? `<p class="note">${escapeHtml(state.summary?.plx_note || "The vemurafenib check uses PLX-4720, the BRAF V600E tool analog, since GDSC2 has no compound named vemurafenib.")}</p>`
      : "";
  return `
    <h2>Sanity check</h2>
    ${plx}
    <p class="note">${escapeHtml(sanity.asserted_direction || "")}. Focal: ${escapeHtml(sanity.focal_group || "")}.</p>
    <div class="grid-2">
      <article class="card">
        <div class="stat-label">2S-Ridge</div>
        <div class="stat-value">${fmtPlain(ridge.rank_biserial, 3)}</div>
        <p class="stat-sub">Rank-biserial · n<sub>focal</sub> ${ridge.n_focal} / n<sub>rest</sub> ${ridge.n_rest}</p>
        <p class="stat-sub">${ridge.direction_holds ? "Direction holds" : "Direction does not hold"}</p>
      </article>
      <article class="card">
        <div class="stat-label">Lineage-only</div>
        <div class="stat-value">${fmtPlain(lin.rank_biserial, 3)}</div>
        <p class="stat-sub">Rank-biserial · n<sub>focal</sub> ${lin.n_focal} / n<sub>rest</sub> ${lin.n_rest}</p>
        <p class="stat-sub">${lin.direction_holds ? "Direction holds" : "Direction does not hold"}</p>
      </article>
    </div>
    ${sanity.note ? `<p class="caption">${escapeHtml(sanity.note)}</p>` : ""}
  `;
}

function renderCrossScreen(rec) {
  const ctrpTw = state.summary?.panel_lifts_two_way?.ctrp_two_stage_ridge_minus_lineage;
  const ctrpBlock = rec.ctrp_included
    ? `<article class="card">
        <div class="stat-label">CTRPv2 development</div>
        <div class="stat-value">${fmt(rec.ctrp_lift_2sridge_over_lineage)}</div>
        <p class="stat-sub">2S-Ridge − lineage-only · n = ${rec.ctrp_n_cell_lines ?? "—"}</p>
        <p class="stat-sub">Lineage-only ${fmt(rec.ctrp_spearman_lineage_only)} · 2S-Ridge ${fmt(rec.ctrp_spearman_two_stage_ridge)}</p>
        <p class="stat-sub">Two-way [${fmtPlain(rec.ctrp_lift_2sridge_over_lineage_ci_lo ?? ctrpTw?.two_way?.ci_lo)}, ${fmtPlain(rec.ctrp_lift_2sridge_over_lineage_ci_hi ?? ctrpTw?.two_way?.ci_hi)}]</p>
      </article>`
    : `<article class="card">
        <div class="stat-label">CTRPv2 development</div>
        <div class="stat-value">—</div>
        <p class="stat-sub">Not in the CTRPv2 included set.</p>
      </article>`;

  const gdscFrozen = rec.gdsc2_frozen_included
    ? `<p class="stat-sub">GDSC2 frozen lift ${fmt(rec.gdsc2_frozen_lift_2sridge_over_lineage)} · n = ${rec.gdsc2_frozen_n_cell_lines} · holdout</p>`
    : `<p class="stat-sub">GDSC2 frozen: did not meet n ≥ 20.</p>`;
  const ctrpFrozen = rec.ctrp_frozen_included
    ? `<p class="stat-sub">CTRPv2 frozen Joint-Unpen − lineage ${fmt(rec.ctrp_frozen_lift_joint_unpen_minus_lineage)} · n = ${rec.ctrp_frozen_n_cell_lines} · holdout</p>
       <p class="stat-sub">CTRPv2 frozen Joint-2P − lineage ${fmt(rec.ctrp_frozen_lift_joint_2p_minus_lineage)}</p>`
    : rec.ctrp_included
      ? `<p class="stat-sub">CTRPv2 frozen: did not meet n ≥ 20.</p>`
      : `<p class="stat-sub">CTRPv2 frozen: not in the CTRPv2 included set.</p>`;

  const gdscTw = state.summary?.primary_lift_two_way?.two_way;
  const shared = rec.in_both_screens
    ? `<article class="card">
        <div class="stat-label">Both included sets</div>
        <p class="stat-sub">GDSC2 lift ${fmt(rec.lift_2sridge_over_lineage)}</p>
        <p class="stat-sub">CTRPv2 lift ${fmt(rec.ctrp_lift_2sridge_over_lineage)}</p>
        <p class="caption">One of ${state.summary?.shared_compounds?.n ?? 72} compounds present in both included sets. Panel two-way: GDSC2 [${fmtPlain(gdscTw?.ci_lo)}, ${fmtPlain(gdscTw?.ci_hi)}] · CTRPv2 [${fmtPlain(rec.ctrp_lift_2sridge_over_lineage_ci_lo ?? ctrpTw?.two_way?.ci_lo)}, ${fmtPlain(rec.ctrp_lift_2sridge_over_lineage_ci_hi ?? ctrpTw?.two_way?.ci_hi)}].</p>
      </article>`
    : `<article class="card">
        <div class="stat-label">Both included sets</div>
        <p class="stat-sub">This compound is not in both included sets.</p>
      </article>`;

  return `
    <h2>CTRPv2 and holdout</h2>
    <div class="grid-2">
      ${ctrpBlock}
      <article class="card">
        <div class="stat-label">Holdout lifts</div>
        ${gdscFrozen}
        ${ctrpFrozen}
      </article>
    </div>
    <div class="grid-2" style="margin-top:14px">${shared}</div>
  `;
}

async function renderDetail(id) {
  setNav("drug");
  main.innerHTML = `<p class="note">Loading compound ${id}…</p>`;
  let rec;
  try {
    rec = await getJson(`/api/drugs/${id}`);
  } catch (err) {
    main.innerHTML = `<p>Could not load drug ${id}. ${escapeHtml(err.message)}</p>`;
    return;
  }
  const ref = rec.reference_available;
  const over = ref && rec.reproducibility_adjusted_score > 1;
  const points = rec.scatter?.points || [];
  const feats = rec.features?.features || [];
  const lineages = [...new Set(points.map((p) => p.collapsed_lineage || "Unknown"))].sort();

  main.innerHTML = `
    <div class="detail-head">
      <div>
        <a class="back" href="#/compounds">← Compounds</a>
        <h1>${escapeHtml(rec.drug_name)}</h1>
        <p class="lede">${escapeHtml(rec.target_pathway || "Unclassified")} · ${rec.n_cell_lines} cell lines · drug ${rec.drug_id}</p>
      </div>
    </div>
    <div class="stats">
      <article class="card"><div class="stat-label">Lineage-only</div><div class="stat-value">${fmt(rec.spearman_lineage_only)}</div></article>
      <article class="card"><div class="stat-label">2S-Ridge</div><div class="stat-value">${fmt(rec.spearman_two_stage_ridge)}</div></article>
      <article class="card"><div class="stat-label">2S-EN</div><div class="stat-value">${fmt(rec.spearman_two_stage_en)}</div></article>
      <article class="card"><div class="stat-label">B3</div><div class="stat-value">${fmt(rec.spearman_b3)}</div></article>
    </div>
    <div class="grid-2">
      <article class="card">
        <div class="stat-label">Lift, 2S-Ridge − lineage</div>
        <div class="stat-value">${fmt(rec.lift_2sridge_over_lineage)}</div>
        ${
          state.summary?.primary_lift_two_way
            ? `<p class="stat-sub">Two-way [${fmtPlain(state.summary.primary_lift_two_way.two_way?.ci_lo)}, ${fmtPlain(state.summary.primary_lift_two_way.two_way?.ci_hi)}]</p>`
            : ""
        }
        <p class="stat-sub">Rank lo ${fmt(rec.lift_ci_lower)} · ranks this list (section 3.4)</p>
      </article>
      <article class="card">
        <div class="stat-label">Reproducibility-adjusted reference</div>
        ${
          ref
            ? `<div class="stat-value">${fmtPlain(rec.reproducibility_adjusted_reference, 3)}</div>
               <p class="stat-sub">Cross-study ρ ${fmtPlain(rec.raw_rho, 3)} · reference CI [${fmtPlain(rec.reproducibility_adjusted_reference_ci_lo, 3)}, ${fmtPlain(rec.reproducibility_adjusted_reference_ci_hi, 3)}]</p>
               <p class="stat-sub">Adjusted score ${fmtPlain(rec.reproducibility_adjusted_score, 3)}${
                 over ? ` <span class="badge warn">Above 1.0</span>` : ""
               }</p>
               ${
                 over
                   ? `<p class="caption">The 2S-Ridge Spearman exceeds the reproducibility-adjusted reference. This is a ratio, not a percentage, and not a physical bound.</p>`
                   : ""
               }`
            : `<div class="stat-value">—</div><p class="stat-sub">No CTRPv2 reproducibility-adjusted reference for this compound.</p>`
        }
        <p class="caption">${escapeHtml(state.summary?.reference_note || "The reproducibility-adjusted reference is an approximation from cross-study concordance, not a physical bound.")}</p>
      </article>
    </div>
    ${renderCrossScreen(rec)}
    <h2>Predicted versus observed</h2>
    <p class="note">Filled points are 2S-Ridge. Open rings, when shown, are lineage-only. Colour is collapsed lineage. Lower AUC means more sensitive.</p>
    <label class="toggle"><input type="checkbox" id="toggle-lineage"> Show lineage-only predictions</label>
    <div class="card"><div id="scatter" class="chart"></div>
      <div class="legend">
        ${lineages
          .map(
            (name) =>
              `<span><i class="swatch" style="background:${lineageColor(name, lineages)}"></i>${escapeHtml(name)}</span>`
          )
          .join("")}
        <span><i class="swatch" style="background:transparent;box-shadow:inset 0 0 0 1px #1b1916"></i>Lineage-only</span>
      </div>
    </div>
    <h2>Stage-2 features</h2>
    <p class="note">Top 25 residual expression features by selection frequency across five folds. Both coefficient columns are shown so a gene selected in one fold is not read the same as one selected in all five.</p>
    <div class="table-wrap">
      <table class="feature-table">
        <thead>
          <tr>
            <th>Feature</th>
            <th>Type</th>
            <th>Selection</th>
            <th>Mean coef, all folds</th>
            <th>Mean coef, when selected</th>
          </tr>
        </thead>
        <tbody>
          ${feats
            .map(
              (f) => `<tr>
                <td>${escapeHtml(f.gene_id)}</td>
                <td>${escapeHtml(f.feature_type)}</td>
                <td class="num">${f.n_folds_selected} / ${f.n_folds}</td>
                <td class="num">${fmtPlain(f.mean_coefficient_all_folds, 5)}</td>
                <td class="num">${fmtPlain(f.mean_coefficient_when_selected, 5)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
    ${renderSanity(rec.sanity)}
  `;

  const scatterEl = document.getElementById("scatter");
  const toggle = document.getElementById("toggle-lineage");
  const draw = () => drawScatter(scatterEl, points, toggle.checked);
  toggle.addEventListener("change", draw);
  window.addEventListener("resize", draw, { passive: true });
  draw();
}

function ecdf(values) {
  const xs = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  return xs.map((x, i) => ({ x, y: (i + 1) / xs.length, v: x }));
}

function drawEcdf(el, distributions) {
  const rows = [];
  for (const [arm, values] of Object.entries(distributions)) {
    for (const p of ecdf(values)) rows.push({ ...p, arm: ARM_LABELS[arm] || arm, color: ARM_COLORS[arm] });
  }
  const width = Math.max(320, el.clientWidth || 640);
  const plot = Plot.plot({
    width,
    height: 380,
    marginLeft: 48,
    marginBottom: 44,
    style: { background: "transparent", fontFamily: "IBM Plex Sans, sans-serif" },
    x: { label: "Within-drug Spearman →", domain: [-0.3, 0.8] },
    y: { label: "ECDF", domain: [0, 1] },
    color: { legend: true, domain: Object.values(ARM_LABELS), range: Object.values(ARM_COLORS) },
    marks: [
      Plot.gridX({ stroke: "#d8d0c3" }),
      Plot.gridY({ stroke: "#d8d0c3" }),
      Plot.line(rows, { x: "x", y: "y", stroke: "arm", strokeWidth: 1.8 }),
    ],
  });
  el.replaceChildren(plot);
}

function drawMedians(el, medians) {
  const rows = Object.entries(ARM_LABELS).map(([key, label]) => ({
    label,
    median: medians[key]?.median ?? null,
  }));
  const width = Math.max(320, el.clientWidth || 640);
  const plot = Plot.plot({
    width,
    height: 280,
    marginLeft: 140,
    style: { background: "transparent", fontFamily: "IBM Plex Sans, sans-serif" },
    x: { label: "Panel-median Spearman →" },
    y: { label: null },
    marks: [
      Plot.gridX({ stroke: "#d8d0c3" }),
      Plot.barX(rows, { x: "median", y: "label", fill: "#16382f" }),
      Plot.text(rows, {
        x: "median",
        y: "label",
        text: (d) => fmtPlain(d.median, 3),
        dx: 8,
        textAnchor: "start",
        fill: "#1b1916",
      }),
    ],
  });
  el.replaceChildren(plot);
}

function drawQuartiles(el, quartiles) {
  const width = Math.max(320, el.clientWidth || 640);
  const plot = Plot.plot({
    width,
    height: 240,
    style: { background: "transparent", fontFamily: "IBM Plex Sans, sans-serif" },
    x: { label: "Lineage-only quartile (Q1 = weakest baseline)" },
    y: { label: "Median lift →" },
    marks: [
      Plot.gridY({ stroke: "#d8d0c3" }),
      Plot.barY(quartiles, { x: "quartile", y: "median_lift", fill: "#2a5c4e" }),
    ],
  });
  el.replaceChildren(plot);
}

function orderingTable(block, title) {
  const drugs = (block?.drugs || []).slice(0, 20);
  return `
    <article class="card">
      <h3>${escapeHtml(title)}</h3>
      <p class="caption">${escapeHtml(block?.order || "")}</p>
      <div class="table-wrap">
        <table class="feature-table">
          <thead><tr><th>#</th><th>Drug</th><th>Lift</th><th>CI lo</th><th>2S-Ridge</th></tr></thead>
          <tbody>
            ${drugs
              .map(
                (d) => `<tr data-id="${d.drug_id}">
                  <td class="num">${d.rank}</td>
                  <td><a href="#/drug/${d.drug_id}">${escapeHtml(d.drug_name)}</a></td>
                  <td class="num">${fmt(d.lift_2sridge_over_lineage)}</td>
                  <td class="num">${fmt(d.lift_ci_lo)}</td>
                  <td class="num">${fmt(d.two_stage_ridge)}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      </div>
    </article>`;
}

function twoWayCell(block) {
  if (!block) return "—";
  const tw = block.two_way || {};
  return `${fmt(block.median)} <span class="ci">two-way [${fmtPlain(tw.ci_lo)}, ${fmtPlain(tw.ci_hi)}]</span>`;
}

function drawInto(el, fn) {
  if (!el) return;
  try {
    fn(el);
  } catch (err) {
    console.error(err);
    el.innerHTML = `<p class="caption">${escapeHtml(err.message)}</p>`;
  }
}

function drawArmComparison(el, spec) {
  const rows = (spec?.rows || []).filter((r) => typeof r.median === "number");
  const domain = (spec?.order || []).map((k) => spec.labels[k] || k);
  const screens = ["GDSC2 development", "CTRPv2 development"];
  const width = Math.max(320, el.clientWidth || 720);
  const plot = Plot.plot({
    width,
    height: 380,
    marginBottom: 36,
    marginLeft: 48,
    style: { background: "transparent", fontFamily: "IBM Plex Sans, sans-serif" },
    fx: { domain, label: null },
    x: { axis: null, domain: screens },
    y: { label: "Median within-drug Spearman →" },
    color: { legend: true, domain: screens, range: ["#16382f", "#8f4a2c"] },
    marks: [
      Plot.gridY({ stroke: "#d8d0c3" }),
      Plot.ruleY([0], { stroke: "#c3b9a8" }),
      Plot.barY(rows, { fx: "label", x: "screen", y: "median", fill: "screen" }),
    ],
  });
  el.replaceChildren(plot);
}

function drawPenalty(el, spec) {
  const rows = [];
  for (const [screen, key] of [
    ["GDSC2", "gdsc2"],
    ["CTRPv2", "ctrp"],
  ]) {
    const hist = spec?.[key]?.histogram;
    if (!hist) continue;
    const edges = hist.log10_edges || [];
    const counts = hist.counts || [];
    for (let i = 0; i < counts.length; i++) {
      const y = counts[i];
      if (!y) continue;
      const x1 = 10 ** edges[i];
      const x2 = 10 ** edges[i + 1];
      if (!(x1 > 0 && x2 > x1)) continue;
      rows.push({ screen, x1, x2, y });
    }
  }
  const medians = [
    { screen: "GDSC2", median: spec?.medians_marked?.gdsc2 || 1083 },
    { screen: "CTRPv2", median: spec?.medians_marked?.ctrp || 2593 },
  ];
  const width = Math.max(320, el.clientWidth || 720);
  const plot = Plot.plot({
    width,
    height: 320,
    marginLeft: 52,
    marginBottom: 46,
    style: { background: "transparent", fontFamily: "IBM Plex Sans, sans-serif" },
    fx: { domain: ["GDSC2", "CTRPv2"], label: null },
    x: { type: "log", label: "λ_X / λ_D →" },
    y: { label: "Joint-2P fits" },
    color: { legend: true, domain: ["GDSC2", "CTRPv2"], range: ["#16382f", "#8f4a2c"] },
    marks: [
      Plot.gridY({ stroke: "#d8d0c3" }),
      Plot.rectY(rows, { fx: "screen", x1: "x1", x2: "x2", y: "y", fill: "screen" }),
      Plot.ruleX(medians, {
        fx: "screen",
        x: "median",
        stroke: "screen",
        strokeWidth: 2,
        strokeDasharray: "4 3",
      }),
    ],
  });
  el.replaceChildren(plot);
}

function renderSummary() {
  setNav("summary");
  const s = state.summary;
  const diag = s.lift_diagnostics || {};
  const bland = diag.bland_altman || {};
  const quarts = diag.lineage_quartile_stratification?.quartiles || [];
  const orders = diag.candidate_orderings || {};
  const shuffle = s.negative_controls?.v4_shuffle;
  const random = s.negative_controls?.v4_random_features;
  const nRef = s.n_reference_available_in_panel ?? 66;
  const tw = s.primary_lift_two_way;
  const hold = s.holdout || {};
  const pos = hold.ctrp_frozen?.positive_prediction;
  const neg = hold.ctrp_frozen?.negative_prediction;
  const scale = s.scale_matched_decomposition?.rows || [];
  const val = s.validation_extended || {};
  const prov = s.provenance || {};

  main.innerHTML = `
    <h1>Panel</h1>
    <p class="panel-note">${escapeHtml(s.ranking_note || s.default_sort_note || "")}</p>
    <p class="lede">
      ${s.n_drugs} included compounds on GDSC2 development.
      ${nRef} have a reproducibility-adjusted reference from CTRPv2 concordance.
      ${escapeHtml(s.reference_note || "")}
    </p>
    <article class="card">
      <div class="stat-label">2S-Ridge − lineage-only (two-way)</div>
      <div class="stat-value">${fmt(tw?.median)}</div>
      <p class="stat-sub">Two-way [${fmtPlain(tw?.two_way?.ci_lo)}, ${fmtPlain(tw?.two_way?.ci_hi)}] · ${tw?.n_positive ?? "—"} / ${s.n_drugs} compounds positive</p>
      <p class="caption">${escapeHtml(s.interval_note || "")}</p>
    </article>
    <h2>Arm comparison across both screens</h2>
    <p class="note">Median within-drug Spearman. Shared-penalty arms on the left, lineage-only as the baseline, separate-penalty arms on the right.</p>
    <div class="card"><div id="arm-compare" class="chart"></div></div>
    <h2>Scale-matched decomposition</h2>
    <p class="note">${escapeHtml(s.scale_matched_decomposition?.note || "")}</p>
    <div class="table-wrap">
      <table class="feature-table">
        <thead><tr><th>Contrast</th><th>GDSC2 two-way</th><th>CTRPv2 two-way</th></tr></thead>
        <tbody>
          ${scale
            .map(
              (row) => `<tr>
                <td>${escapeHtml(row.contrast)}</td>
                <td>${twoWayCell(row.gdsc2)}</td>
                <td>${twoWayCell(row.ctrp)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
    <h2>Penalty asymmetry</h2>
    <p class="note">Distribution of the Joint-2P expression-to-lineage penalty ratio. Dashed lines mark the medians (1,083 on GDSC2; 2,593 on CTRPv2).</p>
    <div class="card"><div id="penalty" class="chart"></div></div>
    <h2>Holdout</h2>
    <div class="grid-2">
      <article class="card">
        <h3>GDSC2 frozen (n ≥ 20)</h3>
        <p class="stat-sub">${hold.gdsc2_frozen?.n_drugs ?? 254} compounds · ${escapeHtml(hold.gdsc2_frozen?.metric || "Single within-drug Spearman.")}</p>
        <div class="stat-value">${fmt(hold.gdsc2_frozen?.lift?.median)}</div>
        <p class="stat-sub">2S-Ridge − lineage two-way [${fmtPlain(hold.gdsc2_frozen?.lift?.two_way?.ci_lo)}, ${fmtPlain(hold.gdsc2_frozen?.lift?.two_way?.ci_hi)}]</p>
        <p class="stat-sub">Lineage-only ${fmt(hold.gdsc2_frozen?.lineage_only_median)} · 2S-Ridge ${fmt(hold.gdsc2_frozen?.two_stage_ridge_median)}</p>
      </article>
      <article class="card">
        <h3>CTRPv2 pre-registered test</h3>
        <p class="stat-sub">Single use · ${hold.ctrp_frozen?.n_drugs ?? 482} compounds · commit ${escapeHtml(hold.ctrp_frozen?.preregistration_commit || "")}</p>
        <p class="caption">${escapeHtml(hold.ctrp_frozen?.metric || "")}</p>
      </article>
    </div>
    <div class="grid-2" style="margin-top:14px">
      <article class="banner hold">
        <div class="stat-label">Positive prediction · ${escapeHtml(pos?.name || "Joint-Unpen − lineage-only")}</div>
        <div class="stat-value">${fmt(pos?.median)}</div>
        <p class="stat-sub">Two-way [${fmtPlain(pos?.two_way?.ci_lo)}, ${fmtPlain(pos?.two_way?.ci_hi)}]</p>
        <p class="banner-flag">${pos?.held ? "HELD" : "FAILED PREDICTION"}</p>
      </article>
      <article class="banner fail">
        <div class="stat-label">Negative prediction · ${escapeHtml(neg?.name || "expression-ridge − lineage-only")}</div>
        <div class="stat-value">${fmt(neg?.median)}</div>
        <p class="stat-sub">Two-way [${fmtPlain(neg?.two_way?.ci_lo)}, ${fmtPlain(neg?.two_way?.ci_hi)}]</p>
        <p class="banner-flag">${neg?.held ? "HELD" : "FAILED PREDICTION"}</p>
      </article>
    </div>
    <p class="note">The conjunctive criterion failed: the negative prediction’s two-way interval includes zero.</p>
    <h2>Six-arm medians</h2>
    <div class="card"><div id="medians" class="chart"></div></div>
    <h2>Within-drug Spearman</h2>
    <p class="note">Empirical distribution functions of the 266 within-drug fold-averaged Spearmans.</p>
    <div class="card"><div id="ecdf" class="chart"></div></div>
    <h2>Does lift just mark a weak lineage baseline?</h2>
    <div class="grid-2">
      <article class="card">
        <div class="stat-label">Bland–Altman Spearman</div>
        <div class="stat-value">${fmt(bland.spearman)}</div>
        <p class="stat-sub">lift vs (2S-Ridge + lineage-only) / 2 · p = ${bland.pvalue ? Number(bland.pvalue).toExponential(2) : "—"}</p>
        <p class="caption">Uncoupled form. A positive value means lift is larger where the two-arm average is larger, not where the lineage baseline is weak.</p>
      </article>
      <article class="card">
        <div class="stat-label">Coupled Spearman, for contrast</div>
        <div class="stat-value">${fmt(diag.lift_vs_lineage_only_coupled?.spearman)}</div>
        <p class="stat-sub">lift vs lineage-only</p>
        <p class="caption">Coupled and uninterpretable on its own: lift contains lineage-only by construction.</p>
      </article>
    </div>
    <h2>Lift by lineage-only quartile</h2>
    <p class="note">Median lift rises from the weakest lineage baseline (Q1) to the strongest (Q4).</p>
    <div class="card"><div id="quartiles" class="chart"></div></div>
    <div class="table-wrap" style="margin-top:14px">
      <table class="feature-table">
        <thead>
          <tr><th>Quartile</th><th>n</th><th>Lineage-only range</th><th>Median lift</th><th>Win rate</th></tr>
        </thead>
        <tbody>
          ${quarts
            .map(
              (q) => `<tr>
                <td>${q.quartile}</td>
                <td class="num">${q.n_drugs}</td>
                <td class="num">${fmtPlain(q.lineage_only_range?.[0])} – ${fmtPlain(q.lineage_only_range?.[1])}</td>
                <td class="num">${fmt(q.median_lift)}</td>
                <td class="num">${fmtPlain(q.win_rate, 3)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
    <h2>Pathway-stratified lift</h2>
    <p class="note">Mechanism annotation (TARGET_PATHWAY), n ≥ 10. Not evidence of a defined molecular biomarker.</p>
    <div class="table-wrap">
      <table class="feature-table">
        <thead>
          <tr>
            <th>Pathway</th><th>n</th><th>Lineage-only</th><th>2S-Ridge</th><th>Median lift</th><th>Ridge &gt; lineage</th>
          </tr>
        </thead>
        <tbody>
          ${(s.pathway_stratified || [])
            .map(
              (p) => `<tr>
                <td>${escapeHtml(p.target_pathway)}</td>
                <td class="num">${p.n_drugs}</td>
                <td class="num">${fmt(p.median_lineage_only)}</td>
                <td class="num">${fmt(p.median_two_stage_ridge)}</td>
                <td class="num">${fmt(p.median_lift_2sridge_over_lineage)}</td>
                <td class="num">${p.n_ridge_gt_lineage}/${p.n_drugs}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>
    <h2>Validation</h2>
    <p class="note">Negative controls, general chemosensitivity, and leave-one-drug-out centring.</p>
    <div class="grid-2">
      <article class="card">
        <h3>Cell-line main effect removed</h3>
        <div class="stat-value">${fmt(val.general_chemosensitivity?.lift_after_removing_cell_main_effect)}</div>
        <p class="stat-sub">Original lift ${fmt(val.general_chemosensitivity?.original_lift)}</p>
        <p class="caption">${escapeHtml(val.general_chemosensitivity?.note || "Lift rises to +0.137 when the cell-line main effect is removed.")}</p>
      </article>
      <article class="card">
        <h3>Leave-one-drug-out centring</h3>
        <div class="stat-value">${fmt(val.leave_one_drug_out_centring?.leave_one_drug_out_lift)}</div>
        <p class="stat-sub">Uncentred ${fmt(val.leave_one_drug_out_centring?.original_lift)} · all-drug centring ${fmt(val.leave_one_drug_out_centring?.all_drug_centring_lift)}</p>
      </article>
    </div>
    <h2>Negative controls</h2>
    <p class="note">The lift should collapse when labels are permuted or residual expression is replaced by noise.</p>
    <div class="grid-2">
      ${[shuffle, random]
        .filter(Boolean)
        .map(
          (c) => `<article class="card">
            <h3>${escapeHtml(c.run_id)}</h3>
            <p class="caption">${escapeHtml(c.note || "")}</p>
            <p class="stat-sub">Lineage-only median ${fmt(c.arms?.lineage_only?.median)}</p>
            <p class="stat-sub">2S-Ridge median ${fmt(c.arms?.two_stage_ridge?.median)}</p>
            <p class="stat-sub">2S-EN median ${fmt(c.arms?.two_stage_en?.median)}</p>
            <p class="stat-sub">Lift 2S-Ridge − lineage ${fmt(c.lifts?.lift_two_stage_ridge_minus_lineage?.median)}</p>
            <p class="stat-sub">Lift 2S-EN − lineage ${fmt(c.lifts?.lift_two_stage_en_minus_lineage?.median)}</p>
          </article>`
        )
        .join("")}
    </div>
    <h2>Three candidate orderings</h2>
    <p class="note">
      ${escapeHtml(s.ranking_note || "")}
      Rank correlation of raw lift vs lower-bound orderings:
      ${fmt(orders.lift_ci_lower?.rank_correlation_with_lift_ordering?.spearman)}.
    </p>
    <div class="grid-3">
      ${orderingTable(orders.lift_ci_lower, "Lift CI lower bound")}
      ${orderingTable(orders.lift, "Raw lift")}
      ${orderingTable(orders.two_stage_ridge, "2S-Ridge Spearman")}
    </div>
    <footer class="provenance">
      <h2>Provenance</h2>
      <p class="caption">Bundle ${escapeHtml(prov.bundle_build_utc || s.bundle_build_utc || "")} · git ${escapeHtml(prov.git_commit || s.git_commit || "—")}</p>
      <ul>
        ${(prov.items || [])
          .map((it) => `<li><span class="num">${escapeHtml(it.run_id)}</span> — ${escapeHtml(it.quantity)}</li>`)
          .join("")}
      </ul>
    </footer>
  `;

  drawInto(document.getElementById("arm-compare"), (el) => drawArmComparison(el, s.arm_comparison || {}));
  drawInto(document.getElementById("penalty"), (el) => drawPenalty(el, s.penalty_asymmetry || {}));
  drawInto(document.getElementById("medians"), (el) => drawMedians(el, s.panel_medians || {}));
  drawInto(document.getElementById("ecdf"), (el) => drawEcdf(el, s.spearman_distributions || {}));
  drawInto(document.getElementById("quartiles"), (el) => drawQuartiles(el, quarts));

  main.querySelectorAll("tr[data-id]").forEach((tr) => {
    tr.style.cursor = "pointer";
    tr.addEventListener("click", (e) => {
      if (e.target.closest("a")) return;
      location.hash = `#/drug/${tr.dataset.id}`;
    });
  });
}

async function render() {
  const r = route();
  thesisEl.textContent = state.summary?.thesis || THESIS;
  if (r.name === "summary") return renderSummary();
  if (r.name === "drug") return renderDetail(r.id);
  return renderList();
}

async function boot() {
  thesisEl.textContent = THESIS;
  try {
    const [summary, drugsPayload] = await Promise.all([getJson("/api/summary"), getJson("/api/drugs")]);
    state.summary = summary;
    state.drugs = drugsPayload.drugs;
    state.sort = summary.default_sort?.field || "lift_ci_lower";
    state.order = "desc";
    thesisEl.textContent = summary.thesis || THESIS;
    const foot = document.getElementById("provenance-line");
    if (foot) {
      const built = summary.bundle_build_utc || summary.provenance?.bundle_build_utc || "";
      const commit = summary.git_commit || summary.provenance?.git_commit || "—";
      foot.textContent = `Reads a cached results bundle. No modelling runs in this app. Bundle ${built} · git ${commit}.`;
    }
  } catch (err) {
    main.innerHTML = `<p>Could not load the results bundle. ${escapeHtml(err.message)}</p>`;
    return;
  }
  window.addEventListener("hashchange", () => {
    render();
  });
  render();
}

boot();
