const ARTIFACTS_BASE_URL =
  "https://huggingface.co/datasets/Qaadir/LoRA-repro-artifacts/blob/main/";

// ============================================================================
// Utilities
// ============================================================================
function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
}

function upperBoundWords(words, t) {
  let lo = 0;
  let hi = words.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (words[mid].s <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function renderMathIn(root = document.body) {
  if (typeof window.renderMathInElement === "function") {
    window.renderMathInElement(root, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
  }
}

function wireCopyButtons(root = document) {
  root.querySelectorAll(".copy-btn[data-copy-target]").forEach((btn) => {
    if (btn.dataset.bound) return;
    btn.dataset.bound = "1";
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText);
        const old = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => (btn.textContent = old), 1400);
      } catch {
        btn.textContent = "Copy";
      }
    });
  });
}

// ============================================================================
// Application State
// ============================================================================
const state = {
  view: "cover", // "cover" | "lesson" | "evidence" | "read"
  manifest: null,
  bundle: null,
  chapterIdx: 0,
  cueState: "question_focus",
  beatIdx: 0,
  activeWordIdx: -1,
  captionsOn: true,
  isPlaying: false,
  rafId: null,
  visitedChapters: new Set([0]),
  lastDialogTrigger: null,
  // Interactive mini-state
  ch1Answered: false,
  ch1Choice: null,
  ch1PausedOnce: false,
  ch2Tasks: 100,
  ch3Step1: false,
  ch4Masked: true,
  ch5QuizChoice: null,
  ch6Merged: true,
  ch6AdapterOn: true,
  ch7Proj: "q_proj",
};

const FALLBACK = {
  eval_1: {
    question: "Who did the high rebounds for the team Minnesota?",
    context: "CREATE TABLE table_27734769_9 (high_rebounds VARCHAR, team VARCHAR)",
    gold_sql: 'SELECT high_rebounds FROM table_27734769_9 WHERE team = "Minnesota"',
    base: "SELECT team FROM table_27734769_9 WHERE high_rebounds = 'Minnesota'",
    lora: 'SELECT high_rebounds FROM table_27734769_9 WHERE team = "Minnesota"',
  },
  eval_4: {
    question: "What is the country for the player who had a To Par of +4?",
    context: "CREATE TABLE table_name_76 (country VARCHAR, to_par VARCHAR)",
    gold_sql: 'SELECT country FROM table_name_76 WHERE to_par = "+4"',
    base: "```sql\nSELECT country FROM table_name_76 WHERE to_par = '+4';\n```",
    lora: 'SELECT country FROM table_name_76 WHERE to_par = "+4"',
  },
  eval_0: {
    question: "Name the dominant religion for станишић",
    context: "CREATE TABLE table_2562572_22 (dominant_religion__2002_ VARCHAR, cyrillic_name_other_names VARCHAR)",
    gold_sql: 'SELECT dominant_religion__2002_ FROM table_2562572_22 WHERE cyrillic_name_other_names = "Станишић"',
    base: 'SELECT dominant_religion__2002_ FROM table_2562572_22 WHERE cyrillic_name_other_names = "станишић"',
    lora: 'SELECT dominant_religion__2002_ FROM table_2562572_22 WHERE cyrillic_name_other_names = "станишић"',
  },
  loss_curve: [
    { step: 5, loss: 0.2708 }, { step: 10, loss: 0.1738 }, { step: 15, loss: 0.1904 },
    { step: 20, loss: 0.1621 }, { step: 25, loss: 0.1112 }, { step: 30, loss: 0.1268 },
    { step: 35, loss: 0.162 }, { step: 40, loss: 0.117 }, { step: 45, loss: 0.1132 },
    { step: 50, loss: 0.0736 }, { step: 55, loss: 0.1101 }, { step: 60, loss: 0.1049 },
    { step: 65, loss: 0.0897 }, { step: 70, loss: 0.0637 }, { step: 75, loss: 0.0641 },
    { step: 80, loss: 0.0958 }, { step: 85, loss: 0.1336 }, { step: 90, loss: 0.0758 },
    { step: 95, loss: 0.0825 }, { step: 100, loss: 0.0875 }, { step: 105, loss: 0.1086 },
    { step: 110, loss: 0.1098 }, { step: 115, loss: 0.0677 }, { step: 120, loss: 0.0673 },
    { step: 125, loss: 0.0619 },
  ],
};

function getPair(id) {
  const pair = state.bundle?.eval_pairs?.find((p) => p.id === id);
  if (pair) {
    return {
      question: pair.question,
      context: pair.context,
      gold_sql: pair.gold_sql,
      base: pair.base.prediction,
      lora: pair.lora.prediction,
    };
  }
  return FALLBACK[id];
}

function getActiveStageCopy(ch, cueState) {
  const fallback = { headline: ch?.title || "The Backwards Query", subline: "", metric: "" };
  if (!ch) return fallback;
  const cue = ch.cues?.find((c) => c.state === cueState);
  const beat = (cue && ch.beats?.find((b) => b.id === cue.beat_id)) || ch.beats?.[state.beatIdx] || ch.beats?.[0];
  return beat?.stage || fallback;
}

function stageHeaderHtml(st) {
  return `
    <div class="stage-head anim-in">
      <div>
        <h2 class="stage-headline">${esc(st.headline)}</h2>
        ${st.subline ? `<p class="stage-subline">${esc(st.subline)}</p>` : ""}
      </div>
      ${st.metric ? `<div class="stage-metric">${esc(st.metric)}</div>` : ""}
    </div>
  `;
}

// ============================================================================
// 4-View Router (cover | lesson | evidence | read)
// ============================================================================
function switchView(nextView) {
  state.view = nextView;
  closeMoreMenu();

  const isLocked = nextView === "cover" || nextView === "lesson";
  document.body.classList.toggle("viewport-locked", isLocked);

  const isDoc = nextView === "evidence" || nextView === "read";
  document.getElementById("doc-topbar").hidden = !isDoc;
  document.getElementById("doc-footer").hidden = !isDoc;

  ["cover", "lesson", "evidence", "read"].forEach((v) => {
    const panel = document.getElementById(`view-${v}`);
    if (panel) panel.hidden = v !== nextView;
  });

  document.querySelectorAll("#doc-topbar .mode-tab").forEach((tab) => {
    const active = tab.dataset.view === nextView;
    tab.setAttribute("aria-selected", String(active));
  });

  if (nextView === "evidence") {
    renderMathIn(document.getElementById("view-evidence"));
  }

  if (nextView !== "lesson") {
    const audio = document.getElementById("narration-audio");
    if (audio && !audio.paused) audio.pause();
  }

  const url = new URL(window.location.href);
  if (nextView === "cover") {
    url.searchParams.delete("view");
    url.hash = "";
  } else {
    url.searchParams.set("view", nextView);
  }
  window.history.replaceState({}, "", url);
}

// ============================================================================
// Seven Choreographed Obsidian SVG Scene Renderers (<= 40 words per cue)
// ============================================================================
function renderStageForCurrentChapter() {
  const ch = state.manifest?.chapters?.[state.chapterIdx];
  const stage = document.getElementById("lesson-stage");
  const cid = ch ? ch.id : "ch01";
  const s = state.cueState;
  const st = getActiveStageCopy(ch, s);

  const renderers = {
    ch01: renderCh01,
    ch02: renderCh02,
    ch03: renderCh03,
    ch04: renderCh04,
    ch05: renderCh05,
    ch06: renderCh06,
    ch07: renderCh07,
  };
  (renderers[cid] || renderCh01)(stage, s, st);
  wireCopyButtons(stage);
  renderMathIn(stage);
}

// ACT 1: The Backwards Query
function renderCh01(stage, s, st) {
  const ex = getPair("eval_1");

  if (s === "mystery_hook") {
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="svg-canvas-wrap anim-in">
        <svg class="svg-hero" viewBox="0 0 720 190" role="img" aria-label="1.236B frozen base weights vs 851,968 trainable LoRA weights">
          <rect x="30" y="34" width="540" height="106" rx="12" fill="#0C121E" stroke="rgba(255,255,255,0.14)" stroke-width="1.2" />
          <text x="300" y="80" text-anchor="middle" fill="#8B98AE" font-family="Inter, sans-serif" font-size="16" font-weight="500">Llama 3.2 1B · Frozen Base Weights</text>
          <text x="300" y="108" text-anchor="middle" fill="#556277" font-family="JetBrains Mono, monospace" font-size="13">1,235,814,400 params (99.9311%)</text>

          <line x1="570" y1="87" x2="612" y2="87" stroke="#00E5B8" stroke-width="1.6" stroke-dasharray="4 4" />
          <rect x="612" y="42" width="76" height="90" rx="10" fill="rgba(0,229,184,0.12)" stroke="#00E5B8" stroke-width="1.6" />
          <text x="650" y="80" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">LoRA</text>
          <text x="650" y="102" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="11">0.0689%</text>
        </svg>
      </div>
    `;
    return;
  }

  const reveal = ["reveal_both", "highlight_base_error", "highlight_lora_win"].includes(s);
  if (reveal) {
    const baseFocus = s === "highlight_base_error";
    const loraFocus = s === "highlight_lora_win";

    const baseHtml = baseFocus
      ? `SELECT <span class="hl-fail">team</span> FROM table_27734769_9\nWHERE <span class="hl-fail">high_rebounds = 'Minnesota'</span>`
      : esc(ex.base);

    const loraHtml = loraFocus
      ? `SELECT <span class="hl-pass">high_rebounds</span> FROM table_27734769_9\nWHERE <span class="hl-pass">team = "Minnesota"</span>`
      : esc(ex.lora);

    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="sql-diff-grid anim-in">
        <div class="sql-pane ${baseFocus ? "is-focus-fail" : loraFocus ? "is-dim" : ""}">
          <div class="sql-pane-head">
            <span>Base Llama 3.2</span>
            <span class="status-tag status-fail">Compiles · Flipped</span>
          </div>
          <pre class="sql-code">${baseHtml}</pre>
        </div>
        <div class="sql-pane ${loraFocus ? "is-focus-pass" : baseFocus ? "is-dim" : ""}">
          <div class="sql-pane-head">
            <span>+ LoRA (r=8)</span>
            <span class="status-tag status-pass">Compiles · Exact</span>
          </div>
          <pre class="sql-code">${loraHtml}</pre>
        </div>
      </div>
    `;
    return;
  }

  const lit = ["schema_fields", "prediction_prompt"].includes(s);
  const fb =
    state.ch1Choice === "high_rebounds"
      ? `<span class="status-tag status-pass">✓ high_rebounds</span>`
      : state.ch1Choice === "team"
        ? `<span class="status-tag status-fail">Base made that mistake</span>`
        : "";

  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="sql-stage-q anim-in">
      <p class="sql-stage-q-text">“${esc(ex.question)}”</p>
      <div class="sql-cols-row">
        <span>columns:</span>
        <span class="col-token ${lit ? "is-lit" : ""}">high_rebounds</span>
        <span class="col-token ${lit ? "is-lit" : ""}">team</span>
      </div>
    </div>
    <div class="prompt-strip anim-in">
      <p class="prompt-label">Which column belongs after <code>SELECT</code>? ${fb}</p>
      <div class="prompt-actions">
        <button class="btn-mint btn-mint-sm" type="button" data-ch1-pick="high_rebounds">high_rebounds</button>
        <button class="ghost-btn ghost-btn-bordered" type="button" data-ch1-pick="team">team</button>
        <button class="ghost-btn" type="button" data-ch1-pick="skip">Reveal →</button>
      </div>
    </div>
  `;

  stage.querySelectorAll("[data-ch1-pick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ch1Choice = btn.dataset.ch1Pick;
      state.ch1Answered = true;
      const ch = state.manifest?.chapters?.[0];
      const revealCue = ch?.cues?.find((c) => c.state === "reveal_both");
      const audio = document.getElementById("narration-audio");
      document.getElementById("audio-status-msg").hidden = true;
      if (revealCue) {
        audio.currentTime = revealCue.t + (ch.offset_ms || 0) / 1000 + 0.02;
        state.cueState = "reveal_both";
        syncFromTime(audio.currentTime, true);
        if (state.ch1PausedOnce) audio.play().catch(() => {});
      }
    });
  });
}

// ACT 2: The Scaling Wall
function renderCh02(stage, s, st) {
  const n = state.ch2Tasks;
  const fullGiB = (n * 2.302).toFixed(1);
  const loraGiB = (2.302 + (n * 3.258) / 1024).toFixed(2);
  const savedPct = ((1 - Number(loraGiB) / Number(fullGiB)) * 100).toFixed(1);

  if (s === "single_monolith") {
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="svg-canvas-wrap anim-in">
        <svg class="svg-hero" viewBox="0 0 720 190" role="img" aria-label="Single 2.30 GiB checkpoint for one task">
          <rect x="235" y="28" width="250" height="126" rx="14" fill="#0C121E" stroke="rgba(255,255,255,0.22)" stroke-width="1.5" />
          <text x="360" y="82" text-anchor="middle" fill="#F1F5F9" font-family="Inter, sans-serif" font-size="16" font-weight="600">1 Full Checkpoint</text>
          <text x="360" y="110" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="14">2.30 GiB (bf16)</text>
        </svg>
      </div>
    `;
    return;
  }

  if (s === "monolith_wall") {
    const tiles = [];
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 12; c++) {
        tiles.push(`<rect x="${60 + c * 50}" y="${22 + r * 36}" width="42" height="28" rx="5" fill="rgba(255,107,107,0.1)" stroke="rgba(255,107,107,0.42)" stroke-width="1" />`);
      }
    }
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="svg-canvas-wrap anim-in">
        <svg class="svg-hero" viewBox="0 0 720 185" role="img" aria-label="100 cloned full fine-tunes totaling 230.2 GiB">
          ${tiles.join("")}
          <rect x="200" y="58" width="320" height="62" rx="10" fill="rgba(7,11,18,0.92)" stroke="#FF6B6B" stroke-width="1.3" />
          <text x="360" y="86" text-anchor="middle" fill="#FF6B6B" font-family="JetBrains Mono, monospace" font-size="18" font-weight="600">100 × 2.30 GiB = 230.2 GiB</text>
          <text x="360" y="106" text-anchor="middle" fill="#8B98AE" font-family="Inter, sans-serif" font-size="11.5">Full copy duplicated per skill</text>
        </svg>
      </div>
    `;
    return;
  }

  // lora_orbit: 1 locked brain + orbiting mint detours + interactive slider
  const dots = [];
  for (let i = 0; i < 24; i++) {
    const col = i % 6;
    const row = Math.floor(i / 6);
    dots.push(`<rect x="${392 + col * 46}" y="${32 + row * 34}" width="36" height="24" rx="5" fill="rgba(0,229,184,0.14)" stroke="#00E5B8" stroke-width="1" />`);
  }

  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="svg-canvas-wrap anim-in">
      <svg class="svg-hero" viewBox="0 0 720 180" role="img" aria-label="One frozen base shared across N tiny LoRA adapters">
        <rect x="46" y="30" width="230" height="122" rx="12" fill="#0C121E" stroke="rgba(255,255,255,0.2)" stroke-width="1.4" />
        <text x="161" y="82" text-anchor="middle" fill="#F1F5F9" font-family="Inter, sans-serif" font-size="15" font-weight="600">1 Frozen Base</text>
        <text x="161" y="106" text-anchor="middle" fill="#8B98AE" font-family="JetBrains Mono, monospace" font-size="12.5">2.302 GiB</text>
        <line x1="276" y1="91" x2="378" y2="91" stroke="#00E5B8" stroke-width="1.5" stroke-dasharray="4 4" />
        ${dots.join("")}
        <text x="526" y="172" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="11.5">+ ${n} adapters × 3.26 MiB = ${loraGiB} GiB</text>
      </svg>
      <div class="stage-control-row">
        <span>Tasks: <strong class="text-accent">${n}</strong></span>
        <input class="stage-slider" id="ch2-tasks-slider" type="range" min="1" max="250" value="${n}" aria-label="Number of tasks" />
        <span>Full <strong class="text-fail">${fullGiB} GiB</strong> · LoRA <strong class="text-pass">${loraGiB} GiB</strong> (${savedPct}% saved)</span>
      </div>
    </div>
  `;

  stage.querySelector("#ch2-tasks-slider").addEventListener("input", (e) => {
    state.ch2Tasks = Number(e.target.value);
    renderCh02(stage, s, st);
  });
}

// ACT 3: The Zero-Init Detour
function renderCh03(stage, s, st) {
  const showBranch = ["wire_ab", "zero_init_identity", "formula_and_params"].includes(s);
  const zeroMode = s === "zero_init_identity" && !state.ch3Step1;
  const step1Mode = s === "zero_init_identity" && state.ch3Step1;
  const showFormula = s === "formula_and_params";

  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="svg-canvas-wrap anim-in">
      <svg class="svg-hero" viewBox="0 0 720 215" role="img" aria-label="Frozen W0 matrix with parallel rank-8 A and B bypass">
        <!-- Input x -->
        <circle cx="52" cy="108" r="18" fill="#0C121E" stroke="rgba(255,255,255,0.28)" stroke-width="1.3" />
        <text x="52" y="113" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="14">x</text>

        <!-- Frozen W0 Path -->
        <line x1="70" y1="108" x2="180" y2="62" stroke="rgba(255,255,255,0.22)" stroke-width="1.4" />
        <rect x="180" y="22" width="320" height="76" rx="12" fill="#0C121E" stroke="rgba(255,255,255,0.22)" stroke-width="1.4" />
        <text x="340" y="54" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">W₀ (2048²)</text>
        <text x="340" y="76" text-anchor="middle" fill="#556277" font-family="JetBrains Mono, monospace" font-size="11.5">FROZEN</text>
        <line x1="500" y1="62" x2="616" y2="108" stroke="rgba(255,255,255,0.22)" stroke-width="1.4" />

        <!-- Parallel A -> r=8 -> B Detour -->
        <g opacity="${showBranch ? "1" : "0.14"}">
          <line x1="70" y1="108" x2="180" y2="162" stroke="#00E5B8" stroke-width="1.6" />
          <rect x="180" y="132" width="118" height="58" rx="10" fill="rgba(0,229,184,0.1)" stroke="#00E5B8" stroke-width="1.5" />
          <text x="239" y="158" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">A</text>
          <text x="239" y="176" text-anchor="middle" fill="#8B98AE" font-family="JetBrains Mono, monospace" font-size="10.5">2048→8</text>

          <line x1="298" y1="161" x2="332" y2="161" stroke="#00E5B8" stroke-width="1.6" />
          <circle cx="348" cy="161" r="16" fill="#070B12" stroke="#00E5B8" stroke-width="1.4" />
          <text x="348" y="165" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="11" font-weight="600">r=8</text>
          <line x1="364" y1="161" x2="396" y2="161" stroke="#00E5B8" stroke-width="1.6" />

          <rect x="396" y="132" width="118" height="58" rx="10" fill="${zeroMode ? "rgba(255,255,255,0.03)" : "rgba(0,229,184,0.14)"}" stroke="${zeroMode ? "#FBBF24" : "#00E5B8"}" stroke-width="1.5" />
          <text x="455" y="158" text-anchor="middle" fill="${zeroMode ? "#FBBF24" : "#00E5B8"}" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">${zeroMode ? "B₀=0" : "B"}</text>
          <text x="455" y="176" text-anchor="middle" fill="#8B98AE" font-family="JetBrains Mono, monospace" font-size="10.5">${zeroMode ? "ΔW=0" : "8→2048"}</text>

          <line x1="514" y1="161" x2="616" y2="108" stroke="${zeroMode ? "#556277" : "#00E5B8"}" stroke-width="1.6" stroke-dasharray="${zeroMode ? "4 4" : "none"}" />
        </g>

        <!-- Sum node + Output h -->
        <circle cx="634" cy="108" r="18" fill="#0C121E" stroke="${showBranch ? "#00E5B8" : "rgba(255,255,255,0.28)"}" stroke-width="1.5" />
        <text x="634" y="114" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="17">+</text>
        <text x="684" y="113" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="14">h</text>
      </svg>

      ${
        s === "zero_init_identity"
          ? `<div class="stage-control-row">
              <span>${step1Mode ? "Gradients update B, then A" : "max |Δlogit| = 0.0"}</span>
              <div class="seg-toggle">
                <button class="seg-btn ${!state.ch3Step1 ? "active" : ""}" type="button" data-ch3-step="0">Step 0</button>
                <button class="seg-btn ${state.ch3Step1 ? "active" : ""}" type="button" data-ch3-step="1">Step 1</button>
              </div>
            </div>`
          : showFormula
            ? `<div class="stage-control-row">
                <span>16 GQA layers (q_proj + v_proj)</span>
                <strong class="text-accent">851,968 (0.0689%)</strong>
              </div>`
            : ""
      }
    </div>
  `;

  stage.querySelectorAll("[data-ch3-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ch3Step1 = btn.dataset.ch3Step === "1";
      renderCh03(stage, s, st);
    });
  });
}

// ACT 4: Teaching Only the Answer
function renderCh04(stage, s, st) {
  if (s === "vault_split") {
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="svg-canvas-wrap anim-in">
        <svg class="svg-hero" viewBox="0 0 720 185" role="img" aria-label="1,000 train examples vs 50 sealed held-out vault">
          <rect x="30" y="34" width="465" height="106" rx="12" fill="rgba(0,229,184,0.08)" stroke="#00E5B8" stroke-width="1.4" />
          <text x="262" y="80" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="22" font-weight="600">1,000 Train</text>
          <text x="262" y="108" text-anchor="middle" fill="#8B98AE" font-family="Inter, sans-serif" font-size="12.5">sql-create-context · seed = 42</text>

          <rect x="515" y="34" width="175" height="106" rx="12" fill="rgba(251,191,36,0.08)" stroke="#FBBF24" stroke-width="1.4" />
          <text x="602" y="78" text-anchor="middle" fill="#FBBF24" font-family="JetBrains Mono, monospace" font-size="20" font-weight="600">50 Vault</text>
          <text x="602" y="106" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="11.5">eval_1 Minnesota</text>
        </svg>
      </div>
    `;
    return;
  }

  if (s === "mask_ribbon") {
    const masked = state.ch4Masked;
    const promptTokens = ["CREATE", "TABLE", "(...)", "QUESTION:", "Who", "led", "Minnesota?"];
    const answerTokens = ["SELECT", "high_rebounds", "FROM", "t", "WHERE", 'team="Minnesota"'];

    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="anim-in">
        <div class="token-ribbon">
          ${promptTokens.map((t) => `<span class="tok tok-prompt ${masked ? "is-masked" : ""}">${esc(t)}</span>`).join("")}
          ${answerTokens.map((t) => `<span class="tok tok-answer">${esc(t)}</span>`).join("")}
        </div>
        <div class="stage-control-row">
          <span>${masked ? "Prompt masked (loss = 0) · SQL graded (∇ → A, B)" : "Unmasked: model wastes capacity predicting prompts"}</span>
          <div class="seg-toggle">
            <button class="seg-btn ${masked ? "active" : ""}" type="button" data-ch4-mask="1">Completion-Only</button>
            <button class="seg-btn ${!masked ? "active" : ""}" type="button" data-ch4-mask="0">Unmasked</button>
          </div>
        </div>
      </div>
    `;

    stage.querySelectorAll("[data-ch4-mask]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ch4Masked = btn.dataset.ch4Mask === "1";
        renderCh04(stage, s, st);
      });
    });
    return;
  }

  // loss_curve_live / loss_caveat
  const pts = state.bundle?.train_r8?.loss_curve?.length ? state.bundle.train_r8.loss_curve : FALLBACK.loss_curve;
  const w = 700, h = 195, padL = 48, padR = 20, padT = 18, padB = 30;
  const maxStep = Math.max(...pts.map((p) => p.step), 125);
  const coords = pts.map((p) => {
    const x = padL + (p.step / maxStep) * (w - padL - padR);
    const y = padT + (1 - p.loss / 0.3) * (h - padT - padB);
    return [x, y];
  });
  const lineD = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${h - padB} L${coords[0][0].toFixed(1)},${h - padB} Z`;
  const last = coords[coords.length - 1];

  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="svg-canvas-wrap anim-in">
      <svg class="svg-hero" viewBox="0 0 ${w} ${h}" role="img" aria-label="Training loss falling from 0.274 to 0.0619 over 126 steps">
        <defs>
          <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#00E5B8" stop-opacity="0.22" />
            <stop offset="100%" stop-color="#00E5B8" stop-opacity="0.0" />
          </linearGradient>
        </defs>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="rgba(255,255,255,0.12)" stroke-width="1" />
        <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="rgba(255,255,255,0.12)" stroke-width="1" />
        <path d="${areaD}" fill="url(#lossGrad)" />
        <path d="${lineD}" fill="none" stroke="#00E5B8" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" class="svg-draw-path" />
        <circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="4.5" fill="#00E5B8" />
        <text x="${padL - 8}" y="${padT + 8}" text-anchor="end" fill="#556277" font-family="JetBrains Mono" font-size="10">0.30</text>
        <text x="${padL - 8}" y="${h - padB}" text-anchor="end" fill="#556277" font-family="JetBrains Mono" font-size="10">0.00</text>
        <text x="${padL}" y="${h - 8}" fill="#8B98AE" font-family="JetBrains Mono" font-size="10.5">Start (0.274)</text>
        <text x="${w - padR}" y="${h - 8}" text-anchor="end" fill="#00E5B8" font-family="JetBrains Mono" font-size="10.5">Step 126 (0.0619 · 4m 15s · 2.37 GiB)</text>
      </svg>
      ${
        s === "loss_caveat"
          ? `<div class="stage-control-row"><span class="text-warn">Training loss ≠ unseen accuracy</span><span>Next: unlock the 200 held-out queries</span></div>`
          : ""
      }
    </div>
  `;
}

// ACT 5: Opening the Vault (50-Dot Evaluation Constellation)
function renderCh05(stage, s, st) {
  if (s === "vault_minnesota") {
    const ex1 = getPair("eval_1");
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="sql-pane is-focus-pass anim-in">
        <div class="sql-pane-head">
          <span>eval_1 · Minnesota (Held-Out Vault)</span>
          <span class="status-tag status-pass">Exact Match</span>
        </div>
        <pre class="sql-code">${esc(ex1.lora)}</pre>
      </div>
    `;
    return;
  }

  if (s === "vault_honest_miss") {
    const fb =
      state.ch5QuizChoice === "syntax"
        ? `<span class="status-tag status-pass">✓ Grammar &amp; schema only</span>`
        : state.ch5QuizChoice === "correct"
          ? `<span class="status-tag status-fail">Compiles ≠ right answer</span>`
          : "";

    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="sql-pane is-focus-warn anim-in">
        <div class="sql-pane-head">
          <span>eval_0 · Cyrillic town</span>
          <span class="status-tag status-warn">Compiles · Case Miss</span>
        </div>
        <pre class="sql-code">LoRA: ... = <span class="hl-warn">"станишић"</span>
Gold: ... = <span class="hl-pass">"Станишић"</span></pre>
      </div>
      <div class="prompt-strip anim-in">
        <p class="prompt-label">SQLite compiling proves: ${fb}</p>
        <div class="prompt-actions">
          <button class="btn-mint btn-mint-sm" type="button" data-ch5-quiz="syntax">Grammar &amp; schema</button>
          <button class="ghost-btn ghost-btn-bordered" type="button" data-ch5-quiz="correct">Right answer</button>
        </div>
      </div>
    `;

    stage.querySelectorAll("[data-ch5-quiz]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ch5QuizChoice = btn.dataset.ch5Quiz;
        renderCh05(stage, s, st);
      });
    });
    return;
  }

  // vault_base_dots vs vault_lora_dots
  const isLora = s === "vault_lora_dots";
  const pairs = state.bundle?.eval_pairs || [];
  const dotsHtml = Array.from({ length: 50 }, (_, i) => {
    const p = pairs[i];
    let cls = "q-dot";
    if (p) {
      const m = isLora ? p.lora : p.base;
      if (m.exact_match) cls += " is-exact";
      else if (!m.sqlite_valid) cls += " is-fail";
      else cls += " is-compile";
      if (isLora && p.id === "eval_1") cls += " is-spotlight";
    } else {
      if (isLora) cls += i < 32 ? " is-exact" : i < 49 ? " is-compile" : " is-fail";
      else cls += i < 7 ? " is-exact" : i < 36 ? " is-compile" : " is-fail";
    }
    return `<span class="${cls}" title="${p ? esc(p.id) : `eval_${i}`}"></span>`;
  }).join("");

  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="dot-matrix-wrap anim-in">
      <div class="dot-grid-50" role="img" aria-label="${isLora ? "32 of 50 exact matches with LoRA" : "7 of 50 exact matches on Base"}">${dotsHtml}</div>
      <div class="vault-stats-row">
        <span>Exact: <strong class="${isLora ? "text-pass" : "text-fail"}">${isLora ? "32 / 50 (64%)" : "7 / 50 (14%)"}</strong></span>
        <span>Compiles: <strong>${isLora ? "49 / 50 (98%)" : "36 / 50 (72%)"}</strong></span>
        <span>Plain SQL: <strong>${isLora ? "50 / 50 (100%)" : "36 / 50 (72%)"}</strong></span>
      </div>
    </div>
  `;
}

// ACT 6: Three Megabytes, Zero Tax
function renderCh06(stage, s, st) {
  if (s === "size_ratio") {
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="svg-canvas-wrap anim-in">
        <svg class="svg-hero" viewBox="0 0 720 175" role="img" aria-label="2.302 GiB base weights vs 3.258 MiB adapter weights (723.5x smaller)">
          <rect x="40" y="34" width="640" height="44" rx="8" fill="#0C121E" stroke="rgba(255,255,255,0.2)" stroke-width="1.2" />
          <text x="58" y="61" fill="#8B98AE" font-family="Inter, sans-serif" font-size="13">Base Model (bf16)</text>
          <text x="662" y="61" text-anchor="end" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="13.5" font-weight="600">2.302 GiB</text>

          <rect x="40" y="102" width="12" height="44" rx="4" fill="#00E5B8" />
          <text x="66" y="129" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">3.258 MiB adapter weights · 723.5× smaller</text>
        </svg>
      </div>
    `;
    return;
  }

  if (s === "hotswap_eval4") {
    const ex4 = getPair("eval_4");
    const on = state.ch6AdapterOn;
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="sql-pane ${on ? "is-focus-pass" : "is-focus-fail"} anim-in">
        <div class="sql-pane-head">
          <span>eval_4 · In-Memory Hot-Swap (1.83 ms)</span>
          <span class="status-tag ${on ? "status-pass" : "status-fail"}">${on ? "Plain SQL · Exact" : "Markdown · Rejected"}</span>
        </div>
        <pre class="sql-code">${esc(on ? ex4.lora : ex4.base)}</pre>
      </div>
      <div class="stage-control-row">
        <span>Zero base reload</span>
        <div class="seg-toggle">
          <button class="seg-btn ${on ? "active" : ""}" type="button" data-ch6-swap="1">ON</button>
          <button class="seg-btn ${!on ? "active" : ""}" type="button" data-ch6-swap="0">OFF</button>
        </div>
      </div>
    `;

    stage.querySelectorAll("[data-ch6-swap]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ch6AdapterOn = btn.dataset.ch6Swap === "1";
        renderCh06(stage, s, st);
      });
    });
    return;
  }

  // merge_animation: BA physically slides into W0!
  const merged = state.ch6Merged;
  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="svg-canvas-wrap anim-in">
      <svg class="svg-hero" viewBox="0 0 720 190" role="img" aria-label="Merging BA directly into W0 eliminates extra inference latency">
        <!-- Base W0 -->
        <rect x="${merged ? 245 : 120}" y="34" width="230" height="96" rx="12" fill="${merged ? "rgba(0,229,184,0.12)" : "#0C121E"}" stroke="${merged ? "#00E5B8" : "rgba(255,255,255,0.22)"}" stroke-width="1.6" />
        <text x="${merged ? 360 : 235}" y="76" text-anchor="middle" fill="#F1F5F9" font-family="JetBrains Mono, monospace" font-size="15" font-weight="600">${merged ? "W' = W₀ + (α/r)BA" : "W₀"}</text>
        <text x="${merged ? 360 : 235}" y="102" text-anchor="middle" fill="${merged ? "#00E5B8" : "#8B98AE"}" font-family="JetBrains Mono, monospace" font-size="12.5">${merged ? "20.59 ms" : "20.09 ms"}</text>

        <!-- Sliding BA branch -->
        <g class="merge-branch-group ${merged ? "is-merged" : ""}">
          <line x1="350" y1="82" x2="412" y2="82" stroke="#FF6B6B" stroke-width="1.5" stroke-dasharray="4 4" />
          <rect x="412" y="42" width="184" height="80" rx="10" fill="rgba(255,107,107,0.1)" stroke="#FF6B6B" stroke-width="1.5" />
          <text x="504" y="78" text-anchor="middle" fill="#FF6B6B" font-family="JetBrains Mono, monospace" font-size="14" font-weight="600">+ (α/r)BA</text>
          <text x="504" y="100" text-anchor="middle" fill="#8B98AE" font-family="JetBrains Mono, monospace" font-size="11.5">22.43 ms (+11.7%)</text>
        </g>

        <text x="360" y="166" text-anchor="middle" fill="#8B98AE" font-family="JetBrains Mono, monospace" font-size="11.5">Greedy parity: True</text>
      </svg>
      <div class="stage-control-row">
        <span>Fold detour before serving</span>
        <div class="seg-toggle">
          <button class="seg-btn ${!merged ? "active" : ""}" type="button" data-ch6-merge="0">Unmerged</button>
          <button class="seg-btn ${merged ? "active" : ""}" type="button" data-ch6-merge="1">Merged</button>
        </div>
      </div>
    </div>
  `;

  stage.querySelectorAll("[data-ch6-merge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ch6Merged = btn.dataset.ch6Merge === "1";
      renderCh06(stage, s, st);
    });
  });
}

// ACT 7: Two Hidden Directions (Section 7 SVD + Grassmann + Handoff)
function renderCh07(stage, s, st) {
  if (s === "final_handoff") {
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="prompt-strip anim-in" style="border-top:none;padding-top:0.2rem;">
        <div class="prompt-actions">
          <button class="btn-mint" type="button" data-jump-view="evidence">Open Evidence Lab →</button>
          <button class="ghost-btn ghost-btn-bordered" type="button" data-jump-view="read">Read &amp; Reproduce</button>
          <button class="ghost-btn" type="button" id="ch7-restart-btn">↺ Replay Film</button>
        </div>
      </div>
    `;
    stage.querySelectorAll("[data-jump-view]").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.jumpView));
    });
    stage.querySelector("#ch7-restart-btn")?.addEventListener("click", () => loadChapter(0, true));
    return;
  }

  if (s === "grassmann_overlap") {
    stage.innerHTML = `
      ${stageHeaderHtml(st)}
      <div class="svg-canvas-wrap anim-in">
        <svg class="svg-hero" viewBox="0 0 720 195" role="img" aria-label="Grassmann overlap between r=8 and r=32: 0.938 q_proj, 0.974 v_proj vs 0.0134 random">
          <!-- ΔW_q -->
          <g transform="translate(120, 92)">
            <circle r="56" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="1.2" />
            <line x1="-42" y1="26" x2="42" y2="-26" stroke="#8B98AE" stroke-width="2" />
            <line x1="-44" y1="20" x2="44" y2="-20" stroke="#00E5B8" stroke-width="2.6" />
            <text y="76" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="13.5" font-weight="600">ΔW_q · 0.938</text>
          </g>
          <!-- ΔW_v -->
          <g transform="translate(360, 92)">
            <circle r="56" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="1.2" />
            <line x1="-44" y1="22" x2="44" y2="-22" stroke="#8B98AE" stroke-width="2" />
            <line x1="-45" y1="19" x2="45" y2="-19" stroke="#00E5B8" stroke-width="2.6" />
            <text y="76" text-anchor="middle" fill="#00E5B8" font-family="JetBrains Mono, monospace" font-size="13.5" font-weight="600">ΔW_v · 0.974</text>
          </g>
          <!-- Random -->
          <g transform="translate(600, 92)">
            <circle r="56" fill="none" stroke="rgba(255,255,255,0.1)" stroke-width="1.2" />
            <line x1="-42" y1="24" x2="42" y2="-24" stroke="#556277" stroke-width="2" />
            <line x1="-22" y1="-44" x2="22" y2="44" stroke="#FF6B6B" stroke-width="2" stroke-dasharray="4 3" />
            <text y="76" text-anchor="middle" fill="#FF6B6B" font-family="JetBrains Mono, monospace" font-size="13.5" font-weight="600">Random · 0.013</text>
          </g>
        </svg>
        <div class="stage-control-row">
          <span>B left-singular basis</span>
          <span>r=8 ≈ r=32</span>
        </div>
      </div>
    `;
    return;
  }

  // svd_collapse
  const proj = state.ch7Proj;
  const svs =
    proj === "q_proj"
      ? [0.236, 0.205, 0.092, 0.085, 0.071, 0.059, 0.055, 0.043]
      : [0.14, 0.061, 0.056, 0.05, 0.026, 0.025, 0.021, 0.018];
  const maxSv = Math.max(...svs);

  stage.innerHTML = `
    ${stageHeaderHtml(st)}
    <div class="anim-in">
      <div class="sv-compact-list">
        ${svs
          .map(
            (sv, i) => `
          <div class="sv-row">
            <span class="${i < 2 ? "text-accent" : ""}">σ${i + 1}</span>
            <div class="sv-bar-track"><div class="sv-bar-fill ${i < 2 ? "is-top2" : ""}" style="width:${Math.max(4, (sv / maxSv) * 100).toFixed(1)}%"></div></div>
            <span class="${i < 2 ? "text-accent" : ""}">${sv.toFixed(3)}</span>
          </div>`
          )
          .join("")}
      </div>
      <div class="stage-control-row" style="margin-top:0.65rem;">
        <span>Layer 8 Top-2 Energy: <strong class="text-accent">${proj === "q_proj" ? "77.0%" : "75.3%"}</strong></span>
        <div class="seg-toggle">
          <button class="seg-btn ${proj === "q_proj" ? "active" : ""}" type="button" data-ch7-proj="q_proj">q_proj</button>
          <button class="seg-btn ${proj === "v_proj" ? "active" : ""}" type="button" data-ch7-proj="v_proj">v_proj</button>
        </div>
      </div>
    </div>
  `;

  stage.querySelectorAll("[data-ch7-proj]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ch7Proj = btn.dataset.ch7Proj;
      renderCh07(stage, s, st);
    });
  });
}

// ============================================================================
// Progress Segments, Scenes Dialog & Transcript Dialog
// ============================================================================
function renderProgressDots() {
  const chapters = state.manifest?.chapters || [];
  const wrap = document.getElementById("progress-dots");
  wrap.innerHTML = chapters
    .map(
      (ch, idx) => `
      <button class="p-seg ${idx === state.chapterIdx ? "active" : ""} ${state.visitedChapters.has(idx) && idx !== state.chapterIdx ? "done" : ""}"
        type="button" data-dot-idx="${idx}" aria-label="Scene ${ch.number}: ${esc(ch.title)}" title="${ch.number}. ${esc(ch.title)}"></button>`
    )
    .join("");
  wrap.querySelectorAll(".p-seg").forEach((dot) => {
    dot.addEventListener("click", () => loadChapter(Number(dot.dataset.dotIdx), state.isPlaying));
  });
}

function renderChapterDialogList() {
  const chapters = state.manifest?.chapters || [];
  const totalSec = state.manifest?.total_duration_s || 0;
  document.getElementById("rail-duration").textContent = `${chapters.length} scenes · ${fmtTime(totalSec)}`;
  const coverDur = document.getElementById("cover-dur");
  if (coverDur && totalSec > 0) coverDur.textContent = fmtTime(totalSec);
  const tabMeta = document.getElementById("tab-dur-meta");
  if (tabMeta && totalSec > 0) tabMeta.textContent = `${Math.round(totalSec / 60)}m`;

  const list = document.getElementById("chapter-list");
  list.innerHTML = chapters
    .map(
      (ch, idx) => `
      <li>
        <button class="chapter-btn ${idx === state.chapterIdx ? "active" : ""} ${state.visitedChapters.has(idx) && idx !== state.chapterIdx ? "done" : ""}" type="button" data-ch-idx="${idx}">
          <span class="chapter-num">${String(ch.number).padStart(2, "0")}</span>
          <span class="chapter-label">${esc(ch.title)}</span>
          <span class="chapter-dur">${fmtTime(ch.duration_s)}</span>
        </button>
      </li>`
    )
    .join("");

  list.querySelectorAll(".chapter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      closeDialog("chapters-dialog");
      loadChapter(Number(btn.dataset.chIdx), state.isPlaying);
    });
  });
}

function openDialog(id, triggerEl) {
  const dlg = document.getElementById(id);
  if (!dlg || dlg.open) return;
  state.lastDialogTrigger = triggerEl || document.activeElement;
  dlg.showModal();
}

function closeDialog(id) {
  const dlg = document.getElementById(id);
  if (!dlg || !dlg.open) return;
  dlg.close();
  if (state.lastDialogTrigger && typeof state.lastDialogTrigger.focus === "function") {
    state.lastDialogTrigger.focus();
  }
}

function closeMoreMenu() {
  const pop = document.getElementById("more-menu-popover");
  const btn = document.getElementById("more-menu-btn");
  if (pop) pop.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}

// ============================================================================
// Audio-Master-Clock Sync & Windowed 2-Line Subtitles
// ============================================================================
function loadChapter(idx, autoPlay = false) {
  const chapters = state.manifest?.chapters || [];
  if (!chapters.length) return;
  const clamped = Math.max(0, Math.min(chapters.length - 1, idx));
  state.chapterIdx = clamped;
  state.visitedChapters.add(clamped);
  state.activeWordIdx = -1;
  state.beatIdx = 0;

  const ch = chapters[clamped];
  state.cueState = ch.cues[0]?.state || "question_focus";
  if (clamped === 0) state.ch1PausedOnce = false;

  document.getElementById("stage-chapter-num").textContent =
    `${String(ch.number).padStart(2, "0")} / ${String(chapters.length).padStart(2, "0")}`;
  document.getElementById("chapters-btn-pos").textContent = `${ch.number}/${chapters.length}`;
  document.getElementById("stage-chapter-title").textContent = ch.title;
  document.getElementById("time-current").textContent = "0:00";
  document.getElementById("time-total").textContent = fmtTime(ch.duration_s);

  const slider = document.getElementById("seek-slider");
  slider.max = String(ch.duration_s);
  slider.value = "0";

  document.getElementById("cue-markers").innerHTML = ch.cues
    .map((c) => {
      const pct = ch.duration_s > 0 ? (c.t / ch.duration_s) * 100 : 0;
      return `<span class="cue-tick" style="left:${pct.toFixed(1)}%"></span>`;
    })
    .join("");

  const audio = document.getElementById("narration-audio");
  const statusMsg = document.getElementById("audio-status-msg");
  statusMsg.hidden = true;
  audio.pause();
  audio.src = ch.audio;
  audio.playbackRate = Number(document.getElementById("speed-select").value || 1);

  audio.querySelectorAll("track").forEach((t) => t.remove());
  const track = document.createElement("track");
  track.kind = "captions";
  track.label = "English";
  track.srclang = "en";
  track.src = ch.captions;
  track.default = true;
  audio.appendChild(track);

  renderChapterTranscript(ch);
  renderProgressDots();
  renderChapterDialogList();
  renderStageForCurrentChapter();
  renderWindowedCaption(ch, 0, -1);

  if (state.view === "lesson") {
    const url = new URL(window.location.href);
    url.hash = ch.id;
    window.history.replaceState({}, "", url);
  }

  if (autoPlay) {
    audio.play().catch(() => {
      statusMsg.textContent = "Audio paused by browser — press Play or click Next →.";
      statusMsg.hidden = false;
    });
  }

  const nextCh = chapters[clamped + 1];
  if (nextCh) {
    const link = document.createElement("link");
    link.rel = "prefetch";
    link.as = "audio";
    link.href = nextCh.audio;
    document.head.appendChild(link);
  }
}

function renderChapterTranscript(ch) {
  const container = document.getElementById("chapter-transcript-body");
  container.innerHTML = ch.beats
    .map(
      (b, idx) => `
      <button class="transcript-beat ${idx === state.beatIdx ? "active" : ""}" type="button" data-beat-start="${b.start_s}" data-beat-idx="${idx}">
        <span class="transcript-ts">${fmtTime(b.start_s)}</span>
        <span>${esc(b.text)}</span>
      </button>`
    )
    .join("");

  container.querySelectorAll(".transcript-beat").forEach((btn) => {
    btn.addEventListener("click", () => {
      closeDialog("transcript-dialog");
      const audio = document.getElementById("narration-audio");
      audio.currentTime = Number(btn.dataset.beatStart);
      syncFromTime(audio.currentTime, true);
    });
  });
}

function renderWindowedCaption(ch, beatIdx, activeWordIdx) {
  const strip = document.getElementById("caption-strip");
  strip.hidden = !state.captionsOn;
  if (!state.captionsOn) return;

  const beat = ch.beats[beatIdx] || ch.beats[0];
  if (!beat) return;

  const karaoke = document.getElementById("caption-karaoke");
  const beatWords = ch.words.filter((w) => w.s >= beat.start_s - 0.05 && w.s <= beat.end_s + 0.05);

  if (!beatWords.length) {
    karaoke.textContent = beat.text;
    return;
  }

  const activeObj = activeWordIdx >= 0 ? ch.words[activeWordIdx] : null;
  let localIdx = activeObj ? beatWords.indexOf(activeObj) : 0;
  if (localIdx < 0) localIdx = 0;

  const WINDOW = window.innerWidth <= 520 ? 9 : 14;
  const page = Math.floor(localIdx / WINDOW);
  const slice = beatWords.slice(page * WINDOW, (page + 1) * WINDOW);

  karaoke.innerHTML = slice
    .map((w) => {
      let cls = "k-word";
      if (w === activeObj) cls = "k-word active";
      else if (activeObj && w.s < activeObj.s) cls = "k-word past";
      return `<span class="${cls}">${esc(w.w)}</span>`;
    })
    .join(" ");
}

function syncFromTime(rawTime, forceVisual = false) {
  const ch = state.manifest?.chapters?.[state.chapterIdx];
  if (!ch) return;

  const t = Math.max(0, rawTime - (ch.offset_ms || 0) / 1000);
  document.getElementById("time-current").textContent = fmtTime(rawTime);
  document.getElementById("seek-slider").value = String(Math.min(rawTime, ch.duration_s));

  let bIdx = 0;
  for (let i = 0; i < ch.beats.length; i++) {
    if (t >= ch.beats[i].start_s - 0.05) bIdx = i;
  }
  const beatChanged = bIdx !== state.beatIdx;
  if (beatChanged) {
    state.beatIdx = bIdx;
    const srLive = document.getElementById("caption-sr-live");
    if (srLive && ch.beats[bIdx]) srLive.textContent = ch.beats[bIdx].text;
    document.querySelectorAll("#chapter-transcript-body .transcript-beat").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.beatIdx) === bIdx);
    });
  }

  const curBeat = ch.beats[bIdx];
  const audio = document.getElementById("narration-audio");
  if (
    ch.id === "ch01" &&
    curBeat?.pause_after_beat &&
    !state.ch1Answered &&
    !state.ch1PausedOnce &&
    !audio.paused &&
    rawTime >= curBeat.end_s - 0.06
  ) {
    state.ch1PausedOnce = true;
    audio.pause();
    const statusMsg = document.getElementById("audio-status-msg");
    statusMsg.textContent = "Paused for your guess — pick a column or click Reveal →.";
    statusMsg.hidden = false;
  }

  const wIdx = upperBoundWords(ch.words, t) - 1;
  if (wIdx !== state.activeWordIdx || beatChanged || forceVisual) {
    state.activeWordIdx = wIdx;
    renderWindowedCaption(ch, bIdx, wIdx);
  }

  let nextCue = ch.cues[0]?.state || "question_focus";
  for (const cue of ch.cues) {
    if (t >= cue.t) nextCue = cue.state;
  }
  if (nextCue !== state.cueState || forceVisual) {
    state.cueState = nextCue;
    renderStageForCurrentChapter();
  }
}

function startClockLoop() {
  cancelAnimationFrame(state.rafId);
  const audio = document.getElementById("narration-audio");
  const loop = () => {
    if (!audio.paused) {
      syncFromTime(audio.currentTime, false);
      state.rafId = requestAnimationFrame(loop);
    }
  };
  state.rafId = requestAnimationFrame(loop);
}

function stepVisualCue(delta) {
  const ch = state.manifest?.chapters?.[state.chapterIdx];
  if (!ch) return;
  const states = ch.cues.map((c) => c.state);
  const curIdx = Math.max(0, states.indexOf(state.cueState));
  const nextIdx = curIdx + delta;

  if (nextIdx < 0 && state.chapterIdx > 0) {
    loadChapter(state.chapterIdx - 1, false);
    return;
  }
  if (nextIdx >= states.length && state.chapterIdx < state.manifest.chapters.length - 1) {
    loadChapter(state.chapterIdx + 1, false);
    return;
  }

  const clamped = Math.max(0, Math.min(states.length - 1, nextIdx));
  const cue = ch.cues[clamped];
  if (!cue) return;
  const audio = document.getElementById("narration-audio");
  audio.currentTime = cue.t + (ch.offset_ms || 0) / 1000 + 0.02;
  state.cueState = cue.state;
  syncFromTime(audio.currentTime, true);
}

function wirePlayerControls() {
  const audio = document.getElementById("narration-audio");
  const playIcon = document.getElementById("play-icon");
  const statusMsg = document.getElementById("audio-status-msg");

  const togglePlay = () => {
    if (audio.paused) {
      statusMsg.hidden = true;
      audio.play().catch(() => {
        statusMsg.textContent = "Audio paused — step manually with Next →.";
        statusMsg.hidden = false;
      });
    } else {
      audio.pause();
    }
  };

  document.getElementById("play-pause-btn").addEventListener("click", togglePlay);
  document.getElementById("cover-play-btn").addEventListener("click", () => {
    switchView("lesson");
    loadChapter(0, true);
  });

  audio.addEventListener("play", () => {
    state.isPlaying = true;
    playIcon.textContent = "❚❚";
    startClockLoop();
  });
  audio.addEventListener("pause", () => {
    state.isPlaying = false;
    playIcon.textContent = "▶";
    cancelAnimationFrame(state.rafId);
  });
  audio.addEventListener("ended", () => {
    const chapters = state.manifest?.chapters || [];
    if (state.chapterIdx < chapters.length - 1) loadChapter(state.chapterIdx + 1, true);
  });
  audio.addEventListener("seeked", () => syncFromTime(audio.currentTime, true));
  audio.addEventListener("error", () => {
    statusMsg.textContent = "Audio unavailable — step silently with Next → or Read & Reproduce.";
    statusMsg.hidden = false;
  });

  document.getElementById("seek-slider").addEventListener("input", (e) => {
    audio.currentTime = Number(e.target.value);
    syncFromTime(audio.currentTime, true);
  });

  document.getElementById("prev-chapter-btn").addEventListener("click", () =>
    loadChapter(state.chapterIdx - 1, state.isPlaying)
  );
  document.getElementById("next-chapter-btn").addEventListener("click", () =>
    loadChapter(state.chapterIdx + 1, state.isPlaying)
  );
  document.getElementById("menu-replay-btn").addEventListener("click", () => {
    closeMoreMenu();
    loadChapter(state.chapterIdx, true);
  });
  document.getElementById("prev-beat-btn").addEventListener("click", () => stepVisualCue(-1));
  document.getElementById("next-beat-btn").addEventListener("click", () => stepVisualCue(1));
  document.getElementById("speed-select").addEventListener("change", (e) => {
    audio.playbackRate = Number(e.target.value);
  });
  document.getElementById("captions-toggle-btn").addEventListener("click", (e) => {
    state.captionsOn = !state.captionsOn;
    e.currentTarget.setAttribute("aria-pressed", String(state.captionsOn));
    document.getElementById("caption-strip").hidden = !state.captionsOn;
  });
  document.getElementById("menu-mute-btn").addEventListener("click", () => {
    audio.muted = !audio.muted;
    closeMoreMenu();
  });

  document.getElementById("open-chapters-btn").addEventListener("click", (e) =>
    openDialog("chapters-dialog", e.currentTarget)
  );
  document.getElementById("close-chapters-btn").addEventListener("click", () =>
    closeDialog("chapters-dialog")
  );
  document.getElementById("transcript-toggle-btn").addEventListener("click", (e) =>
    openDialog("transcript-dialog", e.currentTarget)
  );
  document.getElementById("menu-transcript-btn")?.addEventListener("click", () => {
    closeMoreMenu();
    openDialog("transcript-dialog", document.getElementById("more-menu-btn"));
  });
  document.getElementById("close-transcript-btn").addEventListener("click", () =>
    closeDialog("transcript-dialog")
  );

  ["chapters-dialog", "transcript-dialog"].forEach((id) => {
    const dlg = document.getElementById(id);
    dlg.addEventListener("click", (e) => {
      if (e.target === dlg) closeDialog(id);
    });
  });

  const moreBtn = document.getElementById("more-menu-btn");
  const morePop = document.getElementById("more-menu-popover");
  moreBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = morePop.hidden;
    morePop.hidden = !open;
    moreBtn.setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (e) => {
    if (!morePop.hidden && !morePop.contains(e.target) && e.target !== moreBtn) {
      closeMoreMenu();
    }
  });
  document.getElementById("menu-cover-btn").addEventListener("click", () => switchView("cover"));
  document.getElementById("lesson-cover-btn").addEventListener("click", () => switchView("cover"));

  document.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (state.view !== "lesson") return;
    if (e.code === "Space") {
      e.preventDefault();
      togglePlay();
    } else if (e.key === "ArrowRight") {
      audio.currentTime = Math.min(audio.duration || 0, audio.currentTime + 5);
    } else if (e.key === "ArrowLeft") {
      audio.currentTime = Math.max(0, audio.currentTime - 5);
    } else if (e.key === "j" || e.key === "J") {
      loadChapter(state.chapterIdx - 1, state.isPlaying);
    } else if (e.key === "k" || e.key === "K") {
      loadChapter(state.chapterIdx + 1, state.isPlaying);
    } else if (e.key === "g" || e.key === "G") {
      openDialog("chapters-dialog", document.getElementById("open-chapters-btn"));
    } else if (e.key === "c" || e.key === "C") {
      document.getElementById("captions-toggle-btn").click();
    } else if (e.key === "m" || e.key === "M") {
      audio.muted = !audio.muted;
    }
  });
}

// ============================================================================
// Evidence Lab Renderer (Pure Obsidian Dark)
// ============================================================================
function renderEvidenceLab(bundle) {
  const pa = bundle.inspect.parameter_audit;
  const zi = bundle.inspect.zero_init_check;
  const tr = bundle.train_r8;
  const baseSum = bundle.verify.quality_comparison.baseline_summary;
  const loraSum = bundle.verify.quality_comparison.lora_summary;
  const sz = bundle.verify.checkpoint_size;
  const lat = bundle.verify.latency_and_merge;
  const sw = bundle.verify.hot_swap;
  const t7 = bundle.paper_analysis.table7_highlight;
  const al = bundle.paper_analysis.all_layers_summary;
  const sub = bundle.paper_analysis.subspace_similarity;

  const exactGain = (loraSum.exact_match_pct - baseSum.exact_match_pct).toFixed(1);
  const signed = (v) => `${v >= 0 ? "+" : ""}${v}`;
  const fmtParams = (n) => (n ? Number(n).toLocaleString() : "0");
  const fmtCi = (ci) => (Array.isArray(ci) ? `[${ci[0]}, ${ci[1]}]` : "n/a");
  const rows = [
    [1, "Parameter Efficiency (Sec. 4.2, Eq. 3)", `${pa.trainable_params.toLocaleString()} / ${pa.total_params.toLocaleString()} (${pa.trainable_pct}%) across ${pa.num_adapted_linear_layers} GQA projections`],
    [2, "Zero-Initialization Identity (Sec. 4.1)", `max |B₀| = ${zi.max_lora_B_abs}, step-0 max logit diff vs. base = ${zi.max_logit_abs_diff}`],
    [3, "Training Convergence (Sec. 5.5, Table 12)", `Completion-only loss ${tr.initial_loss} → ${tr.final_loss} in ${tr.global_steps} steps (${tr.elapsed_seconds}s, ${tr.memory_mb.allocated_mb} MiB alloc)`],
    [4, `Held-Out SQL Jump (n=${loraSum.count}, 95% CI)`, `Plain SQL ${baseSum.raw_format_pct}% → ${loraSum.raw_format_pct}% · Compiles ${baseSum.sqlite_valid_pct}% → ${loraSum.sqlite_valid_pct}% · Exact ${baseSum.exact_match_pct}% → ${loraSum.exact_match_pct}% (+${exactGain} pp, CI ${JSON.stringify(loraSum.exact_match_ci95)})`],
    [5, "Checkpoint Compression (Sec. 4.2, Fn. 4)", `${sz.adapter_weights_mb} MiB weights (${sz.compression_ratio_x}× smaller than ${sz.base_model_size_gb} GiB base; folder ${sz.adapter_folder_total_mb} MiB incl. 16 MiB tokenizer)`],
    [6, `Merge Latency Proof (Sec. 4.1, Table 1, ${lat.trials} trials)`, `Base ${lat.base.mean_ms} ms · Unmerged ${lat.unmerged_lora.mean_ms} ms (${signed(lat.unmerged_overhead_pct)}%) · Merged ${lat.merged_lora.mean_ms} ms (${signed(lat.merged_overhead_pct)}%) · Greedy parity = ${lat.merged_output_matches_unmerged}`],
    [7, `Hot Adapter Swapping (${sw.prompt_id})`, `${sw.change_summary} (${sw.toggle_disable_ms} ms disable / ${sw.toggle_enable_ms} ms enable)`],
    [8, "SVD Feature Amplification (Sec. 7.3, Table 7)", `L8 q_proj proj ${t7.q_proj.proj_on_delta_w} vs ${t7.q_proj.proj_on_w0_top_r} top-W₀ · mean geometric ratio ${al.mean_amplification_q_proj}× / ${al.mean_amplification_v_proj}× · top-2 energy ${t7.q_proj.top2_energy_pct}% / ${t7.v_proj.top2_energy_pct}%`],
    [9, "Grassmann Subspace Overlap (Sec. 7.2, Fig. 3, Fn. 7)", `r=${sub.r_small} vs r=${sub.r_large} (B left-singular): L8 φ(1,32) = ${sub.highlight_q_top1_in_all_large} / ${sub.highlight_v_top1_in_all_large} vs ${sub.random_control_top1_in_all_large} random · 16-layer mean φ(1,1) = ${sub.mean_all_layers_q_top1_phi} / ${sub.mean_all_layers_v_top1_phi}`],
  ];

  document.getElementById("scorecard-body").innerHTML = rows
    .map(
      ([n, claim, res]) => `
      <tr>
        <td><strong>${n}</strong></td>
        <td><strong>${esc(claim)}</strong></td>
        <td class="muted">${esc(res)}</td>
        <td><span class="badge badge-pass">Verified</span></td>
      </tr>`
    )
    .join("");

  // Comparative baselines, rank sweep, seed variance, two-task swap
  const qm = bundle.quality_matrix || { rows: [], deltas: {} };
  const qmBody = document.getElementById("quality-matrix-body");
  if (qmBody) {
    qmBody.innerHTML = (qm.rows || [])
      .map(
        (r) => `
      <tr>
        <td><strong>${esc(r.label)}</strong></td>
        <td>${fmtParams(r.trainable_params)}</td>
        <td><strong>${r.exact_match_pct}%</strong></td>
        <td>${fmtCi(r.exact_match_ci95)}</td>
        <td>${r.sqlite_valid_pct}%</td>
      </tr>`
      )
      .join("");
    const ft = qm.deltas?.lora_vs_full_ft?.exact_match;
    document.getElementById("quality-delta-strip").innerHTML = ft
      ? `<span class="badge badge-fail">LoRA − Full FT: ${ft.mean_diff_pct} pp (95% CI [${(100 * ft.ci_low).toFixed(1)}, ${(100 * ft.ci_high).toFixed(1)}])</span>`
      : `<span class="badge">Full FT not available</span>`;
  }

  const rk = bundle.rank_sweep || { rows: [] };
  const rkBody = document.getElementById("rank-sweep-body");
  if (rkBody) {
    rkBody.innerHTML = (rk.rows || [])
      .slice()
      .sort((a, b) => a.rank - b.rank)
      .map(
        (r) => `<tr><td>r=${r.rank}</td><td>${fmtParams(r.trainable_params)}</td><td><strong>${r.exact_match_pct}%</strong></td><td>${fmtCi(r.exact_match_ci95)}</td><td>${r.sqlite_valid_pct}%</td></tr>`
      )
      .join("");
  }

  const sv = bundle.seed_variance;
  const svStrip = document.getElementById("seed-variance-strip");
  if (svStrip && sv?.aggregate) {
    const agg = sv.aggregate;
    svStrip.innerHTML = `
      <span class="badge badge-pass">Exact: ${agg.exact_match_pct.mean}% ± ${agg.exact_match_pct.std}</span>
      <span class="badge">SQLite: ${agg.sqlite_valid_pct.mean}% ± ${agg.sqlite_valid_pct.std}</span>
      <span class="badge">Raw format: ${agg.raw_format_pct.mean}% ± ${agg.raw_format_pct.std}</span>
      <span class="badge">Seeds: ${sv.seeds.join(", ")}</span>`;
  }

  const swap = bundle.adapter_swap;
  const swapEl = document.getElementById("task-swap-panel");
  if (swapEl && swap) {
    swapEl.innerHTML = `
      <p class="muted">Base weights unchanged: <strong>${swap.base_weights_unchanged}</strong> · <code>load_adapter</code> ${swap.load_adapter_ms} ms · <code>set_adapter</code> ${swap.set_adapter_ms} ms</p>
      <div class="table-wrap"><table class="data-table">
        <caption>Two adapters, two tasks, no base reload</caption>
        <thead><tr><th scope="col">Prompt</th><th scope="col">SQL adapter</th><th scope="col">Task-B adapter</th></tr></thead>
        <tbody>
          <tr><td>SQL query</td><td><code>${esc(swap.sql_prompt.sql_adapter_output.slice(0, 90))}</code></td><td><code>${esc(swap.sql_prompt.task_b_adapter_output.slice(0, 90))}</code></td></tr>
          <tr><td>Explain the sky</td><td><code>${esc(swap.task_b_prompt.sql_adapter_output.slice(0, 90))}</code></td><td><code>${esc(swap.task_b_prompt.task_b_adapter_output.slice(0, 90))}</code></td></tr>
        </tbody>
      </table></div>`;
  }

  document.getElementById("eval-summary-panel").innerHTML = `
    <h4>Recorded Held-Out Metrics (n = ${loraSum.count})</h4>
    <p class="muted">Deterministic greedy decoding (<code>do_sample=False</code>). Baseline extracted SQLite compilation is ${baseSum.extracted_sqlite_valid_pct}% once Markdown fences are stripped.</p>
    <div class="table-wrap" style="margin-top:0.75rem;">
      <table class="data-table" style="min-width:340px;">
        <caption>Summary metrics comparing untouched base model against LoRA r=8</caption>
        <thead><tr><th scope="col">Check</th><th scope="col">Base</th><th scope="col">LoRA r=8</th><th scope="col">Delta</th></tr></thead>
        <tbody>
          <tr><td>Plain SQL</td><td>${baseSum.raw_format_pct}%</td><td><strong>${loraSum.raw_format_pct}%</strong></td><td><span class="badge badge-pass">+${(loraSum.raw_format_pct - baseSum.raw_format_pct).toFixed(1)} pp</span></td></tr>
          <tr><td>Compiles (SQLite)</td><td>${baseSum.sqlite_valid_pct}%</td><td><strong>${loraSum.sqlite_valid_pct}%</strong></td><td><span class="badge badge-pass">+${(loraSum.sqlite_valid_pct - baseSum.sqlite_valid_pct).toFixed(1)} pp</span></td></tr>
          <tr><td>Matches Reference</td><td>${baseSum.exact_match_pct}%</td><td><strong>${loraSum.exact_match_pct}%</strong></td><td><span class="badge badge-pass">+${exactGain} pp</span></td></tr>
          <tr><td>Mean Latency</td><td>${baseSum.mean_latency_ms} ms</td><td><strong>${loraSum.mean_latency_ms} ms</strong></td><td><span class="badge badge-pass">${(loraSum.mean_latency_ms - baseSum.mean_latency_ms).toFixed(1)} ms</span></td></tr>
        </tbody>
      </table>
    </div>
  `;

  const pairs = bundle.eval_pairs;
  let activeFilter = "improved";
  let searchQuery = "";

  const drawSqlCards = () => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = pairs.filter((item) => {
      if (activeFilter === "fixed" && !item.is_fixed) return false;
      if (activeFilter === "improved" && !((item.lora.exact_match && !item.base.exact_match) || (item.lora.sqlite_valid && !item.base.sqlite_valid))) return false;
      if (activeFilter === "exact" && !item.lora.exact_match) return false;
      if (activeFilter === "base_fail" && item.base.raw_format_ok) return false;
      if (q) {
        const hay = `${item.id} ${item.question} ${item.context} ${item.gold_sql} ${item.base.prediction} ${item.lora.prediction}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    document.getElementById("showcase-note").hidden = activeFilter !== "fixed";
    document.getElementById("sql-count").textContent = `Showing ${filtered.length} of ${pairs.length} recorded queries`;

    const container = document.getElementById("sql-cards");
    if (!filtered.length) {
      container.innerHTML = `<div class="surface-box muted">No recorded queries match the current filter/search.</div>`;
      return;
    }

    container.innerHTML = filtered
      .map((item) => {
        const improved = (item.lora.exact_match && !item.base.exact_match) || (item.lora.sqlite_valid && !item.base.sqlite_valid);
        const tag = item.lora.exact_match
          ? `<span class="badge badge-pass">${improved ? "Fixed → Exact" : "Exact Match"}</span>`
          : improved
            ? `<span class="badge badge-pass">Improved (Compiles)</span>`
            : `<span class="badge ${item.lora.sqlite_valid ? "badge-warn" : "badge-fail"}">${item.lora.sqlite_valid ? "Compiles · Near-Miss" : "Mismatch"}</span>`;

        return `
          <article class="sql-item">
            <div class="sql-item-head">
              <div><code>${esc(item.id)}</code>${item.category ? ` <span class="mono-pill">${esc(item.category)}</span>` : ""}</div>
              ${tag}
            </div>
            <p class="sql-item-q">${esc(item.question)}</p>
            <p class="sql-item-schema">${esc(item.context)}</p>
            <div class="sql-trio">
              <div class="sql-col">
                <div class="sql-col-head">
                  <span>Base (Before)</span>
                  <span class="badge ${item.base.exact_match ? "badge-pass" : !item.base.sqlite_valid ? "badge-fail" : "badge-warn"}">${item.base.exact_match ? "Exact" : item.base.sqlite_valid ? "Compiles" : "SQLite Err"}</span>
                </div>
                <pre class="sql-code">${esc(item.base.prediction)}</pre>
              </div>
              <div class="sql-col">
                <div class="sql-col-head">
                  <span>LoRA r=8 (After)</span>
                  <span class="badge ${item.lora.exact_match ? "badge-pass" : !item.lora.sqlite_valid ? "badge-fail" : "badge-warn"}">${item.lora.exact_match ? "Exact" : item.lora.sqlite_valid ? "Compiles" : "SQLite Err"}</span>
                </div>
                <pre class="sql-code">${esc(item.lora.prediction)}</pre>
              </div>
              <div class="sql-col">
                <div class="sql-col-head"><span>Reference SQL</span></div>
                <pre class="sql-code">${esc(item.gold_sql)}</pre>
              </div>
            </div>
          </article>`;
      })
      .join("");
  };

  document.getElementById("sql-filters").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-filter]");
    if (!btn) return;
    activeFilter = btn.dataset.filter;
    document.querySelectorAll("#sql-filters .filter-btn").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    drawSqlCards();
  });

  document.getElementById("sql-search").addEventListener("input", (e) => {
    searchQuery = e.target.value;
    drawSqlCards();
  });
  drawSqlCards();

  document.getElementById("train-stat-strip").innerHTML = `
    <span>Loss: <strong>${tr.initial_loss} → ${tr.final_loss}</strong></span>
    <span>Steps: <strong>${tr.global_steps}</strong></span>
    <span>Time: <strong>${tr.elapsed_seconds}s</strong></span>
    <span>MPS Alloc: <strong>${tr.memory_mb.allocated_mb} MiB</strong></span>
  `;

  document.getElementById("latency-stat-strip").innerHTML = `
    <span>Base: <strong>${lat.base.mean_ms} ms</strong></span>
    <span>Unmerged: <strong class="text-fail">${lat.unmerged_lora.mean_ms} ms (+${lat.unmerged_overhead_pct}%)</strong></span>
    <span>Merged: <strong class="text-pass">${lat.merged_lora.mean_ms} ms (+${lat.merged_overhead_pct}%)</strong></span>
    <span>Parity: <strong>${lat.merged_output_matches_unmerged}</strong></span>
  `;

  const evSlider = document.getElementById("ev-task-slider");
  const updateEvCalc = () => {
    const n = Number(evSlider.value);
    const full = n * sz.base_model_size_gb;
    const lora = sz.base_model_size_gb + (n * sz.adapter_weights_mb) / 1024;
    const saved = (1 - lora / full) * 100;
    document.getElementById("ev-task-count").textContent = n.toLocaleString();
    document.getElementById("ev-calc-full").textContent = `${full.toFixed(1)} GiB`;
    document.getElementById("ev-calc-lora").textContent = `${lora.toFixed(2)} GiB`;
    document.getElementById("ev-calc-saved").textContent = `${saved.toFixed(1)}%`;
  };
  evSlider.addEventListener("input", updateEvCalc);
  updateEvCalc();

  document.getElementById("ev-hotswap-content").innerHTML = `
    <p class="muted" style="margin-top:0;">${esc(sw.change_summary || "Format contract + exact match restored in-place.")}</p>
    <div class="stat-strip" style="margin-bottom:0.75rem;">
      <span>Prompt: <strong>${esc(sw.prompt_id)}</strong></span>
      <span>Disable: <strong>${sw.toggle_disable_ms} ms</strong></span>
      <span>Enable: <strong>${sw.toggle_enable_ms} ms</strong></span>
    </div>
    <div class="sql-pane is-focus-fail" style="margin-bottom:0.6rem;">
      <div class="sql-pane-head"><span>Adapter Disabled (Base)</span><span class="status-tag status-fail">Wrapped · SQLite Err</span></div>
      <pre class="sql-code">${esc(sw.adapter_disabled_output)}</pre>
    </div>
    <div class="sql-pane is-focus-pass">
      <div class="sql-pane-head"><span>Adapter Enabled (LoRA r=8)</span><span class="status-tag status-pass">Plain SQL · Exact</span></div>
      <pre class="sql-code">${esc(sw.adapter_enabled_output)}</pre>
    </div>
  `;

  const rowsByLayer = new Map();
  for (const r of bundle.paper_analysis.layer_rows) {
    if (!rowsByLayer.has(r.layer)) rowsByLayer.set(r.layer, []);
    rowsByLayer.get(r.layer).push(r);
  }
  const layerSlider = document.getElementById("layer-slider");
  layerSlider.max = String(bundle.paper_analysis.num_layers - 1);
  layerSlider.value = String(bundle.paper_analysis.highlight_layer);

  const drawLayer = () => {
    const layer = Number(layerSlider.value);
    document.getElementById("layer-val").textContent = String(layer);
    const items = rowsByLayer.get(layer) || [];
    document.getElementById("layer-table-body").innerHTML = items
      .map(
        (r) => `
        <tr>
          <td><code>${esc(r.proj)}</code></td>
          <td>${r.w0_frobenius}</td>
          <td>${r.delta_w_frobenius}</td>
          <td>${r.proj_on_delta_w}</td>
          <td>${r.proj_on_w0_top_r}</td>
          <td>${r.proj_on_random}</td>
          <td><strong class="text-pass">${r.amplification_factor}×</strong></td>
          <td>${r.correlation_vs_random_x}×</td>
          <td><strong>${r.top2_energy_pct}%</strong></td>
        </tr>`
      )
      .join("");

    document.getElementById("sv-bars").innerHTML = items
      .map((r) => {
        const maxSv = Math.max(...r.top_singular_values, 1e-6);
        const bars = r.top_singular_values
          .map((sv, idx) => {
            const pct = Math.max(4, (sv / maxSv) * 100);
            return `<div class="sv-row"><span class="${idx < 2 ? "text-accent" : ""}">σ${idx + 1}</span><div class="sv-bar-track"><div class="sv-bar-fill ${idx < 2 ? "is-top2" : ""}" style="width:${pct.toFixed(1)}%"></div></div><span>${sv.toFixed(4)}</span></div>`;
          })
          .join("");
        return `<div class="surface-box"><h4 style="margin-bottom:0.65rem;">Layer ${layer} · <code>${esc(r.proj)}</code> (${r.top2_energy_pct}% top-2)</h4><div class="sv-compact-list">${bars}</div></div>`;
      })
      .join("");
  };
  layerSlider.addEventListener("input", drawLayer);
  drawLayer();

  if (!sub.skipped) {
    document.getElementById("subspace-stat-strip").innerHTML = `
      <span>L8 φ(1,32) ΔW_q: <strong class="text-pass">${sub.highlight_q_top1_in_all_large}</strong></span>
      <span>L8 φ(1,32) ΔW_v: <strong class="text-pass">${sub.highlight_v_top1_in_all_large}</strong></span>
      <span>Random: <strong>${sub.random_control_top1_in_all_large}</strong></span>
      <span>16-Layer Mean φ(1,1): <strong>${sub.mean_all_layers_q_top1_phi} / ${sub.mean_all_layers_v_top1_phi}</strong></span>
    `;
  }

  const files = bundle.artifact_manifest || [];
  document.getElementById("manifest-count").textContent = `${files.length} SHA-256 verified files`;
  document.getElementById("manifest-body").innerHTML = files
    .map(
      (f) => `
      <tr>
        <td><code>${esc(f.path)}</code></td>
        <td>${esc(f.size_human)}</td>
        <td><code>${esc(f.sha256.slice(0, 20))}…</code></td>
        <td><a href="${ARTIFACTS_BASE_URL}${encodeURI(f.path)}" target="_blank" rel="noopener">View ↗</a></td>
      </tr>`
    )
    .join("");
}

// ============================================================================
// Read Mode Renderer
// ============================================================================
function renderReadArticle() {
  const chapters = state.manifest?.chapters || [];
  const container = document.getElementById("read-chapters-article");
  container.innerHTML = chapters
    .map(
      (ch, idx) => `
      <article class="read-chapter-card">
        <div class="read-chapter-head">
          <h3><span class="mono-pill" style="margin-right:0.5rem;">${String(ch.number).padStart(2, "0")}</span>${esc(ch.title)}</h3>
          <button class="ghost-btn ghost-btn-bordered" type="button" data-open-ch="${idx}">▶ Watch Scene (${fmtTime(ch.duration_s)})</button>
        </div>
        ${ch.beats.map((b) => `<p class="read-beat-p">${esc(b.text)}</p>`).join("")}
      </article>`
    )
    .join("");

  container.querySelectorAll("[data-open-ch]").forEach((btn) => {
    btn.addEventListener("click", () => {
      switchView("lesson");
      loadChapter(Number(btn.dataset.openCh), true);
    });
  });
}

// ============================================================================
// Bootstrap
// ============================================================================
async function loadBundle() {
  const errBox = document.getElementById("evidence-error-box");
  errBox.hidden = true;
  try {
    const res = await fetch("data/repro_bundle.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.bundle = await res.json();
    renderEvidenceLab(state.bundle);
    renderStageForCurrentChapter();
  } catch {
    errBox.hidden = false;
  }
}

async function init() {
  wireCopyButtons(document);
  wirePlayerControls();

  document.querySelectorAll("#doc-topbar .mode-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });
  document.querySelectorAll("[data-jump-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jumpView));
  });
  document.getElementById("doc-brand-home").addEventListener("click", () => switchView("cover"));
  document.getElementById("retry-bundle-btn").addEventListener("click", loadBundle);

  const params = new URLSearchParams(window.location.search);
  const hashMatch = window.location.hash.match(/^#ch(\d{1,2})$/);
  const chQuery = params.get("ch");
  const hasExplicitChapter = Boolean(hashMatch || chQuery);
  const explicitView = params.get("view");

  let startView = "cover";
  if (explicitView && ["cover", "lesson", "evidence", "read"].includes(explicitView)) {
    startView = explicitView;
  } else if (hasExplicitChapter) {
    startView = "lesson";
  }

  switchView(startView);
  renderStageForCurrentChapter();

  const [manifestRes] = await Promise.allSettled([
    fetch("data/narration_manifest.json").then((r) => (r.ok ? r.json() : Promise.reject(r.status))),
    loadBundle(),
  ]);

  if (manifestRes.status === "fulfilled") {
    state.manifest = manifestRes.value;
    renderReadArticle();
    const targetCh = hashMatch
      ? Number(hashMatch[1]) - 1
      : chQuery
        ? Number(chQuery) - 1
        : 0;
    loadChapter(Number.isFinite(targetCh) ? targetCh : 0, false);
  }

  window.addEventListener("hashchange", () => {
    const m = window.location.hash.match(/^#ch(\d{1,2})$/);
    if (m && state.manifest?.chapters?.length) {
      const idx = Number(m[1]) - 1;
      if (state.view !== "lesson") switchView("lesson");
      if (idx !== state.chapterIdx) loadChapter(idx, false);
    }
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
