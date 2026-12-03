// Manga Translator frontend.
// One image -> a single job. Several files, or a ZIP/CBZ/PDF -> a batch of page jobs.
// Either way, one page at a time is shown in the viewer + translation editor.
const STAGES = ["detecting", "reading", "translating", "cleaning", "typesetting"];
const IMAGE_RE = /\.(png|jpe?g|webp|gif|bmp|avif|heic|heif)$/i;
const SUPPORTED_RE = /\.(png|jpe?g|webp|gif|bmp|avif|heic|heif|zip|cbz|epub|rar|cbr|pdf)$/i;

let files = [];          // what the user picked
let job = null;          // the page currently shown
let batch = null;        // current batch, if any
let selectedId = null;   // job id of the selected page in a batch
let shownId = null;      // job id whose result is currently rendered
let scrolledFor = null;  // batch id whose first page we already scrolled into view
let shownStatus = null;  // status of the selected page when we last rendered it

// ------------------------------------------------------------------ setup

let appCfg = null;  // /api/config, kept for language names etc.

async function loadConfig() {
  const cfg = await (await fetch("/api/config")).json();
  appCfg = cfg;
  const fill = (el, langs, def) => {
    el.innerHTML = Object.entries(langs)
      .map(([code, name]) => `<option value="${code}" ${code === def ? "selected" : ""}>${name}</option>`)
      .join("");
  };
  fill($("#source-lang"), cfg.source_langs, "auto");
  fill($("#target-lang"), cfg.target_langs, "en");
  fill($("#font-style"), cfg.font_styles, "manga");
  // Quality: show what 1,000 pages would roughly cost with each
  $("#quality").innerHTML = Object.entries(cfg.qualities).map(([k, q]) =>
    `<option value="${k}" ${k === cfg.default_quality ? "selected" : ""}>` +
    `${q.label} · ≈ ${fmtUsd(q.est_page_usd * 1000)} / 1,000 pages</option>`).join("");
  fill($("#edit-font"), cfg.font_styles, "manga");
  $("#again-quality").innerHTML = Object.entries(cfg.qualities)
    .map(([k, q]) => `<option value="${k}">${q.label.split(" (")[0]}</option>`).join("");
  if (cfg.translator === "mock") {
    $("#mode-note").hidden = false;
    $("#mode-note").textContent =
      "Demo mode: no ANTHROPIC_API_KEY set, so translations are placeholders. Detection, OCR and typesetting are real.";
  }
}

// ------------------------------------------------------------------ file picker

const LOW_RES_HEIGHT = 1100;  // pages smaller than this give noticeably worse OCR and lettering

function fmtSize(bytes) {
  return bytes > 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function addFiles(list) {
  const added = [...list].filter((f) => SUPPORTED_RE.test(f.name) || f.type.startsWith("image/"));
  for (const f of added) {
    if (!files.some((x) => x.name === f.name && x.size === f.size)) files.push(f);
  }
  renderFileList();
}

function renderFileList() {
  const grid = $("#file-grid");
  grid.innerHTML = "";
  $("#file-list").hidden = files.length === 0;
  $("#translate-btn").disabled = files.length === 0;
  $("#dropzone").classList.toggle("has-file", files.length > 0);

  const images = files.filter((f) => IMAGE_RE.test(f.name) || (f.type.startsWith("image/") && !f.name));
  const docs = files.length - images.length;
  $("#file-count").textContent = [
    images.length && `${images.length} image${images.length > 1 ? "s" : ""}`,
    docs && `${docs} document${docs > 1 ? "s" : ""} (pages are counted after upload)`,
  ].filter(Boolean).join(" · ");

  files.forEach((f, i) => {
    const card = document.createElement("div");
    card.className = "file-card";
    const ext = (f.name.split(".").pop() || "img").toUpperCase();
    card.innerHTML = `<div class="preview"><span class="doc">${ext}</span></div>
      <div class="meta"><b></b><span>${fmtSize(f.size)}</span></div>
      <button class="remove" type="button" title="Remove">✕</button>`;
    card.querySelector("b").textContent = f.name || "pasted image";
    card.querySelector(".remove").addEventListener("click", () => { files.splice(i, 1); renderFileList(); });
    if (IMAGE_RE.test(f.name) || f.type.startsWith("image/")) {
      const img = new Image();
      img.onload = () => {
        card.querySelector(".preview").replaceChildren(img);
        if (img.naturalHeight < LOW_RES_HEIGHT && img.naturalWidth < LOW_RES_HEIGHT) {
          card.classList.add("lowres");
          card.insertAdjacentHTML("beforeend",
            `<span class="badge" title="${img.naturalWidth}×${img.naturalHeight}px: small pages give worse OCR and lettering. Tip: tick 'Clean up low-quality scans'.">⚠ Low-res</span>`);
        }
      };
      img.src = URL.createObjectURL(f);  // HEIC won't decode in most browsers: the card keeps its label
    }
    grid.appendChild(card);
  });
}

$("#clear-all").addEventListener("click", () => { files = []; renderFileList(); $("#file-input").value = ""; });

const dz = $("#dropzone");
$("#file-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
["dragenter", "dragover"].forEach((ev) =>
  dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) =>
  dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
document.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((i) => i.type.startsWith("image/"));
  if (item) addFiles([new File([item.getAsFile()], `pasted-${Date.now()}.png`, { type: "image/png" })]);
});

// ------------------------------------------------------------------ start

$("#translate-btn").addEventListener("click", async () => {
  // Every upload is a batch (one page or many), so it also shows on the dashboard
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name || "pasted.png"));
  form.append("source_lang", $("#source-lang").value);
  form.append("target_lang", $("#target-lang").value);
  form.append("style", $("#style").value);
  form.append("glossary", $("#glossary").value);
  form.append("font_style", $("#font-style").value);
  form.append("text_bg", $("#text-bg").value);
  form.append("quality", $("#quality").value);
  form.append("enhance", $("#enhance").checked ? "true" : "false");

  $("#translate-btn").disabled = true;
  $("#result-panel").hidden = true;
  $("#error").hidden = true;
  $("#progress-panel").hidden = false;
  renderStages("queued");
  resetBatchView();

  const res = await fetch("/api/batches", { method: "POST", body: form });
  if (!res.ok) return showError((await res.json()).detail || res.statusText);
  batch = await res.json();
  history.replaceState(null, "", `?batch=${batch.id}`);  // reload/bookmark reopens this batch
  pollBatch();
});

function resetBatchView() {
  batch = null; job = null; selectedId = null; shownId = null;
  $("#page-strip").innerHTML = "";
  $("#page-chips").innerHTML = "";
}

function renderStages(stage) {
  // "waiting" = queued for translation behind the previous page; show it on the Translate step
  if (stage === "waiting") stage = "translating";
  if (stage === "enhancing") stage = "detecting";  // scan cleanup happens before detection
  const idx = stage === "done" ? STAGES.length : STAGES.indexOf(stage);
  document.querySelectorAll("#stages li").forEach((li, i) => {
    li.className = i < idx ? "done" : i === idx ? "active" : "";
  });
}

function showError(msg) {
  $("#error").hidden = false;
  $("#error").textContent = msg;
  $("#translate-btn").disabled = false;
}

// ------------------------------------------------------------------ batch

let pollTimer = null;

// Start polling again (e.g. after a retry) unless a poll is already scheduled
function ensurePolling() {
  if (!pollTimer) pollBatch();
}

async function pollBatch() {
  pollTimer = null;
  batch = await (await fetch(`/api/batches/${batch.id}`)).json();
  const multi = batch.total > 1;

  renderHead();
  renderProgress();
  renderSummary();
  renderChips();
  renderDownloadCard();
  renderCost();
  renderStrip();
  $("#page-strip").hidden = !multi;
  // Results open once there's a page to show (or a failed single page, for its Retry buttons)
  $("#result-panel").hidden = !multi && batch.done === 0 && batch.status !== "done";

  // Show the first finished page automatically, and refresh the selected one when it finishes
  if (!selectedId) {
    const first = batch.pages.find((p) => p.status === "done")
      || (batch.status === "done" && batch.pages.find((p) => p.status === "error"));
    if (first) selectPage(first.id);
  } else if (selectedId !== shownId) {
    const sel = batch.pages.find((p) => p.id === selectedId);
    if (sel && (sel.status === "done" || sel.status === "error") && sel.status !== shownStatus) selectPage(selectedId);
  }

  if (batch.status !== "done") { pollTimer = setTimeout(pollBatch, 1500); return; }
  $("#translate-btn").disabled = false;
}

// ------------------------------------------------------------------ progress page parts

const STAGE_LABEL = { queued: "Pending", enhancing: "Cleaning scan", detecting: "Detecting text",
  reading: "Reading", waiting: "In line", translating: "Translating", cleaning: "Erasing",
  typesetting: "Lettering" };
// How many of the 5 steps a page has finished, by its current stage
const STAGE_STEP = { queued: 0, enhancing: 0, detecting: 0, reading: 1, waiting: 2, translating: 2,
  cleaning: 3, typesetting: 4, done: 5 };

function langName(code) {
  if (code === "auto") return "Auto-detect";
  const all = { ...(appCfg?.source_langs || {}), ...(appCfg?.target_langs || {}) };
  return (all[code] || code).split(" (")[0];
}

// Title line: swap the upload box for "Translation Progress · Auto-detect → English · 29 pages"
function renderHead() {
  $("#upload-panel").hidden = true;
  $("#job-head").hidden = false;
  document.querySelector("main").classList.add("results");
  const quality = batch.quality === "best" ? "Best quality" : "Economy";
  $("#job-sub").textContent = `${batch.name} · ${langName(batch.source_lang)} → ${langName(batch.target_lang)}`
    + ` · ${batch.total} page${batch.total === 1 ? "" : "s"} · ${quality}`;
  $("#stop-btn").hidden = batch.status === "done";
}

function renderProgress() {
  const finished = batch.done + batch.failed;
  const done = batch.status === "done";
  const errors = batch.failed - (batch.stopped || 0);
  // done: all good · stopped: some pages were stopped · errors: some pages really failed
  const state = !done ? "running" : batch.stopped ? "stopped" : errors ? "errors" : "done";
  const card = $("#progress-panel");
  card.hidden = false;
  card.classList.toggle("done", state === "done");
  card.classList.toggle("stopped", state === "stopped" || state === "errors");
  $("#pc-icon").textContent = { running: "文", done: "✓", stopped: "⏸", errors: "!" }[state];
  $("#pc-title").textContent = { running: "Processing", done: "Overall Progress",
    stopped: "Stopped", errors: "Finished with errors" }[state];
  $("#pc-count").textContent = `${done ? batch.done : finished}/${batch.total}`;
  $("#bar-fill").style.width = `${(100 * (done ? batch.done : finished)) / batch.total}%`;
  // "2 Translating · 3 Erasing · 6 Pending"
  const counts = {};
  for (const p of batch.pages) {
    if (p.status === "queued" || p.status === "running") {
      const label = STAGE_LABEL[p.status === "queued" ? "queued" : p.stage] || "Working";
      counts[label] = (counts[label] || 0) + 1;
    }
  }
  const order = Object.values(STAGE_LABEL);
  $("#pc-detail").textContent = done ? "" : Object.entries(counts)
    .sort((a, b) => order.indexOf(b[0]) - order.indexOf(a[0])).map(([l, n]) => `${n} ${l}`).join(" · ");
  $("#pc-detail").hidden = done;
  // Single pages show the 5 steps; chapters show per-page chips instead
  const single = batch.total === 1;
  $("#stages").hidden = !single || done;
  if (single) {
    const p = batch.pages[0];
    renderStages(p.status === "done" ? "done" : p.status === "queued" ? "queued" : p.stage);
  }
}

function renderSummary() {
  const show = batch.done + batch.failed > 0;
  $("#summary-card").hidden = !show;
  if (!show) return;
  const stopped = batch.stopped || 0;
  const errors = batch.failed - stopped;
  const parts = [`${batch.total} page${batch.total === 1 ? "" : "s"}`, `${batch.done} translated`];
  if (stopped) parts.push(`${stopped} stopped`);
  if (errors) parts.push(`${errors} failed`);
  parts.push(`est. cost ${fmtUsd(batch.cost_usd)}`);
  $("#summary-text").textContent = `🗒 ${parts.join(" · ")}`;
  $("#retry-failed").hidden = !batch.failed;
  $("#retry-failed").textContent = errors ? `↻ Retry failed (${batch.failed})` : `▶ Resume (${stopped})`;
}

function renderChips() {
  const box = $("#page-chips");
  box.hidden = batch.total < 2;
  if (box.hidden) return;
  batch.pages.forEach((p, i) => {
    let chip = box.querySelector(`[data-id="${p.id}"]`);
    if (!chip) {
      chip = document.createElement("button");
      chip.type = "button";
      chip.dataset.id = p.id;
      chip.addEventListener("click", () => {
        const page = batch.pages.find((x) => x.id === p.id);
        if (page && (page.status === "done" || page.status === "error")) {
          selectPage(p.id);
          scrollToWorkspace();
        }
      });
      box.appendChild(chip);
    }
    const n = i + 1;
    if (p.status === "done") {
      chip.className = "chip done";
      chip.innerHTML = `✓ ${n}`;
      chip.title = `Page ${n}: done (${fmtUsd(p.cost_usd)}). Click to open.`;
    } else if (p.status === "error" && p.stopped) {
      chip.className = "chip paused";
      chip.innerHTML = `⏸ ${n}`;
      chip.title = `Page ${n}: stopped before it was translated. Resume or click to retry.`;
    } else if (p.status === "error") {
      chip.className = "chip error";
      chip.innerHTML = `! ${n}`;
      chip.title = `Page ${n}: failed. Click to see why and retry.`;
    } else {
      const step = STAGE_STEP[p.status === "queued" ? "queued" : p.stage] ?? 0;
      const dots = [0, 1, 2, 3, 4].map((k) => `<i class="${k < step ? "on" : k === step && p.status === "running" ? "now" : ""}"></i>`).join("");
      const label = p.status === "running" ? `<span class="lbl">${STAGE_LABEL[p.stage] || "Working"}</span>` : "";
      chip.className = `chip ${p.status}`;
      chip.innerHTML = `${n} <span class="dots">${dots}</span>${label}`;
      chip.title = `Page ${n}: ${STAGE_LABEL[p.status === "queued" ? "queued" : p.stage] || p.status}`;
    }
    chip.classList.toggle("selected", p.id === selectedId);
  });
}

function renderDownloadCard() {
  $("#download-card").hidden = batch.done === 0;
  $("#download-all").href = batch.download_url;
  $("#keep-days").textContent = appCfg?.retention_days ?? 10;
  $("#keep-until").textContent = new Date(batch.expires_at * 1000)
    .toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" });
}

$("#stop-btn").addEventListener("click", async () => {
  $("#stop-btn").disabled = true;
  await fetch(`/api/batches/${batch.id}/stop`, { method: "POST" });
  $("#stop-btn").disabled = false;
  ensurePolling();
});

// ‹ 3 / 26 › between finished pages
// Pages the arrows step through: finished and failed ones (failed pages show Retry)
function donePageIds() {
  return batch ? batch.pages.filter((p) => p.status === "done" || p.status === "error").map((p) => p.id) : [];
}

function renderPageNav() {
  const ids = batch ? batch.pages.map((p) => p.id) : [];
  $("#page-nav").hidden = ids.length < 2 && !(job && job.status === "done" && !job.regions.length);
  const i = ids.indexOf(selectedId || shownId);
  $("#page-pos").textContent = i >= 0 ? `${i + 1} / ${ids.length}` : `– / ${ids.length}`;
  // Short note about the page on screen, e.g. "No text found on this page"
  let note = "";
  if (job && job.id === selectedId) {
    if (job.status === "error") note = "Failed";
    else if (job.status === "done" && !job.regions.length) note = "No text found on this page";
  }
  $("#page-note").hidden = !note;
  $("#page-note").textContent = note;
}

function scrollToWorkspace() {
  const top = $("#toolbar").getBoundingClientRect().top + window.scrollY;
  window.scrollTo({ top });
}

function stepPage(step) {
  const ids = donePageIds();
  if (!ids.length) return;
  const i = ids.indexOf(selectedId);
  const next = ids[Math.min(ids.length - 1, Math.max(0, (i < 0 ? 0 : i) + step))];
  if (next && next !== selectedId) {
    selectPage(next);
    // Slide the thumbnail strip sideways to the current page (without scrolling the window)
    const thumb = document.querySelector(`.thumb[data-id="${next}"]`);
    const strip = $("#page-strip");
    if (thumb) strip.scrollTo({ left: thumb.offsetLeft - strip.clientWidth / 2 + thumb.clientWidth / 2 });
  }
}

$("#prev-page").addEventListener("click", () => stepPage(-1));
$("#next-page").addEventListener("click", () => stepPage(1));
document.addEventListener("keydown", (e) => {
  // Arrow keys flip pages, unless you're typing or the fullscreen reader is open
  if (!$("#reader").hidden || ["TEXTAREA", "INPUT", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (e.key === "ArrowRight") stepPage(1);
  else if (e.key === "ArrowLeft") stepPage(-1);
});

function renderCost() {
  if (!batch) return;
  const page = batch.pages.find((p) => p.id === shownId);
  const parts = [];
  if (page && batch.total > 1) parts.push(`This page: ${fmtUsd(page.cost_usd)}`);
  parts.push(`${batch.total > 1 ? "All pages" : "Cost"}: ${fmtUsd(batch.cost_usd)}`);
  $("#cost-info").textContent = `${parts.join(" · ")} (est.)`;
}

function renderStrip() {
  const strip = $("#page-strip");
  batch.pages.forEach((p, i) => {
    let el = strip.querySelector(`[data-id="${p.id}"]`);
    if (!el) {
      el = document.createElement("button");
      el.className = "thumb";
      el.dataset.id = p.id;
      el.title = p.filename;
      el.innerHTML = `<img alt="" loading="lazy"><span class="num">${i + 1}</span><span class="state"></span>`;
      el.querySelector("img").src = `/api/jobs/${p.id}/image/original`;
      el.addEventListener("click", () => selectPage(p.id));
      strip.appendChild(el);
    }
    const label = p.stage === "waiting" ? "In line…"
      : { queued: "Waiting", running: "Working…", done: "Done", error: "Failed" }[p.status];
    el.querySelector(".state").textContent = label;
    el.classList.remove("queued", "running", "done", "error");
    el.classList.add(p.status);
    el.classList.toggle("selected", p.id === selectedId);
  });
}

async function selectPage(id) {
  selectedId = id;
  document.querySelectorAll(".thumb, .chip").forEach((t) => t.classList.toggle("selected", t.dataset.id === id));
  const page = await (await fetch(`/api/jobs/${id}`)).json();
  shownStatus = page.status;
  $("#page-msg").hidden = true;
  if (page.status === "done") {
    job = page;
    showResult(page);
    return;
  }
  // Not translated (yet): show the original, and for a failure, why + Retry buttons
  closePop();
  $("#hotspots").innerHTML = "";
  job = page;
  shownId = null;
  $("#img-original").src = page.original_url;
  $("#cmp-original").src = page.original_url;
  $("#img-translated").removeAttribute("src");
  $("#bubbles").innerHTML = page.status === "error" ? ""
    : '<p class="note">This page is being translated…</p>';
  $("#retry-box").hidden = page.status !== "error";
  setRedo(page.status === "error");
  $("#retry-reason").textContent = `This page failed: ${page.error || "unknown error"}`;
  $("#edit-actions").hidden = true;
  $("#again-box").hidden = true;
  renderPageNav();
}

async function retryPage(id, quality) {
  const res = await fetch(`/api/jobs/${id}/retry`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(quality ? { quality } : {}),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    return pageMessage(err.detail || "Couldn't start the retry", true);
  }
  if (id === selectedId) {
    shownId = null;
    shownStatus = "queued";
    $("#retry-box").hidden = true;
    $("#edit-actions").hidden = true;
    $("#again-box").hidden = true;
    setRedo(false);
    $("#bubbles").innerHTML = "";
    pageMessage(`Translating this page again${quality === "best" ? " with Best quality" : ""}…`);
  }
  ensurePolling();
}

function pageMessage(text, bad = false) {
  $("#page-msg").hidden = false;
  $("#page-msg").textContent = text;
  $("#page-msg").classList.toggle("bad", bad);
}

$("#retry-economy").addEventListener("click", () => retryPage(selectedId, job?.quality || "economy"));
$("#retry-best").addEventListener("click", () => retryPage(selectedId, "best"));
$("#again-btn").addEventListener("click", () => retryPage(selectedId, $("#again-quality").value));

// Redo page (viewer toolbar): pick a quality from a small menu, then translate this page again
function setRedo(enabled) {
  $("#redo-btn").disabled = !enabled;
  $("#redo-btn").title = enabled ? "Translate this page again" : "Available once this page has finished";
  if (!enabled) closeRedoMenu();
}
function closeRedoMenu() {
  $("#redo-menu").hidden = true;
  $("#redo-btn").setAttribute("aria-expanded", "false");
}
$("#redo-btn").addEventListener("click", (e) => {
  e.stopPropagation();
  const menu = $("#redo-menu");
  if (!menu.hidden) return closeRedoMenu();
  for (const b of menu.querySelectorAll("button[data-quality]")) {
    const q = appCfg?.qualities?.[b.dataset.quality];
    const name = b.dataset.quality === "best" ? "Best quality" : "Economy";
    b.textContent = q ? `Redo with ${name} · ≈ ${fmtUsd(q.est_page_usd)}` : `Redo with ${name}`;
  }
  menu.hidden = false;
  $("#redo-btn").setAttribute("aria-expanded", "true");
  // The menu lines up with the button's right edge; on narrow screens slide it back on-screen
  menu.style.right = "0px";
  const left = menu.getBoundingClientRect().left;
  if (left < 8) menu.style.right = `${left - 8}px`;
});
$("#redo-menu").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-quality]");
  if (!b) return;
  closeRedoMenu();
  retryPage(selectedId, b.dataset.quality);
});
document.addEventListener("click", (e) => { if (!e.target.closest(".redo-wrap")) closeRedoMenu(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeRedoMenu(); });
$("#retry-failed").addEventListener("click", async () => {
  $("#retry-failed").disabled = true;
  for (const p of batch.pages.filter((p) => p.status === "error")) await retryPage(p.id);
  // (stopped and failed pages alike: resuming a stopped chapter is the same as retrying it)
  $("#retry-failed").disabled = false;
});

// ------------------------------------------------------------------ viewer + editor

function bust(url) { return `${url}?t=${Date.now()}`; }

function showResult(page) {
  shownId = page.id;
  shownStatus = page.status;
  $("#retry-box").hidden = true;
  $("#edit-actions").hidden = false;
  $("#again-box").hidden = false;
  setRedo(true);
  $("#again-quality").value = page.quality === "best" ? "economy" : "best";  // suggest the other one
  renderCost();
  renderPageNav();
  $("#result-panel").hidden = false;
  $("#img-original").src = page.original_url;
  $("#img-translated").src = bust(page.translated_url);
  $("#cmp-original").src = page.original_url;
  $("#cmp-translated").src = $("#img-translated").src;
  // Long webtoon strips scroll at full width instead of shrinking to the window height
  $("#img-translated").onload = (e) => {
    $("#compare").classList.toggle("strip", isStrip(e.target));
    drawHotspots();
  };
  if (popId !== null && page.id !== popPage) closePop();  // a different page: close the panel
  $("#edit-font").value = page.font_style || "manga";
  $("#download").href = page.translated_url;
  const stem = page.filename.split(" / ").pop().replace(/\.\w+$/, "");
  $("#download").download = stem + "_translated.png";

  const list = $("#bubbles");
  list.innerHTML = "";
  if (!page.regions.length) list.innerHTML = '<p class="note">No text found on this page.</p>';
  page.regions.forEach((r) => {
    const row = document.createElement("div");
    row.className = "bubble";
    row.innerHTML = `<div class="num">${r.id + 1}</div><div class="src"></div><textarea rows="2"></textarea>
      <div class="bubble-tools">
        <span class="size-ctl" title="Text size for this bubble (it never goes outside its box)">
          Size <button type="button" class="size-down" aria-label="Smaller text">−</button>
          <b class="size-val"></b>
          <button type="button" class="size-up" aria-label="Bigger text">+</button></span>
        <label title="Draw this bubble's text only where the original lettering was">
          <input type="checkbox" class="fit-orig"> Fit to original box</label>
        <label title="A background behind the text makes it easier to read over busy artwork">
          Background <select class="text-bg">
            <option value="none">None</option><option value="box">Box</option><option value="soft">Soft</option>
          </select></label>
        <span class="move-ctl">Move
          <span class="nudge" role="group" aria-label="Move this bubble's text">
            <button type="button" data-dx="-1" data-dy="-1" aria-label="Move up-left">↖</button>
            <button type="button" data-dx="0" data-dy="-1" aria-label="Move up">↑</button>
            <button type="button" data-dx="1" data-dy="-1" aria-label="Move up-right">↗</button>
            <button type="button" data-dx="-1" data-dy="0" aria-label="Move left">←</button>
            <button type="button" class="nudge-reset" data-reset="1" aria-label="Back to automatic position" title="Back to automatic position">⟲</button>
            <button type="button" data-dx="1" data-dy="0" aria-label="Move right">→</button>
            <button type="button" data-dx="-1" data-dy="1" aria-label="Move down-left">↙</button>
            <button type="button" data-dx="0" data-dy="1" aria-label="Move down">↓</button>
            <button type="button" data-dx="1" data-dy="1" aria-label="Move down-right">↘</button>
          </span></span>
      </div>`;
    row.querySelector(".src").textContent = r.source_text;
    const ta = row.querySelector("textarea");
    ta.value = r.translated_text;
    ta.dataset.id = r.id;
    row.dataset.scale = r.font_scale ?? 1;
    row.querySelector(".size-val").textContent = `${Math.round(row.dataset.scale * 100)}%`;
    row.querySelector(".fit-orig").checked = !!r.fit_original;
    row.querySelector(".text-bg").value = r.text_bg || "none";
    row.dataset.ox = r.offset_x || 0;
    row.dataset.oy = r.offset_y || 0;
    row.querySelector(".nudge-reset").classList.toggle("moved", !!(r.offset_x || r.offset_y));
    list.appendChild(row);
  });
  updatePageBg();
  // The first page shown for a batch: scroll so the toolbar sits at the top, then
  // toolbar + whole page + editor fill the screen
  // (no auto-scroll: the progress cards above stay in view, the page is just below)
}

// Save the editor (text, per-bubble size and box) and redraw the page. Only the lettering
// step runs, so it's quick and free. Clicks that arrive while a redraw is running are
// merged into one more redraw afterwards.
let rendering = false, renderAgain = false;
async function saveEdits() {
  if (!job || job.status !== "done") return;
  if (rendering) { renderAgain = true; return; }
  rendering = true;
  $("#rerender-btn").disabled = true;
  const translations = [...document.querySelectorAll("#bubbles .bubble")].map((row) => {
    const ta = row.querySelector("textarea");
    return { id: Number(ta.dataset.id), text: ta.value, scale: Number(row.dataset.scale),
             fit_original: row.querySelector(".fit-orig").checked,
             offset_x: Number(row.dataset.ox), offset_y: Number(row.dataset.oy),
             text_bg: row.querySelector(".text-bg").value };
  });
  const res = await fetch(`/api/jobs/${job.id}/translations`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ translations, font_style: $("#edit-font").value }),
  });
  rendering = false;
  $("#rerender-btn").disabled = false;
  if (!res.ok) return pageMessage("Re-render failed: this page isn't finished.", true);
  job = await res.json();
  $("#img-translated").src = bust(job.translated_url);
  $("#cmp-translated").src = $("#img-translated").src;
  if (renderAgain) { renderAgain = false; saveEdits(); }
}
$("#rerender-btn").addEventListener("click", saveEdits);

// Change a bubble's text size by `step` (10% steps, 40%..200%). Returns false at the limit.
function stepSize(row, step) {
  const scale = Math.min(2, Math.max(0.4, Math.round((Number(row.dataset.scale) + step) * 10) / 10));
  if (scale === Number(row.dataset.scale)) return false;
  row.dataset.scale = scale;
  row.querySelector(".size-val").textContent = `${Math.round(scale * 100)}%`;
  return true;
}
// Move a bubble's text by (dx, dy) image pixels
function moveText(row, dx, dy) {
  row.dataset.ox = Number(row.dataset.ox) + Math.round(dx);
  row.dataset.oy = Number(row.dataset.oy) + Math.round(dy);
  row.querySelector(".nudge-reset").classList.toggle("moved", row.dataset.ox != 0 || row.dataset.oy != 0);
}

// Per-bubble size -/+ and "Fit to original box": redraw right away
$("#bubbles").addEventListener("click", (e) => {
  const btn = e.target.closest(".size-down, .size-up");
  if (!btn) return;
  if (stepSize(btn.closest(".bubble"), btn.classList.contains("size-up") ? 0.1 : -0.1)) saveEdits();
});
// ------------------------------------------------- edit on the page (click a bubble)
// Each translated bubble gets an invisible click target over the translated image. Clicking
// one opens a small floating panel with that bubble's text, Size, Fit and Move controls.
// The panel just drives the same controls as the bubble's row in the editor list below,
// so both always agree, and you see each change on the page right where you're looking.
let popId = null;           // bubble id the floating panel is editing (null = closed)
let popPage = null;         // page (job id) that bubble belongs to
let popTextTimer = null;

function bubbleRow(id) {
  const ta = document.querySelector(`#bubbles textarea[data-id="${id}"]`);
  return ta ? ta.closest(".bubble") : null;
}

// Where a bubble's text is drawn, in image pixels (mirrors typeset.py: Fit to original box
// uses the original text box; Move shifts it).
function bubbleRect(r) {
  const b = (r.fit_original ? r.box : r.render_box) || r.box;
  const dx = r.offset_x || 0, dy = r.offset_y || 0;
  return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy];
}

function drawHotspots() {
  const layer = $("#hotspots"), img = $("#img-translated");
  layer.innerHTML = "";
  if (!job || job.status !== "done" || !img.naturalWidth) return;
  const W = img.naturalWidth, H = img.naturalHeight;
  for (const r of job.regions || []) {
    if (!(r.translated_text || "").trim()) continue;
    const [x1, y1, x2, y2] = bubbleRect(r);
    const hs = document.createElement("button");
    hs.type = "button";
    hs.className = "hotspot" + (r.id === popId ? " selected" : "");
    hs.dataset.id = r.id;
    hs.title = `Bubble ${r.id + 1}: click to adjust, drag to move, scroll to resize`;
    hs.setAttribute("aria-label", `Adjust bubble ${r.id + 1}`);
    Object.assign(hs.style, {
      left: `${Math.max(0, x1) / W * 100}%`, top: `${Math.max(0, y1) / H * 100}%`,
      width: `${(Math.min(W, x2) - Math.max(0, x1)) / W * 100}%`,
      height: `${(Math.min(H, y2) - Math.max(0, y1)) / H * 100}%`,
    });
    layer.appendChild(hs);
  }
  if (popId !== null) requestAnimationFrame(placePop);
}

// Click a bubble: open its panel. Drag it: move the text. Mouse wheel over the selected
// bubble: resize its text. While dragging, the outline carries a copy of the text so you
// can see where it'll land; the page is redrawn when you let go.
let drag = null;           // {hs, id, x, y, moved, imgRect, base} while the pointer is down
let suppressClick = false; // a drag ends with a click event; don't treat it as a click

$("#hotspots").addEventListener("pointerdown", (e) => {
  const hs = e.target.closest(".hotspot");
  if (!hs || e.button !== 0) return;
  // On touch screens only the selected bubble drags, so the page still scrolls normally
  if (e.pointerType === "touch" && !hs.classList.contains("selected")) return;
  const imgRect = $("#img-translated").getBoundingClientRect(), r = hs.getBoundingClientRect();
  drag = { hs, id: Number(hs.dataset.id), x: e.clientX, y: e.clientY, moved: false, imgRect,
           base: [r.left - imgRect.left, r.top - imgRect.top] };
  hs.setPointerCapture(e.pointerId);
});

$("#hotspots").addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) < 4) return;   // small wobble = still a click
  if (!drag.moved) {
    drag.moved = true;
    const { hs, imgRect, base } = drag;
    hs.classList.add("dragging");
    Object.assign(hs.style, {   // a moving copy of the text under the outline
      backgroundImage: `url("${$("#img-translated").src}")`,
      backgroundSize: `${imgRect.width}px ${imgRect.height}px`,
      backgroundPosition: `${-base[0]}px ${-base[1]}px`,
    });
  }
  drag.hs.style.transform = `translate(${dx}px, ${dy}px)`;
});

function endDrag(e) {
  if (!drag) return;
  const d = drag;
  drag = null;
  if (!d.moved) return;   // it was a click: the click handler opens the panel
  suppressClick = true;
  setTimeout(() => { suppressClick = false; }, 0);
  const img = $("#img-translated");
  const k = img.naturalWidth / d.imgRect.width;   // screen pixels -> image pixels
  const row = bubbleRow(d.id);
  if (row && e.type === "pointerup") {
    moveText(row, (e.clientX - d.x) * k, (e.clientY - d.y) * k);
    if (popId !== d.id) openPop(d.id); else syncPop();
    saveEdits();   // the redraw replaces the outlines (and the moving copy)
  } else {
    d.hs.classList.remove("dragging");
    d.hs.style.transform = d.hs.style.backgroundImage = "";
  }
}
$("#hotspots").addEventListener("pointerup", endDrag);
$("#hotspots").addEventListener("pointercancel", endDrag);

$("#hotspots").addEventListener("click", (e) => {
  const hs = e.target.closest(".hotspot");
  if (hs && !suppressClick) openPop(Number(hs.dataset.id));
});

// Mouse wheel over the selected bubble: up = bigger, down = smaller. Small trackpad
// movements add up until they're worth one 10% step; redraws are grouped.
let wheelSum = 0, wheelTimer = null;
$("#hotspots").addEventListener("wheel", (e) => {
  const hs = e.target.closest(".hotspot.selected");
  if (!hs) return;   // not selected: let the page scroll as usual
  e.preventDefault();
  wheelSum += e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;   // Firefox can report lines
  if (Math.abs(wheelSum) < 50) return;
  const row = bubbleRow(Number(hs.dataset.id));
  const changed = row && stepSize(row, wheelSum < 0 ? 0.1 : -0.1);
  wheelSum = 0;
  if (!changed) return;
  syncPop();
  clearTimeout(wheelTimer);
  wheelTimer = setTimeout(saveEdits, 250);
}, { passive: false });

function openPop(id) {
  const row = bubbleRow(id);
  if (!row) return;
  popId = id;
  popPage = job.id;
  $("#pop-title").textContent = `Bubble ${id + 1}`;
  $("#pop-text").value = row.querySelector("textarea").value;
  document.querySelectorAll(".hotspot").forEach((h) => h.classList.toggle("selected", Number(h.dataset.id) === id));
  document.querySelectorAll("#bubbles .bubble").forEach((b) => b.classList.toggle("active", b === row));
  syncPop();
  $("#bubble-pop").hidden = false;
  placePop();
}

function closePop() {
  popId = popPage = null;
  placePop.scrollFor = null;
  clearTimeout(popTextTimer);
  $("#bubble-pop").hidden = true;
  document.querySelectorAll(".hotspot.selected, #bubbles .bubble.active")
    .forEach((el) => el.classList.remove("selected", "active"));
}

// Copy the row's current settings into the panel
function syncPop() {
  const row = popId !== null && bubbleRow(popId);
  if (!row) return;
  $("#pop-size").textContent = row.querySelector(".size-val").textContent;
  $("#pop-fit").checked = row.querySelector(".fit-orig").checked;
  $("#pop-bg").value = row.querySelector(".text-bg").value;
  $("#pop-nudge .nudge-reset").classList.toggle("moved", row.querySelector(".nudge-reset").classList.contains("moved"));
}

// Put the panel next to the bubble (right, else left, else below); on phones it docks
// to the bottom of the screen so it never covers the bubble you're adjusting.
function placePop() {
  const pop = $("#bubble-pop");
  if (pop.hidden || popId === null) return;
  const hs = document.querySelector(`.hotspot[data-id="${popId}"]`);
  const docked = window.innerWidth <= 600 || !hs;
  pop.classList.toggle("docked", docked);
  if (docked) {
    pop.style.left = pop.style.top = "";
    // Keep the bubble visible above the docked panel
    if (hs && placePop.scrollFor !== popId) {
      placePop.scrollFor = popId;
      const r = hs.getBoundingClientRect(), free = window.innerHeight - pop.offsetHeight;
      if (r.bottom > free - 8 || r.top < 8) window.scrollBy({ top: r.top - Math.max(8, (free - r.height) / 2), behavior: "smooth" });
    }
    return;
  }
  const r = hs.getBoundingClientRect(), pw = pop.offsetWidth, ph = pop.offsetHeight, gap = 12;
  let left = r.right + gap;
  if (left + pw > window.innerWidth - 8) left = r.left - gap - pw;
  let top = r.top + r.height / 2 - ph / 2;
  if (left < 8) { left = r.left + r.width / 2 - pw / 2; top = r.bottom + gap; }
  left = Math.min(Math.max(8, left), window.innerWidth - pw - 8);
  top = Math.min(Math.max(8, top), window.innerHeight - ph - 8);
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}
window.addEventListener("resize", () => requestAnimationFrame(placePop));
window.addEventListener("scroll", () => requestAnimationFrame(placePop), { passive: true });

// Panel controls press the matching control in the bubble's row
function rowControl(selector) {
  const row = popId !== null && bubbleRow(popId);
  return row ? row.querySelector(selector) : null;
}
$("#pop-smaller").addEventListener("click", () => { rowControl(".size-down")?.click(); syncPop(); });
$("#pop-bigger").addEventListener("click", () => { rowControl(".size-up")?.click(); syncPop(); });
// Whole page background: shows the bubbles' common choice ("Mixed" if they differ) and
// sets every bubble on the page at once
function updatePageBg() {
  const values = new Set([...document.querySelectorAll("#bubbles .text-bg")].map((s) => s.value));
  $("#page-bg").value = values.size === 1 ? [...values][0] : "mixed";
}
$("#page-bg").addEventListener("change", (e) => {
  document.querySelectorAll("#bubbles .text-bg").forEach((s) => { s.value = e.target.value; });
  syncPop();
  saveEdits();
});

$("#pop-bg").addEventListener("change", (e) => {
  const sel = rowControl(".text-bg");
  if (!sel) return;
  sel.value = e.target.value;
  sel.dispatchEvent(new Event("change", { bubbles: true }));
});
$("#pop-fit").addEventListener("change", (e) => {
  const box = rowControl(".fit-orig");
  if (!box) return;
  box.checked = e.target.checked;
  box.dispatchEvent(new Event("change", { bubbles: true }));
});
// The panel's arrow pad is a copy of the row's; a click presses the same arrow in the row
$("#pop-nudge").innerHTML = [
  ["↖", "Move up-left"], ["↑", "Move up"], ["↗", "Move up-right"],
  ["←", "Move left"], ["⟲", "Back to automatic position"], ["→", "Move right"],
  ["↙", "Move down-left"], ["↓", "Move down"], ["↘", "Move down-right"],
].map(([icon, label]) => `<button type="button" aria-label="${label}" title="${label}"`
  + (icon === "⟲" ? ' class="nudge-reset"' : "") + `>${icon}</button>`).join("");
$("#pop-nudge").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  rowControl(`.nudge button[aria-label="${b.getAttribute("aria-label")}"]`)?.click();
  syncPop();
});
// Typing: copy into the row and redraw after a short pause
$("#pop-text").addEventListener("input", (e) => {
  const ta = rowControl("textarea");
  if (!ta) return;
  ta.value = e.target.value;
  clearTimeout(popTextTimer);
  popTextTimer = setTimeout(saveEdits, 700);
});
$("#pop-close").addEventListener("click", closePop);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && popId !== null) closePop(); });
document.addEventListener("mousedown", (e) => {
  if (popId !== null && !e.target.closest("#bubble-pop, .hotspot, #bubbles")) closePop();
});

// Arrow pad: move a bubble's text. One click = ~0.5% of the page width (5px on a 1024px
// page); the middle button puts it back where the app placed it.
$("#bubbles").addEventListener("click", (e) => {
  const btn = e.target.closest(".nudge button");
  if (!btn) return;
  const row = btn.closest(".bubble");
  if (btn.dataset.reset) {
    if (row.dataset.ox == 0 && row.dataset.oy == 0) return;
    row.dataset.ox = 0; row.dataset.oy = 0;
  } else {
    const step = Math.max(2, Math.round(($("#img-original").naturalWidth || 1000) / 200));
    moveText(row, Number(btn.dataset.dx) * step, Number(btn.dataset.dy) * step);
  }
  row.querySelector(".nudge-reset").classList.toggle("moved", row.dataset.ox != 0 || row.dataset.oy != 0);
  saveEdits();
});
$("#bubbles").addEventListener("change", (e) => {
  if (e.target.classList.contains("text-bg")) updatePageBg();
  if (e.target.classList.contains("fit-orig") || e.target.classList.contains("text-bg")) saveEdits();
});

// Changing the font of a finished page re-renders it right away
$("#edit-font").addEventListener("change", () => $("#rerender-btn").click());

// Live preview of the chosen lettering font
$("#font-style").addEventListener("change", (e) => {
  $("#font-preview").className = `font-preview font-${e.target.value}`;
});

// ------------------------------------------------------------------ before/after slider

(function setupSlider() {
  const cmp = $("#compare");
  let dragging = false;
  const move = (e) => {
    const rect = cmp.getBoundingClientRect();
    const pct = Math.min(100, Math.max(0, ((e.clientX - rect.left) / rect.width) * 100));
    cmp.style.setProperty("--pos", `${pct}%`);
  };
  cmp.addEventListener("pointerdown", (e) => { dragging = true; cmp.setPointerCapture(e.pointerId); move(e); });
  cmp.addEventListener("pointermove", (e) => dragging && move(e));
  cmp.addEventListener("pointerup", () => { dragging = false; });
})();

function isStrip(img) {
  return img.naturalHeight > 2.5 * img.naturalWidth;
}

// ------------------------------------------------------------------ fullscreen reader

const reader = { pages: [], index: 0, original: false };

function readerPages() {
  // Finished pages of the current batch, or just the page on screen
  if (batch) return batch.pages.filter((p) => p.status === "done").map((p) => p.id);
  return job ? [job.id] : [];
}

function renderReader() {
  const id = reader.pages[reader.index];
  if (!id) return;
  const img = $("#reader-img");
  img.onload = () => {
    // Strips: full width, scroll down to read. Pages: fit the whole page on screen.
    $("#reader").classList.toggle("scroll", isStrip(img));
  };
  img.src = `/api/jobs/${id}/image/${reader.original ? "original" : "translated"}`;
  $("#reader-count").textContent = `${reader.index + 1} / ${reader.pages.length}`;
  $("#reader-orig").classList.toggle("on", reader.original);
  // Preload the next page so flipping is instant
  const next = reader.pages[reader.index + 1];
  if (next) new Image().src = `/api/jobs/${next}/image/translated`;
}

function openReader() {
  reader.pages = readerPages();
  if (!reader.pages.length) return;
  reader.index = Math.max(0, reader.pages.indexOf(shownId));
  reader.original = false;
  $("#reader").hidden = false;
  try { $("#reader").requestFullscreen?.().catch(() => {}); } catch (e) { /* not allowed: overlay still works */ }
  renderReader();
}

function closeReader() {
  $("#reader").hidden = true;
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
}

function flip(step) {
  reader.index = Math.min(reader.pages.length - 1, Math.max(0, reader.index + step));
  $("#reader").scrollTop = 0;
  renderReader();
}

$("#read-btn").addEventListener("click", openReader);
$("#reader-close").addEventListener("click", closeReader);
$("#reader-prev").addEventListener("click", () => flip(-1));
$("#reader-next").addEventListener("click", () => flip(1));
$(".reader-zone.prev").addEventListener("click", () => flip(-1));
$(".reader-zone.next").addEventListener("click", () => flip(1));
$("#reader-orig").addEventListener("click", () => { reader.original = !reader.original; renderReader(); });
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement && !$("#reader").hidden) $("#reader").hidden = true;
});
document.addEventListener("keydown", (e) => {
  if ($("#reader").hidden) return;
  if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); flip(1); }
  else if (e.key === "ArrowLeft") flip(-1);
  else if (e.key === "Escape") closeReader();
  else if (e.key.toLowerCase() === "o" && !reader.original) { reader.original = true; renderReader(); }
});
document.addEventListener("keyup", (e) => {
  if (!$("#reader").hidden && e.key.toLowerCase() === "o") { reader.original = false; renderReader(); }
});

document.querySelectorAll(".seg button").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("active", x === b));
    $("#viewer").className = b.dataset.view;
    if (!["translated", "side"].includes(b.dataset.view)) closePop();
    else requestAnimationFrame(placePop);
  }));

// Opened from the dashboard (or reloaded): /index.html?batch=<id>
async function openBatchFromUrl() {
  const id = new URLSearchParams(location.search).get("batch");
  if (!id) return;
  const res = await fetch(`/api/batches/${id}`);
  if (!res.ok) return history.replaceState(null, "", location.pathname);
  resetBatchView();
  batch = await res.json();
  $("#progress-panel").hidden = false;
  pollBatch();
}

currentUser.then(async () => {
  await loadConfig();
  openBatchFromUrl();
});
