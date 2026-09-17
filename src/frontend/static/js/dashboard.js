"use strict";

/* -------------------------------------------------------- utilidades */

function notify(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(notify._t);
  notify._t = setTimeout(() => { el.hidden = true; }, 3500);
}

const STATUS_LABEL = {
  safe: "Completo",
  partial: "Incompleto",
  unsafe: "Sin EPP",
};

// Mismas palabras que se queman en el video en vivo y en la foto de
// evidencia (ver _RISK_STATUS_WORD en engine.py): antes esta columna decía
// "Crítico/Alto" mientras el video y la foto decían "SIN EPP/FALTA" -- dos
// vocabularios para lo mismo. Ahora es un solo lenguaje visual en todo el
// sistema.
const RISK_LABEL = {
  critical: "SIN EPP",
  high: "FALTA",
  moderate: "Medio",
  low: "Bajo",
};

const EVENT_LABEL = { no_ppe: "Sin EPP", zone_intrusion: "Intrusión en zona" };

const itemInfo = (itemsDef, key) =>
  itemsDef.find((it) => it.key === key) || { key, label: key, detectable: false };

/* ------------------------------------------------------------ estado */

async function refreshProcessing() {
  try {
    const p = await (await fetch("/api/processing")).json();
    const vid = p.video || {};
    const pill = document.getElementById("status-pill");
    const txt = document.getElementById("status-text");
    const dot = pill.querySelector(".dot");
    const bar = document.getElementById("video-bar");
    const vs = document.getElementById("video-status");

    // Sincronizar tab activo con la fuente del servidor
    const src = p.source || "camera";
    const activeTab = document.querySelector(".tab.active");
    if (!activeTab || activeTab.dataset.src !== src) {
      activateTab(src);
    }

    if (p.camera_error && src === "camera") {
      txt.textContent = "Sin señal";
      pill.className = "status-pill bad";
      document.getElementById("no-signal").hidden = false;
    } else if (src === "camera") {
      txt.textContent = "Cámara en vivo";
      pill.className = "status-pill ok";
      document.getElementById("no-signal").hidden = true;
    } else if (src === "video") {
      if (vid.active) {
        txt.textContent = "Reproduciendo video";
        pill.className = "status-pill ok";
        vs.textContent = vid.total > 0
          ? `${Math.round(vid.pos/vid.total*100)}%  ·  ${vid.pos}/${vid.total} frames`
          : "";
        bar.style.width = vid.total > 0 ? Math.round(vid.pos/vid.total*100)+"%" : "0%";
      } else if (vid.done) {
        txt.textContent = "Video finalizado";
        pill.className = "status-pill warn";
        vs.textContent = vid.total > 0 ? `${vid.total} frames procesados` : "Finalizado";
        bar.style.width = "100%";
        document.getElementById("btn-video").disabled = false;
      } else {
        txt.textContent = "Sin video";
        pill.className = "status-pill warn";
      }
    } else {
      txt.textContent = "Foto analizada";
      pill.className = "status-pill ok";
    }
    dot.style.display = "inline-block";
  } catch (e) {
    document.getElementById("status-pill").className = "status-pill bad";
    document.getElementById("status-text").textContent = "Sin conexión";
  }
}

/* --------------------------------------------------------------- EPP */

function updateAnalysisTag(r) {
  const tag = document.getElementById("analysis-tag");
  const age = r.updated_at ? (Date.now() / 1000 - r.updated_at) : null;

  tag.classList.remove("tag-ok", "tag-warn", "tag-bad");
  if (age === null || age > 10) {
    tag.textContent = "Sin análisis reciente";
    tag.classList.add("tag-bad");
  } else if (!r.total_persons) {
    tag.textContent = "Sin personas en cuadro";
    tag.classList.add("tag-warn");
  } else if (r.unsafe > 0) {
    tag.textContent = `${r.total_persons} persona(s) · ${r.unsafe} sin EPP`;
    tag.classList.add("tag-bad");
  } else if (r.partial > 0) {
    tag.textContent = `${r.total_persons} persona(s) · ${r.partial} incompleta(s)`;
    tag.classList.add("tag-warn");
  } else {
    tag.textContent = `${r.total_persons} persona(s) · EPP OK`;
    tag.classList.add("tag-ok");
  }
}

async function refreshPpe() {
  try {
    const r = await (await fetch("/api/ppe/report")).json();

    document.getElementById("ppe-total").textContent = r.total_persons;
    document.getElementById("ppe-safe").textContent = r.safe;
    document.getElementById("ppe-partial").textContent = r.partial;
    document.getElementById("ppe-unsafe").textContent = r.unsafe;

    updateAnalysisTag(r);
    updateVehicleTag(r.vehicles || []);
    renderChecklist(r.items_def || [], r.items);
    renderPersons(r.persons || [], r.items_def || []);
  } catch (e) { console.error("ppe:", e); }
}

function updateVehicleTag(vehicles) {
  const tag = document.getElementById("vehicle-tag");
  if (!vehicles.length) { tag.hidden = true; return; }
  const counts = {};
  vehicles.forEach((v) => { counts[v.class_name] = (counts[v.class_name] || 0) + 1; });
  const labels = { forklift: "Montacargas" };
  tag.textContent = Object.entries(counts)
    .map(([k, n]) => `${labels[k] || k}: ${n}`)
    .join(" · ");
  tag.hidden = false;
}

function renderChecklist(itemsDef, items) {
  const box = document.getElementById("ppe-checklist");
  box.innerHTML = "";
  itemsDef.forEach((def) => {
    const data = items[def.key];
    const div = document.createElement("div");
    div.className = "check-row";

    let icon, iconCls;
    if (!def.detectable) {
      icon = "—";
      iconCls = "na";
    } else if (!data) {
      icon = "◦";
      iconCls = "wait";
    } else if (data.missing === 0 && data.checked > 0) {
      icon = "✓";
      iconCls = "ok";
    } else if (data && data.missing > 0) {
      icon = "✕";
      iconCls = "bad";
    } else {
      icon = "◦";
      iconCls = "wait";
    }

    const detail = def.detectable && data
      ? `<span class="check-count">${data.checked}/${data.checked + data.missing}</span>`
      : '<span class="check-count muted">esperando…</span>';

    div.innerHTML = `
      <span class="check-icon ${iconCls}">${icon}</span>
      <span class="check-name">${def.label}</span>
      ${detail}`;
    box.appendChild(div);
  });
}

/* ------------------------------------------------------------- personas */

function renderPersons(persons, itemsDef) {
  const box = document.getElementById("persons-list");
  box.innerHTML = "";
  if (!persons.length) {
    box.innerHTML = '<p class="empty">Sin personas a la vista.</p>';
    return;
  }
  persons.forEach((p) => {
    const card = document.createElement("div");
    card.className = `person-card ${p.status}`;
    const chips = itemsDef.map((def) => {
      const val = p.items ? p.items[def.key] : undefined;
      let icon, cls;
      if (!def.detectable) { icon = "—"; cls = "na"; }
      else if (val === undefined) { icon = "◦"; cls = "wait"; }
      else if (val) { icon = "✓"; cls = "ok"; }
      else { icon = "✕"; cls = "bad"; }
      return `<span class="chip ${cls}" title="${def.label}">${icon} <i>${def.label.split(" ")[0]}</i></span>`;
    });
    const confPct = Number.isFinite(p.confidence) ? Math.round(p.confidence * 100) : null;
    card.innerHTML = `
      <div class="person-head">
        <b>${p.id + 1} · ${STATUS_LABEL[p.status] || "Persona"}</b>
        ${confPct !== null ? `<span class="person-conf" title="Confianza de detección">${confPct}%</span>` : ""}
        ${p.missing && p.missing.length
          ? `<span class="person-missing">${p.missing.map((k) => itemInfo(itemsDef, k).label).join(", ")}</span>`
          : ""}
      </div>
      <div class="person-chips">${chips.join("")}</div>`;
    box.appendChild(card);
  });
}

/* ------------------------------------------------------------ eventos */

let _lastEvents = [];

async function refreshEvents() {
  try {
    const events = await (await fetch("/api/events?limit=30")).json();
    _lastEvents = events;
    const tbody = document.getElementById("events-body");
    tbody.innerHTML = "";
    if (!events.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty">Sin eventos aún.</td></tr>';
      return;
    }
    events.forEach((ev) => {
      const time = new Date(ev.created_at).toLocaleTimeString("es-CO");
      const label = ev.zone_label || EVENT_LABEL[ev.type] || ev.type.replace(/_/g, " ");
      const snap = ev.snapshot
        ? `<img class="snap" src="/snapshots/${ev.snapshot}" alt="evidencia" onclick="openEvidence(${ev.id})">`
        : '<span class="muted">—</span>';
      const vTime = fmtVideoTime(ev.video_time);
      const originCell = vTime
        ? `${escapeHtml(displayName(ev.source || "—"))}<br><span class="muted" style="font-size:10px">min ${vTime}</span>`
        : escapeHtml(displayName(ev.source || "—"));
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${time}</td>
        <td>${snap}</td>
        <td class="muted" title="${escapeHtml(ev.source || "")}">${originCell}</td>
        <td><span class="pill ${ev.risk_level}">${RISK_LABEL[ev.risk_level] || ev.risk_level}</span></td>
        <td>${label}</td>
        <td><span class="status ${ev.status}">${statusLabel(ev.status)}</span></td>
        <td>${ev.status === "open"
          ? `<button class="act" onclick="resolve(${ev.id})">Resolver</button>
             <button class="act" onclick="escalate(${ev.id})">Escalar</button>`
          : ""}</td>`;
      tbody.appendChild(tr);
    });
  } catch (e) { console.error("events:", e); }
}

function fmtVideoTime(seconds) {
  if (seconds === null || seconds === undefined) return null;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

let _evidenceEventId = null;

function openEvidence(id) {
  const ev = _lastEvents.find((e) => e.id === id);
  if (!ev || !ev.snapshot) return;
  const vTime = fmtVideoTime(ev.video_time);
  _evidenceEventId = id;
  document.getElementById("evidence-img").src = `/snapshots/${ev.snapshot}`;
  document.getElementById("evidence-title").textContent =
    new Date(ev.created_at).toLocaleTimeString("es-CO") + (ev.source ? " · " + ev.source : "")
    + (vTime ? ` · min ${vTime} del video` : "");
  document.getElementById("evidence-desc").textContent = ev.zone_label || "";
  document.getElementById("evidence-actions").hidden = ev.status !== "open";
  document.getElementById("evidence-panel").hidden = false;
}

function closeEvidence() {
  document.getElementById("evidence-panel").hidden = true;
}

async function resetEvents() {
  if (!confirm("¿Borrar todo el historial de eventos y sus fotos? No se puede deshacer.")) return;
  try {
    await fetch("/api/events/reset", { method: "POST" });
    closeEvidence();
    notify("Historial de eventos reiniciado.");
    refreshEvents();
  } catch (e) {
    notify("Error de conexión al reiniciar eventos.");
  }
}

function statusLabel(s) {
  return s === "open" ? "Abierto"
    : s === "escalated" ? "Escalado"
    : s === "resolved" ? "Resuelto" : "Revisado";
}

async function resolve(id) {
  await fetch(`/api/events/${id}/resolve`, { method: "POST" });
  refreshEvents();
}

async function escalate(id) {
  await fetch(`/api/events/${id}/escalate`, { method: "POST" });
  refreshEvents();
}

/* ------------------------------------------------------------- fuente */

function activateTab(src) {
  document.querySelectorAll(".tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.src === src);
  });
  document.getElementById("video-controls").hidden = src !== "video";
  document.getElementById("photo-controls").hidden = src !== "photo";
}

async function changeSource(src) {
  activateTab(src);
  fetch("/api/source", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source: src }),
  }).catch(() => {});
}

/* ------------------------------------------------------------- upload */

function uploadFile(kind) {
  const inputId = kind === "video" ? "video-input" : "photo-input";
  const file = document.getElementById(inputId).files && document.getElementById(inputId).files[0];
  if (!file) { notify("Selecciona un archivo primero."); return; }

  const form = new FormData();
  form.append("file", file);
  form.append("kind", kind);

  if (kind === "video") {
    document.getElementById("btn-video").disabled = true;
    document.getElementById("video-status").textContent = "Subiendo video…";
    document.getElementById("video-bar").style.width = "0%";
  } else {
    document.getElementById("photo-status").textContent = "Analizando imagen…";
  }

  fetch("/api/upload", { method: "POST", body: form })
    .then((r) => r.json())
    .then((data) => {
      if (!data.ok) {
        notify("Error: " + (data.error || "desconocido"));
        if (kind === "video") {
          document.getElementById("btn-video").disabled = false;
          document.getElementById("video-status").textContent = "";
        } else {
          document.getElementById("photo-status").textContent = "";
        }
      } else if (kind === "video") {
        activateTab("video");
        document.getElementById("video-status").textContent = "Video cargado. Reproduciendo…";
        notify("Video cargado. Reproduciendo en el visor.");
        document.getElementById("btn-video").disabled = false;
      } else {
        document.getElementById("photo-status").textContent = "Imagen analizada.";
        notify("Imagen analizada. El resultado queda en el visor.");
      }
    })
    .catch((err) => {
      console.error(err);
      notify("Error de conexión al subir archivo.");
      if (kind === "video") {
        document.getElementById("btn-video").disabled = false;
        document.getElementById("video-status").textContent = "";
      } else {
        document.getElementById("photo-status").textContent = "";
      }
    });
}

/* ------------------------------------------------------------- library */

function fmtDuration(s) {
  if (!s) return "–";
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return `${m}:${String(r).padStart(2, "0")}`;
}

function fmtSize(bytes) {
  if (!bytes) return "–";
  return bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.round(bytes / 1e3)} KB`;
}

let _libraryVideos = [];

async function refreshVideos() {
  try {
    const r = await (await fetch("/api/videos")).json();
    _libraryVideos = (r.videos || []).map((v, i) => ({ ...v, index: i }));
    renderLibrary();
  } catch (e) { console.error("videos:", e); }
}

function renderLibrary() {
  const box = document.getElementById("video-library");
  const status = document.getElementById("library-status");
  box.innerHTML = "";
  if (!_libraryVideos.length) {
    status.textContent = "Aún no hay videos. Sube uno o descarga de YouTube.";
    box.innerHTML = '<p class="empty">—</p>';
    return;
  }
  status.textContent = `${_libraryVideos.length} video(s) disponibles.`;
  _libraryVideos.forEach((v) => {
    const card = document.createElement("div");
    card.className = "vid-card";
    const thumb = v.thumb
      ? `<img class="vid-thumb" src="/thumbs/${encodeURIComponent(v.thumb)}" alt="" loading="lazy">`
      : '<div class="vid-thumb placeholder">▶</div>';
    card.innerHTML = `
      ${thumb}
      <div class="vid-meta">
        <div class="vid-name" title="${escapeHtml(v.name)}">${escapeHtml(displayName(v.name))}</div>
        <div class="vid-sub">${fmtDuration(v.duration)} · ${fmtSize(v.size)}</div>
        <button class="act primary" id="play-${v.index}" onclick="playVideo(${v.index})">Reproducir</button>
      </div>`;
    box.appendChild(card);
  });
}

function displayName(name) {
  return name.replace(/\.mp4$/i, "").replace(/_/g, " ").trim();
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

async function playVideo(index) {
  const v = _libraryVideos[index];
  if (!v) return;
  try {
    const r = await (await fetch("/api/videos/play", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: v.name }),
    })).json();
    if (!r.ok) { notify("Error: " + (r.error || "no se pudo reproducir")); return; }
    activateTab("video");
    document.getElementById("video-status").textContent = `Reproduciendo: ${displayName(v.name)}…`;
    notify("Reproduciendo video de la biblioteca.");
  } catch (e) {
    notify("Error de conexión al reproducir.");
    console.error(e);
  }
}

let _dlPoller = null;

async function downloadVideo() {
  const url = document.getElementById("dl-url").value.trim();
  if (!url) { notify("Pega una URL de YouTube primero."); return; }
  if (!/youtube\..*v=|youtu\.be\//.test(url)) {
    notify("Esa URL no parece de YouTube.");
    return;
  }
  const btn = document.getElementById("btn-dl");
  const barEl = document.getElementById("dl-bar");
  const st = document.getElementById("dl-status");
  btn.disabled = true;
  st.textContent = "Iniciando descarga…";
  barEl.style.width = "0%";
  try {
    const r = await (await fetch("/api/videos/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    })).json();
    if (!r.ok) { notify("Error: " + (r.error || "descarga no iniciada")); btn.disabled = false; return; }
    if (r.already) { notify("Ese video ya está en la biblioteca."); }
    startDlPoll(url);
  } catch (e) {
    btn.disabled = false;
    notify("Error de conexión al descargar.");
    console.error(e);
  }
}

function startDlPoll(url) {
  clearInterval(_dlPoller);
  const btn = document.getElementById("btn-dl");
  const barEl = document.getElementById("dl-bar");
  const st = document.getElementById("dl-status");
  _dlPoller = setInterval(async () => {
    const r = await (await fetch(`/api/videos/download/status?url=${encodeURIComponent(url)}`)).json();
    const s = r.status || {};
    if (s.state === "downloading") {
      st.textContent = `Descargando… ${Math.round(s.progress)}%`;
      barEl.style.width = `${s.progress}%`;
    } else if (s.state === "done") {
      clearInterval(_dlPoller);
      st.textContent = "Descarga completada.";
      barEl.style.width = "100%";
      btn.disabled = false;
      document.getElementById("dl-url").value = "";
      notify("Video descargado a la biblioteca.");
      refreshVideos();
    } else if (s.state === "error") {
      clearInterval(_dlPoller);
      st.textContent = "Error en la descarga.";
      barEl.style.width = "0%";
      btn.disabled = false;
      notify("Error: " + (s.error || "desconocido"));
    }
  }, 1500);
}

/* ------------------------------------------------------------ bootstrap */

document.querySelectorAll(".tab").forEach((t) => {
  t.addEventListener("click", () => changeSource(t.dataset.src));
});
document.getElementById("btn-video").addEventListener("click", () => uploadFile("video"));
document.getElementById("btn-photo").addEventListener("click", () => uploadFile("photo"));
document.getElementById("btn-dl").addEventListener("click", downloadVideo);
document.getElementById("btn-reset-events").addEventListener("click", resetEvents);
document.getElementById("evidence-close").addEventListener("click", closeEvidence);
document.getElementById("evidence-resolve").addEventListener("click", async () => {
  if (_evidenceEventId == null) return;
  await resolve(_evidenceEventId);
  closeEvidence();
});
document.getElementById("evidence-escalate").addEventListener("click", async () => {
  if (_evidenceEventId == null) return;
  await escalate(_evidenceEventId);
  closeEvidence();
});

window.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && document.activeElement && document.activeElement.id === "dl-url") {
    downloadVideo();
  }
});

refreshProcessing();
refreshPpe();
refreshEvents();
refreshVideos();
setInterval(refreshProcessing, 1000);
setInterval(refreshPpe, 2000);
setInterval(refreshEvents, 3000);
setInterval(refreshVideos, 8000);
