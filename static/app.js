import { escapeHtml, renderMarkdown } from "/static/markdown.js?v=19";

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

const state = {
  user: null,
  editingAdminUserId: null,
  adminUsersCache: [],
  sessionId: null,
  title: "Neuer Chat",
  messages: [],
  sessions: [],
  capabilities: null,
  activeModel: null,
  activeModelId: null,
  models: [],
  modelSwitching: false,
  switchingTarget: null,
  online: null,
  llmOnline: false,
  streaming: false,
  autoScroll: true,
  abortController: null,
  memoriesCache: [],
  ipLocation: null,
  gpsCache: null,
  params: {
    mode: "auto",
    temperature: null, // null => router default
    maxTokens: 4096,
    useMemory: localStorage.getItem("wintermute_memory") !== "0",
    useRag: false,
    webMode: "auto",
    enableTools: true,
    locationMode: localStorage.getItem("wintermute_location_mode") || "auto",
    embedMedia: localStorage.getItem("wintermute_embed_media") !== "0",
    verbose: localStorage.getItem("wintermute_verbose") === "1",
  },
};

const el = {
  sidebar: document.getElementById("sidebar"),
  backdrop: document.getElementById("sidebarBackdrop"),
  sidebarToggleBtn: document.getElementById("sidebarToggleBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  saveNowBtn: document.getElementById("saveNowBtn"),
  sessionSearch: document.getElementById("sessionSearch"),
  sessionList: document.getElementById("sessionList"),
  healthDot: document.getElementById("healthDot"),
  healthText: document.getElementById("healthText"),
  userDisplayName: document.getElementById("userDisplayName"),
  userRoleBadge: document.getElementById("userRoleBadge"),
  settingsMenuBtn: document.getElementById("settingsMenuBtn"),
  settingsMenu: document.getElementById("settingsMenu"),
  memoryBtn: document.getElementById("memoryBtn"),
  accountBtn: document.getElementById("accountBtn"),
  adminUsersBtn: document.getElementById("adminUsersBtn"),
  themeBtn: document.getElementById("themeBtn"),
  accountModal: document.getElementById("accountModal"),
  closeAccountModal: document.getElementById("closeAccountModal"),
  accountForm: document.getElementById("accountForm"),
  accFullName: document.getElementById("accFullName"),
  accEmail: document.getElementById("accEmail"),
  accCustomPrompt: document.getElementById("accCustomPrompt"),
  accMsg: document.getElementById("accMsg"),
  passwordForm: document.getElementById("passwordForm"),
  pwdCurrent: document.getElementById("pwdCurrent"),
  pwdNew: document.getElementById("pwdNew"),
  pwdConfirm: document.getElementById("pwdConfirm"),
  pwdMsg: document.getElementById("pwdMsg"),
  adminModal: document.getElementById("adminModal"),
  closeAdminModal: document.getElementById("closeAdminModal"),
  adminUsersList: document.getElementById("adminUsersList"),
  adminUserForm: document.getElementById("adminUserForm"),
  adminFormTitle: document.getElementById("adminFormTitle"),
  adminCancelEditBtn: document.getElementById("adminCancelEditBtn"),
  admUsername: document.getElementById("admUsername"),
  admFullName: document.getElementById("admFullName"),
  admEmail: document.getElementById("admEmail"),
  admRole: document.getElementById("admRole"),
  admPassword: document.getElementById("admPassword"),
  admPwdLabel: document.getElementById("admPwdLabel"),
  admActive: document.getElementById("admActive"),
  admCustomPrompt: document.getElementById("admCustomPrompt"),
  admMsg: document.getElementById("admMsg"),
  admSubmitBtn: document.getElementById("admSubmitBtn"),
  logoutBtn: document.getElementById("logoutBtn"),
  chatTitle: document.getElementById("chatTitle"),
  headerPills: document.getElementById("headerPills"),
  offlineBanner: document.getElementById("offlineBanner"),
  offlineBannerText: document.getElementById("offlineBannerText"),
  retryHealthBtn: document.getElementById("retryHealthBtn"),
  messagesWrap: document.getElementById("messagesWrap"),
  messagesInner: document.getElementById("messagesInner"),
  scrollToBottomBtn: document.getElementById("scrollToBottomBtn"),
  advancedParamsBtn: document.getElementById("advancedParamsBtn"),
  advancedParamsMenu: document.getElementById("advancedParamsMenu"),
  advancedActiveDot: document.getElementById("advancedActiveDot"),
  modelSelectGroup: document.getElementById("modelSelectGroup"),
  modelSelect: document.getElementById("modelSelect"),
  modeSelect: document.getElementById("modeSelect"),
  tempSlider: document.getElementById("tempSlider"),
  tempVal: document.getElementById("tempVal"),
  tempResetBtn: document.getElementById("tempResetBtn"),
  maxTokensSelect: document.getElementById("maxTokensSelect"),
  memoryToggle: document.getElementById("memoryToggle"),
  ragToggle: document.getElementById("ragToggle"),
  webModeSelect: document.getElementById("webModeSelect"),
  toolsToggle: document.getElementById("toolsToggle"),
  locationToggle: document.getElementById("locationToggle"),
  mediaToggle: document.getElementById("mediaToggle"),
  verboseToggle: document.getElementById("verboseToggle"),
  memoryModal: document.getElementById("memoryModal"),
  closeMemoryModal: document.getElementById("closeMemoryModal"),
  memoryAddForm: document.getElementById("memoryAddForm"),
  memoryAddInput: document.getElementById("memoryAddInput"),
  memoryAddCategory: document.getElementById("memoryAddCategory"),
  memorySearchInput: document.getElementById("memorySearchInput"),
  memoryCountBadge: document.getElementById("memoryCountBadge"),
  memoryPruneBtn: document.getElementById("memoryPruneBtn"),
  memoryMsg: document.getElementById("memoryMsg"),
  memoryList: document.getElementById("memoryList"),
  promptInput: document.getElementById("promptInput"),
  sendBtn: document.getElementById("sendBtn"),
};

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("wintermute_theme", theme);
  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) {
    metaTheme.setAttribute("content", theme === "light" ? "#F4F7FA" : "#111318");
  }
}

setTheme(localStorage.getItem("wintermute_theme") || "dark");

function isMobileViewport() {
  return window.matchMedia("(max-width: 820px)").matches;
}

if (!isMobileViewport() && localStorage.getItem("wintermute_sidebar_collapsed") === "1") {
  el.sidebar.classList.add("collapsed");
}

function closeMobileSidebar() {
  el.sidebar.classList.remove("open");
  el.backdrop.classList.remove("open");
}

el.sidebarToggleBtn.addEventListener("click", () => {
  if (isMobileViewport()) {
    el.sidebar.classList.toggle("open");
    el.backdrop.classList.toggle("open");
  } else {
    const collapsed = el.sidebar.classList.toggle("collapsed");
    localStorage.setItem("wintermute_sidebar_collapsed", collapsed ? "1" : "0");
  }
});
el.backdrop.addEventListener("click", closeMobileSidebar);

function closeAdvancedMenu() {
  el.advancedParamsMenu.hidden = true;
  el.advancedParamsBtn.setAttribute("aria-expanded", "false");
}

el.advancedParamsBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const nextHidden = !el.advancedParamsMenu.hidden;
  el.advancedParamsMenu.hidden = nextHidden;
  el.advancedParamsBtn.setAttribute("aria-expanded", nextHidden ? "false" : "true");
});

function closeSettingsMenu() {
  el.settingsMenu.hidden = true;
  el.settingsMenuBtn.setAttribute("aria-expanded", "false");
}

el.settingsMenuBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const nextHidden = !el.settingsMenu.hidden;
  el.settingsMenu.hidden = nextHidden;
  el.settingsMenuBtn.setAttribute("aria-expanded", nextHidden ? "false" : "true");
});

document.addEventListener("click", (e) => {
  if (!el.settingsMenu.hidden && !el.settingsMenu.contains(e.target) && e.target !== el.settingsMenuBtn) {
    closeSettingsMenu();
  }
  if (!el.advancedParamsMenu.hidden && !el.advancedParamsMenu.contains(e.target) && !el.advancedParamsBtn.contains(e.target)) {
    closeAdvancedMenu();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (!el.settingsMenu.hidden) closeSettingsMenu();
    if (!el.advancedParamsMenu.hidden) closeAdvancedMenu();
  }
});

el.themeBtn.addEventListener("click", () => {
  closeSettingsMenu();
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  setTheme(cur === "dark" ? "light" : "dark");
});

el.logoutBtn.addEventListener("click", async () => {
  closeSettingsMenu();
  await fetch("/auth/logout", { method: "POST" });
  window.location.href = "/login";
});

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  if (res.status === 401) {
    window.location.href = "/login";
    throw new Error("Nicht angemeldet");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

function updateHeaderPills() {
  const p = state.params;
  const activeName = state.activeModel || state.capabilities?.model || "";
  const activeMeta = state.models.find((m) => m.id === state.activeModelId);
  const modelTooltip = activeMeta
    ? `${activeMeta.id} (${activeMeta.size_gib} GiB)`
    : activeName;

  const pillHtml = [];
  if (activeName) {
    pillHtml.push(
      `<span class="pill model-pill" title="${escapeHtml(modelTooltip)}">${escapeHtml(activeName)}</span>`
    );
  }
  const rest = [];
  rest.push(`Thinking:${p.mode}`);
  rest.push(`Temp:${p.temperature === null ? "auto" : p.temperature.toFixed(2)}`);
  if (p.useMemory) rest.push("Memory");
  if (p.useRag) rest.push("RAG");
  if (p.webMode !== "off") rest.push(`Web:${p.webMode}`);
  if (p.enableTools) rest.push("Tools");
  if (p.verbose) rest.push("Verbose");
  for (const txt of rest) {
    pillHtml.push(`<span class="pill">${escapeHtml(txt)}</span>`);
  }
  el.headerPills.innerHTML = pillHtml.join("");

  const hasCustom =
    p.temperature !== null ||
    !p.useMemory ||
    p.useRag ||
    !p.enableTools ||
    p.maxTokens !== (state.capabilities?.defaults?.max_tokens || 4096) ||
    !p.embedMedia ||
    p.verbose;
  el.advancedActiveDot.hidden = !hasCustom;
}

function renderModelSelector() {
  if (!el.modelSelectGroup || !el.modelSelect) return;
  const isAdmin = state.user?.role === "admin";
  if (!isAdmin || !Array.isArray(state.models) || state.models.length === 0) {
    el.modelSelectGroup.hidden = true;
    return;
  }
  el.modelSelectGroup.hidden = false;
  el.modelSelect.innerHTML = state.models
    .map((m) => {
      const defTag = m.is_default ? " (Standard)" : "";
      const label = `${m.name} (${m.size_gib} GiB)${defTag}`;
      const selected = m.id === state.activeModelId ? " selected" : "";
      return `<option value="${escapeHtml(m.id)}"${selected}>${escapeHtml(label)}</option>`;
    })
    .join("");
  if (state.activeModelId) {
    el.modelSelect.value = state.activeModelId;
  }
  el.modelSelect.disabled = state.modelSwitching || state.streaming;
}

function renderSessions() {
  const q = el.sessionSearch.value.trim().toLowerCase();
  const filtered = state.sessions.filter(
    (s) => !q || (s.title || "").toLowerCase().includes(q)
  );
  if (!filtered.length) {
    el.sessionList.innerHTML = `<div class="muted" style="padding:12px;font-size:0.84rem;">Keine gespeicherten Chats.</div>`;
    return;
  }
  el.sessionList.innerHTML = filtered
    .map((s) => {
      const active = s.id === state.sessionId ? "active" : "";
      return `
        <div class="session-item ${active}" data-id="${escapeHtml(s.id)}">
          <span class="session-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>
          <div class="session-actions">
            <button type="button" class="icon-btn rename-btn" data-id="${escapeHtml(s.id)}" title="Umbenennen">✎</button>
            <button type="button" class="icon-btn danger delete-btn" data-id="${escapeHtml(s.id)}" title="Löschen">🗑</button>
          </div>
        </div>`;
    })
    .join("");
}

const AUTO_SCROLL_THRESHOLD = 48;
let _programmaticScroll = false;
let _programmaticScrollTimer = null;
let _touchStartY = null;
let _streamRenderRafId = null;
let _streamMsgRowEl = null;

function isNearBottom() {
  const wrap = el.messagesWrap;
  return wrap.scrollHeight - wrap.scrollTop - wrap.clientHeight <= AUTO_SCROLL_THRESHOLD;
}

function updateScrollBottomBtn() {
  if (!el.scrollToBottomBtn) return;
  const wrap = el.messagesWrap;
  const hasOverflow = wrap.scrollHeight - wrap.clientHeight > AUTO_SCROLL_THRESHOLD;
  el.scrollToBottomBtn.hidden = !hasOverflow || state.autoScroll;
}

function scrollToBottom({ force = false, smooth = false } = {}) {
  if (!force && !state.autoScroll) {
    updateScrollBottomBtn();
    return;
  }
  if (force) {
    state.autoScroll = true;
  }
  const wrap = el.messagesWrap;
  _programmaticScroll = true;
  if (_programmaticScrollTimer) {
    clearTimeout(_programmaticScrollTimer);
  }
  if (smooth) {
    wrap.scrollTo({ top: wrap.scrollHeight, behavior: "smooth" });
    _programmaticScrollTimer = setTimeout(() => {
      _programmaticScroll = false;
      updateScrollBottomBtn();
    }, 350);
  } else {
    wrap.scrollTop = wrap.scrollHeight;
    _programmaticScrollTimer = setTimeout(() => {
      _programmaticScroll = false;
      updateScrollBottomBtn();
    }, 60);
  }
  updateScrollBottomBtn();
}

function disengageAutoScroll() {
  _programmaticScroll = false;
  if (_programmaticScrollTimer) {
    clearTimeout(_programmaticScrollTimer);
    _programmaticScrollTimer = null;
  }
  state.autoScroll = false;
  updateScrollBottomBtn();
}

el.messagesWrap.addEventListener(
  "wheel",
  (e) => {
    if (e.deltaY < 0) {
      disengageAutoScroll();
    }
  },
  { passive: true }
);

el.messagesWrap.addEventListener(
  "touchstart",
  (e) => {
    _touchStartY = e.touches[0]?.clientY ?? null;
  },
  { passive: true }
);

el.messagesWrap.addEventListener(
  "touchmove",
  (e) => {
    if (_touchStartY !== null && e.touches[0] && e.touches[0].clientY > _touchStartY + 6) {
      disengageAutoScroll();
    }
  },
  { passive: true }
);

el.messagesWrap.addEventListener("pointerdown", (e) => {
  if (e.offsetX > el.messagesWrap.clientWidth) {
    disengageAutoScroll();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key !== "PageUp" && e.key !== "ArrowUp" && e.key !== "Home") return;
  const active = document.activeElement;
  if (
    active &&
    (active.tagName === "INPUT" ||
      active.tagName === "TEXTAREA" ||
      active.tagName === "SELECT" ||
      active.isContentEditable)
  ) {
    return;
  }
  disengageAutoScroll();
});

el.messagesWrap.addEventListener(
  "scroll",
  () => {
    if (_programmaticScroll) {
      updateScrollBottomBtn();
      return;
    }
    state.autoScroll = isNearBottom();
    updateScrollBottomBtn();
  },
  { passive: true }
);

if (el.scrollToBottomBtn) {
  el.scrollToBottomBtn.addEventListener("click", () => {
    scrollToBottom({ force: true, smooth: !state.streaming });
  });
}

function buildAssistantRowInnerHtml(msg, { thinkingOpen = true } = {}) {
  const verbose = state.params.verbose;
  const openAttr = thinkingOpen ? " open" : "";
  const thinkingHtml =
    verbose && msg.reasoning
      ? `<details class="thinking-box"${openAttr}><summary>Gedankengang (Verbose)</summary><div class="thinking-content">${escapeHtml(msg.reasoning)}</div></details>`
      : "";
  const statusHtml = msg.status
    ? `<div class="status-banner">${escapeHtml(msg.status)}</div>`
    : "";
  const bodyHtml = `<div class="markdown-body">${renderMarkdown(msg.content || (msg._pending ? "..." : ""), {
    embedMedia: state.params.embedMedia,
    deferIframes: Boolean(msg._pending),
  })}</div>`;
  const toolBadges = [];
  const sourceChips = [];
  const toolDetails = [];
  if (Array.isArray(msg.tools)) {
    for (const t of msg.tools) {
      toolBadges.push(`<span class="badge">Tool: ${escapeHtml(t.name)}</span>`);
      if (verbose) {
        const argsTxt = t.arguments ? JSON.stringify(t.arguments) : "{}";
        const prevTxt = t.result_preview ? ` -> ${t.result_preview}` : "";
        toolDetails.push(`${t.name}(${argsTxt})${prevTxt}`);
      }
    }
  }
  if (msg.sources?.rag) {
    for (const r of msg.sources.rag.slice(0, 6)) {
      const label = escapeHtml(r.title || r.source || "RAG");
      if (r.source && /^https?:\/\//i.test(r.source)) {
        sourceChips.push(
          `<a class="badge" href="${escapeHtml(r.source)}" target="_blank" rel="noopener noreferrer">RAG: ${label} ↗</a>`
        );
      } else {
        sourceChips.push(
          `<span class="badge" title="${escapeHtml(r.source || "")}">RAG: ${label}</span>`
        );
      }
    }
  }
  if (msg.sources?.web) {
    for (const w of msg.sources.web.slice(0, 6)) {
      sourceChips.push(
        `<a class="badge" href="${escapeHtml(w.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(w.title || w.url)} ↗</a>`
      );
    }
  }
  const sourcesHtml = sourceChips.length
    ? `<div class="sources-row"><span class="sources-label">Quellen:</span>${sourceChips.join("")}</div>`
    : "";
  const badgesHtml = toolBadges.length ? `<div class="badges-row">${toolBadges.join("")}</div>` : "";
  const toolDetailHtml =
    verbose && toolDetails.length
      ? `<div class="tool-detail-box">${escapeHtml(toolDetails.join("\n"))}</div>`
      : "";
  const metaHtml =
    verbose && msg.metaText
      ? `<div class="msg-meta">${escapeHtml(msg.metaText)}</div>`
      : "";
  return `
    <div class="msg-bubble">
      ${statusHtml}
      ${thinkingHtml}
      ${bodyHtml}
      ${sourcesHtml}
      ${badgesHtml}
      ${toolDetailHtml}
    </div>
    ${metaHtml}`;
}

function flushStreamRender(assistantMsg) {
  if (_streamRenderRafId !== null) {
    cancelAnimationFrame(_streamRenderRafId);
    _streamRenderRafId = null;
  }
  if (!_streamMsgRowEl || !_streamMsgRowEl.isConnected) {
    renderMessages({ scroll: false });
    return;
  }
  const existingThinking = _streamMsgRowEl.querySelector("details.thinking-box");
  const thinkingOpen = existingThinking ? existingThinking.open : true;
  _streamMsgRowEl.innerHTML = buildAssistantRowInnerHtml(assistantMsg, { thinkingOpen });
  scrollToBottom({ force: false });
}

function scheduleStreamRender(assistantMsg) {
  if (_streamRenderRafId !== null) return;
  _streamRenderRafId = requestAnimationFrame(() => {
    _streamRenderRafId = null;
    flushStreamRender(assistantMsg);
  });
}

function renderMessages({ scroll = false } = {}) {
  el.chatTitle.textContent = state.title;
  if (!state.messages.length) {
    const modelName = state.activeModel || state.capabilities?.model || "gemma-4-12b";
    const toolCount = state.capabilities?.tools?.length || 0;
    el.messagesInner.innerHTML = `
      <div class="welcome-box">
        <div class="welcome-kicker">WINTERMUTE // LOCAL NEURAL CORE</div>
        <h2>Bereit für deinen Prompt</h2>
        <p>Verbunden mit <span class="mono">${escapeHtml(modelName)}</span> (${toolCount} lokale Tools &amp; MCP aktiv). Starte eine neue Anfrage oder wähle einen gespeicherten Chat.</p>
        <div class="starter-grid">
          <button type="button" class="starter-chip" data-prompt="Fasse die aktuellen System-Metriken des Wintermute-Nodes zusammen.">System-Metriken prüfen</button>
          <button type="button" class="starter-chip" data-prompt="Durchsuche mein lokales RAG nach aktuellen Notizen.">Lokales RAG durchsuchen</button>
          <button type="button" class="starter-chip" data-prompt="Analysiere folgendes Architektur-Problem Schritt für Schritt: ">Architektur-Analyse</button>
        </div>
      </div>`;
    _streamMsgRowEl = null;
    updateScrollBottomBtn();
    return;
  }

  el.messagesInner.innerHTML = state.messages
    .map((msg) => {
      if (msg.role === "user") {
        return `<div class="msg-row user"><div class="msg-bubble">${escapeHtml(msg.content)}</div></div>`;
      }
      return `<div class="msg-row assistant">${buildAssistantRowInnerHtml(msg)}</div>`;
    })
    .join("");

  if (state.streaming) {
    _streamMsgRowEl = el.messagesInner.lastElementChild;
  }
  scrollToBottom({ force: scroll });
}

el.messagesInner.addEventListener("click", async (e) => {
  const starter = e.target.closest(".starter-chip");
  if (starter) {
    el.promptInput.value = starter.dataset.prompt || "";
    autoResizeInput();
    el.promptInput.focus();
    return;
  }
  const btn = e.target.closest(".copy-code-btn");
  if (!btn) return;
  const codeEl = btn.closest(".code-block")?.querySelector("pre code");
  if (!codeEl) return;
  await navigator.clipboard.writeText(codeEl.textContent || "").catch(() => {});
  const prev = btn.textContent;
  btn.textContent = "Kopiert";
  setTimeout(() => {
    btn.textContent = prev;
  }, 1500);
});

el.messagesInner.addEventListener(
  "error",
  (e) => {
    const img = e.target;
    if (img && img.tagName === "IMG" && img.classList.contains("media-image")) {
      const card = img.closest(".media-image-card");
      if (card) card.classList.add("media-image-failed");
    }
  },
  true
);

async function refreshSessions() {
  try {
    const data = await apiJson("/api/sessions");
    state.sessions = data.sessions || [];
    renderSessions();
  } catch (_err) {
    // Keep existing list if offline
  }
}

const _DEFAULT_PLACEHOLDER = isTouchDevice()
  ? "Nachricht an Wintermute..."
  : "Nachricht an Wintermute... (Enter = Senden, Shift+Enter = Umbruch)";

function isTouchDevice() {
  return window.matchMedia("(pointer: coarse)").matches;
}

function applyConnectionState(online, llmOk, modelSwitch = null) {
  const wasOffline = state.online === false;
  state.online = online;
  state.llmOnline = llmOk;

  const isSwitching = Boolean(state.modelSwitching || modelSwitch?.switching);
  const switchTarget = state.switchingTarget || modelSwitch?.target_model || "neues Modell";

  if (!online) {
    el.healthDot.className = "status-dot offline";
    el.healthText.textContent = "Wintermute-LLM offline";
    el.offlineBanner.hidden = false;
    el.offlineBanner.classList.remove("warn");
    el.offlineBannerText.textContent =
      "Wintermute-Node offline (Uplink / SSH-Tunnel inaktiv). Starte Start_Wintermute.bat lokal.";
    if (!state.streaming) {
      el.sendBtn.disabled = true;
    }
    el.promptInput.placeholder =
      "Wintermute-Node offline — starte Start_Wintermute.bat lokal...";
    return;
  }

  if (isSwitching) {
    el.healthDot.className = "status-dot warn";
    el.healthText.textContent = `Wechsle Modell (${switchTarget})...`;
    el.offlineBanner.hidden = false;
    el.offlineBanner.classList.add("warn");
    el.offlineBannerText.textContent =
      `Lade Modell ${switchTarget} — llama-server.exe wird neu gestartet...`;
    if (!state.streaming) {
      el.sendBtn.disabled = true;
    }
    el.promptInput.placeholder = `Wechsle Modell auf ${switchTarget}...`;
    return;
  }

  if (!llmOk) {
    el.healthDot.className = "status-dot warn";
    el.healthText.textContent = "Uplink aktiv (LLM gestoppt)";
    el.offlineBanner.hidden = false;
    el.offlineBanner.classList.add("warn");
    el.offlineBannerText.textContent =
      "Wintermute-Uplink verbunden, aber llama-server.exe ist gestoppt.";
    if (!state.streaming) {
      el.sendBtn.disabled = true;
    }
    el.promptInput.placeholder =
      "Wintermute-LLM (llama-server.exe) ist gestoppt...";
    return;
  }

  el.healthDot.className = "status-dot online";
  el.healthText.textContent = "Wintermute-LLM online";
  el.offlineBanner.hidden = true;
  el.offlineBanner.classList.remove("warn");
  el.sendBtn.disabled = false;
  el.promptInput.placeholder = _DEFAULT_PLACEHOLDER;

  if (wasOffline) {
    loadCapabilities();
    refreshSessions();
  }
}

async function refreshHealth() {
  try {
    const data = await apiJson("/api/health");
    if (data.active_model && data.active_model !== state.activeModel) {
      state.activeModel = data.active_model;
      state.activeModelId = data.active_model_id || state.activeModelId;
      if (state.capabilities) {
        state.capabilities.model = data.active_model;
      }
      updateHeaderPills();
      renderModelSelector();
      if (!state.messages.length) {
        scheduleStreamRender(assistantMsg);
      }
    }
    applyConnectionState(Boolean(data.online), Boolean(data.llm?.ok), data.model_switch || null);
  } catch (_err) {
    applyConnectionState(false, false, null);
  }
}

el.retryHealthBtn.addEventListener("click", () => {
  el.offlineBannerText.textContent = "Prüfe Uplink zu Wintermute...";
  refreshHealth();
});

async function loadCapabilities() {
  try {
    const caps = await apiJson("/api/capabilities");
    state.capabilities = caps;
    state.activeModel = caps.model || state.activeModel;
    state.activeModelId = caps.active_model_id || state.activeModelId;
    state.models = Array.isArray(caps.models) ? caps.models : [];
    if (caps.defaults) {
      state.params.maxTokens = caps.defaults.max_tokens || 4096;
      el.maxTokensSelect.value = String(state.params.maxTokens);
      state.params.enableTools = Boolean(caps.defaults.enable_tools ?? true);
      el.toolsToggle.classList.toggle("active", state.params.enableTools);
      el.toolsToggle.textContent = `Tools: ${state.params.enableTools ? "Ein" : "Aus"}`;
    }
    renderModelSelector();
    updateHeaderPills();
    if (!state.messages.length) {
      renderMessages();
    }
  } catch (_err) {
    // Offline at startup is non-fatal
  }
}

function startNewChat() {
  if (state.streaming && state.abortController) {
    state.abortController.abort();
  }
  state.sessionId = null;
  state.title = "Neuer Chat";
  state.messages = [];
  renderSessions();
  renderMessages({ scroll: true });
  closeMobileSidebar();
  el.promptInput.focus();
}

async function loadSession(sessionId) {
  if (state.streaming) return;
  const data = await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
  state.sessionId = data.id;
  state.title = data.title || "Chat";
  state.messages = (data.messages || []).map((m) => ({
    role: m.role,
    content: m.content || "",
  }));
  renderSessions();
  renderMessages({ scroll: true });
  closeMobileSidebar();
}

async function saveCurrentSession(explicitTitle = null) {
  if (!state.messages.length) return;
  const cleanMsgs = state.messages.map((m) => ({
    role: m.role,
    content: m.content,
  }));
  const saved = await apiJson("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: state.sessionId,
      title: explicitTitle,
      messages: cleanMsgs,
    }),
  });
  state.sessionId = saved.id;
  state.title = saved.title;
  el.chatTitle.textContent = saved.title;
  await refreshSessions();
}

el.sessionList.addEventListener("click", async (e) => {
  const delBtn = e.target.closest(".delete-btn");
  if (delBtn) {
    e.stopPropagation();
    const id = delBtn.dataset.id;
    if (!confirm("Diesen Chat wirklich löschen?")) return;
    await apiJson(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (state.sessionId === id) {
      startNewChat();
    }
    await refreshSessions();
    return;
  }
  const renBtn = e.target.closest(".rename-btn");
  if (renBtn) {
    e.stopPropagation();
    const id = renBtn.dataset.id;
    const current = state.sessions.find((s) => s.id === id)?.title || "";
    const next = prompt("Neuer Chat-Titel:", current);
    if (next && next.trim()) {
      const updated = await apiJson(`/api/sessions/${encodeURIComponent(id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: next.trim() }),
      });
      if (state.sessionId === id) {
        state.title = updated.title;
        el.chatTitle.textContent = updated.title;
      }
      await refreshSessions();
    }
    return;
  }
  const item = e.target.closest(".session-item");
  if (item) {
    await loadSession(item.dataset.id);
  }
});

el.sessionSearch.addEventListener("input", renderSessions);
el.newChatBtn.addEventListener("click", startNewChat);
el.saveNowBtn.addEventListener("click", () => saveCurrentSession());

// Parameter controls
el.modeSelect.addEventListener("change", () => {
  state.params.mode = el.modeSelect.value;
  updateHeaderPills();
});
el.tempSlider.addEventListener("input", () => {
  const val = Number(el.tempSlider.value);
  state.params.temperature = val;
  el.tempVal.textContent = val.toFixed(2);
  updateHeaderPills();
});
el.tempResetBtn.addEventListener("click", () => {
  state.params.temperature = null;
  el.tempVal.textContent = "Auto";
  updateHeaderPills();
});
el.maxTokensSelect.addEventListener("change", () => {
  state.params.maxTokens = Number(el.maxTokensSelect.value);
  updateHeaderPills();
});
el.memoryToggle.addEventListener("click", () => {
  state.params.useMemory = !state.params.useMemory;
  localStorage.setItem("wintermute_memory", state.params.useMemory ? "1" : "0");
  syncMemoryButton();
  updateHeaderPills();
});
el.ragToggle.addEventListener("click", () => {
  state.params.useRag = !state.params.useRag;
  el.ragToggle.classList.toggle("active", state.params.useRag);
  el.ragToggle.textContent = `RAG: ${state.params.useRag ? "Ein" : "Aus"}`;
  updateHeaderPills();
});
el.webModeSelect.addEventListener("change", () => {
  state.params.webMode = el.webModeSelect.value;
  updateHeaderPills();
});
el.toolsToggle.addEventListener("click", () => {
  state.params.enableTools = !state.params.enableTools;
  el.toolsToggle.classList.toggle("active", state.params.enableTools);
  el.toolsToggle.textContent = `Tools: ${state.params.enableTools ? "Ein" : "Aus"}`;
  updateHeaderPills();
});
el.verboseToggle.addEventListener("click", () => {
  state.params.verbose = !state.params.verbose;
  localStorage.setItem("wintermute_verbose", state.params.verbose ? "1" : "0");
  el.verboseToggle.classList.toggle("active", state.params.verbose);
  el.verboseToggle.textContent = `Verbose: ${state.params.verbose ? "Ein" : "Aus"}`;
  updateHeaderPills();
  renderMessages({ scroll: false });
});
if (el.mediaToggle) {
  el.mediaToggle.addEventListener("click", () => {
    state.params.embedMedia = !state.params.embedMedia;
    localStorage.setItem("wintermute_embed_media", state.params.embedMedia ? "1" : "0");
    syncMediaButton();
    updateHeaderPills();
    renderMessages({ scroll: false });
  });
}

const GPS_CACHE_TTL_MS = 10 * 60 * 1000;

function syncLocationButton() {
  if (!el.locationToggle) return;
  const mode = state.params.locationMode;
  el.locationToggle.classList.toggle("active", mode !== "off");
  if (mode === "gps") {
    const label = state.gpsCache
      ? `${state.gpsCache.latitude.toFixed(3)}, ${state.gpsCache.longitude.toFixed(3)}`
      : "Live-Abfrage beim Senden";
    el.locationToggle.textContent = "Standort: GPS";
    el.locationToggle.title = `Live Browser-GPS aktiv (${label})`;
  } else if (mode === "off") {
    el.locationToggle.textContent = "Standort: Aus";
    el.locationToggle.title = "Automatischer Standort deaktiviert (Systemprompt-Fallback)";
  } else {
    const ipLabel = state.ipLocation?.label || state.ipLocation?.city || "Auto";
    el.locationToggle.textContent = state.ipLocation?.city
      ? `Standort: ${state.ipLocation.city}`
      : "Standort: IP";
    el.locationToggle.title = `IP-Standort (${ipLabel}) — Klicken für GPS / Aus`;
  }
}

async function loadIpLocation() {
  try {
    const res = await fetch("/api/location/ip");
    if (!res.ok) return;
    const data = await res.json();
    state.ipLocation = data.location || null;
    syncLocationButton();
  } catch {
    // Non-critical
  }
}

function getBrowserGpsLocation() {
  return new Promise((resolve) => {
    const now = Date.now();
    if (state.gpsCache && now - state.gpsCache.fetchedAt < GPS_CACHE_TTL_MS) {
      resolve({
        source: "browser_gps",
        latitude: state.gpsCache.latitude,
        longitude: state.gpsCache.longitude,
        accuracy_m: state.gpsCache.accuracy_m,
      });
      return;
    }
    if (!("geolocation" in navigator)) {
      resolve(null);
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const gps = {
          latitude: pos.coords.latitude,
          longitude: pos.coords.longitude,
          accuracy_m: pos.coords.accuracy,
          fetchedAt: Date.now(),
        };
        state.gpsCache = gps;
        syncLocationButton();
        resolve({
          source: "browser_gps",
          latitude: gps.latitude,
          longitude: gps.longitude,
          accuracy_m: gps.accuracy_m,
        });
      },
      () => {
        resolve(null);
      },
      { enableHighAccuracy: false, timeout: 8000, maximumAge: GPS_CACHE_TTL_MS }
    );
  });
}

if (el.locationToggle) {
  el.locationToggle.addEventListener("click", async () => {
    const order = ["auto", "gps", "off"];
    const idx = order.indexOf(state.params.locationMode);
    const next = order[(idx + 1) % order.length];
    state.params.locationMode = next;
    localStorage.setItem("wintermute_location_mode", next);
    syncLocationButton();
    if (next === "gps") {
      await getBrowserGpsLocation();
    }
  });
}

function syncMemoryButton() {
  if (!el.memoryToggle) return;
  el.memoryToggle.classList.toggle("active", state.params.useMemory);
  el.memoryToggle.textContent = `Memory: ${state.params.useMemory ? "Ein" : "Aus"}`;
}

function syncVerboseButton() {
  el.verboseToggle.classList.toggle("active", state.params.verbose);
  el.verboseToggle.textContent = `Verbose: ${state.params.verbose ? "Ein" : "Aus"}`;
}
function syncMediaButton() {
  if (!el.mediaToggle) return;
  el.mediaToggle.classList.toggle("active", state.params.embedMedia);
  el.mediaToggle.textContent = `Medien: ${state.params.embedMedia ? "Ein" : "Aus"}`;
}
syncMemoryButton();
syncVerboseButton();
syncMediaButton();
syncLocationButton();

function autoResizeInput() {
  el.promptInput.style.height = "auto";
  el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 200)}px`;
}

el.promptInput.addEventListener("input", autoResizeInput);
el.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !isTouchDevice()) {
    e.preventDefault();
    sendMessage();
  }
});

function setStreamingUI(active) {
  state.streaming = active;
  el.sendBtn.textContent = active ? "Stopp" : "Senden";
  el.sendBtn.classList.toggle("stop", active);
  renderModelSelector();
}

if (el.modelSelect) {
  el.modelSelect.addEventListener("change", async () => {
    const selectedId = el.modelSelect.value;
    if (!selectedId || selectedId === state.activeModelId || state.modelSwitching) {
      return;
    }
    const targetMeta = state.models.find((m) => m.id === selectedId);
    const targetLabel = targetMeta ? targetMeta.name : selectedId;
    const previousId = state.activeModelId;

    state.modelSwitching = true;
    state.switchingTarget = targetLabel;
    renderModelSelector();
    applyConnectionState(true, true, { switching: true, target_model: targetLabel });

    try {
      const res = await apiJson("/api/model/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: selectedId }),
      });
      state.activeModel = res.active_model || targetLabel;
      state.activeModelId = res.active_model_id || selectedId;
      if (Array.isArray(res.models)) {
        state.models = res.models;
      }
      if (state.capabilities) {
        state.capabilities.model = state.activeModel;
      }
      updateHeaderPills();
      if (!state.messages.length) {
        scheduleStreamRender(assistantMsg);
      }
    } catch (err) {
      if (previousId) {
        el.modelSelect.value = previousId;
      }
      el.healthDot.className = "status-dot offline";
      el.healthText.textContent = "Modell-Wechsel fehlgeschlagen";
      el.offlineBanner.hidden = false;
      el.offlineBanner.classList.remove("warn");
      el.offlineBannerText.textContent = `Modell-Wechsel fehlgeschlagen: ${err.message}`;
    } finally {
      state.modelSwitching = false;
      state.switchingTarget = null;
      renderModelSelector();
      await refreshHealth();
    }
  });
}

el.sendBtn.addEventListener("click", () => {
  if (state.streaming && state.abortController) {
    state.abortController.abort();
    return;
  }
  sendMessage();
});

async function sendMessage() {
  const text = el.promptInput.value.trim();
  if (!text || state.streaming) return;

  el.promptInput.value = "";
  autoResizeInput();

  state.messages.push({ role: "user", content: text });
  const assistantMsg = {
    role: "assistant",
    content: "",
    reasoning: "",
    status: "Verbinde...",
    tools: [],
    sources: null,
    metaText: "",
    _pending: true,
  };
  state.messages.push(assistantMsg);
  renderMessages({ scroll: true });
  _streamMsgRowEl = el.messagesInner.lastElementChild;

  const historyPayload = state.messages
    .slice(0, -1)
    .map((m) => ({ role: m.role, content: m.content }));

  const controller = new AbortController();
  state.abortController = controller;
  setStreamingUI(true);

  let userLocation = null;
  if (state.params.locationMode === "gps") {
    userLocation = await getBrowserGpsLocation();
  }

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        messages: historyPayload,
        session_id: state.sessionId,
        save_session: true,
        mode: state.params.mode,
        temperature: state.params.temperature,
        max_tokens: state.params.maxTokens,
        use_memory: state.params.useMemory,
        use_rag: state.params.useRag,
        web_mode: state.params.webMode,
        enable_tools: state.params.enableTools,
        location_mode: state.params.locationMode,
        user_location: userLocation,
        stream: true,
      }),
    });

    if (res.status === 401) {
      window.location.href = "/login";
      return;
    }
    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let metaMode = "";
    let metaTemp = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line || line.startsWith(":") || !line.startsWith("data:")) continue;
        const payloadStr = line.slice(5).trim();
        if (payloadStr === "[DONE]") continue;

        let evt;
        try {
          evt = JSON.parse(payloadStr);
        } catch (_e) {
          continue;
        }

        if (evt.type === "status") {
          assistantMsg.status = evt.message || "";
        } else if (evt.type === "tool_call") {
          assistantMsg.tools.push({
            name: evt.name,
            arguments: evt.arguments,
            result_preview: evt.result_preview || "",
          });
        } else if (evt.type === "reasoning") {
          assistantMsg.reasoning += evt.content || "";
        } else if (evt.type === "delta") {
          assistantMsg.status = "";
          assistantMsg.content += evt.content || "";
        } else if (evt.type === "sources") {
          assistantMsg.sources = { rag: evt.rag || [], web: evt.web || [] };
        } else if (evt.type === "meta") {
          metaMode = evt.mode || "";
          metaTemp = evt.temperature !== undefined ? Number(evt.temperature).toFixed(2) : "";
        } else if (evt.type === "stats") {
          const ttft = evt.ttft_ms ? `${Math.round(evt.ttft_ms)} ms TTFT` : "";
          const tps = evt.tps ? `${evt.tps} tok/s` : "";
          const parts = [metaMode, metaTemp ? `T=${metaTemp}` : "", ttft, tps].filter(Boolean);
          assistantMsg.metaText = parts.join(" · ");
        } else if (evt.type === "session") {
          state.sessionId = evt.id;
          state.title = evt.title || state.title;
          el.chatTitle.textContent = state.title;
        } else if (evt.type === "error") {
          assistantMsg.status = "";
          assistantMsg.content += `\n\n**Fehler:** ${evt.detail || "Unbekannter Fehler"}`;
        }
        scheduleStreamRender(assistantMsg);
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      assistantMsg.status = "";
      if (!assistantMsg.content) assistantMsg.content = "_Abgebrochen._";
    } else {
      assistantMsg.status = "";
      assistantMsg.content = `**Verbindungsfehler:** ${err.message}`;
    }
  } finally {
    assistantMsg._pending = false;
    assistantMsg.status = "";
    state.abortController = null;
    setStreamingUI(false);
    flushStreamRender(assistantMsg);
    _streamMsgRowEl = null;
    refreshSessions();
  }
}

function showModalMsg(targetEl, text, isError = false) {
  targetEl.textContent = text;
  targetEl.classList.toggle("error", isError);
  targetEl.hidden = false;
}

function renderCurrentUser() {
  const u = state.user;
  if (!u) return;
  el.userDisplayName.textContent = u.full_name || u.username;
  el.userRoleBadge.textContent = u.role.toUpperCase();
  el.userRoleBadge.classList.toggle("admin", u.role === "admin");
  el.adminUsersBtn.hidden = u.role !== "admin";
  renderModelSelector();
}

async function loadCurrentUser() {
  try {
    state.user = await apiJson("/auth/me");
    renderCurrentUser();
  } catch (_err) {
    // Redirect handled by apiJson
  }
}

el.accountBtn.addEventListener("click", () => {
  closeSettingsMenu();
  if (!state.user) return;
  el.accFullName.value = state.user.full_name || "";
  el.accEmail.value = state.user.email || "";
  el.accCustomPrompt.value = state.user.custom_prompt || "";
  el.accMsg.hidden = true;
  el.pwdMsg.hidden = true;
  el.passwordForm.reset();
  el.accountModal.showModal();
  closeMobileSidebar();
});

el.closeAccountModal.addEventListener("click", () => el.accountModal.close());
el.accountModal.addEventListener("click", (e) => {
  if (e.target === el.accountModal) el.accountModal.close();
});

el.accountForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.accMsg.hidden = true;
  try {
    const updated = await apiJson("/api/account", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        full_name: el.accFullName.value.trim(),
        email: el.accEmail.value.trim(),
        custom_prompt: el.accCustomPrompt.value.trim(),
      }),
    });
    state.user = updated;
    renderCurrentUser();
    showModalMsg(el.accMsg, "Profil & persönlicher Prompt gespeichert.");
  } catch (err) {
    showModalMsg(el.accMsg, err.message, true);
  }
});

el.passwordForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.pwdMsg.hidden = true;
  if (el.pwdNew.value !== el.pwdConfirm.value) {
    showModalMsg(el.pwdMsg, "Die neuen Passwörter stimmen nicht überein.", true);
    return;
  }
  try {
    await apiJson("/api/account/password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        current_password: el.pwdCurrent.value,
        new_password: el.pwdNew.value,
      }),
    });
    el.passwordForm.reset();
    showModalMsg(el.pwdMsg, "Passwort erfolgreich geändert.");
  } catch (err) {
    showModalMsg(el.pwdMsg, err.message, true);
  }
});

function resetAdminForm() {
  state.editingAdminUserId = null;
  el.adminFormTitle.textContent = "+ Neuen Benutzer anlegen";
  el.adminCancelEditBtn.hidden = true;
  el.admUsername.disabled = false;
  el.admUsername.value = "";
  el.admFullName.value = "";
  el.admEmail.value = "";
  el.admRole.value = "user";
  el.admPassword.value = "";
  el.admPassword.required = true;
  el.admPwdLabel.textContent = "Passwort * (mind. 8 Zeichen)";
  el.admActive.checked = true;
  el.admCustomPrompt.value = "";
  el.admSubmitBtn.textContent = "Benutzer anlegen";
  el.admMsg.hidden = true;
}

function renderAdminUsersList() {
  const list = state.adminUsersCache;
  if (!list.length) {
    el.adminUsersList.innerHTML = `<div class="muted">Keine Benutzer gefunden.</div>`;
    return;
  }
  el.adminUsersList.innerHTML = list
    .map((u) => {
      const statusTxt = u.is_active ? "aktiv" : "gesperrt";
      const isSelf = state.user && state.user.id === u.id;
      return `
        <div class="admin-user-row">
          <div class="admin-user-info">
            <div class="admin-user-title">
              <span>${escapeHtml(u.full_name || u.username)}</span>
              <span class="role-badge ${u.role === "admin" ? "admin" : ""}">${escapeHtml(u.role.toUpperCase())}</span>
              ${!u.is_active ? `<span class="role-badge">GESPERRT</span>` : ""}
            </div>
            <div class="admin-user-meta">${escapeHtml(u.username)}${u.email ? ` · ${escapeHtml(u.email)}` : ""} · ${statusTxt}</div>
          </div>
          <div class="admin-user-actions">
            <button type="button" class="icon-btn adm-edit-btn" data-id="${u.id}" title="Bearbeiten">✎</button>
            ${isSelf ? "" : `<button type="button" class="icon-btn danger adm-del-btn" data-id="${u.id}" title="Löschen">🗑</button>`}
          </div>
        </div>`;
    })
    .join("");
}

async function refreshAdminUsers() {
  const data = await apiJson("/api/admin/users");
  state.adminUsersCache = data.users || [];
  renderAdminUsersList();
}

el.adminUsersBtn.addEventListener("click", async () => {
  closeSettingsMenu();
  resetAdminForm();
  await refreshAdminUsers();
  el.adminModal.showModal();
  closeMobileSidebar();
});

el.closeAdminModal.addEventListener("click", () => el.adminModal.close());
el.adminModal.addEventListener("click", (e) => {
  if (e.target === el.adminModal) el.adminModal.close();
});
el.adminCancelEditBtn.addEventListener("click", resetAdminForm);

el.adminUsersList.addEventListener("click", async (e) => {
  const editBtn = e.target.closest(".adm-edit-btn");
  if (editBtn) {
    const uid = Number(editBtn.dataset.id);
    const u = state.adminUsersCache.find((x) => x.id === uid);
    if (!u) return;
    state.editingAdminUserId = uid;
    el.adminFormTitle.textContent = `Benutzer bearbeiten: ${u.username}`;
    el.adminCancelEditBtn.hidden = false;
    el.admUsername.value = u.username;
    el.admUsername.disabled = true;
    el.admFullName.value = u.full_name || "";
    el.admEmail.value = u.email || "";
    el.admRole.value = u.role;
    el.admPassword.value = "";
    el.admPassword.required = false;
    el.admPwdLabel.textContent = "Neues Passwort (leer = unverändert)";
    el.admActive.checked = Boolean(u.is_active);
    el.admCustomPrompt.value = u.custom_prompt || "";
    el.admSubmitBtn.textContent = "Änderungen speichern";
    el.admMsg.hidden = true;
    return;
  }
  const delBtn = e.target.closest(".adm-del-btn");
  if (delBtn) {
    const uid = Number(delBtn.dataset.id);
    if (!confirm("Diesen Benutzer wirklich löschen?")) return;
    try {
      await apiJson(`/api/admin/users/${uid}`, { method: "DELETE" });
      if (state.editingAdminUserId === uid) resetAdminForm();
      await refreshAdminUsers();
    } catch (err) {
      showModalMsg(el.admMsg, err.message, true);
    }
  }
});

el.adminUserForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.admMsg.hidden = true;
  try {
    if (state.editingAdminUserId === null) {
      await apiJson("/api/admin/users", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: el.admUsername.value.trim(),
          full_name: el.admFullName.value.trim(),
          email: el.admEmail.value.trim(),
          role: el.admRole.value,
          password: el.admPassword.value,
          is_active: el.admActive.checked,
          custom_prompt: el.admCustomPrompt.value.trim(),
        }),
      });
      resetAdminForm();
      showModalMsg(el.admMsg, "Benutzer erfolgreich angelegt.");
    } else {
      const payload = {
        full_name: el.admFullName.value.trim(),
        email: el.admEmail.value.trim(),
        role: el.admRole.value,
        is_active: el.admActive.checked,
        custom_prompt: el.admCustomPrompt.value.trim(),
      };
      if (el.admPassword.value) {
        payload.new_password = el.admPassword.value;
      }
      await apiJson(`/api/admin/users/${state.editingAdminUserId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      resetAdminForm();
      showModalMsg(el.admMsg, "Benutzer aktualisiert.");
    }
    await refreshAdminUsers();
  } catch (err) {
    showModalMsg(el.admMsg, err.message, true);
  }
});

el.promptInput.placeholder = _DEFAULT_PLACEHOLDER;

function renderMemories() {
  const list = state.memoriesCache || [];
  if (el.memoryCountBadge) {
    el.memoryCountBadge.textContent = `${list.length} ${list.length === 1 ? "Eintrag" : "Einträge"}`;
  }
  if (!list.length) {
    el.memoryList.innerHTML = `<div class="muted">Keine Erinnerungen gespeichert.</div>`;
    return;
  }
  el.memoryList.innerHTML = list
    .map((m) => {
      const dateStr = escapeHtml((m.updated_at || m.created_at || "").slice(0, 10));
      return `
        <div class="memory-item ${m.pinned ? "pinned" : ""}">
          <div class="memory-item-body">
            <div class="memory-content">${escapeHtml(m.content)}</div>
            <div class="memory-meta">
              <span class="memory-badge">${escapeHtml(m.category)}</span>
              <span>Wichtigkeit ${escapeHtml(String(m.importance))}/5</span>
              <span>Zugriffe ${escapeHtml(String(m.access_count))}</span>
              ${dateStr ? `<span>${dateStr}</span>` : ""}
            </div>
          </div>
          <div class="memory-actions">
            <button type="button" class="icon-btn mem-pin-btn" data-id="${m.id}" data-pinned="${m.pinned ? "1" : "0"}" title="${m.pinned ? "Lösen" : "Anpinnen"}">${m.pinned ? "★" : "☆"}</button>
            <button type="button" class="icon-btn danger mem-del-btn" data-id="${m.id}" title="Löschen">🗑</button>
          </div>
        </div>`;
    })
    .join("");
}

async function loadMemories(query = "") {
  const qs = query.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
  const data = await apiJson(`/api/memory${qs}`);
  state.memoriesCache = data.memories || [];
  renderMemories();
}

el.memoryBtn.addEventListener("click", async () => {
  closeSettingsMenu();
  el.memoryMsg.hidden = true;
  el.memorySearchInput.value = "";
  el.memoryModal.showModal();
  closeMobileSidebar();
  try {
    await loadMemories();
  } catch (err) {
    showModalMsg(el.memoryMsg, err.message, true);
  }
});

el.closeMemoryModal.addEventListener("click", () => el.memoryModal.close());
el.memoryModal.addEventListener("click", (e) => {
  if (e.target === el.memoryModal) el.memoryModal.close();
});

let _memSearchTimer = null;
el.memorySearchInput.addEventListener("input", () => {
  clearTimeout(_memSearchTimer);
  _memSearchTimer = setTimeout(() => {
    loadMemories(el.memorySearchInput.value).catch((err) => {
      showModalMsg(el.memoryMsg, err.message, true);
    });
  }, 200);
});

el.memoryAddForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  el.memoryMsg.hidden = true;
  const content = el.memoryAddInput.value.trim();
  if (!content) return;
  try {
    const res = await apiJson("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content,
        category: el.memoryAddCategory.value,
        importance: 4,
        pinned: true,
      }),
    });
    el.memoryAddInput.value = "";
    showModalMsg(
      el.memoryMsg,
      res.deduplicated ? "Ähnliche Erinnerung aktualisiert." : "Erinnerung gespeichert."
    );
    await loadMemories(el.memorySearchInput.value);
  } catch (err) {
    showModalMsg(el.memoryMsg, err.message, true);
  }
});

el.memoryPruneBtn.addEventListener("click", async () => {
  el.memoryMsg.hidden = true;
  try {
    const rep = await apiJson("/api/memory/prune", { method: "POST" });
    const removed = (rep.ttl_deleted || 0) + (rep.cap_deleted || 0);
    showModalMsg(el.memoryMsg, `Bereinigung abgeschlossen (${removed} entfernt).`);
    await loadMemories(el.memorySearchInput.value);
  } catch (err) {
    showModalMsg(el.memoryMsg, err.message, true);
  }
});

el.memoryList.addEventListener("click", async (e) => {
  const pinBtn = e.target.closest(".mem-pin-btn");
  if (pinBtn) {
    const mid = Number(pinBtn.dataset.id);
    const nextPinned = pinBtn.dataset.pinned !== "1";
    try {
      await apiJson(`/api/memory/${mid}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pinned: nextPinned }),
      });
      await loadMemories(el.memorySearchInput.value);
    } catch (err) {
      showModalMsg(el.memoryMsg, err.message, true);
    }
    return;
  }
  const delBtn = e.target.closest(".mem-del-btn");
  if (delBtn) {
    const mid = Number(delBtn.dataset.id);
    try {
      await apiJson(`/api/memory/${mid}`, { method: "DELETE" });
      await loadMemories(el.memorySearchInput.value);
    } catch (err) {
      showModalMsg(el.memoryMsg, err.message, true);
    }
  }
});

updateHeaderPills();
renderMessages();
loadCurrentUser();
loadCapabilities();
loadIpLocation();
refreshHealth();
refreshSessions();
setInterval(refreshHealth, 15000);
