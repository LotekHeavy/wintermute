import { escapeHtml, renderMarkdown } from "/static/markdown.js";

const state = {
  sessionId: null,
  title: "Neuer Chat",
  messages: [],
  sessions: [],
  capabilities: null,
  online: null,
  llmOnline: false,
  streaming: false,
  abortController: null,
  params: {
    mode: "auto",
    temperature: null, // null => router default
    maxTokens: 4096,
    useRag: false,
    webMode: "off",
    enableTools: true,
  },
};

const el = {
  sidebar: document.getElementById("sidebar"),
  backdrop: document.getElementById("sidebarBackdrop"),
  mobileMenuBtn: document.getElementById("mobileMenuBtn"),
  newChatBtn: document.getElementById("newChatBtn"),
  saveNowBtn: document.getElementById("saveNowBtn"),
  sessionSearch: document.getElementById("sessionSearch"),
  sessionList: document.getElementById("sessionList"),
  healthDot: document.getElementById("healthDot"),
  healthText: document.getElementById("healthText"),
  themeBtn: document.getElementById("themeBtn"),
  logoutBtn: document.getElementById("logoutBtn"),
  chatTitle: document.getElementById("chatTitle"),
  headerPills: document.getElementById("headerPills"),
  offlineBanner: document.getElementById("offlineBanner"),
  offlineBannerText: document.getElementById("offlineBannerText"),
  retryHealthBtn: document.getElementById("retryHealthBtn"),
  messagesWrap: document.getElementById("messagesWrap"),
  messagesInner: document.getElementById("messagesInner"),
  modeSelect: document.getElementById("modeSelect"),
  tempSlider: document.getElementById("tempSlider"),
  tempVal: document.getElementById("tempVal"),
  tempResetBtn: document.getElementById("tempResetBtn"),
  maxTokensSelect: document.getElementById("maxTokensSelect"),
  ragToggle: document.getElementById("ragToggle"),
  webModeSelect: document.getElementById("webModeSelect"),
  toolsToggle: document.getElementById("toolsToggle"),
  promptInput: document.getElementById("promptInput"),
  sendBtn: document.getElementById("sendBtn"),
};

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("wintermute_theme", theme);
}

setTheme(localStorage.getItem("wintermute_theme") || "dark");

function closeMobileSidebar() {
  el.sidebar.classList.remove("open");
  el.backdrop.classList.remove("open");
}

el.mobileMenuBtn.addEventListener("click", () => {
  el.sidebar.classList.toggle("open");
  el.backdrop.classList.toggle("open");
});
el.backdrop.addEventListener("click", closeMobileSidebar);

el.themeBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  setTheme(cur === "dark" ? "light" : "dark");
});

el.logoutBtn.addEventListener("click", async () => {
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
  const pills = [];
  if (state.capabilities?.model) pills.push(state.capabilities.model);
  pills.push(`Thinking: ${p.mode}`);
  pills.push(`Temp: ${p.temperature === null ? "Auto" : p.temperature.toFixed(2)}`);
  if (p.useRag) pills.push("RAG");
  if (p.webMode !== "off") pills.push(`Web: ${p.webMode}`);
  if (p.enableTools) pills.push("Tools");
  el.headerPills.innerHTML = pills
    .map((txt) => `<span class="pill">${escapeHtml(txt)}</span>`)
    .join("");
}

function renderSessions() {
  const q = el.sessionSearch.value.trim().toLowerCase();
  const filtered = state.sessions.filter(
    (s) => !q || (s.title || "").toLowerCase().includes(q)
  );
  if (!filtered.length) {
    el.sessionList.innerHTML = `<div class="muted" style="padding:12px;font-size:0.85rem;">Keine gespeicherten Chats.</div>`;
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

function renderMessages() {
  el.chatTitle.textContent = state.title;
  if (!state.messages.length) {
    const modelName = state.capabilities?.model || "Gemma 4 12B";
    const toolCount = state.capabilities?.tools?.length || 0;
    el.messagesInner.innerHTML = `
      <div class="welcome-box">
        <h2>Wintermute Web-Chat</h2>
        <p>Verbunden mit deinem lokalen <strong>${escapeHtml(modelName)}</strong> (${toolCount} Tools verfügbar).<br>
        Starte einen neuen Chat oder wähle links eine gespeicherte Konversation.</p>
      </div>`;
    return;
  }

  el.messagesInner.innerHTML = state.messages
    .map((msg) => {
      if (msg.role === "user") {
        return `<div class="msg-row user"><div class="msg-bubble">${escapeHtml(msg.content)}</div></div>`;
      }
      const thinkingHtml = msg.reasoning
        ? `<details class="thinking-box"><summary>Gedankengang anzeigen</summary><div class="thinking-content">${escapeHtml(msg.reasoning)}</div></details>`
        : "";
      const statusHtml = msg.status
        ? `<div class="status-banner">${escapeHtml(msg.status)}</div>`
        : "";
      const bodyHtml = `<div class="markdown-body">${renderMarkdown(msg.content || (msg._pending ? "..." : ""))}</div>`;
      const badges = [];
      if (Array.isArray(msg.tools)) {
        for (const t of msg.tools) {
          badges.push(`<span class="badge">Tool: ${escapeHtml(t.name)}</span>`);
        }
      }
      if (msg.sources?.rag) {
        for (const r of msg.sources.rag.slice(0, 4)) {
          badges.push(`<span class="badge">RAG: ${escapeHtml(r.title || r.source)}</span>`);
        }
      }
      if (msg.sources?.web) {
        for (const w of msg.sources.web.slice(0, 4)) {
          badges.push(
            `<a class="badge" href="${escapeHtml(w.url)}" target="_blank" rel="noopener noreferrer">Web: ${escapeHtml(w.title || w.url)}</a>`
          );
        }
      }
      const badgesHtml = badges.length ? `<div class="badges-row">${badges.join("")}</div>` : "";
      const metaHtml = msg.metaText
        ? `<div class="msg-meta">${escapeHtml(msg.metaText)}</div>`
        : "";
      return `
        <div class="msg-row assistant">
          <div class="msg-bubble">
            ${statusHtml}
            ${thinkingHtml}
            ${bodyHtml}
            ${badgesHtml}
          </div>
          ${metaHtml}
        </div>`;
    })
    .join("");

  el.messagesWrap.scrollTop = el.messagesWrap.scrollHeight;
}

el.messagesInner.addEventListener("click", async (e) => {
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

async function refreshSessions() {
  try {
    const data = await apiJson("/api/sessions");
    state.sessions = data.sessions || [];
    renderSessions();
  } catch (_err) {
    // Keep existing list if offline
  }
}

const _DEFAULT_PLACEHOLDER =
  "Nachricht an Wintermute... (Enter = Senden, Shift+Enter = Umbruch)";

function applyConnectionState(online, llmOk) {
  const wasOffline = state.online === false;
  state.online = online;
  state.llmOnline = llmOk;

  if (!online) {
    el.healthDot.className = "status-dot offline";
    el.healthText.textContent = "Heim-PC offline";
    el.offlineBanner.hidden = false;
    el.offlineBanner.classList.remove("warn");
    el.offlineBannerText.textContent =
      "Heim-PC / Wintermute nicht erreichbar (SSH-Tunnel inaktiv). Starte Start_Wintermute.bat auf deinem PC.";
    if (!state.streaming) {
      el.sendBtn.disabled = true;
    }
    el.promptInput.placeholder =
      "Wintermute ist aktuell offline — starte Start_Wintermute.bat auf deinem Heim-PC...";
    return;
  }

  if (!llmOk) {
    el.healthDot.className = "status-dot offline";
    el.healthText.textContent = "API online (LLM aus)";
    el.offlineBanner.hidden = false;
    el.offlineBanner.classList.add("warn");
    el.offlineBannerText.textContent =
      "Wintermute-API verbunden, aber llama-server.exe läuft nicht.";
    if (!state.streaming) {
      el.sendBtn.disabled = true;
    }
    el.promptInput.placeholder =
      "llama-server.exe ist auf dem Heim-PC gestoppt...";
    return;
  }

  el.healthDot.className = "status-dot online";
  el.healthText.textContent = "Heim-LLM online";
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
    applyConnectionState(Boolean(data.online), Boolean(data.llm?.ok));
  } catch (_err) {
    applyConnectionState(false, false);
  }
}

el.retryHealthBtn.addEventListener("click", () => {
  el.offlineBannerText.textContent = "Prüfe Verbindung zum Heim-PC...";
  refreshHealth();
});

async function loadCapabilities() {
  try {
    const caps = await apiJson("/api/capabilities");
    state.capabilities = caps;
    if (caps.defaults) {
      state.params.maxTokens = caps.defaults.max_tokens || 4096;
      el.maxTokensSelect.value = String(state.params.maxTokens);
      state.params.enableTools = Boolean(caps.defaults.enable_tools ?? true);
      el.toolsToggle.classList.toggle("active", state.params.enableTools);
      el.toolsToggle.textContent = `Tools: ${state.params.enableTools ? "Ein" : "Aus"}`;
    }
    updateHeaderPills();
    renderMessages();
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
  renderMessages();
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
  renderMessages();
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

function autoResizeInput() {
  el.promptInput.style.height = "auto";
  el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 200)}px`;
}

el.promptInput.addEventListener("input", autoResizeInput);
el.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

function setStreamingUI(active) {
  state.streaming = active;
  el.sendBtn.textContent = active ? "Stopp" : "Senden";
  el.sendBtn.classList.toggle("stop", active);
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
  renderMessages();

  const historyPayload = state.messages
    .slice(0, -1)
    .map((m) => ({ role: m.role, content: m.content }));

  const controller = new AbortController();
  state.abortController = controller;
  setStreamingUI(true);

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
        use_rag: state.params.useRag,
        web_mode: state.params.webMode,
        enable_tools: state.params.enableTools,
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
          assistantMsg.tools.push({ name: evt.name, arguments: evt.arguments });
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
        renderMessages();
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
    renderMessages();
    refreshSessions();
  }
}

updateHeaderPills();
renderMessages();
loadCapabilities();
refreshHealth();
refreshSessions();
setInterval(refreshHealth, 15000);
