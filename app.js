(() => {
  const API_BASE = window.API_BASE || "http://localhost:8000";

  // -----------------------------
  // DOM helpers
  // -----------------------------
  const $ = (id) => document.getElementById(id);
  const on = (el, ev, fn) => el && el.addEventListener(ev, fn);

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  async function fetchJSON(url, options = {}) {
    const res = await fetch(url, options);
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { raw: text };
    }
    if (!res.ok) {
      const msg = data?.error || data?.detail || text || `HTTP ${res.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function buildFormData(obj) {
    const fd = new FormData();
    for (const [k, v0] of Object.entries(obj)) {
      let v = v0;
      if (v === undefined) continue;
      if (v === null) v = "";
      fd.append(k, String(v));
    }
    return fd;
  }

  // -----------------------------
  // State
  // -----------------------------
  const state = {
    chatId: "",
    history: [],
    models: [],
    activeModel: "",
    domainDefault: "both",
    chatCourse: "course_default",
    chatModelBucket: "",
    isSending: false,
    streamPreferred: true, // try stream first, fallback
  };

  // -----------------------------
  // Elements (your HTML IDs)
  // -----------------------------
  const el = {
    refreshChats: $("refresh-chats"),
    modelSelect: $("model-select"),
    domainDefault: $("domain-default"),
    chatTitle: $("chat-title"),
    newChatBtn: $("new-chat-btn"),
    chatsList: $("chats-list"),
    activeChatInfo: $("active-chat-info"),

    uploadForm: $("upload-form"),
    uploadFiles: $("files"),
    uploadDomain: $("domain"),
    uploadCourse: $("course"),
    uploadModelBucket: $("model-bucket"),
    uploadReplace: $("replace"),
    uploadStatus: $("upload-status"),

    refreshFiles: $("refresh-files"),
    fileList: $("file-list"),

    chatWindow: $("chat-window"),
    thinkingText: $("thinking-text"),
    chatForm: $("chat-form"),
    message: $("message"),
  };

  // -----------------------------
  // Thinking panel
  // -----------------------------
  function setThinking(text) {
    if (!el.thinkingText) return;
    el.thinkingText.textContent = text || "";
  }

  function renderThinkingFromObject(thinking) {
    if (!thinking) return setThinking("");
    const lines = [];
    if (thinking.mode) lines.push(`Mode: ${thinking.mode}`);
    if (thinking.target_domain) lines.push(`Domain: ${thinking.target_domain}`);
    if (thinking.course) lines.push(`Course: ${thinking.course}`);
    lines.push(`Model bucket: ${thinking.model_bucket || "(shared)"}`);
    if (thinking.model_used) lines.push(`Model used: ${thinking.model_used}`);
    if (typeof thinking.nlp_retrieved === "number") lines.push(`NLP chunks: ${thinking.nlp_retrieved}`);
    if (typeof thinking.dl_retrieved === "number") lines.push(`DL chunks: ${thinking.dl_retrieved}`);
    if (thinking.explanation) {
      lines.push("");
      lines.push(thinking.explanation);
    }
    setThinking(lines.join("\n"));
  }

  // -----------------------------
  // Pretty formatting for assistant output
  // -----------------------------
  function formatAssistantText(raw) {
    const text = String(raw || "").replaceAll("\r\n", "\n");
    const lines = text.split("\n");

    // Detect sections
    // We will build HTML safely: escape all content and only add our own tags.
    let html = "";
    let inExplanation = false;
    let inQuiz = false;

    // Quiz parsing state
    let currentQ = null; // { qLine, options: [], answer: "" }
    const quizItems = [];

    function flushQuestion() {
      if (currentQ) {
        quizItems.push(currentQ);
        currentQ = null;
      }
    }

    function openSection(title) {
      html += `<div class="assistant-section">
        <div class="assistant-section-title">${escapeHtml(title)}</div>
        <div class="assistant-section-body">`;
    }
    function closeSection() {
      html += `</div></div>`;
    }

    // First pass: parse into explanation blocks + quiz blocks + sources blocks
    const explanationParas = [];
    const sourcesLines = [];
    const otherLines = [];

    let mode = "other"; // other | explanation | quiz | sources

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trimEnd();
      const l = line.trim();

      if (!l) {
        // blank line: keep paragraph separation
        if (mode === "explanation") explanationParas.push("");
        else if (mode === "other") otherLines.push("");
        continue;
      }

      const lower = l.toLowerCase();

      if (lower === "explanation:" || lower === "explanation") {
        mode = "explanation";
        inExplanation = true;
        inQuiz = false;
        continue;
      }
      if (lower === "quiz:" || lower === "quiz") {
        mode = "quiz";
        inQuiz = true;
        inExplanation = false;
        continue;
      }
      if (lower === "sources used:" || lower === "sources:") {
        mode = "sources";
        inQuiz = false;
        inExplanation = false;
        continue;
      }

      if (mode === "sources") {
        sourcesLines.push(l);
        continue;
      }

      if (mode === "quiz") {
        // Parse quiz items:
        // Q1) ... OR Q1: ...
        // A) ... / B) ... / C) ...
        // Answer: X
        const qMatch = l.match(/^Q(\d+)[\)\:\.]?\s*(.+)$/i);
        const optMatch = l.match(/^[A-C][\)\:\.]?\s+(.+)$/i);
        const ansMatch = l.match(/^Answer[\s]*[:\-]\s*([A-C])$/i);

        if (qMatch) {
          flushQuestion();
          currentQ = { num: qMatch[1], q: qMatch[2], options: [], answer: "" };
          continue;
        }
        if (optMatch && currentQ) {
          // store option with its letter
          const letter = l[0].toUpperCase();
          currentQ.options.push({ letter, text: optMatch[1] });
          continue;
        }
        if (ansMatch && currentQ) {
          currentQ.answer = ansMatch[1].toUpperCase();
          continue;
        }

        // If quiz mode but line doesn't match, treat as continuation of question text
        if (currentQ) {
          currentQ.q += " " + l;
        } else {
          // stray line in quiz section
          otherLines.push(l);
        }
        continue;
      }

      if (mode === "explanation") {
        explanationParas.push(l);
      } else {
        otherLines.push(l);
      }
    }

    flushQuestion();

    // Build HTML
    // Explanation
    if (explanationParas.length > 0) {
      openSection("Explanation");

      // Turn explanation into paragraphs / bullets if it starts with "-" lines
      const blocks = [];
      let buf = [];
      function flushBuf() {
        if (buf.length) {
          blocks.push(buf.join(" "));
          buf = [];
        }
      }

      for (const p of explanationParas) {
        if (p === "") {
          flushBuf();
          blocks.push(""); // paragraph break
        } else {
          buf.push(p);
        }
      }
      flushBuf();

      // Render blocks
      for (const b of blocks) {
        if (b === "") {
          html += `<div class="assistant-spacer"></div>`;
          continue;
        }

        // If looks like bullet list in one line, keep as paragraph
        html += `<p class="assistant-paragraph">${escapeHtml(b)}</p>`;
      }

      closeSection();
    }

    // Quiz
    if (quizItems.length > 0) {
      openSection("Quiz");

      html += `<div class="quiz-list">`;
      for (const qi of quizItems) {
        html += `<div class="quiz-item">
          <div class="quiz-q"><span class="quiz-qnum">Q${escapeHtml(qi.num)}</span> ${escapeHtml(qi.q)}</div>
          <div class="quiz-options">`;

        for (const opt of qi.options) {
          const isCorrect = qi.answer && opt.letter === qi.answer;
          html += `<div class="quiz-opt ${isCorrect ? "correct" : ""}">
              <span class="quiz-opt-letter">${escapeHtml(opt.letter)})</span>
              <span class="quiz-opt-text">${escapeHtml(opt.text)}</span>
            </div>`;
        }

        if (qi.answer) {
          html += `<div class="quiz-answer">Answer: <strong>${escapeHtml(qi.answer)}</strong></div>`;
        }

        html += `</div></div>`;
      }
      html += `</div>`;

      closeSection();
    }

    // Other text (fallback)
    const other = otherLines.join("\n").trim();
    if (other) {
      openSection("Answer");
      // keep line breaks nicely
      const safe = escapeHtml(other).replaceAll("\n", "<br/>");
      html += `<div class="assistant-plain">${safe}</div>`;
      closeSection();
    }

    // Sources
    if (sourcesLines.length > 0) {
      openSection("Sources used");
      html += `<ul class="sources-list">`;
      for (const s of sourcesLines) {
        if (!s.trim()) continue;
        html += `<li>${escapeHtml(s)}</li>`;
      }
      html += `</ul>`;
      closeSection();
    }

    // If nothing parsed, fallback
    if (!html.trim()) {
      const safe = escapeHtml(text).replaceAll("\n", "<br/>");
      html = `<div class="assistant-plain">${safe}</div>`;
    }

    return html;
  }

  // Inject minimal styling for clean look (works even if you don’t touch style.css)
  function injectMessageStyles() {
    const css = `
      .chat-bubble { margin: 12px 0; padding: 12px 14px; border-radius: 14px; }
      .chat-bubble.user { opacity: 0.95; }
      .chat-bubble.assistant { opacity: 0.98; }

      .bubble-role { font-size: 12px; opacity: 0.75; margin-bottom: 8px; }
      .bubble-text pre { margin: 0; white-space: pre-wrap; word-break: break-word; }

      .assistant-section { margin-top: 10px; padding: 10px 12px; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; }
      .assistant-section:first-child { margin-top: 0; }
      .assistant-section-title { font-weight: 600; margin-bottom: 8px; opacity: 0.95; }
      .assistant-paragraph { margin: 0 0 8px 0; line-height: 1.45; }
      .assistant-spacer { height: 8px; }
      .assistant-plain { line-height: 1.45; }

      .quiz-list { display: flex; flex-direction: column; gap: 10px; }
      .quiz-item { padding: 10px 12px; border-radius: 14px; background: rgba(255,255,255,0.04); }
      .quiz-q { font-weight: 600; margin-bottom: 8px; }
      .quiz-qnum { opacity: 0.85; margin-right: 6px; }
      .quiz-options { display: flex; flex-direction: column; gap: 6px; }
      .quiz-opt { display: flex; gap: 8px; padding: 6px 8px; border-radius: 10px; background: rgba(0,0,0,0.12); }
      .quiz-opt.correct { outline: 1px solid rgba(16,185,129,0.55); background: rgba(16,185,129,0.10); }
      .quiz-opt-letter { font-weight: 700; min-width: 26px; opacity: 0.9; }
      .quiz-answer { margin-top: 8px; opacity: 0.9; }

      .sources-list { margin: 0; padding-left: 18px; }
      .sources-list li { margin: 6px 0; opacity: 0.9; }
    `;
    const style = document.createElement("style");
    style.textContent = css;
    document.head.appendChild(style);
  }

  // -----------------------------
  // Chat rendering
  // -----------------------------
  function clearChatWindow() {
    if (!el.chatWindow) return;
    el.chatWindow.innerHTML = "";
  }

  function makeBubble(role, text, { pending = false } = {}) {
    if (!el.chatWindow) return null;

    const item = document.createElement("div");
    item.className = `chat-bubble ${role}`;
    if (pending) item.classList.add("pending");

    const bodyHtml =
      role === "assistant"
        ? `<div class="bubble-text assistant-render">${formatAssistantText(text)}</div>`
        : `<div class="bubble-text"><pre>${escapeHtml(text || "")}</pre></div>`;

    item.innerHTML = `
      <div class="bubble-role">${role === "user" ? "You" : "Assistant"}</div>
      ${bodyHtml}
    `;

    el.chatWindow.appendChild(item);
    el.chatWindow.scrollTop = el.chatWindow.scrollHeight;
    return item;
  }

  function updateBubble(bubble, text, role = "assistant") {
    if (!bubble) return;
    const container = bubble.querySelector(".bubble-text");
    if (!container) return;

    if (role === "assistant") {
      container.innerHTML = formatAssistantText(text || "");
    } else {
      const pre = container.querySelector("pre");
      if (pre) pre.textContent = text || "";
    }

    if (el.chatWindow) el.chatWindow.scrollTop = el.chatWindow.scrollHeight;
  }

  function setActiveChatInfo(text) {
    if (!el.activeChatInfo) return;
    el.activeChatInfo.textContent = text || "";
  }

  function setSending(v) {
    state.isSending = v;
    if (el.message) el.message.disabled = v;
    const sendBtn = el.chatForm?.querySelector("button[type='submit']");
    if (sendBtn) sendBtn.disabled = v;
  }

  // -----------------------------
  // Sidebar: models
  // -----------------------------
  async function loadModels() {
    try {
      const data = await fetchJSON(`${API_BASE}/api/models`);
      state.models = Array.isArray(data.models) ? data.models : [];

      if (el.modelSelect) {
        el.modelSelect.innerHTML = "";

        if (state.models.length === 0) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "No models found";
          el.modelSelect.appendChild(opt);
        } else {
          for (const m of state.models) {
            const opt = document.createElement("option");
            opt.value = m;
            opt.textContent = m;
            el.modelSelect.appendChild(opt);
          }
        }

        state.activeModel = el.modelSelect.value || state.models[0] || "";
        if (state.activeModel) el.modelSelect.value = state.activeModel;
      }

      if (el.uploadModelBucket) {
        const keepFirst = document.createElement("option");
        keepFirst.value = "";
        keepFirst.textContent = "Shared (all models)";

        el.uploadModelBucket.innerHTML = "";
        el.uploadModelBucket.appendChild(keepFirst);

        for (const m of state.models) {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          el.uploadModelBucket.appendChild(opt);
        }
      }
    } catch (e) {
      console.error("loadModels failed:", e);
    }
  }

  // -----------------------------
  // Sidebar: chats
  // -----------------------------
  function renderChats(chats) {
    if (!el.chatsList) return;
    el.chatsList.innerHTML = "";

    if (!Array.isArray(chats) || chats.length === 0) {
      const li = document.createElement("li");
      li.className = "list-item";
      li.textContent = "No chats yet.";
      el.chatsList.appendChild(li);
      return;
    }

    for (const c of chats) {
      const li = document.createElement("li");
      li.className = "list-item";
      if (c.chat_id === state.chatId) li.classList.add("active");

      li.innerHTML = `
        <div class="item-main">
          <div class="item-title">${escapeHtml(c.title || "Untitled")}</div>
          <div class="item-sub">${escapeHtml(c.domain_default || "both")} • ${escapeHtml(c.model || "")}</div>
        </div>
        <div class="item-actions">
          <button class="btn-mini open">Open</button>
          <button class="btn-mini danger delete">Delete</button>
        </div>
      `;

      on(li.querySelector("button.open"), "click", () => loadChat(c.chat_id));
      on(li.querySelector("button.delete"), "click", async () => {
        const ok = confirm("Delete this chat?");
        if (!ok) return;
        await deleteChat(c.chat_id);
      });

      el.chatsList.appendChild(li);
    }
  }

  async function refreshChats() {
    try {
      const data = await fetchJSON(`${API_BASE}/api/chats`);
      renderChats(data.chats || []);
    } catch (e) {
      console.error("refreshChats failed:", e);
    }
  }

  async function createChat() {
    const title = (el.chatTitle?.value || "").trim() || "New chat";
    const model = (el.modelSelect?.value || state.activeModel || "llama3").trim();
    const domain_default = (el.domainDefault?.value || "both").trim();

    const fd = buildFormData({
      title,
      model,
      domain_default,
      course: state.chatCourse,
      model_bucket: state.chatModelBucket,
    });

    const chat = await fetchJSON(`${API_BASE}/api/chats/new`, { method: "POST", body: fd });

    state.chatId = chat.chat_id;
    state.history = Array.isArray(chat.messages) ? chat.messages : [];
    state.activeModel = chat.model || model;

    clearChatWindow();
    setThinking("Create or select a chat, then ask a question to see how the agents collaborate.");
    setActiveChatInfo(`Active chat: ${chat.title} (${chat.chat_id.slice(0, 8)}…)`);

    await refreshChats();
  }

  async function loadChat(chatId) {
    try {
      const chat = await fetchJSON(`${API_BASE}/api/chats/${encodeURIComponent(chatId)}`);

      state.chatId = chat.chat_id;
      state.history = Array.isArray(chat.messages) ? chat.messages : [];

      if (chat.model && el.modelSelect) el.modelSelect.value = chat.model;
      if (chat.domain_default && el.domainDefault) el.domainDefault.value = chat.domain_default;

      clearChatWindow();
      for (const m of state.history) {
        makeBubble(m.role, m.content);
      }

      setThinking("Create or select a chat, then ask a question to see how the agents collaborate.");
      setActiveChatInfo(`Active chat: ${chat.title || "Untitled"} (${chat.chat_id.slice(0, 8)}…)`);

      await refreshChats();
    } catch (e) {
      alert(`Failed to load chat: ${e.message}`);
    }
  }

  async function deleteChat(chatId) {
    try {
      await fetchJSON(`${API_BASE}/api/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" });

      if (state.chatId === chatId) {
        state.chatId = "";
        state.history = [];
        clearChatWindow();
        setThinking("Create or select a chat, then ask a question to see how the agents collaborate.");
        setActiveChatInfo("No chat selected. Create one to start!");
      }

      await refreshChats();
    } catch (e) {
      alert(`Failed to delete chat: ${e.message}`);
    }
  }

  // -----------------------------
  // Upload
  // -----------------------------
  function showUploadStatus(text) {
    if (!el.uploadStatus) return;
    el.uploadStatus.style.display = "block";
    el.uploadStatus.textContent = text || "";
  }
  function hideUploadStatus() {
    if (!el.uploadStatus) return;
    el.uploadStatus.style.display = "none";
    el.uploadStatus.textContent = "";
  }

  async function handleUpload(e) {
    e.preventDefault();
    hideUploadStatus();

    const files = el.uploadFiles?.files;
    if (!files || files.length === 0) {
      showUploadStatus("Select at least one file.");
      return;
    }

    const fd = new FormData();
    for (const f of files) fd.append("files", f);

    const domain = (el.uploadDomain?.value || "nlp").trim();
    const course = (el.uploadCourse?.value || "course_default").trim() || "course_default";
    const model_bucket = (el.uploadModelBucket?.value || "").trim();
    const replace = el.uploadReplace?.checked ? "true" : "false";

    fd.append("domain", domain);
    fd.append("course", course);
    fd.append("model_bucket", model_bucket);
    fd.append("replace", replace);

    showUploadStatus("Uploading & ingesting…");

    try {
      await fetchJSON(`${API_BASE}/api/upload`, { method: "POST", body: fd });
      showUploadStatus("Upload finished.");
      await refreshFiles();
    } catch (err) {
      showUploadStatus(`Upload failed: ${err.message}`);
    } finally {
      if (el.uploadFiles) el.uploadFiles.value = "";
    }
  }

  // -----------------------------
  // Files list
  // -----------------------------
  function renderFiles(files) {
    if (!el.fileList) return;
    el.fileList.innerHTML = "";

    if (!Array.isArray(files) || files.length === 0) {
      const li = document.createElement("li");
      li.className = "list-item";
      li.textContent = "No indexed files.";
      el.fileList.appendChild(li);
      return;
    }

    for (const f of files) {
      const li = document.createElement("li");
      li.className = "list-item";
      const mb = f.model_bucket || "";

      li.innerHTML = `
        <div class="item-main">
          <div class="item-title">${escapeHtml(f.file || "unknown")}</div>
          <div class="item-sub">
            ${escapeHtml(f.domain || "")} • ${escapeHtml(f.course || "")} • ${escapeHtml(mb || "shared")} • ${escapeHtml(f.chunks ?? 0)} chunks
          </div>
        </div>
        <div class="item-actions">
          <button class="btn-mini danger delete">Delete</button>
        </div>
      `;

      on(li.querySelector("button.delete"), "click", async () => {
        const ok = confirm(
          `Delete this file’s indexed chunks?\n\n${f.file}\n(domain=${f.domain}, course=${f.course}, bucket=${mb || "shared"})`
        );
        if (!ok) return;

        try {
          const qs = new URLSearchParams({
            domain: f.domain || "nlp",
            course: f.course || "course_default",
            model_bucket: mb,
          });

          await fetchJSON(`${API_BASE}/api/files/${encodeURIComponent(f.file)}?${qs.toString()}`, {
            method: "DELETE",
          });

          await refreshFiles();
        } catch (e) {
          alert(`Delete failed: ${e.message}`);
        }
      });

      el.fileList.appendChild(li);
    }
  }

  async function refreshFiles() {
    try {
      const data = await fetchJSON(`${API_BASE}/api/files`);
      renderFiles(data.files || []);
    } catch (e) {
      console.error("refreshFiles failed:", e);
    }
  }

  // -----------------------------
  // Streaming (SSE over POST)
  // -----------------------------
  async function sendChatStreaming(payload, handlers) {
    const fd = buildFormData(payload);
    const res = await fetch(`${API_BASE}/api/chat/stream`, { method: "POST", body: fd });

    if (!res.ok || !res.body) {
      const txt = await res.text().catch(() => "");
      throw new Error(`Streaming failed: ${res.status} ${txt}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    function emit(eventName, obj) {
      if (eventName === "meta") handlers.onMeta?.(obj);
      else if (eventName === "status") handlers.onStatus?.(obj);
      else if (eventName === "token") handlers.onToken?.(obj);
      else if (eventName === "done") handlers.onDone?.(obj);
      else if (eventName === "error") handlers.onError?.(obj);
    }

    function parseSSE(textChunk) {
      buffer += textChunk;
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const lines = part.split("\n");
        let eventName = "message";
        let dataLine = "";

        for (const line of lines) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }

        if (!dataLine) continue;

        let obj;
        try {
          obj = JSON.parse(dataLine);
        } catch {
          obj = { raw: dataLine };
        }

        emit(eventName, obj);
      }
    }

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parseSSE(decoder.decode(value, { stream: true }));
    }
  }

  async function sendChatNonStreaming(payload) {
    const fd = buildFormData(payload);
    return await fetchJSON(`${API_BASE}/api/chat`, { method: "POST", body: fd });
  }

  // -----------------------------
  // Send message
  // -----------------------------
  async function handleChatSubmit(e) {
    e.preventDefault();
    if (state.isSending) return;

    const text = (el.message?.value || "").trim();
    if (!text) return;

    if (!state.chatId) {
      alert("Create a chat first (New Chat).");
      return;
    }

    makeBubble("user", text);

    const assistantBubble = makeBubble("assistant", "", { pending: true });
    let assistantText = "";

    if (el.message) el.message.value = "";
    setSending(true);
    setThinking("Working…");

    const model = (el.modelSelect?.value || "llama3").trim();
    const domain_default = (el.domainDefault?.value || "both").trim();

    const payload = {
      message: text,
      history: JSON.stringify(state.history || []),
      chat_id: state.chatId,
      model,
      domain_default,
      course: state.chatCourse,
      model_bucket: state.chatModelBucket,
    };

    try {
      if (state.streamPreferred) {
        await sendChatStreaming(payload, {
          onMeta: (meta) => {
            if (meta?.chat_id) state.chatId = meta.chat_id;
            if (meta?.thinking) renderThinkingFromObject(meta.thinking);
          },
          onToken: (tok) => {
            const delta = tok?.delta || "";
            if (!delta) return;
            assistantText += delta;
            updateBubble(assistantBubble, assistantText, "assistant");
          },
          onDone: (done) => {
            if (done?.thinking) renderThinkingFromObject(done.thinking);
            if (Array.isArray(done?.history)) state.history = done.history;

            if (done?.reply) {
              assistantText = done.reply;
              updateBubble(assistantBubble, assistantText, "assistant");
            }

            assistantBubble?.classList.remove("pending");
            refreshChats();
          },
          onError: (err) => {
            updateBubble(assistantBubble, `Error: ${err?.error || "Streaming error"}`, "assistant");
            assistantBubble?.classList.remove("pending");
          },
        });
      } else {
        const data = await sendChatNonStreaming(payload);
        if (data?.thinking) renderThinkingFromObject(data.thinking);
        if (Array.isArray(data?.history)) state.history = data.history;

        const reply = data?.reply || "(no reply)";
        updateBubble(assistantBubble, reply, "assistant");
        assistantBubble?.classList.remove("pending");
        refreshChats();
      }
    } catch (err) {
      // fallback to non-stream once
      try {
        const data = await sendChatNonStreaming(payload);
        if (data?.thinking) renderThinkingFromObject(data.thinking);
        if (Array.isArray(data?.history)) state.history = data.history;

        const reply = data?.reply || "(no reply)";
        updateBubble(assistantBubble, reply, "assistant");
        assistantBubble?.classList.remove("pending");
        refreshChats();
      } catch (err2) {
        updateBubble(assistantBubble, `Error: ${err2.message || err.message}`, "assistant");
        assistantBubble?.classList.remove("pending");
      }
    } finally {
      setSending(false);
    }
  }

  // -----------------------------
  // Bind UI
  // -----------------------------
  function bind() {
    on(el.refreshChats, "click", refreshChats);
    on(el.newChatBtn, "click", createChat);

    on(el.modelSelect, "change", () => {
      state.activeModel = el.modelSelect.value || state.activeModel;
    });

    on(el.domainDefault, "change", () => {
      state.domainDefault = el.domainDefault.value || "both";
    });

    on(el.uploadForm, "submit", handleUpload);
    on(el.refreshFiles, "click", refreshFiles);

    on(el.chatForm, "submit", handleChatSubmit);
  }

  async function boot() {
    injectMessageStyles();
    bind();
    await loadModels();
    await refreshChats();
    await refreshFiles();
    if (el.domainDefault) el.domainDefault.value = state.domainDefault;

    setThinking("Create or select a chat, then ask a question to see how the agents collaborate.");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
