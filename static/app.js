const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const pdfInput = document.getElementById("pdf-input");
const uploadLabel = document.querySelector(".upload-btn");
const docsList = document.getElementById("docs-list");
const dropOverlay = document.getElementById("drop-overlay");
const mmrSlider = document.getElementById("mmr-slider");
const mmrValue = document.getElementById("mmr-value");

mmrSlider.addEventListener("input", () => {
  mmrValue.textContent = Number(mmrSlider.value).toFixed(2);
});

function appendMessage(role, text, isError = false) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}${isError ? " error" : ""}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  wrapper.appendChild(bubble);
  chatLog.appendChild(wrapper);
  chatLog.scrollTop = chatLog.scrollHeight;
  return bubble;
}

function renderDocuments(documents) {
  docsList.innerHTML = "";
  if (!documents.length) {
    const empty = document.createElement("span");
    empty.className = "docs-empty";
    empty.textContent = "None uploaded yet";
    docsList.appendChild(empty);
    return;
  }

  for (const name of documents) {
    const chip = document.createElement("span");
    chip.className = "doc-chip";
    chip.textContent = name;
    docsList.appendChild(chip);
  }
}

async function loadDocuments() {
  try {
    const res = await fetch("/api/documents");
    if (!res.ok) return;
    const data = await res.json();
    renderDocuments(data.documents || []);
  } catch {
    // Ignore transient load error on startup
  }
}

async function uploadPdf(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".pdf")) {
    appendMessage("system", "Please select a .pdf file.", true);
    return;
  }

  uploadLabel.classList.add("disabled");
  const statusBubble = appendMessage("system", `Uploading ${file.name}...`);

  try {
    const res = await fetch("/api/upload", {
      method: "POST",
      headers: {
        "Content-Type": "application/pdf",
        "X-Filename": encodeURIComponent(file.name),
      },
      body: file,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Upload failed.");
    }
    statusBubble.textContent = `Uploaded ${data.filename} (${data.pages} pages, ${data.chunks} chunks indexed).`;
    await loadDocuments();
  } catch (err) {
    statusBubble.parentElement.classList.add("error");
    statusBubble.textContent = `Upload failed: ${err.message}`;
  } finally {
    uploadLabel.classList.remove("disabled");
    pdfInput.value = "";
  }
}

function appendSources(wrapper, sources) {
  if (!Array.isArray(sources) || !sources.length) return;

  const details = document.createElement("details");
  details.className = "sources-drawer";

  const summary = document.createElement("summary");
  summary.textContent = `${sources.length} retrieved context chunk${sources.length > 1 ? "s" : ""} (MMR)`;
  details.appendChild(summary);

  const list = document.createElement("div");
  list.className = "sources-items";

  for (const item of sources) {
    const card = document.createElement("div");
    card.className = "source-item";

    const meta = document.createElement("div");
    meta.className = "source-meta";

    const title = document.createElement("span");
    if (item.source) {
      title.textContent = item.page ? `${item.source} · p.${item.page}` : item.source;
    } else {
      title.textContent = `${item.role || "Memory"}`;
    }

    const score = document.createElement("span");
    score.className = "source-score";
    score.textContent = item.score != null ? `sim ${Number(item.score).toFixed(3)}` : "";

    meta.appendChild(title);
    meta.appendChild(score);

    const snippet = document.createElement("div");
    snippet.className = "source-snippet";
    snippet.textContent = item.snippet || "";

    card.appendChild(meta);
    card.appendChild(snippet);
    list.appendChild(card);
  }

  details.appendChild(list);
  wrapper.appendChild(details);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function sendMessage(text) {
  appendMessage("user", text);
  const botBubble = appendMessage("assistant", "Thinking...");
  sendBtn.disabled = true;
  chatInput.disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        lambda_mult: Number(mmrSlider.value),
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Request failed.");
    }
    botBubble.textContent = data.response;
    appendSources(botBubble.parentElement, data.sources);
  } catch (err) {
    botBubble.parentElement.classList.remove("assistant");
    botBubble.parentElement.classList.add("system", "error");
    botBubble.textContent = `Error: ${err.message}`;
  } finally {
    sendBtn.disabled = false;
    chatInput.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = "";
  chatInput.style.height = "auto";
  sendMessage(text);
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

chatInput.addEventListener("input", () => {
  chatInput.style.height = "auto";
  chatInput.style.height = `${Math.min(chatInput.scrollHeight, 140)}px`;
});

pdfInput.addEventListener("change", () => {
  if (pdfInput.files.length > 0) {
    uploadPdf(pdfInput.files[0]);
  }
});

let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth += 1;
  dropOverlay.hidden = false;
});

window.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) dropOverlay.hidden = true;
});

window.addEventListener("dragover", (e) => {
  e.preventDefault();
});

window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  dropOverlay.hidden = true;
  const file = e.dataTransfer?.files?.[0];
  if (file) uploadPdf(file);
});

loadDocuments();
