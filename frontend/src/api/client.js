const API_BASE = import.meta.env.VITE_API_BASE_URL || "";

async function parseError(response) {
  try {
    const body = await response.json();
    return body.detail || body.message || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchDocuments() {
  const res = await fetch(`${API_BASE}/api/v1/documents`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadPdf(file) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/api/v1/documents/upload`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteDocument(documentId) {
  const res = await fetch(`${API_BASE}/api/v1/documents/${documentId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/**
 * Stream RAG answer over Server-Sent Events (SSE).
 * Emits metadata (sources, grounded flag, provider/model) followed by text tokens.
 */
export async function streamChat({
  question,
  documentIds,
  chatHistory,
  provider,
  onMetadata,
  onToken,
  onDone,
  signal,
}) {
  const res = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      document_ids: documentIds?.length ? documentIds : null,
      chat_history: chatHistory,
      provider: provider || null,
    }),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseError(res));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (!line) {
        currentEvent = "message";
        continue;
      }
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
        continue;
      }
      if (line.startsWith("data:")) {
        const dataStr = line.slice(5).trim();
        if (!dataStr) continue;
        const payload = JSON.parse(dataStr);
        if (currentEvent === "metadata") {
          onMetadata?.(payload);
        } else if (currentEvent === "token") {
          onToken?.(payload.text || "");
        } else if (currentEvent === "done") {
          onDone?.();
        }
      }
    }
  }
}
