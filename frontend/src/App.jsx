import { useCallback, useEffect, useRef, useState } from "react";
import {
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  streamChat,
  uploadPdf,
} from "./api/client";
import ChatPanel from "./components/ChatPanel";
import DocumentSidebar from "./components/DocumentSidebar";

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [messages, setMessages] = useState([]);
  const [health, setHealth] = useState(null);
  const [provider, setProvider] = useState("gemini");
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);
  const [isStreaming, setIsStreaming] = useState(false);

  const abortRef = useRef(null);

  const refreshState = useCallback(async () => {
    try {
      const [docsData, healthData] = await Promise.all([
        fetchDocuments(),
        fetchHealth(),
      ]);
      setDocuments(docsData.documents || []);
      setHealth(healthData);
      if (healthData?.active_provider) {
        setProvider((prev) => prev || healthData.active_provider);
      }
    } catch (err) {
      setUploadStatus({
        type: "error",
        message: `Backend unreachable: ${err.message}`,
      });
    }
  }, []);

  useEffect(() => {
    refreshState();
  }, [refreshState]);

  const handleUploadFiles = async (files) => {
    setUploading(true);
    setUploadStatus(null);
    let lastMsg = "";
    try {
      for (const file of files) {
        const res = await uploadPdf(file);
        lastMsg = res.message;
      }
      setUploadStatus({ type: "success", message: lastMsg });
      await refreshState();
    } catch (err) {
      setUploadStatus({ type: "error", message: err.message });
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDoc = async (documentId) => {
    try {
      await deleteDocument(documentId);
      setSelectedDocIds((prev) => prev.filter((id) => id !== documentId));
      setUploadStatus({ type: "success", message: "Document deleted from index." });
      await refreshState();
    } catch (err) {
      setUploadStatus({ type: "error", message: err.message });
    }
  };

  const handleToggleDoc = (documentId) => {
    setSelectedDocIds((prev) =>
      prev.includes(documentId)
        ? prev.filter((id) => id !== documentId)
        : [...prev, documentId]
    );
  };

  const handleSendMessage = async (question) => {
    const userMsg = { id: `u-${Date.now()}`, role: "user", content: question };
    const assistantId = `a-${Date.now()}`;
    const assistantMsg = {
      id: assistantId,
      role: "assistant",
      content: "",
      sources: [],
      grounded: undefined,
    };

    const historyPayload = messages
      .filter((m) => m.content)
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat({
        question,
        documentIds: selectedDocIds,
        chatHistory: historyPayload,
        provider,
        signal: controller.signal,
        onMetadata: (meta) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? { ...m, sources: meta.sources || [], grounded: meta.grounded }
                : m
            )
          );
        },
        onToken: (text) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId ? { ...m, content: m.content + text } : m
            )
          );
        },
      });
    } catch (err) {
      if (err.name !== "AbortError") {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: `Error: ${err.message}`, grounded: false }
              : m
          )
        );
      }
    } finally {
      setIsStreaming(false);
      abortRef.current = null;
    }
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
    setIsStreaming(false);
  };

  return (
    <div className="app-shell">
      <DocumentSidebar
        documents={documents}
        selectedDocIds={selectedDocIds}
        onToggleDoc={handleToggleDoc}
        onClearSelection={() => setSelectedDocIds([])}
        onUploadFiles={handleUploadFiles}
        onDeleteDoc={handleDeleteDoc}
        uploading={uploading}
        uploadStatus={uploadStatus}
      />

      <ChatPanel
        messages={messages}
        isStreaming={isStreaming}
        hasDocuments={documents.length > 0}
        health={health}
        provider={provider}
        onProviderChange={setProvider}
        onSendMessage={handleSendMessage}
        onStopStreaming={handleStopStreaming}
        onClearChat={() => setMessages([])}
      />
    </div>
  );
}
