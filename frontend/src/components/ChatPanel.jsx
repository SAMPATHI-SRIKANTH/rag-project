import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  Send,
  Sparkles,
  ShieldCheck,
  ShieldAlert,
  RotateCcw,
  Square,
  Bot,
  User,
} from "lucide-react";
import SourceCitations from "./SourceCitations";

const SUGGESTED_PROMPTS = [
  "Summarize the core findings and architecture of the uploaded document.",
  "List all key technical requirements or metrics mentioned.",
  "What risks, limitations, or edge cases are highlighted?",
];

export default function ChatPanel({
  messages,
  isStreaming,
  hasDocuments,
  health,
  provider,
  onProviderChange,
  onSendMessage,
  onStopStreaming,
  onClearChat,
}) {
  const [input, setInput] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    onSendMessage(trimmed);
    setInput("");
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <main className="chat-panel">
      <header className="chat-header">
        <div className="header-left">
          <span className="status-dot" />
          <span className="header-title">Document Q&amp;A Workspace</span>
          {health && (
            <span className="pill">
              {health.total_vectors} vectors · {health.chat_model}
            </span>
          )}
        </div>

        <div className="header-actions">
          <label className="provider-select-wrap">
            <span>LLM:</span>
            <select
              value={provider}
              onChange={(e) => onProviderChange(e.target.value)}
              disabled={isStreaming}
            >
              <option value="gemini">Gemini</option>
              <option value="openai">OpenAI</option>
            </select>
          </label>

          <button
            type="button"
            className="secondary-btn"
            onClick={onClearChat}
            disabled={messages.length === 0 || isStreaming}
          >
            <RotateCcw size={14} />
            Clear
          </button>
        </div>
      </header>

      <div className="chat-messages">
        {messages.length === 0 ? (
          <div className="welcome-state">
            <div className="welcome-badge">
              <Sparkles size={20} />
            </div>
            <h2>Ask anything grounded in your PDFs</h2>
            <p>
              Answers are retrieved via semantic similarity, verified against a
              relevance threshold, and cited down to the exact filename and page.
            </p>

            <div className="suggestions">
              {SUGGESTED_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="suggestion-chip"
                  disabled={!hasDocuments || isStreaming}
                  onClick={() => onSendMessage(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
            {!hasDocuments && (
              <p className="hint-text">
                Upload at least one PDF in the left sidebar to begin querying.
              </p>
            )}
          </div>
        ) : (
          messages.map((msg) => (
            <div key={msg.id} className={`message-row ${msg.role}`}>
              <div className="avatar">
                {msg.role === "user" ? <User size={16} /> : <Bot size={16} />}
              </div>
              <div className="message-bubble">
                {msg.role === "assistant" && msg.grounded !== undefined && (
                  <div className={`ground-badge ${msg.grounded ? "ok" : "warn"}`}>
                    {msg.grounded ? (
                      <>
                        <ShieldCheck size={12} /> Grounded in document context
                      </>
                    ) : (
                      <>
                        <ShieldAlert size={12} /> Insufficient context — refused to hallucinate
                      </>
                    )}
                  </div>
                )}

                <div className="markdown-body">
                  {msg.content ? (
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
                  ) : (
                    <span className="typing-cursor">Thinking...</span>
                  )}
                </div>

                {msg.role === "assistant" && (
                  <SourceCitations sources={msg.sources} />
                )}
              </div>
            </div>
          ))
        )}
        <div ref={endRef} />
      </div>

      <form className="chat-input-bar" onSubmit={handleSubmit}>
        <textarea
          rows={1}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            hasDocuments
              ? "Ask a question about your uploaded PDFs (Enter to send, Shift+Enter for newline)..."
              : "Upload a PDF document first to start chatting..."
          }
          disabled={!hasDocuments}
        />
        {isStreaming ? (
          <button
            type="button"
            className="send-btn stop"
            onClick={onStopStreaming}
            title="Stop generation"
          >
            <Square size={16} />
          </button>
        ) : (
          <button
            type="submit"
            className="send-btn"
            disabled={!hasDocuments || !input.trim()}
            title="Send query"
          >
            <Send size={16} />
          </button>
        )}
      </form>
    </main>
  );
}
