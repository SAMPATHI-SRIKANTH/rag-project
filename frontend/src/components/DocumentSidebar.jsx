import { useRef, useState } from "react";
import {
  FileText,
  Trash2,
  UploadCloud,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Layers,
} from "lucide-react";

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function DocumentSidebar({
  documents,
  selectedDocIds,
  onToggleDoc,
  onClearSelection,
  onUploadFiles,
  onDeleteDoc,
  uploading,
  uploadStatus,
}) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length > 0) {
      onUploadFiles(files);
    }
  };

  const handleFileChange = (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0) {
      onUploadFiles(files);
    }
    e.target.value = "";
  };

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="brand">
          <div className="brand-icon">
            <Layers size={18} />
          </div>
          <div>
            <h1>DocQuery AI</h1>
            <p>Grounded PDF Intelligence</p>
          </div>
        </div>
      </div>

      <div
        className={`dropzone ${isDragging ? "dragging" : ""} ${uploading ? "disabled" : ""}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => !uploading && fileInputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            if (!uploading) fileInputRef.current?.click();
          }
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          multiple
          hidden
          onChange={handleFileChange}
        />
        {uploading ? (
          <>
            <Loader2 className="spin accent" size={26} />
            <span className="dropzone-title">Indexing PDF chunks...</span>
            <span className="dropzone-sub">Extracting text &amp; generating embeddings</span>
          </>
        ) : (
          <>
            <UploadCloud className="accent" size={26} />
            <span className="dropzone-title">Drag &amp; drop PDFs here</span>
            <span className="dropzone-sub">or click to browse (max 25 MB)</span>
          </>
        )}
      </div>

      {uploadStatus && (
        <div className={`status-banner ${uploadStatus.type}`}>
          {uploadStatus.type === "error" ? (
            <AlertCircle size={15} />
          ) : (
            <CheckCircle2 size={15} />
          )}
          <span>{uploadStatus.message}</span>
        </div>
      )}

      <div className="doc-list-header">
        <span>Knowledge Base ({documents.length})</span>
        {selectedDocIds.length > 0 && (
          <button className="link-btn" onClick={onClearSelection} type="button">
            Query all
          </button>
        )}
      </div>

      <div className="doc-list">
        {documents.length === 0 ? (
          <div className="empty-docs">
            Upload a PDF to extract chunks and build your searchable vector index.
          </div>
        ) : (
          documents.map((doc) => {
            const isSelected = selectedDocIds.includes(doc.document_id);
            return (
              <div
                key={doc.document_id}
                className={`doc-card ${isSelected ? "selected" : ""}`}
                onClick={() => onToggleDoc(doc.document_id)}
                title="Click to filter RAG retrieval to this document"
              >
                <div className="doc-icon">
                  <FileText size={16} />
                </div>
                <div className="doc-meta">
                  <div className="doc-name">{doc.filename}</div>
                  <div className="doc-stats">
                    {doc.page_count}p · {doc.chunk_count} chunks · {formatBytes(doc.file_size_bytes)}
                  </div>
                </div>
                <button
                  type="button"
                  className="icon-btn danger"
                  aria-label={`Delete ${doc.filename}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeleteDoc(doc.document_id);
                  }}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            );
          })
        )}
      </div>

      <div className="sidebar-footer">
        {selectedDocIds.length === 0
          ? "Scope: Searching all indexed documents"
          : `Scope: Filtering ${selectedDocIds.length} selected document(s)`}
      </div>
    </aside>
  );
}
