import { useState } from "react";
import { BookOpen, ChevronDown, ChevronUp } from "lucide-react";

export default function SourceCitations({ sources }) {
  const [expanded, setExpanded] = useState(false);

  if (!sources || sources.length === 0) {
    return null;
  }

  return (
    <div className="citations-box">
      <button
        type="button"
        className="citations-toggle"
        onClick={() => setExpanded((prev) => !prev)}
      >
        <span className="citations-label">
          <BookOpen size={13} />
          {sources.length} Grounded Source{sources.length > 1 ? "s" : ""}
        </span>
        {expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
      </button>

      {expanded && (
        <div className="citations-list">
          {sources.map((src, idx) => (
            <div key={`${src.document_id}-${src.page}-${idx}`} className="citation-item">
              <div className="citation-head">
                <span className="citation-file">
                  {src.filename} · Page {src.page}
                </span>
                <span className="citation-score">
                  {Math.round(src.relevance_score * 100)}% match
                </span>
              </div>
              <p className="citation-excerpt">{src.excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
