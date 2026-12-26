"""Thread-safe JSON metadata registry for uploaded documents."""

import json
import threading
from pathlib import Path

from app.schemas.models import DocumentMetadata


class DocumentRegistry:
    """Persists uploaded document metadata and supports hash-based deduplication."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self._path.exists():
            self._write_all([])

    def _read_all(self) -> list[DocumentMetadata]:
        raw = self._path.read_text(encoding="utf-8")
        if not raw.strip():
            return []
        items = json.loads(raw)
        return [DocumentMetadata.model_validate(item) for item in items]

    def _write_all(self, docs: list[DocumentMetadata]) -> None:
        serialized = [doc.model_dump(mode="json") for doc in docs]
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        tmp_path.replace(self._path)

    def list_documents(self) -> list[DocumentMetadata]:
        with self._lock:
            docs = self._read_all()
            return sorted(docs, key=lambda d: d.uploaded_at, reverse=True)

    def get_by_id(self, document_id: str) -> DocumentMetadata | None:
        with self._lock:
            for doc in self._read_all():
                if doc.document_id == document_id:
                    return doc
            return None

    def get_by_hash(self, file_hash: str) -> DocumentMetadata | None:
        with self._lock:
            for doc in self._read_all():
                if doc.file_hash == file_hash:
                    return doc
            return None

    def add(self, metadata: DocumentMetadata) -> None:
        with self._lock:
            docs = self._read_all()
            docs.append(metadata)
            self._write_all(docs)

    def delete(self, document_id: str) -> DocumentMetadata | None:
        with self._lock:
            docs = self._read_all()
            target = next((d for d in docs if d.document_id == document_id), None)
            if target is None:
                return None
            remaining = [d for d in docs if d.document_id != document_id]
            self._write_all(remaining)
            return target
