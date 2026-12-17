/**
 * UploadPanel.jsx
 * ----------------
 * Drag-and-drop file upload for RAG document ingestion.
 * Calls the /api/upload-document endpoint.
 *
 * REACT CONCEPT: Local state with useState for drag state + uploaded files list.
 */
import { useState, useRef } from "react";
import { uploadDocument } from "../api";

export default function UploadPanel({ onToast }) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploaded, setUploaded] = useState([]);
  const inputRef = useRef();

  const handleFiles = async (files) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    for (const file of files) {
      try {
        const res = await uploadDocument(file);
        setUploaded((prev) => [...prev, { name: file.name, chunks: res.ingestion_result?.total_chunks_indexed }]);
        onToast(`✅ "${file.name}" indexed — ${res.ingestion_result?.total_chunks_indexed} chunks`, "success");
      } catch {
        onToast(`❌ Failed to upload "${file.name}"`, "error");
      }
    }
    setUploading(false);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    handleFiles(e.dataTransfer.files);
  };

  return (
    <section className="panel">
      <div className="panel-header">
        <h2 className="panel-title">📄 RAG Knowledge Base</h2>
        <p className="panel-sub">Upload PDFs for deeper document analysis</p>
      </div>

      <div
        className={`upload-zone ${dragging ? "drag-over" : ""}`}
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
      >
        <div className="upload-icon">{uploading ? "⏳" : "⬆️"}</div>
        <p className="upload-text">{uploading ? "Indexing into ChromaDB..." : "Drop PDF / TXT here or click"}</p>
        <p className="upload-sub">Earnings reports, 10-Ks, analyst research</p>
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.txt,.md"
          multiple
          style={{ display: "none" }}
          onChange={(e) => handleFiles(e.target.files)}
        />
      </div>

      {uploaded.length > 0 && (
        <div className="upload-status">
          {uploaded.map((f, i) => (
            <span key={i} className="upload-tag">
              📎 {f.name} {f.chunks ? `(${f.chunks} chunks)` : ""}
            </span>
          ))}
        </div>
      )}
    </section>
  );
}
