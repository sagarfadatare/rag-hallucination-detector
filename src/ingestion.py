from pathlib import Path
from pypdf import PdfReader
from src.config import MAX_FILE_MB, MAX_TOTAL_CHUNKS

def read_file(path: str) -> str:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(path)
    if file_path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"{file_path.name} exceeds the {MAX_FILE_MB} MB limit.")
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {page_num}]\n{text}")
        return "\n\n".join(pages)
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix}")

def chunk_text(text: str, source: str, chunk_size=700, overlap=100):
    text = " ".join(text.split())
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append({
                "id": f"{Path(source).name}-chunk-{len(chunks)+1}",
                "source": Path(source).name,
                "text": piece,
            })
        if end == len(text):
            break
        start = end - overlap
    return chunks

def load_documents(paths, chunk_size=700, overlap=100):
    all_chunks = []
    for path in paths:
        text = read_file(path)
        all_chunks.extend(chunk_text(text, path, chunk_size, overlap))
        if len(all_chunks) > MAX_TOTAL_CHUNKS:
            raise ValueError(
                f"Document set exceeds {MAX_TOTAL_CHUNKS} chunks. "
                "Upload fewer or shorter documents."
            )
    return all_chunks
