from src.ingestion import chunk_text

def test_chunk_text_returns_chunks():
    text = "A" * 1500
    chunks = chunk_text(text, "sample.txt", chunk_size=500, overlap=50)
    assert len(chunks) > 1
    assert all(item["text"] for item in chunks)
    assert chunks[0]["source"] == "sample.txt"

def test_empty_text():
    assert chunk_text("   ", "empty.txt") == []
