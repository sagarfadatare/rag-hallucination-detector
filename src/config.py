import os

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "15"))
MAX_TOTAL_CHUNKS = int(os.getenv("MAX_TOTAL_CHUNKS", "500"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "4"))