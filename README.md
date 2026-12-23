# 🔍 RAG Hallucination Detector

An AI-powered application that detects hallucinations in Retrieval-Augmented Generation (RAG) systems by verifying generated answers against retrieved document evidence.

The application allows users to upload documents, ask questions, generate evidence-based answers, and evaluate whether individual claims are supported by the source documents.

## 🚀 Key Features

- 📄 **Multi-Document Support:** Upload PDF and TXT documents.
- 🔎 **Hybrid Retrieval:** Combines semantic search and BM25 keyword-based retrieval.
- 🌍 **Multilingual Embeddings:** Supports multilingual document retrieval using FastEmbed.
- 🤖 **LLM Integration:** Generate answers using supported LLM providers.
- 🧠 **Claim Extraction:** Breaks generated answers into individual factual claims.
- ✅ **Hallucination Detection:** Evaluates claims against retrieved evidence.
- 📊 **Faithfulness Evaluation:** Calculates the proportion of supported claims.
- 📚 **Evidence Tracking:** Displays supporting evidence and source references.
- ⚙️ **Configurable Retrieval:** Adjust chunk size, overlap, and top-k retrieval.
- 🖥️ **Interactive Interface:** Built with Gradio.

## 🏗️ Project Architecture

```text
rag-hallucination-detector/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── retrieval.py
│   ├── providers.py
│   ├── evaluation.py
│   └── pipeline.py
│
└── tests/
    ├── test_retrieval_quality.py
    └── test_retrieval_metrics.py
```

## 🔄 How It Works

1. **Document Upload:** Users upload PDF or TXT documents.
2. **Text Extraction:** Extracts text from uploaded documents.
3. **Chunking:** Splits document text into smaller overlapping chunks.
4. **Embedding Generation:** Converts chunks into vector representations using FastEmbed.
5. **Hybrid Retrieval:** Uses semantic similarity and BM25 keyword search to retrieve relevant evidence.
6. **Answer Generation:** An LLM generates an answer using the retrieved evidence.
7. **Claim Extraction:** Extracts individual factual claims from the generated answer.
8. **Claim Verification:** An evaluation LLM compares claims against the retrieved evidence.
9. **Hallucination Detection:** Classifies claims as supported, contradicted, or insufficiently evidenced.
10. **Results:** Displays the evaluation summary, claims, confidence values, and evidence.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Frontend | Gradio |
| Document Processing | PyPDF |
| Embeddings | FastEmbed |
| Vector Operations | NumPy |
| Semantic Retrieval | Embedding Similarity |
| Keyword Retrieval | BM25 |
| LLM Integration | Configured LLM Providers |
| Evaluation | Claim Extraction and Evidence Verification |
| Testing | Pytest |
| Environment Management | Python-dotenv |
| Deployment Target | Hugging Face Spaces |

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-hallucination-detector.git
cd rag-hallucination-detector
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory.

```env
# LLM Provider API Keys
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key
NVIDIA_API_KEY=your_nvidia_api_key

# Embedding Configuration
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

# Application Configuration
MAX_FILE_MB=15
MAX_TOTAL_CHUNKS=500
DEFAULT_TOP_K=4
```

**API Key Resources:**

- Google Gemini: https://aistudio.google.com/app/apikey
- OpenAI: https://platform.openai.com/api-keys
- NVIDIA: https://build.nvidia.com/

> Configure only the providers supported and enabled by your `src/providers.py` implementation. Ensure the environment variable names match the names expected by your code.

### 5. Environment Variable Reference

| Variable | Description | Default |
|---|---|---|
| `EMBEDDING_MODEL` | Embedding model used for retrieval | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `MAX_FILE_MB` | Maximum individual file size in MB | `15` |
| `MAX_TOTAL_CHUNKS` | Maximum number of document chunks | `500` |
| `DEFAULT_TOP_K` | Default number of retrieved chunks | `4` |

### 6. Run the Application

```bash
python app.py
```

Open the local Gradio URL displayed in your terminal.

## 🔎 Hybrid Retrieval System

The project combines two retrieval techniques:

### 1. Semantic Search

- Uses FastEmbed to generate document and query embeddings.
- Calculates cosine similarity between query and document vectors.
- Helps retrieve contextually relevant information.

### 2. BM25 Keyword Search

- Uses BM25Okapi from the `rank-bm25` library.
- Finds relevant documents based on keyword matching.
- Helps retrieve exact terms and technical expressions.

### 3. Reciprocal Rank Fusion (RRF)

Combines the rankings from semantic search and BM25.

The RRF formula is:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- `d` = document chunk.
- `R` = retrieval methods.
- `k` = ranking constant.
- `rank` = position of a chunk in a retrieval result.

This approach combines semantic relevance with keyword matching.

## 🧪 Hallucination Evaluation

The evaluation component verifies individual claims using retrieved evidence.

### Claim Classification

| Verdict | Meaning |
|---|---|
| SUPPORTED | Evidence supports the claim. |
| CONTRADICTED | Evidence conflicts with the claim. |
| INSUFFICIENT_EVIDENCE | Available evidence cannot verify the claim. |

### Faithfulness Score

The application calculates faithfulness using:

\[
Faithfulness=\frac{Supported\ Claims}{Total\ Evaluated\ Claims}
\]

The score represents the proportion of evaluated claims classified as supported. It is not a guarantee that the answer is factually correct.

## 📊 Retrieval Evaluation

The project includes retrieval evaluation tests using:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)

These metrics help measure whether relevant document chunks appear in the retrieved results.

Run the retrieval quality tests:

```bash
pytest tests/test_retrieval_quality.py -v
```

Run retrieval metric tests:

```bash
pytest tests/test_retrieval_metrics.py -v
```

Run all tests:

```bash
pytest -v
```

## 🔐 Security and Best Practices

- Never expose API keys in source code.
- Never commit `.env` files to GitHub.
- Keep API credentials in environment variables.
- Use Hugging Face Secrets when deploying.
- Treat uploaded document content as untrusted input.
- Restrict document upload size and total chunk count.
- Avoid placing sensitive documents in public deployments.

Add the following to `.gitignore`:

```gitignore
# Environment
.env
.env.*
!.env.example

# Python
__pycache__/
*.py[cod]
.venv/

# Testing
.pytest_cache/

# Model cache
fastembed_cache/

# IDE
.vscode/
.idea/
```

## ☁️ Deployment

The application is designed for deployment on Hugging Face Spaces.

General deployment steps:

1. Create a Hugging Face account.
2. Create a new Space.
3. Select Gradio as the SDK.
4. Upload the project files.
5. Configure the required API keys under Space Settings → Secrets.
6. Configure the required dependencies.
7. Launch the application.

**Important:** Do not upload your `.env` file to the Space repository. Configure credentials using Hugging Face Secrets.

## 🔮 Future Improvements

- Cross-encoder reranking.
- Advanced hallucination detection.
- More detailed retrieval evaluation.
- Improved multilingual text processing.
- Support for additional document formats.
- More LLM provider integrations.
- Automated evaluation benchmarks.
- Detailed evaluation reports and visualizations.

## 🎯 Project Objective

The main objective of this project is to improve the reliability and transparency of RAG-based AI applications by identifying unsupported, contradicted, and unverifiable claims.

It provides a practical approach to evaluating whether LLM-generated answers are grounded in retrieved document evidence.

## 👨‍💻 Author

**Your Name**

GitHub: [YOUR_USERNAME](https://github.com/YOUR_USERNAME)

---

⭐ If you find this project useful, consider giving it a star!

**Built with Python, RAG, Hybrid Retrieval, FastEmbed, BM25, LLMs, and Gradio.**
