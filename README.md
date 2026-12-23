# 🔎 RAG Hallucination Detector

### Evidence-Based Evaluation for Retrieval-Augmented Generation (RAG) Systems

An intelligent RAG evaluation application that retrieves relevant information from uploaded documents, generates evidence-grounded answers using LLMs, and evaluates individual factual claims to identify potential hallucinations.

The application combines **multilingual semantic search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and LLM-based claim verification** to improve evidence retrieval and answer reliability.

---

## 🚀 Key Features

- **Document Upload:** Upload multiple PDF and TXT documents.
- **Document Processing:** Extract document text and split it into manageable overlapping chunks.
- **Semantic Search:** Retrieve contextually relevant passages using multilingual embeddings.
- **Hybrid Retrieval:** Combine dense semantic retrieval and sparse BM25 keyword retrieval.
- **Reciprocal Rank Fusion:** Combine retrieval rankings using RRF.
- **Multi-Provider LLM Integration:** Generate and evaluate answers using supported LLM providers.
- **Evidence-Grounded Generation:** Instruct the LLM to answer using retrieved document evidence only.
- **Claim Extraction:** Extract individual factual claims from generated answers.
- **Claim Verification:** Classify claims as supported, contradicted, or insufficiently supported.
- **Evaluation Metrics:** Calculate claim support ratio and display evaluation results.
- **Evidence Traceability:** Display retrieved passages and their evidence IDs.
- **Interactive Interface:** User-friendly Gradio application.

---

## 🏗️ System Architecture

```text
              User
                |
                v
       Upload PDF / TXT Files
                |
                v
        Document Ingestion
                |
                v
          Text Extraction
                |
                v
          Text Chunking
                |
                v
         Hybrid Retrieval
          /           \
         v             v
   Dense Search     BM25 Search
   (FastEmbed)      (Keyword)
         \             /
          v           v
       Reciprocal Rank Fusion
                |
                v
       Relevant Evidence Chunks
                |
                v
        LLM Answer Generation
                |
                v
          Claim Extraction
                |
                v
         Claim Verification
                |
                v
       Evidence-Based Evaluation
                |
                v
          Gradio Interface
```

---

## 🧰 Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Gradio |
| Embeddings | FastEmbed |
| Embedding Model | Multilingual MiniLM L12 |
| Sparse Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion (RRF) |
| Numerical Computing | NumPy |
| Document Processing | PyPDF |
| LLM Integration | OpenAI-compatible API providers |
| Testing | Pytest |
| Model Hosting | Hugging Face |

---

## 📁 Project Structure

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
│   ├── pipeline.py
│   ├── providers.py
│   └── evaluation.py
│
└── tests/
    ├── __init__.py
    ├── test_retrieval_quality.py
    └── test_retrieval_metrics.py
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/rag-hallucination-detector.git
cd rag-hallucination-detector
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

Add the API credentials and provider settings required by your configured LLM providers.

**Important:** Never upload API keys, passwords, or private credentials to GitHub.

### 5. Run the application

```bash
python app.py
```

Open the application:

```text
http://127.0.0.1:7860
```

---

## 🔍 How It Works

### 1. Document Ingestion

Users upload PDF or TXT documents. The ingestion module extracts readable text and divides it into overlapping chunks.

### 2. Hybrid Retrieval

The retrieval engine combines two retrieval approaches:

**Dense Retrieval**
- Uses multilingual embeddings.
- Finds semantically related passages.
- Helps retrieve relevant content even when the question uses different wording.

**Sparse Retrieval**
- Uses BM25 keyword matching.
- Identifies passages containing relevant terms.
- Helps capture exact terminology and keyword matches.

### 3. Reciprocal Rank Fusion

RRF combines the rankings produced by dense and sparse retrieval.

The fusion score is calculated as:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) = retrieved document chunk.
- \(R\) = retrieval rankings.
- \(k\) = RRF constant.
- \(rank_r(d)\) = rank of the chunk in a retrieval method.

### 4. Answer Generation

The selected LLM generates an answer using the retrieved evidence.

The system prompt instructs the model to avoid unsupported information and cite supporting evidence IDs.

### 5. Claim-Level Verification

The evaluation module:

1. Extracts factual claims from the generated answer.
2. Compares each claim against retrieved evidence.
3. Assigns one of three verdicts.

| Verdict | Meaning |
|---|---|
| SUPPORTED | Evidence directly supports the claim. |
| CONTRADICTED | Evidence directly conflicts with the claim. |
| INSUFFICIENT_EVIDENCE | Evidence does not establish or refute the claim. |

### 6. Evaluation Results

The application calculates the claim support ratio:

\[
Faithfulness=\frac{Supported\ Claims}{Total\ Evaluated\ Claims}
\]

This is a claim-level support ratio, not a calibrated probability that the entire answer is true.

---

## 📊 Retrieval Evaluation

The project includes retrieval tests using manually labelled relevant document chunks.

Implemented evaluation metrics:

| Metric | Purpose |
|---|---|
| Precision@K | Measures the proportion of retrieved chunks that are relevant. |
| Recall@K | Measures how many relevant chunks are retrieved. |
| Mean Reciprocal Rank | Measures the ranking position of the first relevant result. |

### Run Retrieval Tests

```bash
python -m pytest tests/test_retrieval_quality.py -v -s
```

```bash
python -m pytest tests/test_retrieval_metrics.py -v -s
```

The initial five-question benchmark achieved:

| Metric | Result |
|---|---:|
| Recall@3 | 100% |
| Precision@3 | 33.33% |
| MRR | 1.000 |

These results apply to the small manually labelled test dataset and should not be interpreted as production-level performance.

---

## 🖥️ Application Workflow

1. Launch the Gradio application.
2. Upload one or more PDF or TXT documents.
3. Enter a question based on the uploaded documents.
4. Select an answer-generation LLM provider.
5. Select an evaluation LLM provider.
6. Configure retrieval settings if required.
7. Click **Generate and Evaluate**.
8. Review the generated answer.
9. Inspect claim-level verification results.
10. Examine retrieved evidence and raw evaluator JSON.

---

## 🔐 Security and Privacy

- Keep API credentials in environment variables.
- Never commit `.env` files or private API keys.
- Treat uploaded document content as untrusted input.
- Do not upload confidential documents to publicly accessible application deployments.
- The application provides evidence-based evaluation, not a guarantee of factual correctness.

---

## 🛠️ Future Improvements

Potential development directions:

- Cross-encoder reranking.
- Improved multilingual text processing.
- Advanced document parsing for tables and images.
- Retrieval benchmarking on larger datasets.
- Citation accuracy validation.
- More robust hallucination detection.
- Evaluation dashboards and analytics.
- Production deployment and monitoring.

---

## 🎯 Project Objective

The goal of this project is to build a practical evaluation framework for Retrieval-Augmented Generation systems by combining relevant document retrieval, evidence-grounded generation, and claim-level factuality verification.

It aims to make RAG outputs more transparent, traceable, and easier to evaluate.

---

## 👨‍💻 Author

**Your Name**

GitHub: https://github.com/YOUR_USERNAME

LinkedIn: [Add your LinkedIn profile]

---

⭐ If you find this project useful, consider starring the repository!

**Built with Python, RAG, Hybrid Search, and Generative AI.**