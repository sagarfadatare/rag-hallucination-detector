
import re
import numpy as np

from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from src.config import EMBEDDING_MODEL


class SemanticRetriever:
    """
    Hybrid retrieval using:
    1. Dense semantic search (FastEmbed)
    2. Sparse keyword search (BM25)
    3. Reciprocal Rank Fusion (RRF)
    """

    def __init__(self, model_name=EMBEDDING_MODEL, rrf_k=60):
        self.model = TextEmbedding(model_name=model_name)
        self.rrf_k = rrf_k

    @staticmethod
    def tokenize(text):
        """
        Unicode-aware tokenizer.
        Preserves English and Russian words and separates
        Chinese characters for keyword matching.
        """
        return re.findall(
            r"[\u4e00-\u9fff]|[^\W_]+",
            text.lower(),
            flags=re.UNICODE
        )

    def dense_search(self, question, chunks):
        corpus = [item["text"] for item in chunks]

        vectors = np.asarray(
            list(self.model.embed(corpus)),
            dtype=np.float32
        )

        query_vector = np.asarray(
            list(self.model.embed([question]))[0],
            dtype=np.float32
        )

        denom = (
            np.linalg.norm(vectors, axis=1)
            * np.linalg.norm(query_vector)
        )

        scores = np.divide(
            vectors @ query_vector,
            denom,
            out=np.zeros(len(vectors), dtype=np.float32),
            where=denom != 0,
        )

        return np.argsort(scores)[::-1].tolist()

    def sparse_search(self, question, chunks):
        tokenized_corpus = [
            self.tokenize(item["text"])
            for item in chunks
        ]

        query_tokens = self.tokenize(question)

        if not query_tokens or not any(tokenized_corpus):
            return list(range(len(chunks)))

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)

        return np.argsort(scores)[::-1].tolist()

    def reciprocal_rank_fusion(self, dense_rank, sparse_rank):
        fused_scores = {}

        for ranking in (dense_rank, sparse_rank):
            for rank, index in enumerate(ranking, start=1):
                fused_scores[index] = (
                    fused_scores.get(index, 0.0)
                    + 1.0 / (self.rrf_k + rank)
                )

        return sorted(
            fused_scores,
            key=lambda index: fused_scores[index],
            reverse=True
        ), fused_scores

    def retrieve(self, question, chunks, top_k=4):
        if not chunks:
            return []

        dense_rank = self.dense_search(question, chunks)
        sparse_rank = self.sparse_search(question, chunks)

        final_rank, fused_scores = self.reciprocal_rank_fusion(
            dense_rank,
            sparse_rank
        )

        results = []

        for index in final_rank[:int(top_k)]:
            item = dict(chunks[index])
            item["score"] = float(fused_scores[index])
            item["dense_rank"] = dense_rank.index(index) + 1
            item["sparse_rank"] = sparse_rank.index(index) + 1
            results.append(item)

        return results
