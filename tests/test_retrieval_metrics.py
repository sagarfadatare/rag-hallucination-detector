
from src.retrieval import SemanticRetriever


def precision_at_k(retrieved_ids, relevant_ids, k):
    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    relevant_count = sum(
        1 for item in retrieved if item in relevant_ids
    )

    return relevant_count / len(retrieved)


def recall_at_k(retrieved_ids, relevant_ids, k):
    if not relevant_ids:
        return 0.0

    retrieved = retrieved_ids[:k]

    relevant_count = sum(
        1 for item in retrieved if item in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank

    return 0.0


def test_retrieval_metrics():

    retriever = SemanticRetriever()

    chunks = [
        {
            "id": "C1",
            "source": "sample.txt",
            "text": "Python is used for machine learning, artificial intelligence and data science."
        },
        {
            "id": "C2",
            "source": "sample.txt",
            "text": "Paris is the capital of France and is famous for the Eiffel Tower."
        },
        {
            "id": "C3",
            "source": "sample.txt",
            "text": "SQL is a language for querying and managing relational databases."
        },
        {
            "id": "C4",
            "source": "sample.txt",
            "text": "Neural networks are computational models inspired by biological neurons."
        },
        {
            "id": "C5",
            "source": "sample.txt",
            "text": "The water cycle consists of evaporation, condensation and precipitation."
        },
    ]

    test_cases = [
        {
            "question": "What is Python used for?",
            "relevant": {"C1"},
        },
        {
            "question": "How do relational databases work?",
            "relevant": {"C3"},
        },
        {
            "question": "Explain neural networks.",
            "relevant": {"C4"},
        },
        {
            "question": "Describe the water cycle.",
            "relevant": {"C5"},
        },
        {
            "question": "Where is the Eiffel Tower located?",
            "relevant": {"C2"},
        },
    ]

    k = 3

    precision_scores = []
    recall_scores = []
    mrr_scores = []

    for case in test_cases:

        results = retriever.retrieve(
            case["question"],
            chunks,
            top_k=k
        )

        retrieved_ids = [
            item["id"] for item in results
        ]

        relevant_ids = case["relevant"]

        precision = precision_at_k(
            retrieved_ids, relevant_ids, k
        )

        recall = recall_at_k(
            retrieved_ids, relevant_ids, k
        )

        mrr = reciprocal_rank(
            retrieved_ids, relevant_ids
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        mrr_scores.append(mrr)

        print("\nQuestion:", case["question"])
        print("Relevant:", relevant_ids)
        print("Retrieved:", retrieved_ids)
        print(f"Precision@{k}: {precision:.2%}")
        print(f"Recall@{k}: {recall:.2%}")
        print(f"Reciprocal Rank: {mrr:.3f}")

    print("\n========== FINAL RETRIEVAL METRICS ==========")

    print(
        f"Mean Precision@{k}: "
        f"{sum(precision_scores) / len(precision_scores):.2%}"
    )

    print(
        f"Mean Recall@{k}: "
        f"{sum(recall_scores) / len(recall_scores):.2%}"
    )

    print(
        f"Mean Reciprocal Rank: "
        f"{sum(mrr_scores) / len(mrr_scores):.3f}"
    )
