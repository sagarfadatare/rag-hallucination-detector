
from src.retrieval import SemanticRetriever

def test_retrieval_quality():
    retriever = SemanticRetriever()

    chunks = [
        {
            "id": "C1",
            "source": "sample.txt",
            "text": "Python is a programming language used for AI, machine learning and data science."
        },
        {
            "id": "C2",
            "source": "sample.txt",
            "text": "The capital of France is Paris. Paris is known for the Eiffel Tower."
        },
        {
            "id": "C3",
            "source": "sample.txt",
            "text": "SQL is used to query, manage and retrieve information from relational databases."
        },
        {
            "id": "C4",
            "source": "sample.txt",
            "text": "Neural networks are machine learning models inspired by interconnected neurons."
        },
        {
            "id": "C5",
            "source": "sample.txt",
            "text": "The water cycle includes evaporation, condensation and precipitation."
        }
    ]

    test_cases = [
        ("What is Python used for?", "C1"),
        ("How do relational databases retrieve data?", "C3"),
        ("What are neural networks?", "C4"),
        ("Explain the water cycle.", "C5"),
        ("Which city is the Eiffel Tower located in?", "C2"),
    ]

    passed = 0

    for question, expected_id in test_cases:
        results = retriever.retrieve(question, chunks, top_k=3)

        retrieved_ids = [item["id"] for item in results]
        success = expected_id in retrieved_ids

        if success:
            passed += 1

        print(f"\nQuestion: {question}")
        print(f"Expected: {expected_id}")
        print(f"Retrieved: {retrieved_ids}")
        print(f"Result: {'PASS' if success else 'FAIL'}")

    print(f"\nRetrieval Recall@3: {passed}/{len(test_cases)}")

    assert passed == len(test_cases), "Some relevant chunks were not retrieved."
