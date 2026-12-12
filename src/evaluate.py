import os
import pandas as pd

from src.retrieval import load_chunks, build_index, retrieve
from src.answer import answer_question


BASE_DIR = os.path.dirname(os.path.dirname(__file__))

QUESTIONS_PATH = os.path.join(
    BASE_DIR,
    "data",
    "questions",
    "evaluation_questions.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Frozen settings: do not change during final evaluation
CHUNK_SIZE = 100
TOP_K = 3


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    questions = pd.read_csv(QUESTIONS_PATH)

    chunks = load_chunks(CHUNK_SIZE)

    vectorizer, tfidf_matrix = build_index(chunks)

    results = []

    print("\n" + "=" * 60)
    print("FINAL HELD-OUT EVALUATION")
    print("=" * 60)

    for _, row in questions.iterrows():

        question_id = row["question_id"]
        question = row["question"]
        expected_source = row["expected_source_id"]
        expected_supported = str(
            row["expected_supported"]
        ).strip().lower()

        # Retrieve top 3 sources
        retrieved = retrieve(
            query=question,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            chunks=chunks,
            top_k=TOP_K,
            score_threshold=0.0
        )

        top_sources = [
            item["source_id"] for item in retrieved
        ]

        best_score = (
            retrieved[0]["similarity_score"]
            if retrieved else 0.0
        )

        expected_source_found = (
            expected_source in top_sources
            if pd.notna(expected_source) and expected_source
            else False
        )

        # Test actual answer system
        answer_result = answer_question(
            question,
            chunk_size=CHUNK_SIZE
        )

        predicted_supported = (
            "yes" if answer_result["sources"] else "no"
        )

        predicted_source = (
            answer_result["sources"][0]["source_id"]
            if answer_result["sources"]
            else ""
        )

        support_correct = (
            predicted_supported == expected_supported
        )

        results.append({
            "question_id": question_id,
            "question": question,
            "chunk_size": CHUNK_SIZE,
            "expected_source_id": expected_source,
            "expected_supported": expected_supported,
            "retrieved_sources": ";".join(top_sources),
            "expected_source_in_top3": expected_source_found,
            "best_similarity_score": best_score,
            "predicted_supported": predicted_supported,
            "predicted_source_id": predicted_source,
            "support_prediction_correct": support_correct,
            "answer": answer_result["answer"]
        })

        print("\nQuestion ID:", question_id)
        print("Question:", question)
        print("Expected Source:", expected_source)
        print("Retrieved Sources:", top_sources)
        print("Best Similarity:", round(best_score, 4))
        print("Expected Source in Top 3:", expected_source_found)
        print("Expected Supported:", expected_supported)
        print("Predicted Supported:", predicted_supported)
        print("Predicted Source:", predicted_source)
        print("Prediction Correct:", support_correct)
        print("Answer:", answer_result["answer"])

    # Save results
    output_df = pd.DataFrame(results)

    output_path = os.path.join(
        OUTPUT_DIR,
        "evaluation_results.csv"
    )

    output_df.to_csv(output_path, index=False)

    # Calculate metrics
    total_questions = len(output_df)

    support_accuracy = (
        output_df["support_prediction_correct"].mean() * 100
    )

    supported_questions = output_df[
        output_df["expected_supported"] == "yes"
    ]

    source_recall = (
        supported_questions["expected_source_in_top3"].mean() * 100
        if len(supported_questions) > 0
        else 0
    )

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    print("Total Questions:", total_questions)

    print(
        "Support Prediction Accuracy:",
        f"{support_accuracy:.2f}%"
    )

    print(
        "Expected Source Found in Top 3:",
        f"{source_recall:.2f}%"
    )

    print("\nResults saved to:")
    print(output_path)


if __name__ == "__main__":
    main()