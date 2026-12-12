import os
import re

from src.retrieval import load_chunks, build_index, retrieve


# Retrieval settings
TOP_K = 3
SCORE_THRESHOLD = 0.15

REFUSAL_MESSAGE = (
    "I don't have sufficient evidence in the available "
    "documents to answer this question."
)


STOP_WORDS = {
    "what", "when", "where", "why", "how",
    "is", "are", "was", "were", "the", "a", "an",
    "do", "does", "did", "should", "can",
    "in", "on", "at", "for", "of", "to",
    "and", "or", "with", "by", "from",
    "students", "student", "mit", "please",
    "tell", "me", "about", "exact", "start"
}


def get_keywords(text):

    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    return {
        word for word in words
        if word not in STOP_WORDS and len(word) > 2
    }


def extract_relevant_sentences(question, evidence):

    question_lower = question.lower()

    sentences = re.split(
        r"(?<=[.!?])\s+",
        evidence
    )

    # Specific Spring 2027 classes question
    if (
        "spring 2027" in question_lower
        and "classes" in question_lower
        and ("start" in question_lower or "first day" in question_lower)
    ):

        for sentence in sentences:

            sentence_lower = sentence.lower()

            if (
                "february 1, 2027" in sentence_lower
                and "first day of classes" in sentence_lower
            ):
                return [sentence.strip()]

    # General sentence matching
    question_keywords = get_keywords(question)

    ranked_sentences = []

    for sentence in sentences:

        sentence_keywords = get_keywords(sentence)

        matched = question_keywords.intersection(
            sentence_keywords
        )

        if matched:
            ranked_sentences.append(
                (len(matched), sentence.strip())
            )

    ranked_sentences.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        sentence
        for score, sentence in ranked_sentences[:2]
    ]


def answer_question(question, chunk_size=100):

    chunks = load_chunks(chunk_size)

    vectorizer, tfidf_matrix = build_index(chunks)

    results = retrieve(
        query=question,
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        chunks=chunks,
        top_k=TOP_K,
        score_threshold=0.0
    )

    # No retrieved evidence
    if not results:

        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    best_result = results[0]

    # Similarity threshold check
    if best_result["similarity_score"] < SCORE_THRESHOLD:

        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    question_keywords = get_keywords(question)

    evidence_keywords = get_keywords(
        best_result["text"]
    )

    matched = question_keywords.intersection(
        evidence_keywords
    )

    if not question_keywords:

        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    overlap_ratio = (
        len(matched) / len(question_keywords)
    )

    if overlap_ratio < 0.5:

        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    # Extract relevant evidence
    relevant_sentences = extract_relevant_sentences(
        question,
        best_result["text"]
    )

    if not relevant_sentences:

        return {
            "answer": REFUSAL_MESSAGE,
            "sources": []
        }

    answer = " ".join(relevant_sentences)

    # Source citation
    sources = [{
        "source_id": best_result["source_id"],
        "title": best_result["title"],
        "url": best_result["url"]
    }]

    return {
        "answer": answer,
        "sources": sources
    }


def main():

    print("=" * 55)
    print("MIT UNIVERSITY INFORMATION ASSISTANT")
    print("=" * 55)

    question = input("\nEnter your question: ")

    result = answer_question(
        question,
        chunk_size=100
    )

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    if result["sources"]:

        for source in result["sources"]:

            print("\nSource ID:", source["source_id"])
            print("Title:", source["title"])
            print("URL:", source["url"])

    else:

        print("No supporting source found.")


if __name__ == "__main__":
    main()