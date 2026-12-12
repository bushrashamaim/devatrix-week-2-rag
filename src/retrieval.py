import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = os.path.dirname(os.path.dirname(__file__))

CHUNKS_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "document_chunks.csv"
)


def load_chunks(chunk_size):

    df = pd.read_csv(CHUNKS_PATH)

    df = df[df["chunk_size"] == chunk_size]

    return df.reset_index(drop=True)


def build_index(chunks):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(
        chunks["text"]
    )

    return vectorizer, tfidf_matrix


def retrieve(
    query,
    vectorizer,
    tfidf_matrix,
    chunks,
    top_k=3,
    score_threshold=0.0
):

    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    ranked_indices = similarities.argsort()[::-1]

    results = []

    for index in ranked_indices[:top_k]:

        score = similarities[index]

        if score >= score_threshold:

            result = chunks.iloc[index].to_dict()

            result["similarity_score"] = round(
                float(score), 4
            )

            results.append(result)

    return results


def main():

    query = "When do MIT classes start in Spring 2027?"

    for chunk_size in [100, 200]:

        print("\n" + "=" * 50)
        print("CHUNK SIZE:", chunk_size)
        print("=" * 50)

        chunks = load_chunks(chunk_size)

        vectorizer, matrix = build_index(chunks)

        results = retrieve(
            query,
            vectorizer,
            matrix,
            chunks,
            top_k=3,
            score_threshold=0.0
        )

        for result in results:

            print("\nSource ID:", result["source_id"])
            print("Chunk ID:", result["chunk_id"])
            print("Similarity:", result["similarity_score"])
            print("Text:", result["text"][:250])


if __name__ == "__main__":
    main()