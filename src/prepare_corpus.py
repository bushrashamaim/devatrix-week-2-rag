import os
import re
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
CORPUS_DIR = os.path.join(BASE_DIR, "data", "corpus")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MANIFEST_PATH = os.path.join(
    BASE_DIR, "data", "source_manifest.csv"
)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-z0-9\s.,!?'-]", "", text)
    return text.strip()


def load_documents():

    manifest = pd.read_csv(MANIFEST_PATH)

    documents = []

    source_mapping = {
        "registration.txt": "MIT_REG",
        "academic_calendar.txt": "MIT_CAL",
        "key_dates.txt": "MIT_DATES"
    }

    for filename, source_id in source_mapping.items():

        file_path = os.path.join(CORPUS_DIR, filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        source_info = manifest[
            manifest["source_id"] == source_id
        ]

        if source_info.empty:
            raise ValueError(f"Missing source: {source_id}")

        source_info = source_info.iloc[0]

        documents.append({
            "source_id": source_id,
            "filename": filename,
            "title": source_info["title"],
            "url": source_info["url"],
            "section": source_info["section"],
            "text": clean_text(text)
        })

    return documents


def create_chunks(documents, chunk_size):

    chunks = []

    for document in documents:

        words = document["text"].split()

        for start in range(0, len(words), chunk_size):

            chunk_words = words[start:start + chunk_size]

            chunks.append({
                "chunk_id": f'{document["source_id"]}_{chunk_size}_{start // chunk_size + 1}',
                "source_id": document["source_id"],
                "title": document["title"],
                "url": document["url"],
                "section": document["section"],
                "chunk_size": chunk_size,
                "word_count": len(chunk_words),
                "text": " ".join(chunk_words)
            })

    return chunks


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    documents = load_documents()

    print("\nDOCUMENTS LOADED:", len(documents))

    all_chunks = []

    for size in [100, 200]:

        chunks = create_chunks(documents, size)

        all_chunks.extend(chunks)

        print(f"\nChunk size: {size} words")
        print("Total chunks:", len(chunks))

    df = pd.DataFrame(all_chunks)

    output_path = os.path.join(
        OUTPUT_DIR,
        "document_chunks.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nChunking completed successfully!")
    print("Total chunks:", len(df))
    print("Saved:", output_path)


if __name__ == "__main__":
    main()