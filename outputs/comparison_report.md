# Week 2: Document Search and Grounded Answers (RAG)

## 1. Project Overview

The purpose of this project is to build an MIT University Information Assistant using Retrieval-Augmented Generation (RAG) principles.

The system retrieves relevant information from three official MIT Registrar sources and provides evidence-based answers with source citations.

## 2. Data Sources

Three sources were used:

- MIT Registration Information
- MIT Academic Calendar
- MIT Key Dates

Source URLs and metadata are recorded in `data/source_manifest.csv`.

## 3. Chunk Size Comparison

Two chunk sizes were tested:

| Chunk Size | Total Chunks | Expected Source Found in Top 3 |
| ---------- | -----------: | -----------------------------: |
| 100 words  |            4 |                            90% |
| 200 words  |            3 |                            90% |

Both chunk sizes achieved the same expected-source retrieval rate on the development questions.

The 100-word chunk size was selected for the final evaluation.

## 4. Retrieval Configuration

The final configuration was:

- Chunk size: 100 words
- Retrieval method: TF-IDF
- Similarity measure: Cosine Similarity
- Top-K: 3
- Minimum similarity threshold: 0.15
- Keyword overlap threshold: 0.5

These settings were frozen before the held-out evaluation.

## 5. Held-Out Evaluation Results

A separate set of 10 evaluation questions was used.

| Metric                         | Result |
| ------------------------------ | -----: |
| Total Questions                |     10 |
| Support Prediction Accuracy    |    90% |
| Expected Source Found in Top 3 |   100% |
| Correct Predictions            |      9 |
| Incorrect Predictions          |      1 |

The system correctly answered supported questions and refused unsupported questions, with one incorrect refusal.

## 6. Failure Analysis

Question EVAL06:

"When does the MIT IAP session begin in January 2027?"

The retrieval system found the correct MIT_DATES source, but the answer system refused to answer.

The expected answer was January 4, 2027.

This indicates a limitation in the keyword matching and answer extraction process.

## 7. Limitations

- The system uses TF-IDF rather than semantic embeddings.
- Keyword matching may fail when questions use different wording.
- The answer extraction process is rule-based.
- The system only contains information from three MIT Registrar sources.
- Information outside the available documents cannot be answered reliably.

## 8. Conclusion

The project successfully demonstrates document cleaning, chunking, TF-IDF retrieval, source citation, and evidence-based answer generation.

The final held-out evaluation achieved 90% support prediction accuracy and 100% expected-source retrieval in the Top 3 for supported questions.

The system also demonstrates the ability to refuse questions when sufficient evidence is unavailable.
