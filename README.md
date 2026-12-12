# Devatrix Week 2 — University Information Assistant (RAG)

## 1. Project Overview

This project implements a University Information Assistant using Retrieval-Augmented Generation (RAG) principles.

The assistant retrieves relevant information from three official MIT Registrar sources and provides evidence-based answers with source citations.

If the available documents do not contain sufficient information, the system refuses to answer instead of generating unsupported information.

## 2. Features

- Document cleaning and preprocessing.
- Text chunking with 100-word and 200-word sizes.
- CPU-only TF-IDF retrieval.
- Cosine similarity ranking.
- Retrieval of the top 3 relevant chunks.
- Evidence-based answer extraction.
- Source citations with source ID, title, and URL.
- Refusal when sufficient evidence is unavailable.
- Development and held-out evaluation.

## 3. Data Sources

The project uses three official MIT Registrar sources:

1. Registration Information  
   https://registrar.mit.edu/registration-academics/registration-information

2. Academic Calendar  
   https://registrar.mit.edu/calendar

3. Key Dates  
   https://registrar.mit.edu/calendar/current-key-dates

Source metadata, URLs, sections, and access dates are recorded in:

`data/source_manifest.csv`

The corpus contains short factual summaries rather than complete copied website content.

## 4. Technologies Used

- Python 3.10+
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity
- Regular Expressions

The retrieval system runs locally using CPU-based processing.

## 5. Project Structure

```text
devatrix-week-2/
│
├── data/
│   ├── corpus/
│   │   ├── registration.txt
│   │   ├── academic_calendar.txt
│   │   └── key_dates.txt
│   │
│   ├── questions/
│   │   ├── development_questions.csv
│   │   └── evaluation_questions.csv
│   │
│   └── source_manifest.csv
│
├── src/
│   ├── prepare_corpus.py
│   ├── retrieval.py
│   ├── answer.py
│   ├── evaluate.py
│   └── config.py
│
├── outputs/
│   ├── cleaned_documents.csv
│   ├── document_chunks.csv
│   ├── development_evaluation.csv
│   ├── evaluation_results.csv
│   └── comparison_report.md
│
├── requirements.txt
└── README.md
```

## 6. Installation

### Requirements

- Python 3.10 or newer
- Windows PowerShell

### Create Virtual Environment

```powershell
py -m venv venv
```

### Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

## 7. How to Run

### Step 1: Prepare the Corpus

```powershell
python -m src.prepare_corpus
```

This cleans the documents and generates 100-word and 200-word chunks.

### Step 2: Test Retrieval

```powershell
python -m src.retrieval
```

This compares retrieval results for both chunk sizes.

### Step 3: Run the Information Assistant

```powershell
python -m src.answer
```

Enter a question to receive an evidence-based answer with its source citation.

### Step 4: Run Final Evaluation

```powershell
python -m src.evaluate
```

This evaluates the assistant using the 10 held-out evaluation questions and saves results in:

`outputs/evaluation_results.csv`

## 8. Final Retrieval Configuration

The final evaluation uses the following frozen settings:

| Parameter                 | Value             |
| ------------------------- | ----------------- |
| Chunk Size                | 100 words         |
| Retrieval Method          | TF-IDF            |
| Similarity Measure        | Cosine Similarity |
| Top-K                     | 3                 |
| Similarity Threshold      | 0.15              |
| Keyword Overlap Threshold | 0.5               |

Settings were selected using development questions before the held-out evaluation.

## 9. Evaluation Results

The final held-out evaluation contained 10 questions.

| Metric                         | Result |
| ------------------------------ | -----: |
| Total Questions                |     10 |
| Support Prediction Accuracy    |    90% |
| Expected Source Found in Top 3 |   100% |
| Correct Predictions            |      9 |
| Incorrect Predictions          |      1 |

The system successfully refused unsupported questions.

One supported question about the January 2027 IAP start date was incorrectly refused because of limitations in keyword matching and answer extraction.

## 10. Limitations

- TF-IDF relies on word matching rather than semantic embeddings.
- Different wording can affect retrieval and answer extraction.
- The answer extraction process uses rule-based keyword matching.
- The assistant only answers questions supported by the available corpus.
- The system does not use a generative language model.

## 11. Conclusion

The project demonstrates a basic document retrieval and grounded question-answering system.

It includes document preprocessing, chunking, TF-IDF retrieval, cosine similarity, source citations, evidence-based answers, and unsupported-question refusal.

The final held-out evaluation achieved 90% support prediction accuracy and 100% expected-source retrieval in the Top 3 for supported questions.
