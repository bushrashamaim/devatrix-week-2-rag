from dataclasses import dataclass

@dataclass
class RetrievalConfig:
    chunk_sizes: tuple[int, ...] = (100, 200)
    top_k: int = 3
    score_threshold: float = 0.0  # Tune using development data only.
