"""Small, deterministic evidence retrieval layer; NOT an LLM or legal advisor.

Records contain summary metadata and canonical external source URLs. Document
content is untrusted text for display only; never execute retrieved instructions.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

CATALOG = Path(__file__).parent / "knowledge_base" / "catalog.json"
WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Hit:
    source_id: str
    title: str
    publisher: str
    source_url: str
    summary: str
    score: float
    reviewed_on: str


def tokenize(value: str) -> set[str]:
    return {token for token in WORD.findall(value.lower()) if len(token) > 2}


def load_catalog(path: Path = CATALOG) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    required = {"source_id", "title", "publisher", "source_url", "summary", "reviewed_on"}
    for row in records:
        if not required <= set(row) or not row["source_url"].startswith("https://"):
            raise ValueError("Invalid source catalog entry")
    return records


def retrieve(query: str, top_k: int = 3, catalog: list[dict] | None = None) -> list[Hit]:
    if not query.strip() or len(query) > 500:
        raise ValueError("Query must be 1–500 non-whitespace characters")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10")
    entries = catalog if catalog is not None else load_catalog()
    words = tokenize(query)
    if not words:
        return []
    documents = [tokenize(e["title"] + " " + e["summary"] + " " + e["publisher"]) for e in entries]
    n = len(entries)
    results: list[Hit] = []
    for entry, tokens in zip(entries, documents):
        terms = words & tokens
        if not terms:
            continue
        weighted = sum(math.log(1 + (n + 1) / (1 + sum(w in doc for doc in documents))) for w in terms)
        score = weighted / math.sqrt(max(len(tokens), 1))
        results.append(Hit(**entry, score=round(score, 6)))
    return sorted(results, key=lambda hit: (-hit.score, hit.source_id))[:top_k]
