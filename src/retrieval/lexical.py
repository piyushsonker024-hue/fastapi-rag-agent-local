import logging
import math
import re
import threading

from src.vector_store import count as vector_count
from src.vector_store import get_all

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


class BM25Index:
    """A small, dependency-free Okapi BM25 index over the chunks in the vector store.

    Kept as plain Python (no numpy/rank_bm25) since the corpus size this project
    targets (a documentation site, a few hundred to a couple thousand chunks)
    is trivial to score in-process on a laptop.
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, documents: list[dict]):
        self._documents = documents
        doc_tokens = [_tokenize(d["content"]) for d in documents]
        self._doc_lengths = [len(tokens) for tokens in doc_tokens]
        self._avgdl = (sum(self._doc_lengths) / len(self._doc_lengths)) if doc_tokens else 0.0

        self._term_freqs: list[dict[str, int]] = []
        doc_freq: dict[str, int] = {}
        for tokens in doc_tokens:
            freq: dict[str, int] = {}
            for token in tokens:
                freq[token] = freq.get(token, 0) + 1
            self._term_freqs.append(freq)
            for token in freq:
                doc_freq[token] = doc_freq.get(token, 0) + 1

        n = len(documents)
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int) -> list[dict]:
        if not self._documents:
            return []
        query_terms = _tokenize(query)
        if not query_terms:
            return []

        scores = [0.0] * len(self._documents)
        for i, freq in enumerate(self._term_freqs):
            doc_len = self._doc_lengths[i] or 1
            score = 0.0
            for term in query_terms:
                tf = freq.get(term)
                if not tf:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.K1 * (1 - self.B + self.B * doc_len / (self._avgdl or 1))
                score += idf * (tf * (self.K1 + 1)) / denom
            scores[i] = score

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked[:top_k]:
            if scores[i] <= 0:
                continue
            document = self._documents[i]
            results.append(
                {
                    "id": document["id"],
                    "content": document["content"],
                    "metadata": document["metadata"],
                    "score": scores[i],
                }
            )
        return results


_index: BM25Index | None = None
_index_size: int | None = None
_lock = threading.Lock()


def _get_index() -> BM25Index:
    global _index, _index_size
    with _lock:
        current_size = vector_count()
        if _index is None or _index_size != current_size:
            documents = get_all()
            _index = BM25Index(documents)
            _index_size = current_size
            logger.info("lexical index rebuilt: %d chunks", len(documents))
        return _index


def lexical_search(query: str, top_k: int) -> list[dict]:
    """BM25 keyword search over every chunk currently in the vector store.

    The index is lazily built on first use and rebuilt whenever the collection size
    changes (i.e. after ingestion adds/removes chunks in-process, or in a fresh
    process that opens the persistent store after ingestion ran elsewhere).
    """
    return _get_index().search(query, top_k)


def invalidate_index() -> None:
    global _index, _index_size
    with _lock:
        _index = None
        _index_size = None
