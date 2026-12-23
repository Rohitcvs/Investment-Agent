"""
Memory of past reports (RAG): a Chroma vector index of approved reports.

When a person approves a report, it is split into chunks, each chunk is turned into an
embedding (a list of numbers that captures its meaning), and the chunks are stored in
Chroma with the ticker, customer, run ID and date. Before the writer drafts a new report,
the recall step searches the index for that customer's most similar past chunks and gives
them to the writer as background.

Rules this module keeps:
- Only approved reports are added (the graph calls add_report from its memory step,
  which runs only after approval).
- Every search is limited to one customer (where={"customer_id": ...}), so one customer's
  reports never reach another customer's prompt.
- Only hits within `max_distance` (cosine distance: 0 = same meaning, 2 = opposite) count as
  related, so an unrelated report isn't passed to the writer just because it's the closest.

Embeddings are computed here and passed to Chroma (embeddings= and query_embeddings=)
rather than giving Chroma an embedding function, so the same code works with the OpenAI
model in production and the offline hashed_embedding in tests.
"""
import hashlib
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from agents.tools import strip_report_wrapper
from core.observability import log_event
from core.settings import settings

Embed = Callable[[list[str]], list[list[float]]]

COLLECTION = "approved_reports"
CHUNK_CHARS = 1_000           # about 200 words: big enough to keep a point together, small enough to match it
EXCERPT_CHARS = 400           # how much of each related report the writer is shown
DEFAULT_MAX_DISTANCE = 0.75


# --- Chunking ------------------------------------------------------------------------------

def chunk_report(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Split a report into chunks of about `max_chars`, along paragraph and sentence boundaries.

    The report title and disclaimer are removed first: they're the same in every report, so
    they would make every report look alike. A Markdown heading stays with the paragraph
    under it.
    """
    body = strip_report_wrapper(text or "").replace("\\$", "$")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]

    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        sentence_chunk = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            while len(sentence) > max_chars:                      # one very long sentence: hard split
                pieces.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            if sentence_chunk and len(sentence_chunk) + 1 + len(sentence) > max_chars:
                pieces.append(sentence_chunk)
                sentence_chunk = sentence
            else:
                sentence_chunk = f"{sentence_chunk} {sentence}".strip()
        if sentence_chunk:
            pieces.append(sentence_chunk)

    chunks: list[str] = []
    for piece in pieces:                                          # pack small pieces together
        if chunks and (chunks[-1].lstrip().startswith("#") and "\n" not in chunks[-1].strip()
                       or len(chunks[-1]) + 2 + len(piece) <= max_chars):
            chunks[-1] = f"{chunks[-1]}\n\n{piece}"               # a lone heading always joins its text
        else:
            chunks.append(piece)
    return chunks


# --- Embeddings ----------------------------------------------------------------------------

_openai_embedders: dict = {}


def openai_embedding(texts: list[str]) -> list[list[float]]:
    """Embeddings from OpenAI (EMBEDDING_MODEL, text-embedding-3-small by default). Needs OPENAI_API_KEY."""
    from langchain_openai import OpenAIEmbeddings

    model = settings.embedding_model
    if model not in _openai_embedders:
        _openai_embedders[model] = OpenAIEmbeddings(model=model)
    return _openai_embedders[model].embed_documents(list(texts))


def hashed_embedding(texts: list[str], dimensions: int = 256) -> list[list[float]]:
    """A deterministic, offline embedding for TESTS ONLY: hashed bag of words, unit length.

    Texts that share words point in similar directions, which is enough to test search and
    the relevance threshold without a network call. It understands no meaning or synonyms.
    """
    vectors = []
    for text in texts:
        vector = [0.0] * dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % dimensions] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        vectors.append([v / norm for v in vector])
    return vectors


# --- Index ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class ReportHit:
    run_id: str
    ticker: str
    customer_id: str
    saved_at: str
    text: str
    distance: float


class ReportIndex:
    """Approved reports in Chroma, searchable per customer.

    path=None keeps the index in memory (tests), in its own uniquely named collection,
    because Chroma's in-memory client shares state across the whole process. Otherwise
    the index is saved under `path` in the "approved_reports" collection.
    """

    def __init__(self, path: str | None = None, embed: Embed = openai_embedding,
                 max_distance: float = DEFAULT_MAX_DISTANCE, top_k: int | None = None):
        import chromadb

        self.embed = embed
        self.max_distance = max_distance
        self.top_k = top_k or settings.rag_top_k
        if path is None:
            client, name = chromadb.EphemeralClient(), f"{COLLECTION}_{uuid.uuid4().hex}"
        else:
            client, name = chromadb.PersistentClient(path=path), COLLECTION
        self._collection = client.get_or_create_collection(name=name, embedding_function=None,
                                                           configuration={"hnsw": {"space": "cosine"}})

    @classmethod
    def from_settings(cls) -> "ReportIndex | None":
        """The app's index, or None when RAG_ENABLED is false (the workflow then runs without memory).

        Also None, with a logged error, if the index can't be opened: the app must still start.
        """
        if not settings.rag_enabled:
            return None
        try:
            return cls(path=settings.vector_dir, embed=openai_embedding, top_k=settings.rag_top_k)
        except Exception as exc:  # noqa: BLE001
            log_event("report_index_unavailable", path=settings.vector_dir, error=repr(exc))
            return None

    def count(self) -> int:
        """Number of chunks stored."""
        return self._collection.count()

    def add_report(self, run_id: str, ticker: str, customer_id: str, report_text: str,
                   saved_at: str | None = None) -> int:
        """Index an approved report. Re-adding the same run replaces its chunks. Returns the chunk count."""
        chunks = chunk_report(report_text)
        self._collection.delete(where={"run_id": run_id})          # a shorter re-index leaves no stale chunks
        if not chunks:
            return 0
        saved_at = saved_at or datetime.now(timezone.utc).isoformat()
        metadata = {"ticker": ticker.upper(), "customer_id": customer_id, "run_id": run_id, "saved_at": saved_at}
        self._collection.upsert(ids=[f"{run_id}-{i}" for i in range(len(chunks))], documents=chunks,
                                embeddings=self.embed(chunks), metadatas=[dict(metadata) for _ in chunks])
        return len(chunks)

    def search(self, query: str, customer_id: str, k: int | None = None,
               max_distance: float | None = None) -> list[ReportHit]:
        """This customer's past reports most related to `query`: at most k, best chunk per report, nearest first."""
        k = k or self.top_k
        limit = self.max_distance if max_distance is None else max_distance
        if not query or not query.strip() or self.count() == 0:
            return []
        result = self._collection.query(query_embeddings=self.embed([query]), n_results=min(k * 4, self.count()),
                                        where={"customer_id": customer_id},
                                        include=["documents", "metadatas", "distances"])
        best: dict[str, ReportHit] = {}
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
            if distance > limit:
                continue
            hit = ReportHit(run_id=meta["run_id"], ticker=meta["ticker"], customer_id=meta["customer_id"],
                            saved_at=meta["saved_at"], text=text, distance=round(float(distance), 4))
            if hit.run_id not in best or hit.distance < best[hit.run_id].distance:
                best[hit.run_id] = hit
        return sorted(best.values(), key=lambda h: h.distance)[:k]


def related_reports_as_prompt(hits: list[ReportHit]) -> str:
    """Format hits as a short context block for the writer, or "" when there are none."""
    if not hits:
        return ""
    lines = ["## Past approved reports for this customer",
             "Background only: use the current research and technical data for facts and figures, "
             "and mention a past view only if it helps explain what has changed."]
    for hit in hits:
        excerpt = " ".join(hit.text.split())
        if len(excerpt) > EXCERPT_CHARS:
            excerpt = excerpt[:EXCERPT_CHARS].rsplit(" ", 1)[0] + "..."
        lines.append(f"- {hit.ticker}, approved {hit.saved_at[:10]}: {excerpt}")
    return "\n".join(lines) + "\n"
