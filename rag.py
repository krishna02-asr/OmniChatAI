"""Retrieval-augmented generation: load documents, index them, find relevant passages.

Pipeline
    file  -> text per page (OCR for scanned pages) -> sentence-aware passages -> embeddings
    query -> dense search + BM25 keyword search -> reciprocal-rank fusion
          -> cross-encoder rerank -> top-k passages
"""

import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Optional

import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

import config

log = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_BLOCK_LINE = re.compile(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s)")   # Markdown heading or list item
_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    """One passage of a document, with enough metadata to cite it."""

    text: str
    source: str
    page: str = ""

    @property
    def label(self) -> str:
        return f"{self.source}, {self.page}" if self.page else self.source


@dataclass
class DocumentIndex:
    """All passages of one document and their embeddings."""

    name: str
    digest: str
    chunks: list
    embeddings: np.ndarray
    ocr_pages: int = 0


@dataclass
class Hit:
    chunk: Chunk
    score: float          # reranker score (higher is better)
    dense: float = 0.0    # cosine similarity, shown in the UI


# ------------------------------------------------------------------
# Models (loaded once per process)
# ------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(config.EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(config.RERANK_MODEL)


def warm_up() -> None:
    """Load both models so the first question isn't slow."""
    get_embedder()
    get_reranker()


def embed(texts: list) -> np.ndarray:
    vectors = np.array(list(get_embedder().embed(texts, batch_size=32)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


# ------------------------------------------------------------------
# Reading and chunking
# ------------------------------------------------------------------
def file_digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def tokens_in(text: str) -> int:
    """Approximate model tokens (MiniLM's word-piece tokenizer averages ~1.3 per word)."""
    return int(len(text.split()) * 1.3) + 1


def split_sentences(text: str) -> list:
    """Split into sentences. Headings and list items always stand alone, and blank lines
    end a paragraph, so Markdown structure is never glued onto the next sentence."""
    units, paragraph = [], []

    def flush():
        if paragraph:
            joined = re.sub(r"\s+", " ", " ".join(paragraph))
            units.extend(p.strip() for p in _SENTENCE_END.split(joined) if p.strip())
            paragraph.clear()

    for line in text.splitlines():
        line = line.strip()
        if not line:
            flush()
        elif _BLOCK_LINE.match(line):
            flush()
            units.append(re.sub(r"\s+", " ", line))
        else:
            paragraph.append(line)
    flush()
    return units


def split_text(text: str, max_tokens: int = config.RAG_CHUNK_TOKENS,
               overlap: int = config.RAG_OVERLAP_SENTENCES) -> list:
    """Group whole sentences into passages of about `max_tokens`.

    Passages never cut a sentence in half; the last `overlap` sentences of a passage are
    repeated at the start of the next one so context that spans a boundary is kept.
    Sentences longer than the limit are split on words.
    """
    sentences = []
    for sentence in split_sentences(text):
        if tokens_in(sentence) <= max_tokens:
            sentences.append(sentence)
            continue
        words = sentence.split()
        step = max(1, int(max_tokens / 1.3))
        sentences += [" ".join(words[i:i + step]) for i in range(0, len(words), step)]

    passages, current, size = [], [], 0
    for sentence in sentences:
        cost = tokens_in(sentence)
        if current and size + cost > max_tokens:
            passages.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            size = sum(tokens_in(s) for s in current)
        current.append(sentence)
        size += cost
    if current:
        passage = " ".join(current)
        if not passages or passage != passages[-1]:
            passages.append(passage)
    return passages


def render_pdf_page(data: bytes, page_number: int) -> bytes:
    """Render one PDF page (1-based) as PNG bytes for OCR."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        image = pdf[page_number - 1].render(scale=2).to_pil()
        image.thumbnail((1600, 1600))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    finally:
        pdf.close()


def read_document(name: str, data: bytes,
                  ocr: Optional[Callable[[bytes], str]] = None) -> tuple:
    """Return ([(text, page_label)], number_of_ocr_pages) for a PDF, TXT or MD file.

    PDF pages without a text layer are sent to `ocr` (a function taking PNG bytes).
    """
    lower = name.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        pages, ocr_count = [], 0
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < config.OCR_MIN_CHARS and ocr and ocr_count < config.OCR_MAX_PAGES:
                try:
                    text = ocr(render_pdf_page(data, number))
                    ocr_count += 1
                except Exception as exc:
                    log.warning("OCR failed for %s p.%d: %s", name, number, exc)
            pages.append((text, f"p.{number}"))
        return pages, ocr_count
    if lower.endswith((".txt", ".md")):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        return [(text, "")], 0
    raise ValueError("Unsupported file type. Use PDF, TXT or MD.")


def build_index(name: str, data: bytes,
                ocr: Optional[Callable[[bytes], str]] = None) -> DocumentIndex:
    """Split a file into passages and embed them."""
    pages, ocr_count = read_document(name, data, ocr)
    chunks = [
        Chunk(text=passage, source=name, page=page)
        for text, page in pages
        for passage in split_text(text)
    ]
    if not chunks:
        raise ValueError("No readable text found in this file.")
    return DocumentIndex(
        name=name, digest=file_digest(data), chunks=chunks,
        embeddings=embed([c.text for c in chunks]), ocr_pages=ocr_count,
    )


# ------------------------------------------------------------------
# Search
# ------------------------------------------------------------------
def tokenize(text: str) -> list:
    return [w.lower() for w in _WORD.findall(text)]


@dataclass
class Corpus:
    """All loaded documents combined once, so each question is a single matrix product."""

    chunks: list
    matrix: np.ndarray
    bm25: BM25Okapi = field(repr=False)
    terms: list = field(repr=False)   # token set per chunk, for the keyword-match check

    @classmethod
    def from_indexes(cls, indexes: list) -> Optional["Corpus"]:
        if not indexes:
            return None
        chunks = [c for index in indexes for c in index.chunks]
        matrix = np.vstack([index.embeddings for index in indexes])
        tokens = [tokenize(c.text) for c in chunks]
        return cls(chunks=chunks, matrix=matrix, bm25=BM25Okapi(tokens),
                   terms=[set(t) for t in tokens])


def _rrf(rankings: list, k: int = 60) -> dict:
    """Reciprocal-rank fusion: merge several rankings without tuning score scales."""
    fused = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def retrieve(query: str, corpus: Optional[Corpus], top_k: int = config.RAG_TOP_K,
             candidates: int = config.RAG_CANDIDATES, rerank: bool = True) -> list:
    """Return the best Hits for the query across all loaded documents."""
    if corpus is None or not query.strip():
        return []

    dense = corpus.matrix @ embed([query])[0]
    dense_rank = [i for i in np.argsort(-dense)[:candidates] if dense[i] >= config.RAG_MIN_DENSE_SCORE]

    # BM25 scores can be zero or negative in very small corpora, so "matches at least one
    # query word" decides membership and BM25 only decides the order.
    query_terms = set(tokenize(query))
    keyword = corpus.bm25.get_scores(list(query_terms))
    keyword_rank = [i for i in np.argsort(-keyword)[:candidates] if query_terms & corpus.terms[i]]

    fused = _rrf([dense_rank, keyword_rank])
    pool = sorted(fused, key=fused.get, reverse=True)[:candidates]
    if not pool:
        return []

    if rerank:
        scores = list(get_reranker().rerank(query, [corpus.chunks[i].text for i in pool]))
        ranked = sorted(zip(pool, scores), key=lambda pair: pair[1], reverse=True)
        ranked = [(i, s) for i, s in ranked if s >= config.RAG_MIN_RERANK_SCORE]
    else:
        ranked = [(i, fused[i]) for i in pool]

    return [Hit(chunk=corpus.chunks[i], score=float(s), dense=float(dense[i]))
            for i, s in ranked[:top_k]]


def format_context(hits: list) -> str:
    """Wrap retrieved passages for the user message. The system prompt marks this as data."""
    if not hits:
        return ""
    excerpts = "\n\n".join(
        f'<excerpt source="{h.chunk.label}">\n{h.chunk.text}\n</excerpt>' for h in hits
    )
    return (
        f"<documents>\n{excerpts}\n</documents>\n\n"
        "Answer from these excerpts where they apply and cite the source in parentheses, "
        "for example (report.pdf, p.3). If they do not contain the answer, say that the "
        "uploaded documents do not cover it before answering from general knowledge.\n\n"
        "Question: "
    )
