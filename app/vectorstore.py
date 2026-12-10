"""Hybrid (dense + BM25, fused with Reciprocal Rank Fusion) store for knowledge items."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class IndexMismatchError(RuntimeError):
    """The saved index was built with a different embedding model."""


@dataclass
class Item:
    id: str
    text: str
    kind: str  # "schema" | "glossary" | "example"
    meta: dict = field(default_factory=dict)


@dataclass
class Hit:
    item: Item
    score: float


def make_item_id(kind: str, text: str) -> str:
    return hashlib.sha1(f"{kind}|{text}".encode("utf-8")).hexdigest()[:16]


def tokenize(text: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)  # camelCase -> camel Case
    return re.findall(r"[a-z0-9]+", spaced.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class HybridStore:
    def __init__(self, embedder: Embedder, index_dir: Path | None = None) -> None:
        self.embedder = embedder
        self.index_dir = Path(index_dir) if index_dir else None
        self.items: list[Item] = []
        self.embeddings: np.ndarray | None = None
        self._bm25 = None
        self._token_sets: list[set[str]] = []
        self._ids: set[str] = set()
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self.items)

    def count_kind(self, kind: str) -> int:
        return sum(1 for it in self.items if it.kind == kind)

    # ------------------------------------------------------------------ mutation
    def _rebuild_sparse(self) -> None:
        self._token_sets = [set(tokenize(it.text)) for it in self.items]
        if not self.items:
            self._bm25 = None
            return
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([tokenize(it.text) or ["_"] for it in self.items])

    def add(self, items: Iterable[Item]) -> int:
        with self._lock:
            fresh: list[Item] = []
            seen: set[str] = set()
            for it in items:
                if it.id in self._ids or it.id in seen or not it.text.strip():
                    continue
                seen.add(it.id)
                fresh.append(it)
            if not fresh:
                return 0
            vectors = self.embedder.embed([it.text for it in fresh])
            if self.embeddings is not None and self.embeddings.shape[1] != vectors.shape[1]:
                raise IndexMismatchError("Embedding dimension changed; rebuild the workspace index.")
            self.embeddings = vectors if self.embeddings is None else np.vstack([self.embeddings, vectors])
            self.items.extend(fresh)
            self._ids.update(it.id for it in fresh)
            self._rebuild_sparse()
            return len(fresh)

    def remove_kind(self, kind: str) -> int:
        with self._lock:
            keep = [i for i, it in enumerate(self.items) if it.kind != kind]
            removed = len(self.items) - len(keep)
            if removed == 0:
                return 0
            self.items = [self.items[i] for i in keep]
            if self.items and self.embeddings is not None:
                self.embeddings = self.embeddings[keep]
            else:
                self.embeddings = None
            self._ids = {it.id for it in self.items}
            self._rebuild_sparse()
            return removed

    # ------------------------------------------------------------------ search
    def _mask(self, kinds: set[str] | None) -> np.ndarray:
        if not kinds:
            return np.ones(len(self.items), dtype=bool)
        return np.array([it.kind in kinds for it in self.items], dtype=bool)

    def _dense_rank(self, query: str, k: int, mask: np.ndarray) -> list[tuple[int, float]]:
        q = self.embedder.embed([query])[0]
        scores = (self.embeddings @ q).astype(np.float64)
        scores[~mask] = -np.inf
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]

    def _sparse_rank(self, query: str, k: int, mask: np.ndarray) -> list[tuple[int, float]]:
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = np.asarray(self._bm25.get_scores(tokens), dtype=np.float64)
        qset = set(tokens)
        overlap = np.array([bool(qset & ts) for ts in self._token_sets], dtype=bool)
        scores[~(overlap & mask)] = -np.inf
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]

    def search(
        self, query: str, k: int = 5, mode: str = "hybrid", kinds: set[str] | None = None
    ) -> list[Hit]:
        with self._lock:
            if not self.items or not query.strip():
                return []
            mask = self._mask(kinds)
            n_candidates = int(mask.sum())
            if n_candidates == 0:
                return []
            k = min(k, n_candidates)
            if mode == "dense":
                ranked = self._dense_rank(query, k, mask)
            elif mode == "bm25":
                ranked = self._sparse_rank(query, k, mask)
            elif mode == "hybrid":
                pool = min(max(k * 3, 20), n_candidates)
                dense = self._dense_rank(query, pool, mask)
                sparse = self._sparse_rank(query, pool, mask)
                ranked = rrf([[i for i, _ in dense], [i for i, _ in sparse]])[:k]
            else:
                raise ValueError(f"Unknown search mode: {mode}")
            return [Hit(self.items[i], float(s)) for i, s in ranked]

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        if self.index_dir is None:
            return
        with self._lock:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            emb = self.embeddings if self.embeddings is not None else np.zeros((0, 0), dtype=np.float32)
            (self.index_dir / "items.json").write_text(
                json.dumps([asdict(it) for it in self.items], ensure_ascii=False), encoding="utf-8"
            )
            np.save(self.index_dir / "embeddings.npy", emb)
            (self.index_dir / "meta.json").write_text(
                json.dumps({"embedding_model": self.embedder.name, "count": len(self.items)}),
                encoding="utf-8",
            )

    @classmethod
    def load(cls, index_dir: Path, embedder: Embedder) -> "HybridStore":
        store = cls(embedder, index_dir)
        meta_path = Path(index_dir) / "meta.json"
        if not meta_path.exists():
            return store
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("embedding_model") != embedder.name:
            raise IndexMismatchError(
                f"The index was built with {meta.get('embedding_model')!r} but EMBEDDING_MODEL is "
                f"{embedder.name!r}. Re-create the workspace (or restore the old EMBEDDING_MODEL)."
            )
        items = [Item(**d) for d in json.loads((Path(index_dir) / "items.json").read_text(encoding="utf-8"))]
        emb = np.load(Path(index_dir) / "embeddings.npy")
        if len(items) != emb.shape[0]:
            raise IndexMismatchError("The saved index is corrupted (item/embedding count mismatch).")
        if items:
            store.items = items
            store.embeddings = emb.astype(np.float32)
            store._ids = {it.id for it in items}
            store._rebuild_sparse()
        return store
