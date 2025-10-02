import os
import json
from typing import List, Dict, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import difflib
import re
import html
import unicodedata


class VectorStore:
    """Manages the FAISS index for semantic search."""

    def __init__(self, data_path: str, index_path: str, model_name: str = 'intfloat/multilingual-e5-base') -> None:
        self.data_path = data_path
        self.index_path = index_path
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.data: List[Dict[str, str]] = []
        self.index: faiss.Index | None = None
        self.dimension: int | None = None
        self._embedded_texts: List[str] = []
        # similarity thresholds
        self.min_sim_single = 0.55  # stricter for single-token queries
        self.min_sim_multi = 0.45   # multi-word queries
        self.min_top1_single = 0.65 # top-1 must be at least this for single-token
        self.min_top1_multi = 0.55  # top-1 must be at least this for multi-token

    def _load_data(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        if not isinstance(self.data, list):
            raise ValueError("Data JSON must be a list of {term, definition} objects")
        return self.data

    def _normalize(self, text: str) -> str:
        t = html.unescape(text or "")
        t = unicodedata.normalize("NFKC", t)
        t = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", t)
        t = re.sub(r"[ \t]{2,}", " ", t)
        return t.strip()

    def _compose_corpus(self, items: List[Dict[str, str]]) -> List[str]:
        corpus: List[str] = []
        for item in items:
            term = self._normalize(item.get('term') or '')
            definition = self._normalize(item.get('definition') or '')
            if term and definition:
                text = f"{term}. {definition}"
            else:
                text = definition or term
            corpus.append(text)
        return corpus

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = (text or '').lower()
        text = re.sub(r"[^a-z0-9çğıöşü\s]", " ", text)
        return [t for t in text.split() if t]

    @staticmethod
    def _remove_stopwords(tokens: List[str]) -> List[str]:
        tr_stop = {
            "nedir", "nedi", "ne", "bir", "ve", "ile", "icin", "için", "mi", "mı", "mu", "mü",
            "nedir?", "nedir:", "nedir,", "nedir.", "nedir!", "nedir;"
        }
        en_stop = {"what", "is", "are", "a", "an", "the", "of", "and", "or", "to", "for"}
        return [t for t in tokens if t not in tr_stop and t not in en_stop]

    def _expand_short_query(self, tokens: List[str]) -> Tuple[List[str], str, bool]:
        is_single = len(tokens) == 1
        if not is_single:
            return tokens, " ".join(tokens), False
        t = tokens[0]
        mapping = {
            "fon": "yatırım fonu",
            "fund": "investment fund",
            "repo": "repurchase agreement",
            "interest": "interest rate",
            "faiz": "faiz oranı",
            "temettü": "temettü",
            "dividend": "dividend"
        }
        phrase = mapping.get(t, t)
        expanded_tokens = list({t, *phrase.split()})
        expanded_text = f"what is {phrase}?"
        return expanded_tokens, expanded_text, True

    def _encode_corpus(self, texts: List[str]) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        emb = self.model.encode(prefixed, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
        return emb.astype(np.float32)

    def _encode_query(self, query: str) -> np.ndarray:
        q = f"query: {query}"
        emb = self.model.encode([q], convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)

    def build_index(self, force_rebuild: bool = False) -> None:
        print("Attempting to load or build the vector index...")
        if os.path.exists(self.index_path) and not force_rebuild:
            print(f"Loading existing index from {self.index_path}")
            self.index = faiss.read_index(self.index_path)
            self._load_data()
            self._embedded_texts = self._compose_corpus(self.data)
            try:
                self.dimension = self.index.d
            except Exception:
                self.dimension = None
            print("Index and data loaded successfully.")
            return

        print("Building new index...")
        data = self._load_data()
        texts = self._compose_corpus(data)
        self._embedded_texts = texts
        print(f"Creating embeddings for {len(texts)} entries (term + definition, E5 prompts)...")
        embeddings = self._encode_corpus(texts)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
            raise RuntimeError("Embedding generation failed or returned unexpected shape")

        self.dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(self.dimension)
        index.add(embeddings)
        self.index = index

        print(f"Saving new index to {self.index_path}")
        faiss.write_index(self.index, self.index_path)
        print("Index built and saved.")

    def _ensure_index(self) -> None:
        if self.index is None:
            self.build_index(force_rebuild=False)

    def _thin_definition_penalty(self, definition: str) -> float:
        if not definition:
            return -0.2
        d = definition.strip()
        if len(d) < 25:
            return -0.15
        if d.lower().startswith("bkz") and len(d) < 80:
            return -0.12
        return 0.0

    def _term_contains_boost(self, term: str, content_tokens: List[str]) -> float:
        if not term:
            return 0.0
        t_lower = term.lower()
        boost = 0.0
        for tok in content_tokens:
            if not tok:
                continue
            if re.search(rf"(^|\W){re.escape(tok)}(\W|$)", t_lower):
                boost += 0.25
            if t_lower.startswith(tok):
                boost += 0.10
        return min(boost, 0.6)

    def _rerank(self, query_tokens: List[str], candidate_idxs: List[int], faiss_scores: List[float]) -> List[int]:
        if not query_tokens:
            return candidate_idxs
        q_set = set(query_tokens)
        scored: List[Tuple[int, float]] = []
        query_surface = " ".join(query_tokens)
        for rank, idx in enumerate(candidate_idxs):
            base = float(faiss_scores[rank]) if rank < len(faiss_scores) else 0.0
            item = self.data[idx] if 0 <= idx < len(self.data) else {}
            term = (item.get('term') or '')
            definition = (item.get('definition') or '')
            doc_text = self._embedded_texts[idx] if 0 <= idx < len(self._embedded_texts) else ''
            d_tokens = set(self._tokenize(doc_text))
            overlap = len(q_set & d_tokens)
            term_sim = difflib.SequenceMatcher(None, term.lower(), query_surface).ratio()
            overlap_score = 0.02 * overlap
            term_boost = self._term_contains_boost(term, query_tokens) + 0.10 * term_sim
            thin_penalty = self._thin_definition_penalty(definition)
            score = base + overlap_score + term_boost + thin_penalty
            scored.append((idx, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [i for i, _ in scored]

    def _inject_term_matches(self, tokens: List[str], candidates: List[int]) -> List[int]:
        if not tokens:
            return candidates
        pattern = re.compile(rf"(^|\W)({'|'.join(map(re.escape, tokens))})(\W|$)")
        matches: List[int] = []
        for i, item in enumerate(self.data):
            term = (item.get('term') or '').lower()
            if pattern.search(term):
                matches.append(i)
        seen = set()
        ordered = []
        for i in matches + candidates:
            if i not in seen:
                ordered.append(i)
                seen.add(i)
        return ordered

    def _is_gibberish(self, tokens: List[str], raw: str) -> bool:
        if not tokens:
            return True
        letters = sum(ch.isalpha() for ch in raw)
        if letters == 0:
            return True
        return False

    def search(self, query_text: str, top_k: int = 3) -> List[Dict[str, str]]:
        if not query_text or not query_text.strip():
            return []
        self._ensure_index()
        assert self.index is not None
        if not self.data:
            self._load_data()
        if not self._embedded_texts:
            self._embedded_texts = self._compose_corpus(self.data)

        raw_tokens = self._tokenize(query_text)
        tokens_wo_stop = self._remove_stopwords(raw_tokens)
        expanded_tokens, expanded_text, was_single = self._expand_short_query(tokens_wo_stop)
        if self._is_gibberish(expanded_tokens, query_text):
            return []

        query_embedding = self._encode_query(expanded_text)

        base_pool = top_k * (20 if was_single else 10)
        pool_size = min(max(base_pool, top_k), len(self.data))
        scores, indices = self.index.search(query_embedding, pool_size)
        idxs = indices[0].tolist()
        faiss_scores = scores[0].tolist()

        # Similarity filtering (cosine since normalized)
        min_sim = self.min_sim_single if was_single else self.min_sim_multi
        filtered = [(i, s) for i, s in zip(idxs, faiss_scores) if s >= min_sim]
        if not filtered:
            return []
        idxs = [i for i, _ in filtered]
        faiss_scores = [s for _, s in filtered]

        # Top-1 guard: require the best score to exceed a higher threshold
        top1 = max(faiss_scores) if faiss_scores else 0.0
        top1_min = self.min_top1_single if was_single else self.min_top1_multi
        if top1 < top1_min:
            return []

        if was_single:
            idxs = self._inject_term_matches(expanded_tokens, idxs)
            score_map = {i: s for i, s in zip(indices[0].tolist(), scores[0].tolist())}
            faiss_scores = [score_map.get(i, 0.0) for i in idxs]

        reranked = self._rerank(expanded_tokens, idxs, faiss_scores)[:top_k]

        results: List[Dict[str, str]] = []
        for i in reranked:
            if 0 <= i < len(self.data):
                results.append(self.data[i])
        return results 