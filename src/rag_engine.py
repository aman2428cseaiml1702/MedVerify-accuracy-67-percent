"""
RAG Engine Module
Handles multilingual embeddings generation via SentenceTransformer and
dense vector search using FAISS.
"""

import re
from urllib.parse import urlsplit

import os
import sys

# Prevent macOS OpenMP / Rust tokenizers thread conflict
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import faiss
except Exception:
    faiss = None
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

try:
    from src.preprocessing import preprocess_text
    from src.live_retriever import fetch_live_clinical_evidence, fetch_live_clinical_evidence_by_api
except ModuleNotFoundError:
    from preprocessing import preprocess_text
    from live_retriever import fetch_live_clinical_evidence, fetch_live_clinical_evidence_by_api


class NumpyIndexFlatIP:
    """Exact inner-product cosine similarity index fallback when FAISS C++ DLL is restricted."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.vectors = None

    def add(self, vectors: np.ndarray):
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query_vector: np.ndarray, k: int):
        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)
        scores = np.dot(self.vectors, query_vector.T).flatten()
        top_k = min(k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_scores = scores[top_indices]
        return np.array([top_scores], dtype=np.float32), np.array([top_indices], dtype=np.int64)


def create_vector_index(dimension: int):
    """Instantiates FAISS IndexFlatIP if available; otherwise falls back to pure-NumPy index."""
    if faiss is not None:
        try:
            return faiss.IndexFlatIP(dimension)
        except Exception:
            pass
    return NumpyIndexFlatIP(dimension)


class HealthcareRAGEngine:
    """
    RAG engine using paraphrase-multilingual-MiniLM-L12-v2 and FAISS IndexFlatIP
    for cross-lingual semantic matching between English/Hindi/Hinglish claims
    and trusted clinical evidence. Supports both offline dataset indexing and
    real-time live API retrieval.
    """

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        csv_path: str = None,
        df: pd.DataFrame = None,
    ):
        # Hardware auto-detection: GPU if available, else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=self.device)

        # Load evidence dataframe
        if df is not None:
            self.df = df.copy()
        elif csv_path and os.path.exists(csv_path):
            self.df = pd.read_csv(csv_path)
        else:
            raise ValueError("Either a valid DataFrame or an existing CSV path must be provided.")

        self.index = None
        self._build_index()

    def _build_index(self):
        """Encodes evidence texts and populates the FAISS inner-product index, caching embeddings for instant startup."""
        cache_path = os.path.join(os.path.dirname(__file__), "..", "data", "evidence_embeddings.npy")
        embeddings = None
        if os.path.exists(cache_path):
            try:
                cached = np.load(cache_path)
                if cached.shape[0] == len(self.df):
                    embeddings = cached.astype(np.float32)
                    print(f"Loaded {len(embeddings)} precomputed embeddings from cache.")
            except Exception as e:
                print(f"Cache load skipped: {e}")

        if embeddings is None:
            print("Encoding evidence dataset for RAG vector index (this is saved for subsequent instant boots)...")
            texts = self.df["evidence_text"].tolist()
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=True,
                device=self.device
            )
            embeddings = np.array(embeddings, dtype=np.float32)
            try:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                np.save(cache_path, embeddings)
                print(f"Saved {len(embeddings)} embeddings to cache at {cache_path}")
            except Exception as e:
                print(f"Cache save skipped: {e}")

        dimension = embeddings.shape[1]
        self.index = create_vector_index(dimension)
        self.index.add(embeddings)

    # ── Sentence-level relevant excerpt extraction ──────────────────────────
    def _extract_relevant_sentences(self, query_embedding: np.ndarray, text: str, top_n: int = 3, min_len: int = 30) -> list:
        """
        Splits *text* into individual sentences, encodes each one, computes
        cosine similarity against *query_embedding*, and returns the *top_n*
        most relevant sentences together with their similarity scores.

        Returns a list of dicts: [{"sentence": str, "score": float}, ...]
        """
        if not text or len(text.strip()) < min_len:
            return []

        raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) >= min_len]
        if not sentences:
            return []

        sent_embeddings = np.asarray(
            self.model.encode(sentences, normalize_embeddings=True, show_progress_bar=False, device=self.device),
            dtype=np.float32
        )
        cosine_sims = np.dot(sent_embeddings, query_embedding)

        ranked_indices = np.argsort(cosine_sims)[::-1][:top_n]
        results = []
        for idx in ranked_indices:
            results.append({
                "sentence": sentences[idx],
                "score": float(round(float(cosine_sims[idx]), 4))
            })
        return results

    def retrieve_evidence(self, claim: str, top_k: int = 3):
        """
        Retrieves top_k closest evidence snippets for the given claim from local dataset.
        Returns a list of dictionaries with evidence metadata and cosine similarity scores.
        """
        cleaned_claim = preprocess_text(claim)
        query_vector = self.model.encode(
            [cleaned_claim],
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device
        )
        query_vector = np.array(query_vector, dtype=np.float32)

        scores, indices = self.index.search(query_vector, min(top_k, len(self.df)))

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            row = self.df.iloc[idx].to_dict()
            row["similarity_score"] = float(round(float(score), 4))
            row["rank"] = rank + 1

            # Extract the most relevant sentences from the evidence text
            full_text = row.get("evidence_text", "")
            relevant_sents = self._extract_relevant_sentences(query_vector[0], full_text, top_n=3)
            row["relevant_excerpt"] = relevant_sents
            results.append(row)

        return results

    def retrieve_live_evidence(self, claim: str, top_k: int = 3, google_api_key: str = None, language_code: str = None):
        """
        Dynamically fetches live clinical papers & articles from PubMed and Wikipedia APIs,
        combines them with gold-standard Cochrane clinical records, and ranks them by semantic similarity.
        """
        cleaned_claim = preprocess_text(claim)
        live_articles = fetch_live_clinical_evidence(cleaned_claim, max_articles=top_k, google_api_key=google_api_key, language_code=language_code)

        # Live mode must remain source-pure: curated evidence is only a fallback when live APIs return nothing.
        if not live_articles:
            # Strict live mode: never substitute curated data for unavailable external evidence.
            return []

        # Encode live retrieved texts dynamically
        live_texts = [a["evidence_text"] for a in live_articles]
        embeddings = self.model.encode(
            live_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build an ephemeral in-memory index for live results
        dim = embeddings.shape[1]
        ephemeral_index = create_vector_index(dim)
        ephemeral_index.add(embeddings)

        # Encode query and search ephemeral index
        query_vector = self.model.encode(
            [cleaned_claim],
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device
        )
        query_vector = np.array(query_vector, dtype=np.float32)

        search_k = min(top_k, len(live_articles))
        scores, indices = ephemeral_index.search(query_vector, search_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            item = dict(live_articles[idx])
            semantic_score = float(round(float(score), 4))
            correlation_bonus = float(item.get("correlation_score", 0.0))
            item["semantic_similarity_score"] = semantic_score
            item["similarity_score"] = float(round(semantic_score + correlation_bonus, 4))
            item["rank"] = rank + 1

            # If stance is already established from curated dataset, preserve it
            if "stance" in item and item["stance"] in ["supports", "refutes", "uncertain"]:
                results.append(item)
                continue

            # Infer clinical stance from study title and explanation text
            text_corpus = (
                item.get("evidence_text", "") + " " +
                item.get("claim_topic", "") + " " +
                item.get("clinical_explanation", "")
            ).lower()

            if any(term in text_corpus for term in [
                "ineffective", "no effect", "debunk", "myth", "harmful", "toxic", "adverse",
                "contradicts", "disproven", "does not cure", "does not treat", "does not prevent"
            ]):
                item["stance"] = "refutes"
            elif any(term in text_corpus for term in [
                "unproven", "insufficient evidence", "not proven", "lacks evidence", "lacks conclusive",
                "inconclusive", "unclear", "further study needed", "further research is needed",
                "limited evidence", "conflicting evidence", "preliminary evidence", "uncertain"
            ]):
                item["stance"] = "uncertain"
            elif any(term in text_corpus for term in [
                "effective", "effectiveness", "proven", "reduces", "reduce", "reducing",
                "supports", "beneficial", "protective", "protection", "prevention", "prevent",
                "efficacy", "mitigate", "control transmission", "source control", "lowers risk",
                "contain the spread", "randomized controlled trial", "recommended"
            ]):
                item["stance"] = "supports"
            else:
                item["stance"] = "uncertain"

            results.append(item)

        # Keep semantically strong results, but prefer evidence that names the same condition/intervention.
        results.sort(key=lambda item: item.get("similarity_score", 0.0), reverse=True)
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        return results



class ExternalHealthcareRAGEngine:
    """
    Live-only RAG engine. It never loads, indexes, or searches the local evidence dataset.
    Queries external medical & fact-checking APIs (Google Fact Check, PubMed, Europe PMC,
    ClinicalTrials, WHO), calculates the pure cosine similarity between the input claim
    and each API's articles, and selects the single API with the HIGHEST cosine similarity
    to proceed and answer the claim.
    """

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    # ── Sentence-level relevant excerpt extraction ──────────────────────────
    def _extract_relevant_sentences(self, query_embedding: np.ndarray, text: str, top_n: int = 3, min_len: int = 30) -> list:
        """
        Splits *text* into individual sentences, encodes each one, computes
        cosine similarity against *query_embedding*, and returns the *top_n*
        most relevant sentences together with their similarity scores.

        Returns a list of dicts: [{"sentence": str, "score": float}, ...]
        """
        if not text or len(text.strip()) < min_len:
            return []

        # Split on sentence-ending punctuation while keeping the delimiter
        raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        # Filter out very short fragments (headings, stray words)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) >= min_len]
        if not sentences:
            return []

        # Encode every sentence with the same multilingual model
        sent_embeddings = np.asarray(
            self.model.encode(sentences, normalize_embeddings=True, show_progress_bar=False, device=self.device),
            dtype=np.float32
        )
        cosine_sims = np.dot(sent_embeddings, query_embedding)

        # Rank and pick top_n
        ranked_indices = np.argsort(cosine_sims)[::-1][:top_n]
        results = []
        for idx in ranked_indices:
            results.append({
                "sentence": sentences[idx],
                "score": float(round(float(cosine_sims[idx]), 4))
            })
        return results

    @staticmethod
    def _infer_stance(item: dict) -> str:
        # Check if already established
        existing = item.get("stance", "").strip().lower()
        if existing in ["supports", "refutes", "uncertain"]:
            return existing

        text = " ".join([
            item.get("evidence_text", ""), item.get("claim_topic", ""),
            item.get("clinical_explanation", ""),
        ]).lower()
        if any(term in text for term in ("ineffective", "no effect", "harmful", "toxic", "does not cure", "does not treat", "does not prevent", "false", "misleading")):
            return "refutes"
        if any(term in text for term in ("unproven", "insufficient evidence", "not proven", "inconclusive", "unclear", "further research", "limited evidence", "conflicting evidence")):
            return "uncertain"
        if any(term in text for term in ("effective", "effectiveness", "reduces", "beneficial", "protective", "prevention", "efficacy", "randomized controlled trial")):
            return "supports"
        return "uncertain"

    def retrieve_live_evidence(self, claim: str, top_k: int = 3, google_api_key: str = None,
                               language_code: str = None, *, source_status=None):
        cleaned_claim = preprocess_text(claim)
        if top_k < 1:
            return []
        diagnostics = {} if source_status is None else source_status
        api_candidates = fetch_live_clinical_evidence_by_api(
            cleaned_claim, max_articles=top_k, google_api_key=google_api_key,
            language_code=language_code, source_status=diagnostics,
        )
        candidates = []
        for name, articles in api_candidates.items():
            usable = 0
            for article in articles:
                title = (article.get("article_title") or article.get("claim_topic") or "").strip()
                body = (article.get("evidence_text") or "").strip()
                eligible = bool(body) and not article.get("context_only")
                if body or title:
                    candidates.append((name, article, title, body or title, eligible))
                usable += eligible
            if name in diagnostics:
                diagnostics[name].update(usable=usable, matches=[])
        if not candidates:
            return []

        texts = [cleaned_claim] + [body for _, _, _, body, _ in candidates]
        embeddings = np.asarray(self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False, device=self.device,
        ), dtype=np.float32)
        query_embedding = embeddings[0]
        similarities = embeddings[1:] @ query_embedding
        ranking = np.argsort(-similarities, kind="stable")
        for index in ranking:
            name, article, title, _, eligible = candidates[index]
            if name not in diagnostics or len(diagnostics[name]["matches"]) >= 3:
                continue
            diagnostics[name]["matches"].append({
                "title": title or "Untitled record",
                "url": article.get("url", ""),
                "similarity": float(similarities[index]),
                "context_only": not eligible,
            })

        seen = set()
        results = []
        for index in ranking:
            name, article, _, _, eligible = candidates[index]
            if not eligible:
                continue
            keys = _article_keys(article)
            if keys & seen:
                continue
            seen.update(keys)
            item = dict(article)
            similarity = float(round(float(similarities[index]), 4))
            item.update(rank=len(results) + 1, similarity_score=similarity,
                        cosine_similarity=similarity, source_api=name)
            if item.get("stance") not in {"supports", "refutes", "uncertain"}:
                item["stance"] = self._infer_stance(item)
            body = item.get("full_abstract") or item["evidence_text"]
            item["relevant_excerpt"] = self._extract_relevant_sentences(query_embedding, body, top_n=3)
            results.append(item)
            if len(results) >= top_k:
                break
        return results


def _article_keys(article):
    """Deduplicate shared papers without merging unrelated records with empty fields."""
    keys = set()
    title = re.sub(r"\W+", " ", (article.get("article_title") or article.get("claim_topic") or "").casefold()).strip()
    if title:
        keys.add(("title", title))
    doi = re.search(r"10\.\d{4,9}/\S+", (article.get("doi") or "").casefold())
    if doi:
        keys.add(("doi", doi[0].rstrip(".,;")))
    url = urlsplit(article.get("url") or "")
    if url.hostname and url.path.strip("/"):
        keys.add(("url", url.hostname.removeprefix("www.") + url.path.rstrip("/")))
    return keys
