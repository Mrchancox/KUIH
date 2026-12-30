from __future__ import annotations
import re
from functools import lru_cache
from pathlib import Path
import numpy as np

_WORDNET = None


def _require_wordnet(nltk_data: str | None = None):
    import nltk
    if nltk_data:
        p = str(Path(nltk_data).expanduser().resolve())
        if p not in nltk.data.path:
            nltk.data.path.insert(0, p)
    from nltk.corpus import wordnet as wn
    try:
        _ = wn.synsets("dog")
    except LookupError as exc:
        raise RuntimeError("NLTK WordNet corpus is unavailable. Install WordNet or provide its data directory.") from None
    global _WORDNET
    _WORDNET = wn
    return wn


@lru_cache(maxsize=100000)
def _wordnet_term_info(term: str) -> str:
    wn = _WORDNET
    if wn is None:
        return term
    normalized = term.replace("_", " ").strip().lower()
    try:
        synsets = wn.synsets(normalized, pos=wn.NOUN)
        if not synsets:
            synsets = wn.synsets(normalized)
        if not synsets:
            lemma = wn.morphy(normalized)
            if lemma:
                synsets = wn.synsets(lemma, pos=wn.NOUN) or wn.synsets(lemma)
    except Exception:
        synsets = []
    if not synsets:
        return normalized
    syn = synsets[0]
    parts = [f"{normalized}: {syn.definition()}"]
    hypers = syn.hypernyms()
    if hypers:
        hyper = hypers[0]
        hyper_name = hyper.lemmas()[0].name().replace("_", " ")
        parts.append(f"broader concept {hyper_name}: {hyper.definition()}")
    return "; ".join(parts)


_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "with", "for", "from",
    "is", "are", "was", "were", "be", "being", "this", "that", "there", "their", "it", "its",
    "as", "by", "into", "over", "under", "near", "while", "who", "which", "his", "her", "they",
    "them", "he", "she", "we", "you", "i", "photo", "picture", "image", "showing", "shows",
}


def extract_concepts(text: str, max_terms: int = 6) -> list[str]:
    tokens = re.findall(r"[a-z][a-z0-9_-]{1,30}", str(text).lower())
    result, seen = [], set()
    for token in tokens:
        token = token.strip("-_ ")
        if not token or token in _STOPWORDS or token in seen or len(token) < 2:
            continue
        seen.add(token)
        result.append(token)
        if len(result) >= max_terms:
            break
    return result


def wordnet_knowledge_text(text: str, wn, max_terms: int = 6) -> str:
    terms = extract_concepts(text, max_terms=max_terms)
    parts = [_wordnet_term_info(t) for t in terms]
    return "; ".join(parts) if parts else "general visual semantic concepts"

def rank_image_candidates(image_features: np.ndarray, class_prompt_features: np.ndarray,
                          max_image_candidates: int) -> np.ndarray:

    image_scores = np.asarray(image_features, dtype=np.float32) @ class_prompt_features.T
    k_image = min(max_image_candidates, len(class_prompt_features))
    ranked_class_ids = np.argsort(-image_scores, axis=1, kind="stable")[:, :k_image].astype(np.int32)
    image_candidate_ids = np.full((len(image_features), max_image_candidates), -1, dtype=np.int32)
    image_candidate_ids[:, :k_image] = ranked_class_ids
    return image_candidate_ids
