"""Text term t_ij: similarity of two students' self-descriptions.

Uses a small sentence-embedding model that runs locally (no data leaves the computer).
If sentence-transformers is not installed, falls back to TF-IDF similarity and says so.
"""

from pathlib import Path

import numpy as np

from . import progress

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# A copy of the model inside the project (git-ignored) is used first if present,
# so the pipeline works offline and on slow networks.
LOCAL_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "all-MiniLM-L6-v2"
_model = None
_warned = False


def download_model():
    """Fetch the model once (needs internet). After this everything runs offline."""
    from sentence_transformers import SentenceTransformer
    SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"Model {MODEL_NAME} is downloaded and ready.")


def _embed(texts):
    """Return (unit-length vectors, name of the method used).

    Only uses the model if it is already on this computer (never downloads during a run),
    so a slow or blocked network cannot make the pipeline hang.
    """
    global _model, _warned
    try:
        from sentence_transformers import SentenceTransformer
        if _model is None:
            if (LOCAL_MODEL_DIR / "model.safetensors").exists():
                _model = SentenceTransformer(str(LOCAL_MODEL_DIR), device="cpu")
            else:
                _model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
        vecs = _model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=float), MODEL_NAME
    except Exception as e:  # not installed, or model not downloaded yet
        if not _warned:
            _warned = True
            print(f"[text] Using TF-IDF fallback ({type(e).__name__}). "
                  "Run `python -m roommate.text --download` once to use the embedding model.")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        vecs = TfidfVectorizer(stop_words="english").fit_transform(texts)
        return normalize(vecs).toarray(), "tfidf-fallback"


def text_scores(texts, C):
    """Matrix t with the same shape as C.

    For pairs where both students wrote text: cosine similarity of their embeddings,
    rescaled linearly to the range of c over those pairs (as in Phase 1).
    Everywhere else: t_ij = c_ij.
    Returns (t, method_name).
    """
    texts = [str(t or "").strip() for t in texts]
    has = np.array([len(t) > 0 for t in texts])
    T = C.copy()
    idx = np.flatnonzero(has)
    if len(idx) < 2:
        progress.record("text scores", with_text=len(idx), method="none (fewer than 2 texts)")
        return T, "none (fewer than 2 texts)"
    vecs, method = _embed([texts[i] for i in idx])
    progress.record("text scores", with_text=len(idx), method=method)
    raw = vecs @ vecs.T
    iu = np.triu_indices(len(idx), k=1)
    raw_vals = raw[iu]
    c_sub = C[np.ix_(idx, idx)][iu]
    lo, hi = c_sub.min(), c_sub.max()
    rmin, rmax = raw_vals.min(), raw_vals.max()
    if rmax - rmin < 1e-12:
        return T, method
    scaled = lo + (raw - rmin) / (rmax - rmin) * (hi - lo)
    T[np.ix_(idx, idx)] = scaled
    np.fill_diagonal(T, np.diag(C))
    return T, method


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Text-score helper")
    ap.add_argument("--download", action="store_true", help="download the embedding model once")
    if ap.parse_args().download:
        download_model()
