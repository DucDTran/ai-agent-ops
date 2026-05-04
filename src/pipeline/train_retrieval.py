from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List

import faiss
import joblib
import numpy as np
from gensim.models import Word2Vec


def main() -> None:
    seq_path = Path("data/processed/purchase_sequences.pkl")
    item2vec_path = Path("models/item2vec.model")
    faiss_index_path = Path("models/faiss_index.bin")
    vocab_path = Path("models/faiss_vocab.pkl")

    if not seq_path.exists():
        raise FileNotFoundError("Missing purchase sequences. Run preprocess first.")

    with seq_path.open("rb") as f:
        sequences: Dict[str, List[str]] = pickle.load(f)
    corpus = [list(map(str, seq)) for seq in sequences.values() if len(seq) >= 2]
    if not corpus:
        raise ValueError("No valid purchase sequences found for Item2Vec training.")

    model = Word2Vec(
        sentences=corpus,
        vector_size=64,
        window=8,
        min_count=2,
        sg=1,
        workers=4,
        epochs=20,
        seed=42,
    )

    vocab = list(model.wv.index_to_key)
    matrix = np.array([model.wv[item] for item in vocab], dtype="float32")
    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    item2vec_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(item2vec_path))
    faiss.write_index(index, str(faiss_index_path))
    joblib.dump(vocab, vocab_path)

    # Verification printout with one real stock code from vocab.
    query_item = vocab[0]
    q_vec = np.array([model.wv[query_item]], dtype="float32")
    faiss.normalize_L2(q_vec)
    scores, idx = index.search(q_vec, 6)
    neighbors = [(vocab[i], float(s)) for i, s in zip(idx[0], scores[0]) if vocab[i] != query_item][:5]
    print(f"Query item: {query_item}")
    print(f"Top-5 neighbors: {neighbors}")
    print(f"Saved: {item2vec_path}, {faiss_index_path}, {vocab_path}")


if __name__ == "__main__":
    main()
