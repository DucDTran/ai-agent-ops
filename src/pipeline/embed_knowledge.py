from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import frontmatter
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed playbook markdown docs and build FAISS index.")
    parser.add_argument("--knowledge-dir", type=Path, default=Path("data/knowledge"))
    parser.add_argument("--index-out", type=Path, default=Path("models/playbook_index.bin"))
    parser.add_argument("--meta-out", type=Path, default=Path("models/playbook_meta.pkl"))
    parser.add_argument("--verify-query", type=str, default="how do I re-engage a high-value lapsed customer?")
    args = parser.parse_args()

    md_files = sorted(args.knowledge_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown docs found in {args.knowledge_dir}")

    docs = []
    for path in md_files:
        post = frontmatter.load(path)
        if "doc_id" not in post.metadata or "type" not in post.metadata:
            raise ValueError(f"{path} missing required frontmatter keys: doc_id and type")
        docs.append(
            {
                "doc_id": post["doc_id"],
                "type": post["type"],
                "segment": post.get("segment"),
                "max_discount_pct": post.get("max_discount_pct"),
                "text": post.content.strip(),
                "path": str(path),
            }
        )

    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([d["text"] for d in docs], normalize_embeddings=True).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    args.index_out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.index_out))
    joblib.dump(docs, args.meta_out)

    q_vec = model.encode([args.verify_query], normalize_embeddings=True).astype("float32")
    scores, idxs = index.search(q_vec, min(3, len(docs)))
    top = [docs[i]["doc_id"] for i in idxs[0]]
    print(f"Verification query: {args.verify_query}")
    print(f"Top docs: {top}")
    print(f"Saved index: {args.index_out}")
    print(f"Saved metadata: {args.meta_out}")


if __name__ == "__main__":
    main()
