"""Step 4. Embed every chunk with bge-small and save the embeddings (data/embeddings_<size>_<n>.npy).
The evaluation uses only this .npy file. Chroma is optional (--chroma), because it is not needed for retrieval.

  python scripts/04_build_index.py 1200            # embeddings only
  python scripts/04_build_index.py 1200 --chroma   # also write a Chroma collection
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from plantrag import config

args = [a for a in sys.argv[1:] if not a.startswith("--")]
size = int(args[0]) if args else config.DEFAULT_CHUNK
chunks = json.load(open(config.CHUNKS / f"chunks_{size}.json", encoding="utf-8"))
print(f"{len(chunks)} chunks. loading the embedding model...", flush=True)

from sentence_transformers import SentenceTransformer
model = SentenceTransformer(config.EMBED_MODEL)
print("model loaded. embedding (a few minutes on CPU)...", flush=True)

parts = []
for i in range(0, len(chunks), 32):
    parts.append(model.encode([c["text"] for c in chunks[i:i + 32]], normalize_embeddings=True, show_progress_bar=False))
    if (i // 32) % 5 == 0:
        print(f"embedded {min(i + 32, len(chunks))}/{len(chunks)}", flush=True)
E = np.vstack(parts).astype("float32")
out = config.DATA / f"embeddings_{size}_{len(chunks)}.npy"
np.save(out, E)
print("saved", out, E.shape, flush=True)

if "--chroma" in sys.argv:
    import chromadb
    col_name = f"chunks_{size}"
    client = chromadb.PersistentClient(path=str(config.CHROMA))
    try:
        client.delete_collection(col_name)
    except Exception:
        pass
    col = client.create_collection(col_name, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 128):
        b = chunks[i:i + 128]
        col.add(ids=[c["id"] for c in b], embeddings=E[i:i + 128].tolist(), documents=[c["text"] for c in b],
                metadatas=[{"company": c["company"], "page_start": c["page_start"], "page_end": c["page_end"]} for c in b])
    print("chroma collection", col_name, "size", col.count())
