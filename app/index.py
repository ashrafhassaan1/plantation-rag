"""Where the demo gets its chunks and embeddings.

The chunks hold the text of the companies' annual reports, so they are not in git (see the Licence section of the
README). On my PC they are read from data/. On the hosted demo they are downloaded from a private Hugging Face
dataset, using two secrets: HF_DATASET (for example "my-name/plantation-rag-index") and HF_TOKEN (a read token).

Either way, the files must be byte-for-byte the ones I evaluated: their SHA-256 fingerprints are checked below, so
the demo can never run on a different index from the one behind the README numbers.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from plantrag import config

CHUNKS_FILE = "chunks_1200.json"
EMBEDDINGS_FILE = "embeddings_1200_1700.npy"

# SHA-256 of data/chunks/chunks_1200.json and data/embeddings_1200_1700.npy as used in the evaluation
FINGERPRINTS = {
    CHUNKS_FILE: "626758d38fa4e7067a91e6e94bbca351beec6d3c5887be403ab7afe03a635161",
    EMBEDDINGS_FILE: "9ec8ff3e47b96647757637df0deacee57804f49e0871cc6b503e9c0b163acf47",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def local_paths():
    return {CHUNKS_FILE: config.CHUNKS / CHUNKS_FILE, EMBEDDINGS_FILE: config.DATA / EMBEDDINGS_FILE}


def hf_download(name):
    """Download one file from the private dataset (cached on disk by huggingface_hub)."""
    repo = os.environ.get("HF_DATASET")
    if not repo:
        raise RuntimeError("HF_DATASET is not set, and the index files are not in data/. "
                           "Add HF_DATASET and HF_TOKEN as secrets of the hosted app.")
    from huggingface_hub import hf_hub_download  # imported here: not needed on my PC or in CI
    return Path(hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", token=os.environ.get("HF_TOKEN")))


def find_files(download=hf_download, local=None):
    """({file name: path}, "local" or "downloaded")."""
    paths = local if local is not None else local_paths()
    if all(Path(p).exists() for p in paths.values()):
        return paths, "local"
    return {name: download(name) for name in FINGERPRINTS}, "downloaded"


def load_index(download=hf_download, local=None, fingerprints=FINGERPRINTS):
    """(chunks, embeddings), after checking both files are exactly the evaluated ones."""
    paths, _ = find_files(download, local)
    for name, path in paths.items():
        if sha256_file(path) != fingerprints[name]:
            raise RuntimeError(f"{name} is not the file I evaluated (fingerprint mismatch). Upload the original file.")
    chunks = json.loads(Path(paths[CHUNKS_FILE]).read_text(encoding="utf-8"))
    embeddings = np.load(paths[EMBEDDINGS_FILE])
    if len(chunks) != embeddings.shape[0]:
        raise RuntimeError(f"{len(chunks)} chunks but {embeddings.shape[0]} embeddings")
    return chunks, embeddings
