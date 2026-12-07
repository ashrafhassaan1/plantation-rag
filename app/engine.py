"""Loads the index and the search model in the background, so the page appears at once.

Loading bge-small takes roughly half a minute after the app wakes up. Visitors can read the page and click the example
questions (which only need the chunk text) while it loads; only a typed question has to wait for it.
"""
import threading

from plantrag import config

from . import index


def hybrid_retriever(chunks, embeddings):
    """The frozen evaluation configuration: hybrid BM25 + bge-small with RRF, chunk size 1200."""
    from plantrag.retrieval import Retriever
    return Retriever(chunks, "hybrid", config.DEFAULT_CHUNK, embeddings=embeddings)


class Engine:
    def __init__(self, load_index=index.load_index, make_retriever=hybrid_retriever, start=True):
        self._load_index, self._make_retriever = load_index, make_retriever
        self.chunks, self.by_id, self.retriever, self.error = None, {}, None, None
        self.chunks_ready = threading.Event()  # the chunk text is loaded (enough for the saved examples)
        self.ready = threading.Event()         # the search model is loaded too (needed for typed questions)
        if start:
            threading.Thread(target=self.load, daemon=True).start()

    def load(self):
        try:
            chunks, embeddings = self._load_index()
            self.chunks, self.by_id = chunks, {c["id"]: c for c in chunks}
            self.chunks_ready.set()
            self.retriever = self._make_retriever(chunks, embeddings)
        except Exception as error:  # shown on the page instead of crashing the app
            self.error = error
        finally:
            self.chunks_ready.set()
            self.ready.set()
