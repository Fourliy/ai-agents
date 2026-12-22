from collections.abc import Callable

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from assistant.config import Config
from assistant.embeddings import create_embeddings
from assistant.indexer_with_json import reindex_all


class Index:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._embeddings = create_embeddings(
            config.embedding_provider,
            config.embedding_model,
            config,
        )
        self.load: Callable[[], list[Document]] = reindex_all
        self._store: InMemoryVectorStore | None = None
        self._bm25: BM25Retriever | None = None
        self._documents: list[Document] = []
        self._count = 0

    def rebuild(self) -> int:
        documents = self.load()
        store = InMemoryVectorStore.from_documents(
            documents,
            embedding=self._embeddings,
        )
        bm25 = BM25Retriever.from_documents(documents)
        bm25.k = self._config.bm25_k
        self._store = store
        self._bm25 = bm25
        self._documents = documents
        self._count = len(documents)
        return self._count

    @property
    def count(self) -> int:
        return self._count

    def retriever(self) -> BaseRetriever:
        semantic = self._store.as_retriever(
            search_kwargs={"k": self._config.semantic_k}
        )
        if self._config.retrieval_mode == "semantic":
            return semantic
        return EnsembleRetriever(
            retrievers=[semantic, self._bm25],
            weights=[
                self._config.hybrid_semantic_weight,
                self._config.hybrid_bm25_weight,
            ],
        )

    def retrieve(self, query: str) -> list[Document]:
        return self.retriever().invoke(query)

    async def aretrieve(self, query: str) -> list[Document]:
        return await self.retriever().ainvoke(query)
