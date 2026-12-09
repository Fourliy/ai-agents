from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings

from assistant.config import Config
from assistant.indexer_with_json import reindex_all

_TIMEOUT = 60


class Index:
    def __init__(self, config: Config) -> None:
        self._k = config.retriever_k
        self._embeddings = OpenAIEmbeddings(
            model=config.embedding_model,
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=_TIMEOUT,
            chunk_size=32,
            # Иначе клиент шлёт токены tiktoken, а эта модель ждёт строки.
            check_embedding_ctx_length=False,
        )
        self.load: Callable[[], list[Document]] = reindex_all
        self._store: InMemoryVectorStore | None = None
        self._count = 0

    def rebuild(self) -> int:
        documents = self.load()
        store = InMemoryVectorStore.from_documents(
            documents,
            embedding=self._embeddings,
        )
        self._store = store
        self._count = len(documents)
        return self._count

    @property
    def count(self) -> int:
        return self._count

    def retriever(self) -> VectorStoreRetriever:
        return self._store.as_retriever(search_kwargs={"k": self._k})

