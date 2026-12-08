import json
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from assistant.config import Config

_DATA = Path(__file__).resolve().parents[2] / "data"
_PDFS = (
    "usl_r_vkladov.pdf",
    "ouk_potrebitelskiy_kredit_lph.pdf",
)
_JSON = "sberbank_help_documents.json"
_CHUNK_SIZE = 500
_CHUNK_OVERLAP = 0
_TIMEOUT = 60


class Index:
    def __init__(self, config: Config) -> None:
        self._k = config.retriever_k
        self._embeddings = OpenAIEmbeddings(
            model=config.embedding_model,
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=_TIMEOUT,
            # Иначе клиент шлёт токены tiktoken, а эта модель ждёт строки.
            check_embedding_ctx_length=False,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=_CHUNK_SIZE,
            chunk_overlap=_CHUNK_OVERLAP,
        )
        self._store: InMemoryVectorStore | None = None
        self._count = 0

    def rebuild(self) -> int:
        documents = _load()
        chunks = self._splitter.split_documents(documents)
        store = InMemoryVectorStore.from_documents(
            chunks,
            embedding=self._embeddings,
        )
        self._store = store
        self._count = len(chunks)
        return self._count

    @property
    def count(self) -> int:
        return self._count

    def retriever(self) -> VectorStoreRetriever:
        return self._store.as_retriever(search_kwargs={"k": self._k})


def _load() -> list[Document]:
    documents: list[Document] = []
    for name in _PDFS:
        documents.extend(PyPDFLoader(str(_DATA / name)).load())
    payload = json.loads((_DATA / _JSON).read_text(encoding="utf-8"))
    documents.extend(Document(page_content=item["full_text"]) for item in payload)
    return documents
