import re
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
            base_url=config.embedding_base_url,
            timeout=_TIMEOUT,
            chunk_size=32,
            # Иначе клиент шлёт токены tiktoken, а эта модель ждёт строки.
            check_embedding_ctx_length=False,
        )
        self.load: Callable[[], list[Document]] = reindex_all
        self._store: InMemoryVectorStore | None = None
        self._documents: list[Document] = []
        self._count = 0

    def rebuild(self) -> int:
        documents = self.load()
        store = InMemoryVectorStore.from_documents(
            documents,
            embedding=self._embeddings,
        )
        self._store = store
        self._documents = documents
        self._count = len(documents)
        return self._count

    @property
    def count(self) -> int:
        return self._count

    def retriever(self) -> VectorStoreRetriever:
        return self._store.as_retriever(search_kwargs={"k": self._k})

    def related(self, text: str) -> list[Document]:
        words = [
            word
            for word in re.findall(r"[а-яё]{4,}", text.lower())
            if word not in _SKIP_WORDS
        ]
        if not words or not self._documents:
            return []
        focus = max(words, key=len)
        scored: list[tuple[int, int, Document]] = []
        seen: set[str] = set()
        for doc in self._documents:
            content = doc.page_content.lower()
            if content in seen:
                continue
            score = sum(1 for word in words if _contains(content, word))
            if _asks_for_list(text) and "вклад" in content:
                score += len(re.findall(r"«[^»]{3,40}»", doc.page_content))
            if not score:
                continue
            seen.add(content)
            head = content.split("ответ:")[0]
            score += sum(1 for word in words if _contains(head, word))
            if "вопрос:" in content:
                line = content.split("вопрос:", 1)[1].split("ответ:", 1)[0]
                if sum(1 for word in words if _contains(line, word)) == len(words):
                    score += 5 + max(0, 80 - len(line)) // 10
            if re.search(rf"{re.escape(focus)}[^\n]{{0,60}}[–—-]", content):
                score += 3
            scored.append((score, len(doc.page_content), doc))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [doc for _, _, doc in scored[:2]]


_SKIP_WORDS = {
    "какой",
    "какая",
    "какие",
    "какое",
    "такое",
    "такой",
    "такая",
    "есть",
    "этот",
    "эта",
    "это",
    "можно",
    "нужно",
}


def _asks_for_list(text: str) -> bool:
    lowered = text.lower()
    return "вклад" in lowered and any(
        word in lowered for word in ("какие", "есть", "перечень", "виды")
    )


def _contains(content: str, word: str) -> bool:
    if word in content:
        return True
    if len(word) < 8:
        return False
    return word[:-1] in content

