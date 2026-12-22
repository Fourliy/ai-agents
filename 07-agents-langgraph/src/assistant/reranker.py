from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from assistant.config import Config


class Reranker:
    def __init__(self, config: Config) -> None:
        self._model = CrossEncoder(config.cross_encoder_model)
        self._top_k = config.reranker_top_k

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            return []
        pairs = [(query, document.page_content) for document in documents]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [document for document, _ in ranked[: self._top_k]]
