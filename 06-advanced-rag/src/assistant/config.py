import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_PROVIDERS = {"openai", "huggingface"}
_MODES = {"semantic", "hybrid", "hybrid_reranker"}


class Config:
    def __init__(self) -> None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        self.token = self._required("TELEGRAM_TOKEN")
        self.api_key = self._required("OPENAI_API_KEY")
        self.base_url = self._required("OPENAI_BASE_URL")
        self.llm_model = self._required("MODEL")
        self.query_model = self._required("MODEL_QUERY_TRANSFORM")
        self.embedding_provider = self._choice("EMBEDDING_PROVIDER", _PROVIDERS)
        self.huggingface_device = (
            os.environ.get("HUGGINGFACE_DEVICE", "").strip() or "cpu"
        )
        if self.embedding_provider == "huggingface":
            self.embedding_model = self._required("HUGGINGFACE_EMBEDDING_MODEL")
        else:
            self.embedding_model = self._required("EMBEDDING_MODEL")
        self.embedding_base_url = (
            os.environ.get("EMBEDDING_BASE_URL", "").strip() or self.base_url
        )
        self.retrieval_mode = self._choice("RETRIEVAL_MODE", _MODES)
        self.semantic_k = self._positive_int("SEMANTIC_RETRIEVER_K")
        self.bm25_k = self._positive_int("BM25_RETRIEVER_K")
        self.hybrid_semantic_weight = self._weight("ENSEMBLE_SEMANTIC_WEIGHT")
        self.hybrid_bm25_weight = self._weight("ENSEMBLE_BM25_WEIGHT")
        self.reranker_top_k = self._positive_int("RERANKER_TOP_K")
        self.cross_encoder_model = self._required("CROSS_ENCODER_MODEL")
        self.retriever_k = self.semantic_k
        self.show_sources = os.environ.get("SHOW_SOURCES", "").strip().lower() == "true"
        self.langsmith_dataset = os.environ.get("LANGSMITH_DATASET", "").strip()
        self.ragas_llm_model = os.environ.get("RAGAS_LLM_MODEL", "").strip()
        ragas_provider = os.environ.get("RAGAS_EMBEDDING_PROVIDER", "").strip()
        self.ragas_embedding_provider = ragas_provider or self.embedding_provider
        if self.ragas_embedding_provider not in _PROVIDERS:
            logger.info("Неверное значение RAGAS_EMBEDDING_PROVIDER")
            raise SystemExit(
                "RAGAS_EMBEDDING_PROVIDER должно быть openai или huggingface"
            )
        self.ragas_embedding_model = os.environ.get("RAGAS_EMBEDDING_MODEL", "").strip()

    def _required(self, name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            logger.info("Не задана переменная %s", name)
            raise SystemExit(f"Не задана переменная {name}")
        return value

    def _choice(self, name: str, allowed: set[str]) -> str:
        value = self._required(name)
        if value not in allowed:
            logger.info("Неверное значение %s", name)
            raise SystemExit(f"{name} должно быть одним из: {', '.join(sorted(allowed))}")
        return value

    def _positive_int(self, name: str) -> int:
        raw = self._required(name)
        if not raw.isdigit() or int(raw) < 1:
            logger.info("Неверное значение %s", name)
            raise SystemExit(f"{name} должно быть целым числом больше нуля")
        return int(raw)

    def _weight(self, name: str) -> float:
        raw = self._required(name)
        try:
            value = float(raw)
        except ValueError:
            value = -1
        if value < 0:
            logger.info("Неверное значение %s", name)
            raise SystemExit(f"{name} должно быть числом не меньше нуля")
        return value
