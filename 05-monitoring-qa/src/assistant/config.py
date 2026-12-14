import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class Config:
    def __init__(self) -> None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        self.token = self._required("TELEGRAM_TOKEN")
        self.api_key = self._required("OPENAI_API_KEY")
        self.base_url = self._required("OPENAI_BASE_URL")
        self.llm_model = self._required("MODEL")
        self.query_model = self._required("MODEL_QUERY_TRANSFORM")
        self.embedding_model = self._required("EMBEDDING_MODEL")
        self.embedding_base_url = (
            os.environ.get("EMBEDDING_BASE_URL", "").strip() or self.base_url
        )
        self.retriever_k = self._retriever_k()
        self.show_sources = os.environ.get("SHOW_SOURCES", "").strip().lower() == "true"
        self.langsmith_dataset = os.environ.get("LANGSMITH_DATASET", "").strip()
        self.ragas_llm_model = os.environ.get("RAGAS_LLM_MODEL", "").strip()
        self.ragas_embedding_model = os.environ.get("RAGAS_EMBEDDING_MODEL", "").strip()

    def _required(self, name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            logger.info("Не задана переменная %s", name)
            raise SystemExit(f"Не задана переменная {name}")
        return value

    def _retriever_k(self) -> int:
        raw = self._required("RETRIEVER_K")
        if not raw.isdigit() or int(raw) < 1:
            logger.info("Неверное значение RETRIEVER_K")
            raise SystemExit("RETRIEVER_K должно быть целым числом больше нуля")
        return int(raw)
