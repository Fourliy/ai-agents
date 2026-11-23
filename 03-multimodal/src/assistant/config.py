import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_OLLAMA_API_KEY = "ollama"


class Config:
    def __init__(self) -> None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        self.token = self._required("TELEGRAM_BOT_TOKEN")
        self.system_prompt = self._required("SYSTEM_PROMPT")
        self.provider = self._required("LLM_PROVIDER")
        if self.provider not in ("openrouter", "ollama"):
            logger.info("Неверное значение LLM_PROVIDER")
            raise SystemExit("Неверное значение LLM_PROVIDER")
        openrouter_key = self._required("OPENROUTER_API_KEY")
        openrouter_model = self._required("OPENROUTER_MODEL")
        openrouter_vision = self._required("OPENROUTER_VISION_MODEL")
        ollama_base_url = self._required("OLLAMA_BASE_URL")
        ollama_model = self._required("OLLAMA_MODEL")
        ollama_vision = self._required("OLLAMA_VISION_MODEL")
        if self.provider == "openrouter":
            self.base_url = _OPENROUTER_BASE_URL
            self.api_key = openrouter_key
            self.model = openrouter_model
            self.vision_model = openrouter_vision
        else:
            self.base_url = ollama_base_url
            self.api_key = _OLLAMA_API_KEY
            self.model = ollama_model
            self.vision_model = ollama_vision

    def _required(self, name: str) -> str:
        value = os.environ.get(name, "").strip()
        if not value:
            logger.info("Не задана переменная %s", name)
            raise SystemExit(f"Не задана переменная {name}")
        return value
