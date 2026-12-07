import asyncio
import logging
import sys

from assistant.bot import Bot
from assistant.config import Config
from assistant.history import History
from assistant.ledger import Ledger
from assistant.llm import Llm
from assistant.speech import Speech


def main() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger = logging.getLogger("assistant")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    config = Config()
    history = History()
    ledger = Ledger()
    llm = Llm(config)
    speech = Speech()
    bot = Bot(config, history, ledger, llm, speech)
    logger.info(
        "Бот запущен, провайдер %s, модель %s, визуальная модель %s",
        config.provider,
        config.model,
        config.vision_model,
    )
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
