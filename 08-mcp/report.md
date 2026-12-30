# Отчёт о разработке

## Спринт 6: каталог для MCP

В [каталог](mcp/mcp-bank-agent/data/bank_products.json) добавлены 7 продуктов Сбера пяти типов: вклады, кредиты, дебетовые карты, кредитные карты и счета. У каждой записи есть ссылка на официальный источник. Проверено, что JSON читается, все пять типов присутствуют и идентификаторы уникальны.

## Advanced RAG

Telegram-бот отвечает на вопросы по документам Сбербанка. Перед поиском вопрос переписывается с учётом истории чата. Оценка качества сделана командой `/evaluate_dataset` по датасету `06-rag-qa-dataset` (4 примера).

## Общая конфигурация

Во всех трёх экспериментах менялся только `RETRIEVAL_MODE`. Остальные настройки были одинаковыми.

| Параметр | Значение |
| --- | --- |
| LLM ответа, переписывания запроса и судьи RAGAS | `nvidia/nemotron-3.5-lightning` |
| Эмбеддинги индекса и RAGAS | `huggingface`, `intfloat/multilingual-e5-base`, CPU |
| Индекс | 369 документов: справка JSON + чанки двух PDF |
| `SEMANTIC_RETRIEVER_K` | 10 |
| `BM25_RETRIEVER_K` | 10 |
| `ENSEMBLE_SEMANTIC_WEIGHT` / `ENSEMBLE_BM25_WEIGHT` | 0.5 / 0.5 |
| `CROSS_ENCODER_MODEL` | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| `RERANKER_TOP_K` | 3 |
| Датасет | `06-rag-qa-dataset` |

## Эксперименты

### semantic

`RETRIEVAL_MODE=semantic`. Поиск только векторный, в контекст идут 10 ближайших чанков.

### hybrid

`RETRIEVAL_MODE=hybrid`. Semantic и BM25 объединяются через `EnsembleRetriever` с весами 0.5 / 0.5. Каждый ретривер берёт по 10 кандидатов.

### hybrid_reranker

`RETRIEVAL_MODE=hybrid_reranker`. Сначала тот же hybrid, затем cross-encoder переставляет кандидатов и оставляет 3 лучших чанка.

## Метрики RAGAS

| Режим | Faithfulness | Answer Relevancy | Correctness | Answer Similarity | Context Recall | Context Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| semantic | 0.950 | 0.481 | 0.742 | 0.906 | 1.000 | 0.930 |
| hybrid | 0.950 | 0.462 | 0.582 | 0.904 | 1.000 | 0.763 |
| hybrid_reranker | 1.000 | 0.411 | 0.795 | 0.904 | 1.000 | 1.000 |

## Вывод

Лучшую конфигурацию показал режим `hybrid_reranker`. Context Recall во всех режимах равен 1.000: нужный фрагмент поиск находит. Разница видна в точности контекста и качестве ответа. У `hybrid` без reranker Context Precision упал до 0.763, Correctness — до 0.582. Cross-encoder отсёк лишние чанки, оставил 3 наиболее релевантных, и Context Precision вырос до 1.000. Вместе с этим выросли Faithfulness до 1.000 и Correctness до 0.795.

Гипотеза задания подтверждается: Cross-Encoder улучшил Context Precision за счёт более точной оценки релевантности.

Answer Relevancy низкая во всех трёх режимах (0.411–0.481). Это ограничение генерации, а не retrieval: на вопросы «какой пункт?» бот отвечает коротко, например «Пункт 30.», и RAGAS не может восстановить исходный вопрос по такому ответу. Для этой задачи retrieval лучше закрывает `hybrid_reranker`; релевантность ответа поднимается правкой промпта, чтобы модель называла пункт вместе с темой вопроса.
