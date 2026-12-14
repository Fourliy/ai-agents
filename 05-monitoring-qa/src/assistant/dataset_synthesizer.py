import json
import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import Client

from assistant.config import Config

_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / "data"
_DATASET_PATH = _ROOT / "datasets" / "05-rag-qa-dataset.json"
_HELP_JSON = "sberbank_help_documents.json"
_CHUNKS_PER_PDF = 2
_CHUNK_SIZE = 1500
_CHUNK_OVERLAP = 0
_MIN_CHARS = 100
_TIMEOUT = 60

_PROMPT = """
Ты эксперт по созданию вопросно-ответных пар для оценки RAG систем.
На основе предоставленного текста создай {num_questions} вопрос,
на который можно ответить используя этот текст.

Вопрос должен быть реалистичным, конкретным и на русском языке.
Для вопроса создай краткий точный ответ на основе текста.

ВАЖНО: Верни ТОЛЬКО валидный JSON без дополнительного текста:
{{
  "qa_pairs": [
    {{"question": "...", "answer": "..."}}
  ]
}}

Текст:
{chunk_text}
"""


def build(config: Config) -> None:
    pairs = _synthesize(config) + _ready_pairs()
    pairs = _dedupe(pairs)
    _DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    _DATASET_PATH.write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Сохранено {len(pairs)} пар в {_DATASET_PATH}")


def upload(config: Config) -> None:
    if not _DATASET_PATH.exists():
        raise SystemExit(f"Нет файла {_DATASET_PATH}. Сначала выполните make dataset.")
    pairs = json.loads(_DATASET_PATH.read_text(encoding="utf-8"))
    name = config.langsmith_dataset or "05-rag-qa-dataset"
    client = Client()
    found = list(client.list_datasets(dataset_name=name))
    if found:
        dataset_id = found[0].id
    else:
        dataset = client.create_dataset(
            dataset_name=name,
            description="Вопросы и ответы для оценки качества RAG систем",
        )
        dataset_id = dataset.id
    existing = {
        example.inputs.get("question")
        for example in client.list_examples(dataset_id=dataset_id)
        if example.inputs
    }
    examples = []
    for pair in pairs:
        question = pair["question"]
        if question in existing:
            continue
        examples.append(
            {
                "inputs": {"question": question},
                "outputs": {"answer": pair["ground_truth"]},
                "metadata": {
                    **pair.get("metadata", {}),
                    "contexts": pair.get("contexts", []),
                },
            }
        )
    if examples:
        client.create_examples(dataset_id=dataset_id, examples=examples)
    print(
        f"Датасет '{name}': новых {len(examples)}, уже было {len(existing)}"
    )


def _synthesize(config: Config) -> list[dict]:
    llm = ChatOpenAI(
        model=config.llm_model,
        temperature=0.7,
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=_TIMEOUT,
    )
    pairs: list[dict] = []
    for chunk in _sample_chunks():
        content = _ask(llm, chunk.page_content[:2000])
        if content is None:
            continue
        for item in content.get("qa_pairs", []):
            question = str(item.get("question", "")).strip()
            answer = str(item.get("answer", "")).strip()
            if not question or not answer:
                continue
            source = chunk.metadata.get("source", "unknown")
            pairs.append(
                {
                    "question": question,
                    "ground_truth": answer,
                    "contexts": [chunk.page_content],
                    "metadata": {
                        "source": Path(str(source)).name,
                        "page": chunk.metadata.get("page", -1),
                    },
                }
            )
    print(f"Синтезировано {len(pairs)} пар")
    return pairs


def _ask(llm: ChatOpenAI, chunk_text: str) -> dict | None:
    try:
        response = llm.invoke(_PROMPT.format(num_questions=1, chunk_text=chunk_text))
        raw = response.content if isinstance(response.content, str) else str(response.content)
        return json.loads(_json_text(raw))
    except Exception as exc:
        print(f"Чанк пропущен: {exc}")
        return None


def _json_text(content: str) -> str:
    text = content.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1].strip()
            if text.startswith("json"):
                text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _sample_chunks() -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
    )
    picked: list[Document] = []
    for path in sorted(_DATA.glob("*.pdf")):
        pages = PyPDFLoader(str(path)).load()
        chunks = [
            chunk
            for chunk in splitter.split_documents(pages)
            if len(chunk.page_content.strip()) >= _MIN_CHARS
        ]
        if not chunks:
            continue
        if len(chunks) == 1:
            picked.extend(chunks)
            continue
        picked.append(chunks[0])
        picked.append(chunks[len(chunks) // 2])
    print(f"Выбрано {len(picked)} чанков из PDF")
    return picked[: _CHUNKS_PER_PDF * len(list(_DATA.glob("*.pdf")))]


def _ready_pairs() -> list[dict]:
    pairs: list[dict] = []
    for path in sorted(_DATA.glob("*.json")):
        if path.name == _HELP_JSON:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            question = str(item.get("question", "")).strip()
            answer = str(item.get("ground_truth") or item.get("answer") or "").strip()
            if not question or not answer:
                continue
            contexts = item.get("contexts") or []
            pairs.append(
                {
                    "question": question,
                    "ground_truth": answer,
                    "contexts": contexts,
                    "metadata": item.get("metadata") or {"source": path.name},
                }
            )
    if pairs:
        print(f"Загружено готовых пар: {len(pairs)}")
    return pairs


def _dedupe(pairs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for pair in pairs:
        question = pair["question"]
        if question in seen:
            continue
        seen.add(question)
        unique.append(pair)
    return unique


def main() -> None:
    config = Config()
    if len(sys.argv) > 1 and sys.argv[1] == "upload":
        upload(config)
        return
    build(config)


if __name__ == "__main__":
    main()
