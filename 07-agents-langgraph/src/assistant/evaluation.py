import asyncio
import json
import math
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from uuid import uuid4

from langsmith import Client

from assistant.agent import Agent, agent_answer
from assistant.config import Config

_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "answer_similarity",
    "context_recall",
    "context_precision",
)
_LABELS = {
    "faithfulness": "Обоснованность (нет галлюцинаций)",
    "answer_relevancy": "Релевантность ответа",
    "answer_correctness": "Правильность ответа",
    "answer_similarity": "Похожесть на эталон",
    "context_recall": "Полнота контекста",
    "context_precision": "Точность поиска",
}
_TIMEOUT = 180


def _allow_ragas_import() -> None:
    # ragas 0.3.3 импортирует Vertex при загрузке, а в текущем langchain-community его нет.
    import langchain_community.llms as llms

    if "langchain_community.chat_models.vertexai" not in sys.modules:
        module = types.ModuleType("langchain_community.chat_models.vertexai")

        class ChatVertexAI:
            pass

        module.ChatVertexAI = ChatVertexAI
        sys.modules["langchain_community.chat_models.vertexai"] = module
    if not hasattr(llms, "VertexAI"):

        class VertexAI:
            pass

        llms.VertexAI = VertexAI


async def evaluate_dataset(config: Config, agent: Agent) -> str:
    if not config.ragas_llm_model or not config.ragas_embedding_model:
        return "Не заданы RAGAS_LLM_MODEL или RAGAS_EMBEDDING_MODEL."
    if not config.langsmith_dataset:
        return "Не задана переменная LANGSMITH_DATASET."

    async def target(inputs: dict) -> dict:
        question = str(inputs.get("question", "")).strip()
        thread_id = f"eval-{uuid4()}"
        answer, sources = await agent_answer(agent, question, thread_id)
        return {"answer": answer, "documents": sources}

    client = Client()
    experiment_results = await client.aevaluate(
        target,
        data=config.langsmith_dataset,
        experiment_prefix="agent-ragas",
        max_concurrency=0,
    )
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []
    run_ids: list[str] = []
    async for result in experiment_results:
        run = result["run"]
        example = result["example"]
        outputs = run.outputs or {}
        answer = str(outputs.get("answer") or "").strip()
        if not answer or run.error:
            continue
        example_outputs = example.outputs or {}
        questions.append(str((example.inputs or {}).get("question", "")))
        answers.append(answer)
        contexts.append(_contexts(outputs.get("documents") or []))
        ground_truths.append(
            str(example_outputs.get("answer") or example_outputs.get("ground_truth") or "")
        )
        run_ids.append(str(run.id))
    if not questions:
        return "В датасете LangSmith нет примеров. Сначала выполните make dataset-upload."

    scores = await asyncio.to_thread(
        _scores_in_subprocess,
        {
            "questions": questions,
            "answers": answers,
            "contexts": contexts,
            "ground_truths": ground_truths,
        },
    )
    local_judge = "/" not in config.ragas_llm_model
    judge_line = (
        "Судья: локальная модель, без запросов в OpenRouter."
        if local_judge
        else f"Судья: {config.ragas_llm_model}."
    )
    lines = [
        "✅ Evaluation завершен!",
        "",
        f"📊 Датасет: {config.langsmith_dataset}",
        f"📝 Примеров обработано: {len(questions)}",
        judge_line,
        "",
        "🎯 RAGAS Метрики:",
    ]
    for name in _METRIC_NAMES:
        values = scores.get(name) or []
        numbers = [_number(value) for value in values]
        valid = [value for value in numbers if value is not None]
        mean = sum(valid) / len(valid) if valid else None
        mark = _mark(mean)
        shown = f"{mean:.3f}" if mean is not None else "nan"
        lines.append(f"{mark} {_LABELS[name]}: {shown}")
        for index, run_id in enumerate(run_ids):
            score = numbers[index] if index < len(numbers) else None
            if score is None or not run_id:
                continue
            client.create_feedback(
                run_id=run_id,
                key=name,
                score=score,
                comment=f"RAGAS metric: {name}",
            )
    return "\n".join(lines)


def _scores_in_subprocess(payload: dict) -> dict[str, list]:
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", delete=False, encoding="utf-8"
    ) as handle:
        json.dump(payload, handle, ensure_ascii=False)
        path = handle.name
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "assistant.evaluation", "score", path],
            check=False,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
        )
    finally:
        Path(path).unlink(missing_ok=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(detail[-500:] or "Не удалось посчитать метрики RAGAS")
    return json.loads(completed.stdout)


def _ragas_scores(payload: dict) -> dict[str, list]:
    # ragas вызывает nest_asyncio.apply() при импорте. На Python 3.14 это ломает
    # asyncio.timeout, и каждая метрика становится nan. В отдельном процессе цикл
    # не запущен, поэтому вложенный цикл не нужен.
    import nest_asyncio

    nest_asyncio.apply = lambda *args, **kwargs: None
    _allow_ragas_import()
    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from assistant.embeddings import create_embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        AnswerSimilarity,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    config = Config()
    local_judge = "/" not in config.ragas_llm_model
    dataset = Dataset.from_dict(
        {
            "question": payload["questions"],
            "answer": payload["answers"],
            "contexts": payload["contexts"],
            "ground_truth": payload["ground_truths"],
        }
    )
    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=config.ragas_llm_model,
            temperature=0,
            api_key="ollama" if local_judge else config.api_key,
            base_url=config.embedding_base_url if local_judge else config.base_url,
            timeout=600,
            max_tokens=400 if local_judge else 1600,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        create_embeddings(
            config.ragas_embedding_provider,
            config.ragas_embedding_model,
            config,
        )
    )
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(strictness=1),
            AnswerCorrectness(),
            AnswerSimilarity(),
            ContextRecall(),
            ContextPrecision(),
        ],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=600, max_workers=1, max_wait=20, max_retries=1),
    )
    scores: dict[str, list] = {}
    for name in _METRIC_NAMES:
        try:
            raw_scores = result[name]
        except KeyError:
            scores[name] = []
            continue
        scores[name] = [_number(score) for score in raw_scores]
    return scores


def _contexts(documents: list) -> list[str]:
    contexts: list[str] = []
    for document in documents:
        if hasattr(document, "page_content"):
            contexts.append(document.page_content)
        elif isinstance(document, dict):
            contexts.append(str(document.get("page_content", document)))
        else:
            contexts.append(str(document))
    return contexts


def _number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _mark(score: float | None) -> str:
    if score is None:
        return "⚪"
    if score >= 0.8:
        return "🟢"
    if score >= 0.6:
        return "🟡"
    return "🔴"


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "score":
        payload = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        json.dump(_ragas_scores(payload), sys.stdout, ensure_ascii=False)
        return
    raise SystemExit("Запускайте оценку командой бота /evaluate_dataset")


if __name__ == "__main__":
    main()
