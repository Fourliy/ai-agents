import json
import logging
import re
from datetime import date
from decimal import Decimal, DecimalException
from math import isfinite
from pathlib import Path

import httpx
from fastmcp import FastMCP

_CATALOG = Path(__file__).with_name("data") / "bank_products.json"
_SEARCH_FIELDS = ("type", "name", "description", "conditions", "promotions", "tags")
_RATES_URL = "https://www.cbr-xml-daily.ru/daily_json.js"
_CBR_PROVIDER = "https://api.frankfurter.dev/v2/providers/CBR"
_RATE_ERRORS = (httpx.HTTPError, KeyError, ValueError, TypeError, DecimalException)

logger = logging.getLogger(__name__)
mcp = FastMCP("mcp-bank-agent")


def _normalize(text: str) -> str:
    return text.casefold().replace("ё", "е")


@mcp.tool(annotations={"readOnlyHint": True})
def search_products(query: str) -> dict[str, list[dict]]:
    """Ищет продукты Сбера в каталоге по типу, названию, описанию, условиям и акциям.

    Передайте название или несколько ключевых слов, например «дебетовая карта кешбэк».
    Возвращает список совпадений со ссылками на страницы банка.
    """
    words = re.findall(r"\w+", _normalize(query.replace("_", " ")))
    if not words:
        return {"products": []}

    products = json.loads(_CATALOG.read_text(encoding="utf-8"))
    matches = []
    for product in products:
        fields = [product.get(field) for field in _SEARCH_FIELDS]
        text = _normalize(json.dumps(fields, ensure_ascii=False).replace("_", " "))
        if all(word in text for word in words):
            matches.append(product)
    return {"products": matches}


@mcp.tool(annotations={"readOnlyHint": True})
def deposit_income(amount: float, annual_rate_percent: float, months: int) -> dict[str, str]:
    """Считает доход по вкладу без капитализации: сумма, годовая ставка и срок в месяцах.

    Пример: 100000 рублей под 13,5% на 4 месяца.
    Ставку берите из вопроса или из результата search_products, не придумывайте её.
    """
    if not isfinite(amount) or amount <= 0:
        return {"error": "Укажите положительную сумму вклада."}
    if not isfinite(annual_rate_percent) or annual_rate_percent < 0:
        return {"error": "Укажите неотрицательную годовую ставку в процентах."}
    if months <= 0:
        return {"error": "Укажите срок вклада в целых месяцах больше нуля."}
    principal = Decimal(str(amount))
    income = principal * Decimal(str(annual_rate_percent)) / Decimal(100) * months / Decimal(12)
    return {
        "amount": f"{principal:.2f}",
        "annual_rate_percent": str(annual_rate_percent),
        "months": str(months),
        "income": f"{income:.2f}",
        "total": f"{principal + income:.2f}",
        "method": "простые проценты, без капитализации",
    }


@mcp.tool(annotations={"readOnlyHint": True})
async def currency_converter(
    amount: float, from_currency: str, to_currency: str
) -> dict[str, str]:
    """Конвертирует сумму по опубликованным курсам ЦБ РФ через RUB.

    Передайте коды валют, например USD, EUR или RUB. Для запроса курса укажите
    amount=1; для конвертации передайте всю сумму из вопроса.
    """
    if not isfinite(amount) or amount < 0:
        return {"error": "Укажите конечную неотрицательную сумму."}
    source, target = from_currency.strip().upper(), to_currency.strip().upper()
    if not all(re.fullmatch("[A-Z]{3}", code) for code in (source, target)):
        return {"error": "Укажите трёхбуквенные коды валют, например USD и RUB."}
    codes = {source, target} - {"RUB"}
    try:
        async with httpx.AsyncClient(timeout=6) as client:
            try:
                rates, rate_date = await _daily_rates(client, codes)
                source_url = _RATES_URL
            except _RATE_ERRORS as exc:
                logger.warning(
                    "Основной источник курсов недоступен (%s), запрос к Frankfurter/CBR",
                    type(exc).__name__,
                )
                rates, rate_date = await _backup_rates(client, codes)
                source_url = _CBR_PROVIDER
        rates["RUB"] = Decimal(1)
        missing = sorted(codes - rates.keys())
        if missing:
            return {"error": f"В данных ЦБ нет курса для: {', '.join(missing)}."}
        rate = rates[source] / rates[target]
        converted = Decimal(str(amount)) * rate
        return {
            "amount": str(amount),
            "from_currency": source,
            "to_currency": target,
            "rate": f"{rate:.8g}",
            "converted_amount": f"{converted:.2f}",
            "rate_date": rate_date.isoformat(),
            "source_url": source_url,
        }
    except _RATE_ERRORS:
        return {"error": "Не удалось получить курсы ЦБ РФ. Попробуйте позже."}


def _positive_rate(value: Decimal) -> Decimal:
    if not value.is_finite() or value <= 0:
        raise ValueError("Некорректный курс валюты")
    return value


async def _daily_rates(
    client: httpx.AsyncClient, codes: set[str]
) -> tuple[dict[str, Decimal], date]:
    response = await client.get(_RATES_URL, timeout=3)
    response.raise_for_status()
    payload = response.json(parse_float=Decimal)
    quotes = payload["Valute"]
    if not isinstance(quotes, dict) or not quotes:
        raise ValueError("Пустой справочник курсов")
    rates = {
        code: _positive_rate(Decimal(quotes[code]["Value"]) / quotes[code]["Nominal"])
        for code in codes
        if code in quotes
    }
    return rates, date.fromisoformat(payload["Date"][:10])


async def _backup_rates(
    client: httpx.AsyncClient, codes: set[str]
) -> tuple[dict[str, Decimal], date]:
    # Берём прямые котировки к RUB: обратные курсы у провайдера округлены.
    rates = {}
    rate_date = None
    for code in codes:
        response = await client.get(f"{_CBR_PROVIDER}/rate/{code}/RUB")
        if response.status_code in (404, 422):
            continue
        response.raise_for_status()
        quote = response.json(parse_float=Decimal)
        if quote["base"] != code or quote["quote"] != "RUB":
            raise ValueError("Неожиданная валютная пара")
        day = date.fromisoformat(quote["date"])
        if rate_date is not None and day != rate_date:
            raise ValueError("Котировки за разные даты")
        rate_date = day
        rates[code] = _positive_rate(Decimal(quote["rate"]))
    return rates, rate_date or date.today()


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8000)
