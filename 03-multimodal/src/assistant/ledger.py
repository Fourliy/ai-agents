class Ledger:
    def __init__(self) -> None:
        self._rows: list[dict] = []

    def add(self, row: dict) -> None:
        self._rows.append(row)

    def rows(self) -> list[dict]:
        return list(self._rows)

    def totals(self) -> tuple[float, float, float]:
        income = sum(row["amount"] for row in self._rows if row["direction"] == "доход")
        expense = sum(row["amount"] for row in self._rows if row["direction"] == "расход")
        return income, expense, income - expense
