from __future__ import annotations

from pydantic import BaseModel


class CompletionReport(BaseModel):
    expected: list[str]
    completed: list[str]

    @property
    def missing(self) -> list[str]:
        completed = set(self.completed)
        return [e for e in self.expected if e not in completed]

    @property
    def unexpected(self) -> list[str]:
        expected = set(self.expected)
        return [c for c in self.completed if c not in expected]

    @property
    def all_complete(self) -> bool:
        return not self.missing


def check(expected: list[str], completed: list[str]) -> CompletionReport:
    return CompletionReport(expected=expected, completed=completed)
