import json
from typing import Literal, Optional

import pytest

from agent.registry import ToolError, ToolRegistry, schema_for


def make_registry() -> tuple[ToolRegistry, list[dict]]:
    """A registry with one tool that records what it was called with."""
    registry, calls = ToolRegistry(), []

    @registry.register
    def book(city: str, nights: int, budget: float = 100.0, room: Literal["single", "double"] = "single",
             tags: list[str] | None = None) -> str:
        """Book a hotel room."""
        calls.append({"city": city, "nights": nights, "budget": budget, "room": room, "tags": tags})
        return f"{city}:{nights}"

    return registry, calls


def test_spec_is_built_from_the_signature_and_docstring():
    (spec,) = make_registry()[0].specs()
    assert spec == {
        "name": "book",
        "description": "Book a hotel room.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "nights": {"type": "integer"},
                "budget": {"type": "number"},
                "room": {"enum": ["single", "double"], "type": "string"},
                "tags": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
            },
            "required": ["city", "nights"],
            "additionalProperties": False,
        },
    }
    json.dumps(spec)  # it must be sendable to a model


def test_valid_call_runs_with_converted_numbers_and_defaults():
    registry, calls = make_registry()
    assert registry.call("book", {"city": "Oslo", "nights": 2.0, "budget": 80}) == "Oslo:2"
    assert calls == [{"city": "Oslo", "nights": 2, "budget": 80.0, "room": "single", "tags": None}]
    assert type(calls[0]["nights"]) is int and type(calls[0]["budget"]) is float


def test_every_problem_is_reported_and_the_tool_does_not_run():
    registry, calls = make_registry()
    with pytest.raises(ToolError) as error:
        registry.call("book", {"nights": "2", "room": "suite", "tags": ["a", 5], "pets": 1})
    for problem in ("city: missing", "nights: expected integer, got string",
                    'room: must be one of ["single", "double"]', "tags[1]: expected string, got integer",
                    "pets: unknown argument"):
        assert problem in str(error.value)
    assert calls == []


@pytest.mark.parametrize("nights", [True, 2.5, None, "2", float("nan")])
def test_integers_are_strict(nights):
    registry, calls = make_registry()
    with pytest.raises(ToolError, match="nights: expected integer"):
        registry.call("book", {"city": "Oslo", "nights": nights})
    assert calls == []


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), 10**400])
def test_numbers_must_be_finite(budget):
    with pytest.raises(ToolError, match="budget: must be a finite number"):
        make_registry()[0].call("book", {"city": "Oslo", "nights": 1, "budget": budget})


def test_booleans_are_not_confused_with_numbers_in_choices():
    registry = ToolRegistry()

    @registry.register
    def pick(level: Literal[0, 1]) -> int:
        """Pick a level."""
        return level

    assert registry.call("pick", {"level": 1.0}) == 1
    with pytest.raises(ToolError, match="level: must be one of"):
        registry.call("pick", {"level": True})


def test_nested_values_and_optional_are_checked():
    registry = ToolRegistry()

    @registry.register
    def total(prices: dict[str, list[float]], note: Optional[str] = None) -> float:
        """Add up prices."""
        return sum(map(sum, prices.values()))

    assert registry.call("total", {"prices": {"a": [1, 2]}, "note": None}) == 3.0
    with pytest.raises(ToolError, match=r"prices\.a\[0\]: expected number, got string"):
        registry.call("total", {"prices": {"a": ["1"]}})


def test_unknown_tool_and_non_object_arguments():
    registry, _ = make_registry()
    with pytest.raises(ToolError, match="unknown tool 'fly'; available: book"):
        registry.call("fly", {})
    with pytest.raises(ToolError, match="arguments must be an object, got array"):
        registry.call("book", ["Oslo", 2])


def test_errors_from_the_tool_itself_are_not_hidden():
    registry = ToolRegistry()

    @registry.register
    def fail() -> None:
        """Always fails."""
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        registry.call("fail", {})


@pytest.mark.parametrize("hint", [set, tuple[int, str], int | str, dict[int, str], Literal[1.5], object])
def test_unsupported_hints_are_rejected(hint):
    with pytest.raises(TypeError, match="unsupported type hint"):
        schema_for(hint)


def test_functions_that_cannot_be_described_are_rejected():
    def no_docstring(x: int): ...

    def no_hint(x):
        """Doc."""

    def variadic(*values: int):
        """Doc."""

    registry = ToolRegistry()
    for function, error in ((no_docstring, ValueError), (no_hint, TypeError), (variadic, TypeError)):
        with pytest.raises(error):
            registry.register(function)
    assert registry.specs() == []


def test_duplicate_names_are_rejected():
    registry, _ = make_registry()

    def book() -> None:
        """Another book."""

    with pytest.raises(ValueError, match="already registered"):
        registry.register(book)
