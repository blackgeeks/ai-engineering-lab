"""Tools an agent can call: JSON schemas built from type hints, arguments checked before the call."""
import inspect
import json
import math
import types
from collections.abc import Callable
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

Schema = dict[str, Any]

SIMPLE = {str: "string", int: "integer", float: "number", bool: "boolean"}


class ToolError(Exception):
    """A call the model got wrong. The message is meant to be sent back to it."""


def schema_for(hint: Any) -> Schema:
    """JSON schema for one type hint. Unsupported hints raise TypeError."""
    origin, args = get_origin(hint), get_args(hint)
    if hint in SIMPLE:
        return {"type": SIMPLE[hint]}
    if hint is list:
        return {"type": "array"}
    if hint is dict:
        return {"type": "object"}
    if origin is list:
        return {"type": "array", "items": schema_for(args[0])}
    if origin is dict and args[0] is str:
        return {"type": "object", "additionalProperties": schema_for(args[1])}
    if origin is Literal and all(type(a) in (str, int, bool) for a in args):
        kinds = {SIMPLE[type(a)] for a in args}
        return {"enum": list(args)} | ({"type": kinds.pop()} if len(kinds) == 1 else {})
    if origin in (Union, types.UnionType):
        others = [a for a in args if a is not type(None)]
        if len(others) == 1 and len(args) == 2:
            return {"anyOf": [schema_for(others[0]), {"type": "null"}]}
    raise TypeError(f"unsupported type hint: {hint!r}")


def _json_type(value: Any) -> str:
    """Name of a value's JSON type, for error messages."""
    if value is None:
        return "null"
    for kind, name in {**SIMPLE, list: "array", dict: "object"}.items():
        if type(value) is kind:
            return name
    return type(value).__name__


def _same(option: Any, value: Any) -> bool:
    """JSON equality: 1 equals 1.0, but not true (which Python would accept)."""
    if isinstance(option, bool) or isinstance(value, bool):
        return option is value
    return type(value) in (str, int, float) and option == value


def validate(value: Any, schema: Schema, path: str, errors: list[str]) -> Any:
    """Check a value against a schema from schema_for, adding any problems to errors.

    Returns the value converted to what the function expects: 2.0 becomes 2 for an integer,
    and 2 becomes 2.0 for a number.
    """
    if "anyOf" in schema:
        return None if value is None else validate(value, schema["anyOf"][0], path, errors)
    if "enum" in schema:
        for option in schema["enum"]:
            if _same(option, value):
                return option
        errors.append(f"{path}: must be one of {json.dumps(schema['enum'])}")
        return value

    expected = schema["type"]
    if expected == "integer" and type(value) is float and value.is_integer():
        return int(value)
    if expected == "number" and type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            errors.append(f"{path}: must be a finite number")
        return number
    if _json_type(value) != expected:
        errors.append(f"{path}: expected {expected}, got {_json_type(value)}")
        return value
    if expected == "array" and "items" in schema:
        return [validate(v, schema["items"], f"{path}[{i}]", errors) for i, v in enumerate(value)]
    if expected == "object" and "additionalProperties" in schema:
        return {k: validate(v, schema["additionalProperties"], f"{path}.{k}", errors) for k, v in value.items()}
    return value


class Tool:
    """A function plus the schema that describes its arguments."""

    def __init__(self, function: Callable[..., Any]):
        self.function = function
        self.name = function.__name__
        self.description = inspect.getdoc(function) or ""
        if not self.description:
            raise ValueError(f"{self.name} needs a docstring: it is how the model knows what the tool does")

        hints = get_type_hints(function)
        properties: dict[str, Schema] = {}
        required: list[str] = []
        for name, parameter in inspect.signature(function).parameters.items():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise TypeError(f"{self.name}: parameter {name!r} cannot be passed by name")
            if name not in hints:
                raise TypeError(f"{self.name}: parameter {name!r} needs a type hint")
            properties[name] = schema_for(hints[name])
            if parameter.default is parameter.empty:
                required.append(name)
        self.input_schema: Schema = {"type": "object", "properties": properties,
                                     "required": required, "additionalProperties": False}

    def spec(self) -> Schema:
        """What to send to a model so it can choose and call this tool."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    def check(self, arguments: Any) -> dict[str, Any]:
        """Validated keyword arguments, or a ToolError listing every problem at once."""
        if not isinstance(arguments, dict):
            raise ToolError(f"{self.name}: arguments must be an object, got {_json_type(arguments)}")
        properties = self.input_schema["properties"]
        errors = [f"{name}: missing" for name in self.input_schema["required"] if name not in arguments]
        checked = {}
        for name, value in arguments.items():
            if name in properties:
                checked[name] = validate(value, properties[name], name, errors)
            else:
                errors.append(f"{name}: unknown argument")
        if errors:
            raise ToolError(f"{self.name}: invalid arguments: " + "; ".join(errors))
        return checked


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, function: Callable[..., Any]) -> Callable[..., Any]:
        """Add a function as a tool. Works as a decorator and returns the function unchanged."""
        tool = Tool(function)
        if tool.name in self._tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool
        return function

    def specs(self) -> list[Schema]:
        return [tool.spec() for tool in self._tools.values()]

    def call(self, name: str, arguments: Any) -> Any:
        """Run a tool with arguments from a model. Errors raised by the tool itself pass through."""
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool {name!r}; available: {', '.join(self._tools) or 'none'}")
        return tool.function(**tool.check(arguments))
