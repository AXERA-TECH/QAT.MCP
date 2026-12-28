"""Validation shared by knowledge lint and training configuration resolution."""

from math import isfinite
from typing import Any

from jsonschema import Draft202012Validator


def training_config_schema(registry: Any) -> dict[str, dict]:
    if (
        not isinstance(registry, dict)
        or type(registry.get("schema_version")) is not int
        or registry["schema_version"] != 1
    ):
        raise ValueError("Unsupported training-config registry version")
    parameters = registry["parameters"]
    if not isinstance(parameters, dict) or any(
        not isinstance(rule, dict) for rule in parameters.values()
    ):
        raise ValueError("Training-config parameters must contain schema objects")
    Draft202012Validator.check_schema({"type": "object", "properties": parameters})
    return parameters


def valid_training_parameter(rule: dict, value: Any) -> bool:
    types = rule.get("type", ())
    if (type(value) is float and not isfinite(value)) or (
        "integer" in types and value is not None and type(value) is not int
    ):
        return False
    return Draft202012Validator(rule).is_valid(value)
