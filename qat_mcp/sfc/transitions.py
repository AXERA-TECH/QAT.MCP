"""Declarative stage re-entry rules."""

from dataclasses import dataclass
from typing import Any

HANDOFF_PROBE_UNAVAILABLE = "handoff_probe_unavailable"


@dataclass(frozen=True)
class Route:
    id: str
    source: str
    target: str
    on: str
    codes: tuple[str, ...]
    scopes: tuple[str, ...]
    confirm: bool
    category: str | None
    config_scopes: tuple[str, ...] = ()
    exclude_config_scopes: tuple[str, ...] = ()

    @classmethod
    def load(cls, raw: dict[str, Any], stages: list[str]) -> "Route":
        identifier, source, target, on = (raw[key] for key in ("id", "from", "to", "on"))
        codes, scopes = raw.get("finding_codes", []), raw.get("finding_scopes", [])
        config_scopes = raw.get("finding_config_scopes", [])
        excluded = raw.get("exclude_config_scopes", [])
        confirm, category = raw.get("require_confirm", False), raw.get("diagnosis_category")
        if (
            not isinstance(identifier, str)
            or not identifier
            or source not in [*stages, "*"]
            or target not in stages
            or (source != "*" and stages.index(target) > stages.index(source))
            or on
            not in {
                "checkpoint_failed",
                "gate_failed",
                "handoff_invalidated",
                HANDOFF_PROBE_UNAVAILABLE,
                "manual",
            }
            or type(confirm) is not bool
            or (on == HANDOFF_PROBE_UNAVAILABLE and not confirm)
            or (
                on == "manual"
                and (not confirm or source == "*" or category != target.split("_")[0])
            )
            or (on != "manual" and category is not None)
            or any(
                not isinstance(items, list) or not all(isinstance(x, str) and x for x in items)
                for items in (codes, scopes, config_scopes, excluded)
            )
            or (
                on in {"checkpoint_failed", "gate_failed"}
                and not (codes or scopes or config_scopes)
            )
        ):
            raise ValueError(f"Invalid route {identifier}")
        return cls(
            identifier,
            source,
            target,
            on,
            tuple(codes),
            tuple(scopes),
            confirm,
            category,
            tuple(config_scopes),
            tuple(excluded),
        )

    def public(self) -> dict[str, Any]:
        return (
            {
                "id": self.id,
                "from": self.source,
                "to": self.target,
                "on": self.on,
                "manual": self.on == "manual",
                "require_confirm": self.confirm,
                "requires_diagnosis": self.category is not None,
                "diagnosis_category": self.category,
                "finding_codes": list(self.codes),
                "finding_scopes": list(self.scopes),
            }
            | ({"finding_config_scopes": list(self.config_scopes)} if self.config_scopes else {})
            | (
                {"exclude_config_scopes": list(self.exclude_config_scopes)}
                if self.exclude_config_scopes
                else {}
            )
        )

    def matches(self, finding: str | dict) -> bool:
        if isinstance(finding, str):
            return finding in self.codes
        if not isinstance(finding, dict):
            return False
        scope = finding.get("scope")
        if scope == "config":
            config_scope = finding.get("config_scope")
            if config_scope in self.exclude_config_scopes:
                return False
            if config_scope in self.config_scopes:
                return True
        return finding.get("code") in self.codes or scope in self.scopes
