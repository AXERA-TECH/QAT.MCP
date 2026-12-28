"""Load versioned advisory knowledge and rank matches deterministically."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import yaml
from jsonschema.exceptions import SchemaError

from qat_mcp.core.store import DomainError, confined, encode, hash_value
from qat_mcp.core.training_config import training_config_schema, valid_training_parameter

from .definition import Practice, UniqueKeyLoader

WEIGHTS = {
    "rule_codes": (3.0, "rule_match"),
    "findings": (3.0, "finding_match"),
    "symptoms": (2.0, "symptom_match"),
    "structure_tags": (1.5, "structure_overlap"),
    "model_tags": (1.0, "model_match"),
    "practice_tags": (0.8, "practice_match"),
    "project_tags": (1.2, "project_match"),
}
TAG_GROUPS = {
    "structure_tags": "structure",
    "model_tags": "models",
    "practice_tags": "practices",
    "project_tags": "projects",
    "symptoms": "symptoms",
}
LAYERS = {"structure", "practices", "projects", "stages"}
SELECTOR_FIELDS = {"stages", "subflows", "checkpoints", *WEIGHTS}
PARAMETER_FIELDS = {"suggested_parameters", "training_defaults"}
FRONTMATTER_FIELDS = {
    "id",
    "title",
    "version",
    *SELECTOR_FIELDS,
    *PARAMETER_FIELDS,
    "recipes",
    "qat_scope",
    "prompt_id",
    "promote_to_rule",
    "priority",
}
SCOPE_MODULE_FIELDS = ("include_modules", "exclude_modules", "exclude_roles")
SCOPE_FIELDS = {*SCOPE_MODULE_FIELDS, "applies_to", "forward_change", "required_recipe"}
SCOPE_SELECTORS = {"model_tags": "models", "variants": "variants"}
IDENTIFIER = re.compile(r"[\w-]+(?:\.[\w-]+)*")


def _yaml(source: str) -> Any:
    return yaml.load(source, Loader=UniqueKeyLoader)


def strings(value: Any) -> list[str]:
    """Read tags and codes supplied by a checkpoint."""
    if not isinstance(value, (list, tuple)):
        return []
    return sorted({item for item in value if isinstance(item, str) and item})


def _strings(value: Any) -> list[str]:
    values = strings(value)
    if (
        not isinstance(value, list)
        or len(values) != len(value)
        or any(not item.strip() for item in values)
    ):
        raise ValueError("Expected a list of unique nonempty strings")
    return values


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a mapping with string keys")
    return value


def _check_keys(value: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = value.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown fields in {label}: {', '.join(sorted(unknown))}")


@dataclass(frozen=True)
class KnowledgeQuery:
    stage: str | None = None
    subflow: str | None = None
    checkpoint: str | None = None
    structure_tags: list[str] = field(default_factory=list)
    model_tags: list[str] = field(default_factory=list)
    practice_tags: list[str] = field(default_factory=list)
    project_tags: list[str] = field(default_factory=list)
    symptoms: list[str] = field(default_factory=list)
    rule_codes: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    text: str | None = None
    top_k: int = 5

    def __post_init__(self) -> None:
        if type(self.top_k) is not int or not 1 <= self.top_k <= 20:
            raise DomainError(
                "invalid_argument", "top_k must be between 1 and 20", reason="invalid_query"
            )

    def canonical(self) -> dict[str, Any]:
        return asdict(self) | {name: strings(getattr(self, name)) for name in WEIGHTS}


class KnowledgeRef(TypedDict):
    id: str
    version: int | str
    title: str
    path: str
    score: float
    reasons: list[str]
    snippet: str
    advice: NotRequired[str]


class KnowledgeRouteResult(TypedDict):
    query_id: str
    knowledge_pack: dict[str, str]
    knowledge_refs: list[KnowledgeRef]
    recommended_recipes: list[str]
    suggested_parameters: dict[str, Any]
    parameter_sources: dict[str, dict[str, str]]
    parameter_conflicts: NotRequired[list[dict[str, Any]]]
    qat_scope_proposals: list[dict[str, Any]]
    empty_reason: Literal["no_match", "pack_unavailable"] | None


def failure_needs_agent_analysis(refs: list[KnowledgeRef]) -> bool:
    evidence_matches = {"rule_match", "finding_match", "symptom_match", "structure_overlap"}
    return not any(
        reason.partition(":")[0] in evidence_matches for ref in refs for reason in ref["reasons"]
    )


@dataclass(frozen=True)
class KnowledgeEntry:
    id: str
    title: str
    version: int | str
    path: str
    body: str
    metadata: dict[str, Any]
    legacy: bool = False
    reference_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class KnowledgeCatalog:
    pack: dict[str, str]
    entries: dict[str, KnowledgeEntry]
    tags: dict[str, list[str]]
    packs: list[dict[str, str]]
    finding_codes: frozenset[str]
    training_schema: dict[str, dict]

    @classmethod
    def load(
        cls,
        root: Path,
        practice: Practice,
        project_path: Path | None = None,
        project_practice: Practice | None = None,
    ) -> KnowledgeCatalog:
        entries: dict[str, KnowledgeEntry] = {}
        tags: dict[str, list[str]] = {}
        packs = []
        try:
            registry = root.parent / "training-config.yaml"
            training_schema = (
                training_config_schema(_yaml(registry.read_text(encoding="utf-8")))
                if registry.is_file()
                else {}
            )
            findings = _finding_topics(practice)
            project_findings = (
                _finding_topics(project_practice)
                if project_practice is not None and project_practice.source != practice.source
                else {}
            )
            sources = [(root, practice)]
            if project_path is not None:
                sources.append((project_path, project_practice or practice))
            for source, definition in sources:
                available_findings = (
                    findings if definition is practice else findings | project_findings
                )
                if source.is_dir():
                    pack, loaded, registered = _load_pack(
                        source, definition, tags, available_findings
                    )
                else:
                    loaded = _load_legacy(source, available_findings)
                    pack = {
                        "id": "project-legacy",
                        "version": hash_value(
                            [asdict(item) | {"reference_warnings": ()} for item in loaded]
                        ),
                    }
                    registered = {}
                for entry in loaded:
                    if entry.id in entries:
                        raise ValueError(f"Duplicate knowledge id {entry.id}")
                    entries[entry.id] = entry
                for group, values in registered.items():
                    tags[group] = sorted(set(tags.get(group, ())) | set(values))
                packs.append(pack)
        except (
            DomainError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            SchemaError,
            yaml.YAMLError,
        ) as error:
            message = (
                str(error)
                if isinstance(error, ValueError)
                else "Check pack index, tags and entries"
            )
            raise DomainError(
                "practice_invalid", "Invalid knowledge catalog", reason=message
            ) from error
        pack = packs[0] if len(packs) == 1 else {"id": packs[0]["id"], "version": hash_value(packs)}
        return cls(
            pack, entries, tags, packs, frozenset(findings | project_findings), training_schema
        )

    def index(self) -> dict[str, Any]:
        return {
            "knowledge_pack": self.pack,
            "packs": self.packs,
            "tags": self.tags,
            "entries": _index_entries(self.entries.values()),
        }

    def lint_warnings(self) -> list[str]:
        warnings = []
        for entry in sorted(self.entries.values(), key=lambda item: item.id):
            warnings.extend(entry.reference_warnings)
            if entry.legacy:
                continue
            if len(entry.body) > 8000:
                warnings.append(f"{entry.id}: 正文超过 8000 字")
            if not re.search(
                r"^#{1,6} +(?:验证|verification)\b", entry.body, re.IGNORECASE | re.MULTILINE
            ):
                warnings.append(f"{entry.id}: 缺少验证小节")
            if entry.metadata.get("findings") or entry.metadata.get("symptoms"):
                for section in ("现象", "成因", "修复"):
                    if not re.search(rf"^#{{1,6}} +{section}\b", entry.body, re.MULTILINE):
                        warnings.append(f"{entry.id}: 缺少{section}小节")
            for name in sorted(PARAMETER_FIELDS):
                parameters = entry.metadata.get(name, {})
                if "checkpoints" in parameters:
                    warnings.append(f"{entry.id}: {name}.checkpoints 属于检查清单")
                if "s5_qat" in entry.metadata.get("stages", ()):
                    for key, value in sorted(parameters.items()):
                        if key in self.training_schema:
                            if not valid_training_parameter(self.training_schema[key], value):
                                warnings.append(f"{entry.id}: {name}.{key} 不符合训练参数约束")
                        elif name == "training_defaults" or entry.id.startswith("stages."):
                            warnings.append(f"{entry.id}: {name}.{key} 未登记为核心训练参数")
            for target in sorted(
                set(re.findall(r"\[\[([^\]]+)\]\]", entry.body)) - self.entries.keys()
            ):
                warnings.append(f"{entry.id}: 未找到知识链接 {target}")
        return warnings

    def route(self, query: KnowledgeQuery) -> KnowledgeRouteResult:
        ranked = []
        fallback = []
        applicable_parameters = []
        browse = not (
            query.stage
            or query.subflow
            or query.checkpoint
            or query.text
            or any(getattr(query, key) for key in WEIGHTS)
        )
        for entry in self.entries.values():
            fields = entry.metadata
            if entry.legacy and not browse and not _legacy_matches(fields, query):
                continue
            if query.stage and fields.get("stages") and query.stage not in fields["stages"]:
                continue
            if (
                query.checkpoint
                and fields.get("checkpoints")
                and query.checkpoint not in fields["checkpoints"]
            ):
                continue
            priority = fields.get("priority", 0)
            score, reasons = _score(entry, query)
            if query.stage and query.stage in fields.get("stages", ()):
                reasons.append(f"stage_match:{query.stage}")
                stage_fallback = not any(fields.get(key) for key in WEIGHTS)
                if stage_fallback:
                    fallback.append((priority, priority, entry.id, reasons))
                if query.stage == "s5_qat" and (score > 0 or stage_fallback):
                    applicable_parameters.append((round(priority + score, 6), priority, entry.id))
            if score > 0 or browse or (entry.legacy and query.stage):
                ranked.append((round(priority + score, 6), priority, entry.id, reasons))
        ordered = sorted(ranked or fallback, key=lambda item: (-item[0], -item[1], item[2]))
        refs: list[KnowledgeRef] = []
        recipes: list[str] = []
        scopes = []
        for score, _, entry_id, reasons in ordered[: query.top_k]:
            entry = self.entries[entry_id]
            snippet = entry.body[:600]
            refs.append(
                {
                    "id": entry.id,
                    "title": entry.title,
                    "version": entry.version,
                    "path": entry.path,
                    "score": score,
                    "reasons": reasons,
                    "snippet": snippet,
                }
            )
            if entry.legacy:
                refs[-1]["advice"] = entry.body
            fields = entry.metadata
            recipes.extend(fields.get("recipes", ()))
            if query.stage == "s2_baseline_validation" and "qat_scope" in fields:
                scopes.append(_scope_proposal(entry, reasons))
        training = query.stage == "s5_qat"
        parameter_entries = (
            [
                entry_id
                for _, _, entry_id in sorted(
                    applicable_parameters, key=lambda item: (-item[0], -item[1], item[2])
                )
            ]
            if training
            else [ref["id"] for ref in refs]
        )
        parameters, sources, conflicts = self._route_parameters(
            parameter_entries, training=training
        )
        return {
            "query_id": hash_value({"query": query.canonical(), "knowledge_pack": self.pack}),
            "knowledge_pack": self.pack,
            "knowledge_refs": refs,
            "recommended_recipes": list(dict.fromkeys(recipes)),
            "suggested_parameters": parameters,
            "parameter_sources": sources,
            **({"parameter_conflicts": conflicts} if conflicts else {}),
            "qat_scope_proposals": scopes,
            "empty_reason": None if refs else "no_match" if self.entries else "pack_unavailable",
        }

    def _route_parameters(self, entry_ids: list[str], *, training: bool) -> tuple[dict, dict, list]:
        parameters: dict[str, Any] = {}
        sources: dict[str, dict[str, str]] = {}
        conflicts = []
        fields = (
            ("suggested_parameters", "training_defaults") if training else ("suggested_parameters",)
        )
        for name in fields:
            for entry_id in entry_ids:
                for key, value in self.entries[entry_id].metadata.get(name, {}).items():
                    if training:
                        rule = self.training_schema.get(key)
                        if (rule is not None and not valid_training_parameter(rule, value)) or (
                            rule is None
                            and (
                                name == "training_defaults"
                                or entry_id.startswith("stages.")
                                or key == "checkpoints"
                            )
                        ):
                            continue
                    if key not in parameters:
                        parameters[key] = value
                        sources[key] = {"entry": entry_id, "field": name}
                    elif training and parameters[key] != value:
                        conflicts.append(
                            {"parameter": key, "suggested": value, "selected": parameters[key]}
                        )
        return parameters, sources, conflicts


def _index_entries(entries) -> list[dict[str, Any]]:
    result = []
    for entry in sorted(entries, key=lambda item: item.id):
        identity = {"id": entry.id, "title": entry.title, "version": entry.version}
        item = identity | {"path": entry.path}
        if not entry.legacy:
            item["frontmatter"] = identity | entry.metadata
        result.append(item)
    return result


def _scope_proposal(entry: KnowledgeEntry, reasons: list[str]) -> dict[str, Any]:
    scope = entry.metadata["qat_scope"]
    selectors = scope.get("applies_to", {})
    digest = hash_value({"knowledge_id": entry.id, "version": entry.version, "scope": scope})
    return {
        "proposal_id": f"qsp_{digest[:26]}",
        "knowledge_id": entry.id,
        "knowledge_version": entry.version,
        **{key: scope.get(key, []) for key in SCOPE_MODULE_FIELDS},
        "applies_to": {key: selectors.get(key, []) for key in SCOPE_SELECTORS},
        "forward_change": scope.get("forward_change", False),
        "required_recipe": scope.get("required_recipe"),
        "priority": entry.metadata.get("priority", 0),
        "reasons": reasons,
    }


def _legacy_matches(fields: dict[str, Any], query: KnowledgeQuery) -> bool:
    return not (
        (fields.get("model_tags") and not set(fields["model_tags"]) & set(query.model_tags))
        or not set(fields.get("legacy_tags", ())) <= set(query.model_tags)
        or (fields.get("findings") and not set(fields["findings"]) & set(query.findings))
    )


def _score(entry: KnowledgeEntry, query: KnowledgeQuery) -> tuple[float, list[str]]:
    fields = entry.metadata
    score = 0.0
    reasons = []
    for name, (weight, reason) in WEIGHTS.items():
        declared = set(fields.get(name, ()))
        requested = set(getattr(query, name))
        matched = sorted(declared & requested)
        if matched:
            score += weight * (
                len(matched) / len(declared | requested)
                if name == "structure_tags"
                else len(matched)
            )
            reasons.append(f"{reason}:{','.join(matched)}")
    if query.subflow and query.subflow in fields.get("subflows", ()):
        score += 1.0
        reasons.append(f"subflow_match:{query.subflow}")
    if query.text:
        body = f"{entry.title} {entry.body}".casefold()
        matched = sorted({token for token in query.text.casefold().split() if token in body})
        if matched:
            score += 0.8 * len(matched)
            reasons.append(f"text_match:{','.join(matched)}")
    return score, reasons


def _registry_records(practice: Practice, filename: str, collection: str) -> list[dict]:
    if practice.source is None:
        return []
    directory = practice.source.parent
    path = directory / filename
    if not path.exists():
        return []
    raw = _mapping(_yaml(confined(directory, Path(filename)).read_text(encoding="utf-8")), filename)
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ValueError(f"Unsupported registry version in {filename}")
    records = raw.get(collection)
    if not isinstance(records, list):
        raise TypeError(f"{filename} must declare a {collection} list")
    return records


def _registry_ids(practice: Practice, filename: str, collection: str, identifier: str) -> set[str]:
    records = _registry_records(practice, filename, collection)
    ids = [record[identifier] for record in records]
    if collection == "recipes":
        ids = list(dict.fromkeys(ids))
    return set(_strings(ids))


def _finding_topics(practice: Practice) -> dict[str, str | None]:
    records = _registry_records(practice, "finding-codes.yaml", "codes")
    _strings([record["code"] for record in records])
    topics = {record["code"]: record.get("knowledge_topic") for record in records}
    if any(
        topic is not None and (not isinstance(topic, str) or not topic.strip())
        for topic in topics.values()
    ):
        raise ValueError("Finding knowledge_topic must be a nonempty string")
    return topics


def _finding_topic_warnings(
    entry_id: str, codes: list[str], topics: dict[str, str | None]
) -> tuple[str, ...]:
    return tuple(
        f"{entry_id}: Finding {code} 未登记 knowledge_topic"
        for code in codes
        if not topics.get(code)
    )


def _load_pack(
    root: Path,
    practice: Practice,
    inherited_tags: dict[str, list[str]],
    findings: dict[str, str | None],
):
    manifest = _yaml(confined(root, Path("index.yaml")).read_text(encoding="utf-8"))
    packs = {"id": manifest["pack_id"], "version": manifest["version"]}
    if any(not isinstance(value, str) or not value.strip() for value in packs.values()):
        raise ValueError("Knowledge pack needs a string ID and version")
    tags = {
        key: _strings(value)
        for key, value in _yaml(
            confined(root, Path("tags.yaml")).read_text(encoding="utf-8")
        ).items()
    }
    registered = {
        key: sorted(set(tags.get(key, ())) | set(inherited_tags.get(key, ())))
        for key in tags.keys() | inherited_tags.keys()
    }
    files = _strings([item["path"] for item in manifest["files"]])
    articles = {
        item.relative_to(root).as_posix()
        for layer in LAYERS
        for item in (root / layer).rglob("*.md")
        if item.is_file()
    }
    if set(files) != articles:
        raise ValueError("Knowledge index and Markdown files differ")
    stages = {stage.id: stage for stage in practice.stages}
    checks = {code: check for stage in stages.values() for code, check in stage.checkpoints.items()}
    allowed = {
        "stages": set(stages),
        "subflows": {code for stage in stages.values() for code in stage.subflows},
        "checkpoints": set(checks),
        "rule_codes": {rule for check in checks.values() for rule in check.rule_ids},
        **{tag: set(registered.get(group, ())) for tag, group in TAG_GROUPS.items()},
    }
    recipes = _registry_ids(practice, "patch-recipes.yaml", "recipes", "id")
    prompts = (
        {path.stem for path in (practice.source.parent / "prompts").glob("*.md") if path.is_file()}
        if practice.source is not None
        else set()
    )
    entries = []
    for name in files:
        path = Path(name)
        lines = confined(root, path).read_text(encoding="utf-8").splitlines(keepends=True)
        if not lines or lines[0].strip() != "---":
            raise ValueError(f"Missing knowledge frontmatter in {name}")
        end = next(
            (index for index, line in enumerate(lines[1:], 1) if line.strip() == "---"), None
        )
        if end is None:
            raise ValueError(f"Unterminated knowledge frontmatter in {name}")
        fields = _mapping(_yaml("".join(lines[1:end])), name)
        _check_keys(fields, FRONTMATTER_FIELDS, name)
        missing = {"id", "title", "version"} - fields.keys()
        if missing:
            raise ValueError(f"Missing fields in {name}: {', '.join(sorted(missing))}")
        entry_id, title, version = (fields.pop(key) for key in ("id", "title", "version"))
        body = "".join(lines[end + 1 :]).strip()
        if (
            entry_id != ".".join(path.with_suffix("").parts)
            or not IDENTIFIER.fullmatch(entry_id)
            or not isinstance(title, str)
            or not title.strip()
            or type(version) is not int
            or version < 1
            or not body
            or type(fields.get("priority", 0)) is not int
        ):
            raise ValueError(f"Invalid knowledge entry {name}")
        for key, valid in allowed.items():
            unknown = set(_strings(fields.get(key, []))) - valid
            if unknown:
                raise ValueError(f"Unregistered {key} in {name}: {', '.join(sorted(unknown))}")
        if path.parts[0] == "stages" and (
            len(path.parts) != 3 or fields.get("stages") != [path.parts[1]]
        ):
            raise ValueError(f"Stage knowledge directory and stages selector disagree in {name}")
        finding_codes = _strings(fields.get("findings", []))
        for code in finding_codes:
            if code not in findings and not code.startswith("agent_"):
                raise ValueError(f"Unregistered Finding in {name}: {code}")
        for key in PARAMETER_FIELDS:
            values = _mapping(fields.get(key, {}), f"{name}.{key}")
            if json.loads(encode(values)) != values:
                raise ValueError(f"{key} in {name} must contain JSON data with string keys")
        if "qat_scope" in fields:
            _validate_scope(fields["qat_scope"], registered, name)
        warnings = _reference_warnings(fields, checks, recipes, prompts, name)
        warnings += _finding_topic_warnings(entry_id, finding_codes, findings)
        topics = sorted({topic for code in finding_codes if (topic := findings.get(code))})
        if len(topics) > 1:
            warnings += (f"{name}: Finding 混合多个诊断主题 {', '.join(topics)}",)
        entries.append(
            KnowledgeEntry(
                entry_id, title, version, name, body, fields, reference_warnings=warnings
            )
        )
    return packs, entries, tags


def _validate_scope(value: Any, tags: dict[str, list[str]], name: str) -> None:
    label = f"{name}.qat_scope"
    scope = _mapping(value, label)
    _check_keys(scope, SCOPE_FIELDS, label)
    for key in SCOPE_MODULE_FIELDS:
        _strings(scope.get(key, []))
    if set(scope.get("exclude_roles", [])) - {
        "preprocess",
        "postprocess",
        "decode",
        "nms",
        "loss",
        "aux_head",
    }:
        raise ValueError(f"Invalid scope role in {name}")
    if type(scope.get("forward_change", False)) is not bool:
        raise ValueError(f"Invalid scope patch declaration in {name}")
    recipe = scope.get("required_recipe")
    if recipe is not None and (not isinstance(recipe, str) or not IDENTIFIER.fullmatch(recipe)):
        raise ValueError(f"Invalid required_recipe in {name}")
    applies = _mapping(scope.get("applies_to", {}), f"{label}.applies_to")
    _check_keys(applies, set(SCOPE_SELECTORS), f"{label}.applies_to")
    for selector, group in SCOPE_SELECTORS.items():
        values = _strings(applies.get(selector, []))
        if set(values) - set(tags.get(group, ())):
            raise ValueError(f"Unregistered scope {selector} in {name}")


def _reference_warnings(
    fields, checks, recipes: set[str], prompts: set[str], name: str
) -> tuple[str, ...]:
    recommended = set(_strings(fields.get("recipes", [])))
    scope = fields.get("qat_scope", {})
    if scope.get("forward_change") and scope.get("required_recipe"):
        recommended.add(scope["required_recipe"])
    warnings = [f"{name}: 未注册 PatchRecipe {item}" for item in sorted(recommended - recipes)]
    if "prompt_id" in fields:
        prompt_id = fields["prompt_id"]
        if not isinstance(prompt_id, str) or not IDENTIFIER.fullmatch(prompt_id):
            raise ValueError(f"Invalid prompt_id in {name}")
        if prompt_id not in prompts:
            warnings.append(f"{name}: 未注册 Prompt {prompt_id}")
    if "promote_to_rule" in fields:
        promotion = fields["promote_to_rule"]
        checkpoint, _, rule = (
            promotion.partition("/") if isinstance(promotion, str) else ("", "", "")
        )
        if checkpoint not in checks or not IDENTIFIER.fullmatch(rule):
            raise ValueError(f"Invalid promote_to_rule in {name}; expected <checkpoint>/<rule_id>")
        if rule in checks[checkpoint].rule_ids:
            warnings.append(f"{name}: 晋升目标 {promotion} 已注册，可作为规则说明")
    return tuple(warnings)


def _load_legacy(path: Path, findings: dict[str, str | None]) -> list[KnowledgeEntry]:
    entries = []
    for item in _yaml(path.read_text(encoding="utf-8")):
        entry_id, version, body = (item[key] for key in ("id", "version", "advice"))
        if (
            not all(isinstance(value, str) and value for value in (entry_id, version, body))
            or not IDENTIFIER.fullmatch(entry_id)
            or entry_id == "index"
        ):
            raise ValueError("Invalid legacy knowledge entry")
        keys = {
            "stages": "stages",
            "model_tags": "model_ids",
            "legacy_tags": "tags",
            "findings": "finding_codes",
        }
        fields = {new: _strings(item.get(old, [])) for new, old in keys.items()}
        entries.append(
            KnowledgeEntry(
                entry_id,
                entry_id,
                version,
                "project-yaml",
                body,
                fields,
                True,
                reference_warnings=_finding_topic_warnings(entry_id, fields["findings"], findings),
            )
        )
    return entries
