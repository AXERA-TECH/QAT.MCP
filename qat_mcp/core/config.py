"""Trusted server configuration for one project, model and profile."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .store import DomainError, confined

CONFIG_PATCH_SCOPES = ("pt2e_quantizer", "runtime", "export_convert")


def workspace_python(workspace: Path, role: str) -> Path:
    """Locate a uv interpreter beside the isolated pkg directory."""
    bin_dir = confined(workspace.parent, Path("envs") / role / "bin")
    return bin_dir / "python"


@dataclass(frozen=True)
class Project:
    id: str
    root: Path
    python: Path | None
    state_dir: Path
    model: dict[str, Any]
    profile: dict[str, Any]
    entrypoints: dict[str, str]
    operations: dict[str, dict[str, Any]]
    dataset: Path | None
    toolchain: dict[str, Any]
    env_keys: tuple[str, ...]
    practice: Path | None
    knowledge: Path | None
    link_paths: tuple[str, ...]
    asset_roots: tuple[Path, ...]
    adapter: str
    route_allowed_signers: Path | None = None
    patch_recipes: dict[str, dict[str, Any]] = field(default_factory=dict)

    @staticmethod
    def load(path: Path) -> Project:
        path = path.expanduser().resolve()
        try:
            data = tomllib.loads(path.read_text())
            project = data["project"]
            model = data["model"]
            profile = data["profile"]
            root = (path.parent / project["root"]).resolve()
            default_state = root.with_name(f"{root.name}-qat") if root.name else root
            state = (path.parent / project.get("state_dir", default_state)).resolve()
            # Keep the virtual environment's executable path so CPython finds pyvenv.cfg.
            configured_python = project.get("python")
            if configured_python is not None and (
                not isinstance(configured_python, str) or not configured_python.strip()
            ):
                raise ValueError
            python = (
                Path(os.path.abspath(path.parent / configured_python))
                if configured_python is not None
                else None
            )
            dataset = project.get("dataset")
            practice = project.get("practice")
            knowledge = project.get("knowledge")
            signers = project.get("route_allowed_signers")
            recipes = data.get("patch_recipes", {})
            if not isinstance(recipes, dict):
                raise TypeError
            patch_recipes = {}
            for name, recipe in recipes.items():
                if (
                    not re.fullmatch(r"[\w.-]+", name)
                    or not isinstance(recipe, dict)
                    or set(recipe) - {"scope", "config_scope", "diff", "semantic_change"}
                    or not isinstance(recipe.get("scope"), str)
                    or not isinstance(recipe.get("diff"), str)
                    or type(recipe.get("semantic_change", False)) is not bool
                ):
                    raise ValueError
                if "config_scope" in recipe and (
                    recipe["scope"] != "config" or recipe["config_scope"] not in CONFIG_PATCH_SCOPES
                ):
                    raise DomainError(
                        "invalid_argument",
                        "Invalid config_scope for patch recipe",
                        recipe_id=name,
                        allowed_config_scopes=CONFIG_PATCH_SCOPES,
                    )
                diff = confined(path.parent, Path(recipe["diff"]))
                patch_recipes[name] = recipe | {"diff": str(diff)}
            model_id = model["id"]
            profile_id = profile["id"]
            practice_tags = model.get("practice_tags", [])
            if (
                not isinstance(practice_tags, list)
                or any(
                    not isinstance(tag, str) or not re.fullmatch(r"[\w.-]+", tag)
                    for tag in practice_tags
                )
                or len(practice_tags) != len(set(practice_tags))
            ):
                raise DomainError(
                    "invalid_argument",
                    "model.practice_tags must be a list of unique model family tags",
                )
            identities = (project["id"], model_id, profile_id)
            if not all(
                isinstance(item, str) and re.fullmatch(r"[\w.-]+", item) for item in identities
            ):
                raise ValueError
            if not root.is_dir():
                raise ValueError
            if state.is_relative_to(root) or state == state.parent:
                raise ValueError
            entrypoints = data.get("entrypoints", {})
            operations = data.get("operations", {})
            if not isinstance(entrypoints, dict) or not isinstance(operations, dict):
                raise TypeError
            link_paths = tuple(project.get("link_paths", ()))
            asset_roots = tuple(
                (path.parent / item).resolve() for item in project.get("asset_roots", ())
            )
            if any(not asset.is_dir() or asset == asset.parent for asset in asset_roots):
                raise ValueError
            for name in (*entrypoints.values(), *link_paths):
                relative = Path(name)
                if relative.is_absolute() or relative == Path(".") or ".." in relative.parts:
                    raise ValueError
            for name in entrypoints.values():
                confined(root, Path(name))
            config = Project(
                id=project["id"],
                root=root,
                python=python,
                state_dir=state,
                model=model,
                profile=profile,
                entrypoints=entrypoints,
                operations=operations,
                dataset=(path.parent / dataset).resolve() if dataset else None,
                toolchain=data.get("toolchain", {}),
                env_keys=tuple(project.get("env_keys", ())),
                practice=(path.parent / practice).resolve() if practice else None,
                knowledge=(path.parent / knowledge).resolve() if knowledge else None,
                link_paths=link_paths,
                asset_roots=asset_roots,
                adapter=project.get("adapter", "axera"),
                route_allowed_signers=(path.parent / signers).resolve() if signers else None,
                patch_recipes=patch_recipes,
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise DomainError("invalid_argument", "Invalid project configuration") from error
        return config

    def python_for(self, workspace: Path) -> Path:
        return self.python if self.python is not None else workspace_python(workspace, "qat")

    def linked_asset(self, relative: Path) -> Path:
        resolved = (self.root / relative).resolve()
        if not any(resolved.is_relative_to(root) for root in (self.root, *self.asset_roots)):
            raise DomainError("path_not_allowed", "Linked asset is outside the configured roots")
        if not resolved.exists():
            raise DomainError("workspace_create_failed", "A configured linked asset is missing")
        return resolved

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model_id": self.model["id"],
            "profile_id": self.profile["id"],
            "run_scope": "one project, one model, one MCP run",
        }
