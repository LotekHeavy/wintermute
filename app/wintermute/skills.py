"""Modular Markdown-based skills manager for Wintermute."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

SkillSource = Literal["builtin", "local"]

_NAME_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


def normalize_skill_name(raw: str) -> str:
    """Normalize a skill name into a lowercase slug."""
    cleaned = raw.strip().lower().replace(" ", "_")
    cleaned = _NAME_CLEAN_RE.sub("_", cleaned).strip("_")
    return cleaned


@dataclass(frozen=True, slots=True)
class Skill:
    """A single Markdown skill definition."""

    name: str
    description: str
    content: str
    source: SkillSource
    path: Path
    est_tokens: int


def parse_skill_markdown(path: Path, source: SkillSource) -> Skill:
    """Parse a Markdown skill file with optional YAML frontmatter."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    meta: dict[str, object] = {}
    body = raw

    match = _FRONTMATTER_RE.match(raw)
    if match:
        try:
            parsed = yaml.safe_load(match.group(1))
            if isinstance(parsed, dict):
                meta = parsed
        except yaml.YAMLError:
            meta = {}
        body = raw[match.end() :].strip()

    raw_name = str(meta.get("name") or path.stem)
    name = normalize_skill_name(raw_name) or normalize_skill_name(path.stem) or "skill"

    raw_desc = str(meta.get("description") or "").strip()
    if not raw_desc:
        for line in body.splitlines():
            stripped = line.strip().lstrip("#").strip()
            if stripped:
                raw_desc = stripped
                break
    description = raw_desc[:120]

    est_tokens = max(1, len(body) // 4) if body else 1
    return Skill(
        name=name,
        description=description,
        content=body,
        source=source,
        path=path,
        est_tokens=est_tokens,
    )


class SkillManager:
    """Discovers builtin/local Markdown skills and manages persistent/one-shot activation."""

    def __init__(self, builtin_dir: Path, local_dir: Path, state_file: Path) -> None:
        self._builtin_dir = builtin_dir
        self._local_dir = local_dir
        self._state_file = state_file
        self._skills: dict[str, Skill] = {}
        self.reload()

    def reload(self) -> int:
        """Reload all Markdown skills from builtin and local directories (local overrides builtin)."""
        loaded: dict[str, Skill] = {}
        for directory, source in (
            (self._builtin_dir, "builtin"),
            (self._local_dir, "local"),
        ):
            if not directory.is_dir():
                continue
            for md_file in sorted(directory.glob("*.md")):
                skill = parse_skill_markdown(md_file, source)  # type: ignore[arg-type]
                loaded[skill.name] = skill
        self._skills = loaded
        return len(self._skills)

    def _load_enabled(self) -> list[str]:
        if not self._state_file.is_file():
            return []
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                result: list[str] = []
                seen: set[str] = set()
                for item in data:
                    norm = normalize_skill_name(str(item))
                    if norm and norm in self._skills and norm not in seen:
                        seen.add(norm)
                        result.append(norm)
                return result
        except Exception:
            pass
        return []

    def _save_enabled(self, names: list[str]) -> None:
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(
            json.dumps(names, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def list_skills(self) -> list[tuple[Skill, bool]]:
        """Return all discovered skills sorted by name paired with active status."""
        enabled = set(self._load_enabled())
        return [
            (skill, skill.name in enabled)
            for _, skill in sorted(self._skills.items(), key=lambda kv: kv[0])
        ]

    def get_skill(self, name: str) -> Skill | None:
        """Look up a skill by name (case-insensitive)."""
        return self._skills.get(normalize_skill_name(name))

    def enable(self, name: str) -> Skill:
        """Persistently enable a skill by name."""
        norm = normalize_skill_name(name)
        skill = self._skills.get(norm)
        if skill is None:
            raise KeyError(f"Unknown skill: {name}")
        enabled = self._load_enabled()
        if norm not in enabled:
            enabled.append(norm)
            self._save_enabled(enabled)
        return skill

    def disable(self, name: str) -> bool:
        """Persistently disable a skill by name; returns True if it was enabled."""
        norm = normalize_skill_name(name)
        enabled = self._load_enabled()
        if norm not in enabled:
            return False
        self._save_enabled([item for item in enabled if item != norm])
        return True

    def disable_all(self) -> int:
        """Disable all persistently enabled skills; returns count disabled."""
        enabled = self._load_enabled()
        if not enabled:
            return 0
        self._save_enabled([])
        return len(enabled)

    def active_skills(self, extra_names: list[str] | None = None) -> list[Skill]:
        """Return deduplicated active skills (persistent first, then one-shot extras)."""
        ordered_names: list[str] = []
        seen: set[str] = set()
        for raw in [*self._load_enabled(), *(extra_names or [])]:
            norm = normalize_skill_name(raw)
            if norm and norm in self._skills and norm not in seen:
                seen.add(norm)
                ordered_names.append(norm)
        return [self._skills[name] for name in ordered_names]

    def render_skills_prompt(self, extra_names: list[str] | None = None) -> str:
        """Render active skills as a delimited prompt block, or '' if none active."""
        skills = self.active_skills(extra_names=extra_names)
        if not skills:
            return ""
        sections = ["[ACTIVE SKILLS]"]
        for skill in skills:
            sections.append(f"### Skill: {skill.name}\n{skill.content}")
        return "\n\n".join(sections)
