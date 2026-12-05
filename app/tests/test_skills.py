"""Tests for modular Markdown skills (discovery, overrides, one-shot & persistent)."""

from __future__ import annotations

from pathlib import Path

import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.skills import SkillManager, parse_skill_markdown


def test_parse_skill_markdown_with_and_without_frontmatter(tmp_path: Path) -> None:
    with_fm = tmp_path / "sec.md"
    with_fm.write_text(
        "---\nname: Security Audit\ndescription: Checks OWASP risks\n---\nBody rule 1.",
        encoding="utf-8",
    )
    sk1 = parse_skill_markdown(with_fm, "builtin")
    assert sk1.name == "security_audit"
    assert sk1.description == "Checks OWASP risks"
    assert sk1.content == "Body rule 1."
    assert sk1.source == "builtin"

    no_fm = tmp_path / "plain_helper.md"
    no_fm.write_text("# Plain Helper\nAlways be concise.", encoding="utf-8")
    sk2 = parse_skill_markdown(no_fm, "local")
    assert sk2.name == "plain_helper"
    assert sk2.description == "Plain Helper"
    assert "Always be concise." in sk2.content
    assert sk2.source == "local"


def test_skill_manager_override_persistence_and_oneshot(tmp_path: Path) -> None:
    builtin_dir = tmp_path / "builtin"
    local_dir = tmp_path / "local"
    builtin_dir.mkdir()
    local_dir.mkdir()
    state_file = tmp_path / "skills_state.json"

    (builtin_dir / "code_review.md").write_text(
        "---\nname: code_review\ndescription: Builtin review\n---\nBuiltin body",
        encoding="utf-8",
    )
    (builtin_dir / "sec.md").write_text(
        "---\nname: security_audit\ndescription: Builtin sec\n---\nSec body",
        encoding="utf-8",
    )
    (local_dir / "code_review.md").write_text(
        "---\nname: code_review\ndescription: Local override\n---\nLocal body",
        encoding="utf-8",
    )

    mgr = SkillManager(builtin_dir, local_dir, state_file)
    listed = dict((sk.name, (sk, on)) for sk, on in mgr.list_skills())
    assert len(listed) == 2
    assert listed["code_review"][0].source == "local"
    assert listed["code_review"][0].content == "Local body"
    assert listed["code_review"][1] is False

    mgr.enable("code_review")
    # Reload from disk -> persistence check
    mgr2 = SkillManager(builtin_dir, local_dir, state_file)
    assert [sk.name for sk in mgr2.active_skills()] == ["code_review"]

    # Combine persistent + one-shot without duplicates
    prompt_block = mgr2.render_skills_prompt(extra_names=["code_review", "security_audit"])
    assert "[ACTIVE SKILLS]" in prompt_block
    assert prompt_block.count("### Skill: code_review") == 1
    assert "### Skill: security_audit" in prompt_block

    assert mgr2.disable("code_review") is True
    assert mgr2.disable("code_review") is False
    assert mgr2.active_skills() == []

    mgr2.enable("security_audit")
    assert mgr2.disable_all() == 1
    assert mgr2.active_skills() == []


@pytest.mark.asyncio
async def test_core_prepare_turn_injects_oneshot_skill_only_for_turn(
    tmp_path: Path,
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    (settings.builtin_skills_dir).mkdir(parents=True, exist_ok=True)
    (settings.builtin_skills_dir / "custom.md").write_text(
        "---\nname: custom_skill\ndescription: Test skill\n---\nUNIQUE_SKILL_MARKER_123",
        encoding="utf-8",
    )

    core = WintermuteCore(settings=settings)
    prep_one_shot = await core.prepare_turn(
        messages=[{"role": "user", "content": "Check this"}],
        web_mode="off",
        extra_skills=["custom_skill"],
    )
    assert "UNIQUE_SKILL_MARKER_123" in prep_one_shot.messages[0]["content"]

    prep_next = await core.prepare_turn(
        messages=[{"role": "user", "content": "Normal question"}],
        web_mode="off",
    )
    assert "UNIQUE_SKILL_MARKER_123" not in prep_next.messages[0]["content"]
