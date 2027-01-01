"""ci/check_repo.py, the project's rules: each one finds what it is for and passes what is fine."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
DIGEST = "sha256:" + "a" * 64


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_repo", ROOT / "ci" / "check_repo.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load()
LOCAL = {"name": "local/m", "engine": "vllm", "revision": "b" * 40}


def _pins(**changes: object) -> dict[str, object]:
    cfg: dict[str, object] = {"vllm.image": f"vllm/vllm-openai@{DIGEST}", "vllm.extension.commit": "c" * 40,
                              "litellm.version": "1.108.15",
                              "basalt.version": "0.7.3", "basalt.release_sha256": "e" * 64,
                              "basalt.python.version": "3.12.16"}
    cfg.update(changes)
    return cfg


def test_pins_pass_when_exact() -> None:
    assert check.pin_problems(_pins(), [LOCAL]) == []


def test_an_image_without_a_digest_or_a_loose_version_fails() -> None:
    found = check.pin_problems(_pins(**{"vllm.image": "vllm/vllm-openai:latest", "litellm.version": "1.108"}),
                               [LOCAL])
    assert any("vllm.image is not pinned by digest" in p for p in found)
    assert any("litellm.version should be an exact pin" in p for p in found)


def test_basalts_release_needs_its_version_and_checksum() -> None:
    found = check.pin_problems(_pins(**{"basalt.version": "latest", "basalt.release_sha256": "",
                                        "basalt.base.image": "nvidia/cuda:13-runtime"}), [LOCAL])
    assert len(found) == 3
    assert "basalt.base.image is not pinned by digest" in found[0]
    assert "basalt.version should be an exact pin" in found[1] and "basalt.release_sha256" in found[2]


def test_a_short_model_revision_fails() -> None:
    assert check.pin_problems(_pins(), [{**LOCAL, "revision": "abc123"}])
    assert check.pin_problems(_pins(), [{**LOCAL, "image": f"vllm/vllm-openai@{DIGEST}"}]) == []
    assert check.pin_problems(_pins(), [{**LOCAL, "image": "vllm/vllm-openai:latest"}])


def test_a_renovate_comment_moved_off_its_line_fails() -> None:
    pattern = '# renovate: datasource=(?<d>\\S+)\\nversion = "(?<v>[^"]+)"'
    renovate = json.dumps({"customManagers": [{"managerFilePatterns": ["/^a\\.toml$/"], "matchStrings": [pattern]}]})
    assert check.renovate_problems(renovate, "a.toml", '# renovate: datasource=pypi\nversion = "1.0.0"\n') == []
    found = check.renovate_problems(renovate, "a.toml", '# renovate: datasource=pypi\n# why\nversion = "1.0.0"\n')
    assert len(found) == 1 and "a.toml:1:" in found[0]


def test_a_renovate_comment_in_a_workflow_needs_a_manager_for_workflows() -> None:
    workflow = "env:\n  # renovate: datasource=github-releases depName=astral-sh/uv\n  UV_VERSION: 1.0.0\n"
    managers = json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))["customManagers"]
    name = ".github/workflows/ci.yml"
    assert check.renovate_problems(json.dumps({"customManagers": managers}), name, workflow) == []
    others = [manager for manager in managers if "workflows" not in manager["description"]]
    found = check.renovate_problems(json.dumps({"customManagers": others}), name, workflow)
    assert len(found) == 1 and f"{name}:2:" in found[0]


def test_docs_name_only_paths_that_exist(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("", encoding="utf-8")
    assert check.doc_problems(tmp_path, "README.md", "see `src/a.py`\n") == []
    found = check.doc_problems(tmp_path, "README.md", "see `src/b.py`, or run .\\setup.ps1\n")
    assert len(found) == 2 and any("src/b.py" in p for p in found) and "setup.ps1" in " ".join(found)


def test_links_between_the_docs_must_work(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n## What it's doing\n```sh\n# not a heading\n```\n", encoding="utf-8")
    good = "[a](docs/a.md), [b](docs/a.md#what-its-doing), [c](#here), [d](https://example.com/#x)\n# Here\n"
    (tmp_path / "AGENTS.md").write_text(good, encoding="utf-8")
    assert check.link_problems(tmp_path, "AGENTS.md", good) == []
    found = check.link_problems(tmp_path, "AGENTS.md", "[a](docs/b.md)\n[b](docs/a.md#not-a-heading)\n")
    assert len(found) == 2 and "AGENTS.md:1: links to docs/b.md" in found[0] and "#not-a-heading" in found[1]


def test_the_readme_links_by_full_address_and_those_links_must_work_too(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n", encoding="utf-8")
    good = f"[a]({check.GITHUB}docs/a.md#a), [b](#here)\n# Here\n"
    (tmp_path / "README.md").write_text(good, encoding="utf-8")
    assert check.link_problems(tmp_path, "README.md", good) == []
    found = check.link_problems(tmp_path, "README.md",
                                f"[a]({check.GITHUB}docs/b.md)\n[b]({check.GITHUB}docs/a.md#no)\n[c](docs/a.md)\n")
    assert len(found) == 3
    assert "docs/b.md, which doesn't exist" in found[0] and "#no" in found[1] and "broken on PyPI" in found[2]


def test_every_page_in_docs_is_linked(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(f"[a]({check.GITHUB}docs/a.md)\n", encoding="utf-8")
    (tmp_path / "CONTRIBUTING.md").write_text("[b](docs/b.md)\n", encoding="utf-8")
    assert check.unlinked_pages(tmp_path, ["docs/a.md", "docs/b.md"]) == []
    found = check.unlinked_pages(tmp_path, ["docs/c.md"])
    assert found == ["docs/c.md: neither README.md nor CONTRIBUTING.md links to it"]


def test_the_privacy_filters_must_all_be_there() -> None:
    china = ", ".join(f'"{p}"' for p in sorted(check.CHINA_PROVIDERS))
    good = (f'CHINA_PROVIDERS = ({china})\nFP8_OR_BETTER = ("fp8", "bf16")\n'
            'x = {"data_collection": "deny", "zdr": True}\n')
    assert check.privacy_filter_problems(good) == []
    short = good.replace('"deepseek", ', "").replace('"deny"', '"allow"').replace('"fp8", "bf16"', '"int4",')
    short = short.replace("True", "False")
    found = check.privacy_filter_problems(short)
    assert len(found) == 4 and "missing: ['deepseek']" in found[0]


def test_open_weights_is_for_open_models_only() -> None:
    assert check.open_weight_problems([{"name": "cloud/a", "openrouter": "qwen/q", "open_weights": True},
                                       {"name": "cloud/b", "openrouter": "openai/o"}]) == []
    found = check.open_weight_problems([{"name": "cloud/a", "openrouter": "qwen/q"},
                                        {"name": "cloud/b", "openrouter": "openai/o", "open_weights": True}])
    assert len(found) == 2


def test_model_names_and_the_keys_models() -> None:
    models = [LOCAL, {"name": "Cloud/X"}]
    found = check.model_name_problems({"keys.webui.models": ["local/m", "cloud/missing"]}, models)
    assert any("'Cloud/X' isn't <local|cloud>/<name>" in p for p in found)
    assert any("names 'cloud/missing'" in p for p in found)
    assert len(found) == 2
    default: dict[str, object] = {"keys.webui.models": ["local/default", "local/*"]}
    assert check.model_name_problems(default, [LOCAL]) == [] and check.model_name_problems(default, [])


def test_the_package_takes_only_old_versions(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('[tool.uv]\nexclude-newer = "14 days"\n', encoding="utf-8")
    (tmp_path / "uv.lock").write_text("", encoding="utf-8")
    assert check.package_problems(tmp_path) == []
    (tmp_path / "pyproject.toml").write_text('[tool.uv]\nexclude-newer = "3 days"\n', encoding="utf-8")
    (tmp_path / "uv.lock").unlink()
    assert len(check.package_problems(tmp_path)) == 2


SKILL = "---\nname: {name}\ndescription: Do it. Use when asked.\n---\n\n# Steps\n"


def _skill(root: Path, name: str = "do-it", content: str = SKILL) -> Path:
    """A skill with its pointer, as --fix writes it. Returns the pointer."""
    path = root / ".agents" / "skills" / name / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(content.format(name=name), encoding="utf-8")
    check.fix_pointers(root)
    return root / ".claude" / "skills" / name / "SKILL.md"


def test_fix_writes_a_pointer_that_passes(tmp_path: Path) -> None:
    assert check.skill_problems(tmp_path) == [] and check.fix_pointers(tmp_path) == []
    pointer = _skill(tmp_path)
    assert check.text(pointer) == (
        "---\nname: do-it\ndescription: Do it. Use when asked.\n---\n\n"
        "Read `.agents/skills/do-it/SKILL.md` from the top of the repo and follow it.\n"
        "Links in that file are relative to its own folder.\n")
    assert check.skill_problems(tmp_path) == []
    assert check.fix_pointers(tmp_path) == []


def test_a_skill_needs_a_pointer_and_a_pointer_a_skill(tmp_path: Path) -> None:
    pointer = _skill(tmp_path)
    pointer.unlink()
    found = check.skill_problems(tmp_path)
    assert len(found) == 1 and "the pointer to .agents/skills/do-it is missing" in found[0]
    assert check.fix_pointers(tmp_path) == [".claude/skills/do-it/SKILL.md"]
    (tmp_path / ".agents" / "skills" / "do-it" / "SKILL.md").unlink()
    (tmp_path / ".agents" / "skills" / "do-it").rmdir()
    found = check.skill_problems(tmp_path)
    assert len(found) == 1 and "there is no skill .agents/skills/do-it" in found[0]
    assert check.fix_pointers(tmp_path) == [] and pointer.exists()


@pytest.mark.parametrize(("old", "new", "problem"), [
    ("name: do-it", "name: other", "its name isn't the one in"),
    ("description: Do it.", "description: Do that.", "its description isn't the one in"),
    ("Use when asked.", "Use when asked.\n  Or not.", "its description isn't the one in"),
    ("and follow it.", "and follow it. Or don't.", "its text isn't the fixed one"),
    ("---\nname", "name", "has no settings"),
])
def test_a_pointer_that_differs_fails_until_fix_writes_it(tmp_path: Path, old: str, new: str, problem: str) -> None:
    pointer = _skill(tmp_path)
    good = check.text(pointer)
    pointer.write_text(good.replace(old, new), encoding="utf-8")
    found = check.skill_problems(tmp_path)
    assert len(found) == 1 and problem in found[0]
    assert check.fix_pointers(tmp_path) == [".claude/skills/do-it/SKILL.md"]
    assert check.text(pointer) == good


@pytest.mark.parametrize(("content", "problem"), [
    (SKILL.replace("{name}", "other"), "its name has to be its folder's, do-it"),
    (SKILL.replace("name: {name}\n", ""), "has no name"),
    (SKILL.replace(" Do it. Use when asked.", ""), "has no description"),
    ("# Steps\n", "doesn't start with its settings"),
])
def test_a_skill_that_is_wrong_itself_fails_and_gets_no_pointer(tmp_path: Path, content: str, problem: str) -> None:
    pointer = _skill(tmp_path, content=content)
    assert problem in check.skill_problems(tmp_path)[0]
    assert not pointer.exists()


def test_a_pointers_own_settings_are_allowed_and_kept(tmp_path: Path) -> None:
    pointer = _skill(tmp_path)
    own = check.text(pointer).replace("asked.\n---", "asked.\ndisable-model-invocation: true\n---")
    pointer.write_text(own, encoding="utf-8")
    assert check.skill_problems(tmp_path) == [] and check.fix_pointers(tmp_path) == []
    skill = tmp_path / ".agents" / "skills" / "do-it" / "SKILL.md"
    skill.write_text(check.text(skill).replace("Do it.", "Do it all."), encoding="utf-8")
    assert len(check.skill_problems(tmp_path)) == 1
    assert check.fix_pointers(tmp_path) == [".claude/skills/do-it/SKILL.md"]
    assert check.text(pointer) == own.replace("Do it.", "Do it all.")
