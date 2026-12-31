#!/usr/bin/env python3
"""The project's rules from AGENTS.md that a script can check. Run it from anywhere: python3 ci/check_repo.py

- the defaults (src/modelhearth/defaults/config.toml) pin images by digest, and exact versions and commits; the local
  model's revision in models.toml is a full commit hash
- every '# renovate:' comment in the defaults and the workflows is matched by one of renovate.json's custom managers
- git's index stores text files with LF (.gitattributes decides the checkout line endings)
- no PowerShell files (*.ps1, *.psm1, *.psd1)
- the docs (README.md, AGENTS.md, docs/) name only paths that exist and no PowerShell scripts, and their links work
- the README, which PyPI shows too, links to files by their full address; it or CONTRIBUTING.md links to every page
  in docs/
- the code that makes LiteLLM's config gives every OpenRouter model data_collection deny, zdr true, the China-based
  providers to ignore, and (open-weight ones) fp8 or better; the default model list marks only
  open-weight models as open-weight
- model names are <local|cloud>/<name>, and every model a client key in the defaults names is in the default model list
- pyproject.toml takes only versions at least 14 days old, and uv.lock is there
- every agent skill (.agents/skills/<name>/SKILL.md) has its pointer for Claude Code (.claude/skills/<name>/SKILL.md),
  with the same name and description and the fixed text. --fix writes the pointers
Exits 1 when a rule fails. Standard library only, so it runs on any Python 3.11 or later without the package.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = "src/modelhearth/defaults/config.toml"
MODELS_FILE = "src/modelhearth/defaults/models.toml"
MODELS_CODE = "src/modelhearth/_models.py"
# Settings that must be exact pins, and what each looks like
EXACT = {
    "basalt.version": r"\d+\.\d+\.\d+",
    "basalt.release_sha256": r"[0-9a-f]{64}",
    "basalt.python.version": r"\d+\.\d+\.\d+",
    "vllm.extension.commit": r"[0-9a-f]{40}",
    "litellm.version": r"\d+\.\d+\.\d+",
}
# OpenRouter lists every host of these vendors' models with "unknown" quantization
CLOSED_VENDORS = ("openai/", "anthropic/", "google/", "x-ai/")
FULL_QUANTS = {"fp8", "fp16", "bf16", "fp32"}
# China-based providers by parent company (OpenRouter lists some as SG); see docs/gateway.md. A new one
# goes here and in CHINA_PROVIDERS in src/modelhearth/_models.py.
CHINA_PROVIDERS = {"baidu", "alibaba", "deepseek", "z-ai", "streamlake", "stepfun", "siliconflow",
                   "moonshotai", "minimax", "tencent", "xiaomi", "novita", "nex-agi"}
MODEL_NAME = re.compile(r"^(local|cloud)/[a-z0-9][a-z0-9.-]*$")
# The defaults' settings that name models: each client key's
MODEL_SETTING = re.compile(r"keys\.[^.]+\.models")
# .\x.ps1 or .\folder\x.ps1 in a doc: a script the project doesn't have
SCRIPT_RE = re.compile(r"\.\\((?:[\w-]+\\)*)([A-Za-z][\w-]*)\.ps1")
# A path a doc names, from the top of the repo
DOC_PATH_RE = re.compile(r"(?<![\w./-])((?:src|tests|ci|tools|docs|examples)/[\w./-]+\.(?:ps1|sh|py|ya?ml|json|md|toml)"
                         r"|\.github/[\w./-]+\.ya?ml)")
# A Markdown link to a file here, a heading, or both
LINK_RE = re.compile(r"\]\((?!https?:|mailto:)([^)#\s]*)(?:#([^)\s]+))?\)")
# The same by its address on GitHub, as the README links
GITHUB = "https://github.com/seanmccu/modelhearth/blob/main/"
GITHUB_LINK_RE = re.compile(r"\]\(" + re.escape(GITHUB) + r"([^)#\s]+)(?:#([^)\s]+))?\)")
SKILLS = ".agents/skills"      # the real skills, which most coding agents read
POINTERS = ".claude/skills"    # Claude Code reads only this folder
POINTER_TEXT = """Read `{skill}` from the top of the repo and follow it.
Links in that file are relative to its own folder.
"""
MIN_AGE = re.compile(r'(?m)^exclude-newer\s*=\s*"(\d+) days"')


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def flatten(table: dict[str, object], parent: str = "") -> dict[str, object]:
    """{"vllm.port": 8000, ...}: every value that isn't a table, by its dotted name."""
    found: dict[str, object] = {}
    for name, value in table.items():
        key = f"{parent}.{name}" if parent else name
        if isinstance(value, dict):
            found.update(flatten(value, key))
        else:
            found[key] = value
    return found


def read_models(root: Path) -> list[dict[str, object]]:
    return list(tomllib.loads(text(root / MODELS_FILE)).get("model", []))


def git_files(root: Path, *patterns: str) -> list[str]:
    """Paths from root that git tracks."""
    out = subprocess.run(["git", "-C", str(root), "ls-files", "--", *(patterns or ["."])],
                         capture_output=True, text=True, check=True).stdout
    return out.splitlines()


def pin_problems(cfg: dict[str, object], models: list[dict[str, object]]) -> list[str]:
    problems = []
    for key, value in cfg.items():
        if key.split(".")[-1] == "image" and not re.search(r"@sha256:[0-9a-f]{64}$", str(value)):
            problems.append(f"{CONFIG_FILE}: {key} is not pinned by digest (repo@sha256:...): {value}")
    for key, pattern in EXACT.items():
        value = cfg.get(key, "")
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            problems.append(f"{CONFIG_FILE}: {key} should be an exact pin matching {pattern}, got '{value}'")
    # A local model's commit on Hugging Face; it refuses short ones
    for model in models:
        if model.get("engine") and not re.fullmatch(r"[0-9a-f]{40}", str(model.get("revision", ""))):
            problems.append(f"{MODELS_FILE}: {model.get('name')}'s revision should be a full commit hash, got "
                            f"'{model.get('revision', '')}'")
        if model.get("engine") == "basalt" and not re.fullmatch(r"[0-9a-f]{64}", str(model.get("sha256", ""))):
            problems.append(f"{MODELS_FILE}: {model.get('name')}'s sha256 should be its file's, 64 hex digits, got "
                            f"'{model.get('sha256', '')}'")
        if "image" in model and not re.search(r"@sha256:[0-9a-f]{64}$", str(model["image"])):
            problems.append(f"{MODELS_FILE}: {model.get('name')}'s image is not pinned by digest (repo@sha256:...): "
                            f"{model['image']}")
    return problems


def renovate_problems(renovate: str, name: str, content: str) -> list[str]:
    """Each '# renovate:' comment must still be matched by a custom manager for its file, or Renovate silently stops
    updating that pin (a comment line inserted between it and its line is enough)."""
    patterns = [re.compile(ms.replace("(?<", "(?P<"))
                for manager in json.loads(renovate).get("customManagers", [])
                if any(re.search(file.strip("/"), name) for file in manager.get("managerFilePatterns", []))
                for ms in manager.get("matchStrings", [])]
    matched = {m.start() for pattern in patterns for m in pattern.finditer(content)}
    problems = []
    for m in re.finditer(r"(?m)^[ \t]*(# renovate:.*)$", content):
        if m.start(1) not in matched:
            lineno = content.count("\n", 0, m.start(1)) + 1
            problems.append(f"{name}:{lineno}: '{m.group(1)}' isn't matched by any customManagers pattern in "
                            "renovate.json; keep it directly above the line(s) it describes")
    return problems


def line_ending_problems(root: Path) -> list[str]:
    problems = []
    out = subprocess.run(["git", "-C", str(root), "ls-files", "--eol", "--", "."],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        info, _, path = line.partition("\t")
        index_eol = info.split()[0] if info.split() else ""
        if index_eol in ("i/crlf", "i/mixed"):
            problems.append(f"{path}: stored with {index_eol[2:]} line endings in git; text files are stored as LF "
                            f"(run: git add --renormalize {path})")
    return problems


def doc_problems(root: Path, name: str, content: str) -> list[str]:
    problems = []
    for lineno, line in enumerate(content.splitlines(), 1):
        where = f"{name}:{lineno}"
        for m in SCRIPT_RE.finditer(line):
            problems.append(f"{where}: names .\\{m.group(1)}{m.group(2)}.ps1, but the project has no "
                            "PowerShell scripts")
        for m in DOC_PATH_RE.finditer(line):
            if not (root / m.group(1)).exists():
                problems.append(f"{where}: names {m.group(1)}, which doesn't exist")
    return problems


def headings(content: str) -> set[str]:
    """A Markdown file's headings as GitHub names them in links: "Daily use" is #daily-use."""
    prose = re.sub(r"(?ms)^```.*?^```", "", content)
    return {re.sub(r"[^\w\- ]", "", m.group(1).lower()).strip().replace(" ", "-")
            for m in re.finditer(r"(?m)^#+ (.+)$", prose)}


def link_problems(root: Path, name: str, content: str) -> list[str]:
    """Links between the docs: the file is there, and the heading is in it."""
    problems = []
    for lineno, line in enumerate(content.splitlines(), 1):
        for m in (*LINK_RE.finditer(line), *GITHUB_LINK_RE.finditer(line)):
            if m.re is GITHUB_LINK_RE:
                path = root / m.group(1)
            else:
                path = (root / name).parent / m.group(1) if m.group(1) else root / name
                if name == "README.md" and m.group(1):
                    problems.append(f"{name}:{lineno}: links to {m.group(1)}, which is broken on PyPI: use "
                                    f"{GITHUB}{m.group(1)}")
            if not path.exists():
                problems.append(f"{name}:{lineno}: links to {m.group(1)}, which doesn't exist")
            elif m.group(2) and path.suffix == ".md" and m.group(2) not in headings(text(path)):
                problems.append(f"{name}:{lineno}: links to #{m.group(2)}, which {path.name} has no heading for")
    return problems


def unlinked_pages(root: Path, pages: list[str]) -> list[str]:
    """Pages in docs/ that neither the README nor CONTRIBUTING.md links to: nobody would find them."""
    linked = {m.group(1) for name in ("README.md", "CONTRIBUTING.md")
              for pattern in (LINK_RE, GITHUB_LINK_RE) for m in pattern.finditer(text(root / name))}
    return [f"{page}: neither README.md nor CONTRIBUTING.md links to it" for page in pages if page not in linked]


def code_constant(content: str, name: str) -> set[str] | None:
    """A tuple of strings assigned at the top of a module, or None when there is none."""
    for node in ast.parse(content).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = ast.literal_eval(node.value)
            return set(value) if isinstance(value, tuple) else None
    return None


def privacy_filter_problems(content: str) -> list[str]:
    """The code that makes LiteLLM's config sends data_collection deny and zdr true, ignores every China-based provider
    and asks open-weight models for fp8 or better (AGENTS.md, Never)."""
    problems = []
    china = code_constant(content, "CHINA_PROVIDERS")
    if china != CHINA_PROVIDERS:
        problems.append(f"{MODELS_CODE}: CHINA_PROVIDERS must be {sorted(CHINA_PROVIDERS)} (missing: "
                        f"{sorted(CHINA_PROVIDERS - (china or set()))}, extra: "
                        f"{sorted((china or set()) - CHINA_PROVIDERS)})")
    quants = code_constant(content, "FP8_OR_BETTER")
    if not quants or not quants <= FULL_QUANTS:
        problems.append(f"{MODELS_CODE}: FP8_OR_BETTER must be a subset of {sorted(FULL_QUANTS)}")
    if not re.search(r'"data_collection":\s*"deny"', content):
        problems.append(f"{MODELS_CODE}: every cloud model must send data_collection: deny")
    if not re.search(r'"zdr":\s*True\b', content):
        problems.append(f"{MODELS_CODE}: every cloud model must send zdr: true")
    return problems


def open_weight_problems(models: list[dict[str, object]]) -> list[str]:
    """Open-weight is the model list's call: a closed model (OpenRouter lists its hosts as unknown) can't claim it."""
    problems = []
    for model in models:
        openrouter = str(model.get("openrouter", ""))
        if openrouter.startswith(CLOSED_VENDORS) and model.get("open_weights"):
            problems.append(f"{MODELS_FILE}: {model.get('name')} is a closed model: set open_weights = false "
                            "(true matches no host)")
        elif openrouter and not openrouter.startswith(CLOSED_VENDORS) and not model.get("open_weights"):
            problems.append(f"{MODELS_FILE}: {model.get('name')} is open-weight: set open_weights = true "
                            "(fp8 or better)")
    return problems


def model_name_problems(cfg: dict[str, object], models: list[dict[str, object]]) -> list[str]:
    problems = []
    known = {str(m.get("name", "")) for m in models}
    for n in sorted(known):
        if not MODEL_NAME.match(n):
            problems.append(f"{MODELS_FILE}: model name {n!r} isn't <local|cloud>/<name>")
    if any(m.get("engine") for m in models):
        known |= {"local/default", "local/*"}   # the local model in use: a fixed name, and its own
    for key, value in cfg.items():
        if MODEL_SETTING.fullmatch(key):
            for n in value if isinstance(value, list) else str(value).split():
                if n not in known:
                    problems.append(f"{CONFIG_FILE}: {key} names {n!r}, which {MODELS_FILE} doesn't define")
    return problems


def package_problems(root: Path) -> list[str]:
    problems = []
    m = MIN_AGE.search(text(root / "pyproject.toml"))
    if not m or int(m.group(1)) < 14:
        problems.append('pyproject.toml: [tool.uv] needs exclude-newer = "14 days" (or more), so only versions at '
                        "least 14 days old are chosen")
    if not (root / "uv.lock").exists():
        problems.append("uv.lock is missing: run uv lock")
    return problems


def skill_names(root: Path, folder: str) -> list[str]:
    return sorted(path.name for path in (root / folder).glob("*") if path.is_dir())


def read_skill(path: Path) -> tuple[dict[str, str], str] | None:
    """A SKILL.md's settings and the text below them, or None when it has no settings. Each setting is kept as it is
    written, with the lines that continue it, so two files can be compared without reading YAML."""
    m = re.match(r"---\n(.*?\n)---\n(.*)", text(path), re.DOTALL) if path.is_file() else None
    if m is None:
        return None
    settings: dict[str, str] = {}
    key = ""
    for line in m.group(1).splitlines():
        if start := re.match(r"([\w-]+):", line):
            key = start.group(1)
            settings[key] = line
        elif key:
            settings[key] += "\n" + line
    return settings, m.group(2).strip("\n") + "\n"


def skill_itself_problems(name: str, settings: dict[str, str]) -> list[str]:
    """What is wrong with a real skill's own settings: without them there is nothing to write its pointer from."""
    path = f"{SKILLS}/{name}/SKILL.md"
    found = [f"{path}: has no {key}" for key in ("name", "description")
             if not settings.get(key, "").partition(":")[2].strip()]
    if not found and settings["name"].partition(":")[2].strip().strip("\"'") != name:
        found.append(f"{path}: its name has to be its folder's, {name}")
    return found


def skill_problems(root: Path) -> list[str]:
    """Each skill and its pointer match. A pointer may have settings of its own, which only Claude Code has."""
    problems = []
    skills = skill_names(root, SKILLS)
    for name in skills:
        skill = read_skill(root / SKILLS / name / "SKILL.md")
        if skill is None:
            problems.append(f"{SKILLS}/{name}/SKILL.md: missing, or doesn't start with its settings between two --- "
                            "lines")
            continue
        problems += skill_itself_problems(name, skill[0])
        path = f"{POINTERS}/{name}/SKILL.md"
        fix = "run: python3 ci/check_repo.py --fix"
        pointer = read_skill(root / path)
        if pointer is None:
            problems.append(f"{path}: the pointer to {SKILLS}/{name} is missing, or has no settings ({fix})")
            continue
        problems += [f"{path}: its {key} isn't the one in {SKILLS}/{name}/SKILL.md ({fix})"
                     for key in ("name", "description") if pointer[0].get(key) != skill[0].get(key)]
        if pointer[1] != POINTER_TEXT.format(skill=f"{SKILLS}/{name}/SKILL.md"):
            problems.append(f"{path}: its text isn't the fixed one ({fix})")
    problems += [f"{POINTERS}/{name}: there is no skill {SKILLS}/{name} for it. Put the skill there, or delete this"
                 for name in skill_names(root, POINTERS) if name not in skills]
    return problems


def fix_pointers(root: Path) -> list[str]:
    """Writes each skill's pointer, keeps the settings only the pointer has, and returns the ones that changed. It
    skips a skill that is wrong itself, and deletes nothing."""
    written = []
    for name in skill_names(root, SKILLS):
        skill = read_skill(root / SKILLS / name / "SKILL.md")
        if skill is None or skill_itself_problems(name, skill[0]):
            continue
        path = root / POINTERS / name / "SKILL.md"
        own = (read_skill(path) or ({}, ""))[0]
        settings = {**{key: skill[0][key] for key in ("name", "description")},
                    **{key: value for key, value in own.items() if key not in ("name", "description")}}
        content = "\n".join(["---", *settings.values(), "---", "",
                             POINTER_TEXT.format(skill=f"{SKILLS}/{name}/SKILL.md")])
        if not path.is_file() or text(path) != content:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            written.append(f"{POINTERS}/{name}/SKILL.md")
    return written


def problems(root: Path = ROOT) -> list[str]:
    cfg = flatten(tomllib.loads(text(root / CONFIG_FILE)))
    models = read_models(root)
    found = pin_problems(cfg, models)
    if (root / "renovate.json").exists():
        for name in [CONFIG_FILE, *git_files(root, ".github/workflows/*.yml")]:
            found += renovate_problems(text(root / "renovate.json"), name, text(root / name))
    else:
        found.append("renovate.json is missing")
    found += line_ending_problems(root)
    found += [f"{path}: a PowerShell file; the project has none (the package runs everything)"
              for path in git_files(root, "*.ps1", "*.psm1", "*.psd1")]
    for name in git_files(root, "*.md"):
        found += doc_problems(root, name, text(root / name)) + link_problems(root, name, text(root / name))
    found += unlinked_pages(root, git_files(root, "docs/*.md"))
    found += privacy_filter_problems(text(root / MODELS_CODE))
    found += open_weight_problems(models)
    found += model_name_problems(cfg, models)
    found += package_problems(root)
    found += skill_problems(root)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Checks the project's rules from AGENTS.md that a script can check.")
    parser.add_argument("--fix", action="store_true",
                        help=f"first write the pointers in {POINTERS} to the skills in {SKILLS}")
    if parser.parse_args().fix:
        for path in fix_pointers(ROOT):
            print(f"wrote {path}")
    found = problems()
    for problem in found:
        print(f"FAIL: {problem}")
    if found:
        print(f"\n{len(found)} rule(s) failed")
        return 1
    print("modelhearth rules: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
