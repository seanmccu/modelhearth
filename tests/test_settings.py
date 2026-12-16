"""load_settings against the package's defaults and a user's config.toml, and its checks."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import DEFAULTS, MINE, SETTINGS

from modelhearth._config import Key, flatten
from modelhearth._errors import SettingsError
from modelhearth._settings import Part, as_tables, load_settings, settings_from_values


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_the_defaults_and_mine(config_values: dict[Key, Any]) -> None:
    s = load_settings(MINE)
    assert (s.defaults, s.config) == (DEFAULTS, MINE)
    assert s.model.port == config_values[("model", "port")]
    assert s.vllm.image.pinned == config_values[("vllm", "image")]
    assert s.litellm.image.pinned == config_values[("litellm", "image")]
    assert s.litellm.image.tag == config_values[("litellm", "version")]
    assert s.litellm.postgres_image.pinned == config_values[("postgres", "image")]
    assert s.litellm.postgres_image.tag == "16"
    assert [c.name for c in s.keys] == ["chat", "opencode", "zeroclaw", "brother", "sandbox", "review",
                                                   "plan"]
    opencode = s.key("opencode")
    assert opencode is not None
    assert opencode.budget == config_values[("keys", "opencode", "budget")]
    assert opencode.models == tuple(config_values[("keys", "opencode", "models")])
    assert s.tailnet.litellm_port == config_values[("tailnet", "litellm_http_port")]
    assert s.docker.mode == "auto"
    assert s.docker.wsl_distro == config_values[("wsl", "distro")]
    assert s.docker.wsl_memory == "48GB"


def test_the_defaults_alone_work_for_anyone() -> None:
    """Without the user's config.toml: no client keys, and nothing set for this PC."""
    s = load_settings()
    assert (s.defaults, s.config) == (DEFAULTS, None)
    assert s.keys == ()   # each app's key goes in your config.toml
    assert (s.docker.wsl_memory, s.docker.wsl_swap) == (None, None)


def test_the_home_folder_s_config_is_found(home: Path) -> None:
    """~/.modelhearth/config.toml (here the test's MODELHEARTH_HOME) is read by default, models.toml beside it too."""
    for name in ("config.toml", "models.toml"):
        shutil.copyfile(SETTINGS / name, home / name)
    s = load_settings()
    assert s.config == home / "config.toml" and s.litellm.models_file == home / "models.toml"
    assert s.key("opencode") is not None


def test_modelhearth_config_names_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = write(tmp_path / "elsewhere.toml", '[wsl]\nmemory = "8GB"\n')
    monkeypatch.setenv("MODELHEARTH_CONFIG", str(mine))
    assert load_settings().docker.wsl_memory == "8GB"
    monkeypatch.setenv("MODELHEARTH_CONFIG", str(tmp_path / "missing.toml"))
    with pytest.raises(SettingsError, match="MODELHEARTH_CONFIG names .*missing.toml, which does not exist"):
        load_settings()


def test_a_missing_config_file_fails(tmp_path: Path) -> None:
    """A file that's named must be there: a typo doesn't quietly leave every setting at its default."""
    with pytest.raises(SettingsError, match="does not exist"):
        load_settings(tmp_path / "config.toml")


def test_a_setting_nothing_reads_is_a_problem(tmp_path: Path) -> None:
    mine = write(tmp_path / "config.toml", '[litellm]\nkey = "opencode"\n[tailnet]\nprot = 3001\n'
                                           '[wsl]\nmemory = "8GB"\n[keys.opencode]\nbudget = 1\n'
                                           'models = ["local/qwen4-35b-a3b"]\nmodel = "x"\n')
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert [p.split(" sets ")[1].split(",")[0] for p in e.value.problems] == [
        "keys.opencode.model", "litellm.key", "tailnet.prot"]


def test_a_pin_stays_in_the_defaults(tmp_path: Path) -> None:
    mine = write(tmp_path / "config.toml", '[litellm]\nversion = "1.107.0"\n[vllm]\nimage_tag = "latest"\n'
                                           '[vllm.extension]\nrepo = "https://example.com/other.git"\n')
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert e.value.problems == [f"{mine} sets litellm.version: pins stay in {DEFAULTS}",
                                f"{mine} sets vllm.extension.repo: pins stay in {DEFAULTS}",
                                f"{mine} sets vllm.image_tag: pins stay in {DEFAULTS}"]


def test_a_client_key_needs_a_budget_and_models(tmp_path: Path) -> None:
    mine = write(tmp_path / "config.toml", '[keys.opencode]\nbudget = 5\n[keys.zeroclaw]\n'
                                           'models = []\n[keys."Bad!"]\nbudget = 1\n')
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert e.value.problems[:3] == ["[keys.opencode] needs models",
                                    "[keys.zeroclaw] needs budget and models",
                                    "keys: 'Bad!' can't be a key name (a-z, 0-9, _ and -)"]


def test_every_problem_at_once(config_values: dict[Key, Any]) -> None:
    values = {**config_values, ("litellm", "image"): "ghcr.io/berriai/litellm:main",
              ("litellm", "db_port"): config_values[("litellm", "port")], ("model", "port"): "none",
              ("docker", "mode"): "podman", ("wsl", "memory"): 48}
    del values[("keys", "opencode", "budget")]
    with pytest.raises(SettingsError) as e:
        settings_from_values(values, DEFAULTS, MINE)
    text = "\n".join(e.value.problems)
    for expected in ("model.port must be a whole number", "litellm.image: 'ghcr.io/berriai/litellm:main' is not",
                     "[keys.opencode] needs budget", "litellm.db_port and litellm.port are both 4000",
                     "docker.mode must be one of auto, native, wsl", "wsl.memory: '48' is not like 48GB"):
        assert expected in text
    assert len(e.value.problems) == 6


def test_two_parts_can_not_share_a_port(tmp_path: Path) -> None:
    with pytest.raises(SettingsError) as e:
        load_settings(write(tmp_path / "config.toml", "[litellm]\ndb_port = 4000\n"))
    assert e.value.problems == ["litellm.db_port and litellm.port are both 4000"]


def test_config_json_has_config_toml_s_tables_and_names(config_values: dict[Key, Any]) -> None:
    """as_tables (modelhearth config): every setting under its own name, so a script and a person read the same file."""
    tables = as_tables(load_settings(MINE))
    assert [tables.pop(k) for k in ("defaults", "config", "models_file")] == [
        str(DEFAULTS), str(MINE), str(SETTINGS / "models.toml")]
    assert [m["name"] for m in tables.pop("models")][0] == "local/qwen4-35b-a3b"
    assert flatten(tables) == {**config_values, ("model", "use"): "local/qwen4-35b-a3b"}


def test_not_toml_is_a_problem(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="is not TOML"):
        load_settings(write(tmp_path / "config.toml", "WSL_MEMORY=48GB\n"))


def test_parts() -> None:
    assert [p.value for p in Part] == ["model", "litellm"]


def test_what_the_stack_makes_goes_in_its_home_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Secrets, keys and reports go in ~/.modelhearth, or the folder MODELHEARTH_HOME names."""
    from modelhearth._paths import home_dir
    from modelhearth._stack import Stack
    monkeypatch.setenv("MODELHEARTH_HOME", str(tmp_path / "mine"))
    assert Stack(load_settings(MINE)).data_dir == tmp_path / "mine"
    assert home_dir("modelhearth", "MODELHEARTH_HOME", {}) == Path.home() / ".modelhearth"
