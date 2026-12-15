"""load_settings against the package's defaults, a user's config.toml and MODELHEARTH_* variables, and its checks."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import DEFAULTS, MINE, SETTINGS

from modelhearth import Part, SettingsError, load_settings
from modelhearth._config import Key
from modelhearth._settings import settings_from_values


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
    # The defaults' key first, then the user's, in their order
    assert [c.name for c in s.litellm.clients] == ["openwebui", "opencode", "zeroclaw", "brother", "sandbox",
                                                   "review", "plan"]
    opencode = s.litellm.client("opencode")
    assert opencode is not None
    assert opencode.budget == config_values[("litellm", "keys", "opencode", "budget")]
    assert opencode.models == tuple(config_values[("litellm", "keys", "opencode", "models")])
    assert s.openwebui.port == config_values[("openwebui", "port")]
    assert s.tailnet.openwebui_https_port == config_values[("tailnet", "openwebui_https_port")]
    assert s.docker.mode == "auto"
    assert s.docker.wsl_distro == config_values[("wsl", "distro")]
    assert s.docker.wsl_memory == "48GB"


def test_the_defaults_alone_work_for_anyone() -> None:
    """Without the user's config.toml: the gateway's own key only, and nothing set for this PC."""
    s = load_settings()
    assert (s.defaults, s.config) == (DEFAULTS, None)
    assert [c.name for c in s.litellm.clients] == ["openwebui"]   # the agents' keys go in your config.toml
    assert (s.docker.wsl_memory, s.docker.wsl_swap) == (None, None)


def test_the_home_folder_s_config_is_found(home: Path) -> None:
    """~/.modelhearth/config.toml (here the test's MODELHEARTH_HOME) is read by default, models.toml beside it too."""
    for name in ("config.toml", "models.toml"):
        shutil.copyfile(SETTINGS / name, home / name)
    s = load_settings()
    assert s.config == home / "config.toml" and s.litellm.models_file == home / "models.toml"
    assert s.litellm.client("opencode") is not None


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
    mine = write(tmp_path / "config.toml", '[litellm]\nkey = "opencode"\n[openwebui]\nprot = 3001\n'
                                           '[wsl]\nmemory = "8GB"\n[litellm.keys.opencode]\nbudget = 1\n'
                                           'models = ["local/qwen4-35b-a3b"]\nmodel = "x"\n')
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert [p.split(" sets ")[1].split(",")[0] for p in e.value.problems] == [
        "litellm.key", "litellm.keys.opencode.model", "openwebui.prot"]


def test_an_environment_variable_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = write(tmp_path / "config.toml", '[model]\nport = 8001\n')
    monkeypatch.setenv("MODELHEARTH_MODEL_PORT", "8002")
    monkeypatch.setenv("MODELHEARTH_WSL_MEMORY", "32GB")
    monkeypatch.setenv("MODELHEARTH_TAILNET_LITELLM_HTTP_PORT", "")
    s = load_settings(mine)
    assert (s.model.port, s.docker.wsl_memory, s.tailnet.litellm_port) == (8002, "32GB", None)


def test_a_setting_with_another_name_now_says_which(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = write(tmp_path / "config.toml", "[vllm]\nport = 8001\nstart_wait_minutes = 5\n")
    monkeypatch.setenv("MODELHEARTH_VLLM_START_MAX_USED_MIB", "1900")
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert e.value.problems == [
        f"{mine} sets vllm.port, which is called model.port now",
        f"{mine} sets vllm.start_wait_minutes, which is called model.start_wait_minutes now",
        "the environment variable MODELHEARTH_VLLM_START_MAX_USED_MIB is called "
        "MODELHEARTH_MODEL_START_MAX_USED_MIB now"]


def test_an_environment_variable_sets_a_client_key_s_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """A list's items are separated by spaces."""
    monkeypatch.setenv("MODELHEARTH_LITELLM_KEYS_OPENCODE_MODELS", "local/qwen4-35b-a3b cloud/glm-5.3")
    monkeypatch.setenv("MODELHEARTH_LITELLM_KEYS_OPENCODE_BUDGET", "2.5")
    opencode = load_settings(MINE).litellm.client("opencode")
    assert opencode is not None and opencode.models == ("local/qwen4-35b-a3b", "cloud/glm-5.3")
    assert opencode.budget == 2.5


def test_an_environment_variable_that_names_no_setting_is_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELHEARTH_MODEL_PROT", "8001")
    monkeypatch.setenv("MODELHEARTH_LITELLM_KEYS_NOBODY_MODELS", "local/qwen4-35b-a3b")   # no such client in the files
    with pytest.raises(SettingsError) as e:
        load_settings()
    assert e.value.problems == ["the environment variable MODELHEARTH_LITELLM_KEYS_NOBODY_MODELS isn't one of these "
                                "settings",
                                "the environment variable MODELHEARTH_MODEL_PROT isn't one of these settings"]


def test_a_pin_stays_in_the_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = write(tmp_path / "config.toml", '[litellm]\nversion = "1.107.0"\n[vllm]\nimage_tag = "latest"\n')
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert e.value.problems == [f"{mine} sets litellm.version: pins stay in {DEFAULTS}",
                                f"{mine} sets vllm.image_tag: pins stay in {DEFAULTS}"]
    monkeypatch.setenv("MODELHEARTH_POSTGRES_IMAGE", "docker.io/library/postgres:latest")
    with pytest.raises(SettingsError) as e:
        load_settings()
    assert e.value.problems == [f"MODELHEARTH_POSTGRES_IMAGE would change postgres.image, a pin: pins stay in "
                                f"{DEFAULTS}"]


def test_a_client_key_needs_a_budget_and_models(tmp_path: Path) -> None:
    mine = write(tmp_path / "config.toml", '[litellm.keys.opencode]\nbudget = 5\n[litellm.keys.zeroclaw]\n'
                                           'models = []\n[litellm.keys."Bad!"]\nbudget = 1\n')
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert e.value.problems[:3] == ["[litellm.keys.opencode] needs models",
                                    "[litellm.keys.zeroclaw] needs budget and models",
                                    "litellm.keys: 'Bad!' can't be a key name (a-z, 0-9, _ and -)"]


def test_every_problem_at_once(config_values: dict[Key, Any]) -> None:
    values = {**config_values, ("litellm", "image"): "ghcr.io/berriai/litellm:main",
              ("openwebui", "port"): config_values[("litellm", "port")], ("model", "port"): "none",
              ("docker", "mode"): "podman", ("wsl", "memory"): 48}
    del values[("litellm", "keys", "opencode", "budget")]
    with pytest.raises(SettingsError) as e:
        settings_from_values(values, DEFAULTS, MINE)
    text = "\n".join(e.value.problems)
    for expected in ("model.port must be a whole number", "litellm.image: 'ghcr.io/berriai/litellm:main' is not",
                     "[litellm.keys.opencode] needs budget", "openwebui.port and litellm.port are both 4000",
                     "docker.mode must be one of auto, native, wsl", "wsl.memory: '48' is not like 48GB"):
        assert expected in text
    assert len(e.value.problems) == 6


def test_a_port_an_environment_variable_set_is_named_by_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODELHEARTH_OPENWEBUI_PORT", "4000")
    with pytest.raises(SettingsError) as e:
        load_settings()
    assert e.value.problems == ["MODELHEARTH_OPENWEBUI_PORT and litellm.port are both 4000"]


def test_not_toml_is_a_problem(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="is not TOML"):
        load_settings(write(tmp_path / "config.toml", "WSL_MEMORY=48GB\n"))


def test_parts() -> None:
    assert [p.value for p in Part] == ["model", "litellm", "openwebui"]


def test_what_the_stack_makes_goes_in_its_home_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Secrets, keys and reports go in ~/.modelhearth, or the folder MODELHEARTH_HOME names."""
    from modelhearth import Stack
    from modelhearth._paths import home_dir
    monkeypatch.setenv("MODELHEARTH_HOME", str(tmp_path / "mine"))
    assert Stack(load_settings(MINE)).data_dir == tmp_path / "mine"
    assert home_dir("modelhearth", "MODELHEARTH_HOME", {}) == Path.home() / ".modelhearth"
