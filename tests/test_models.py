"""The model list (models.toml): reading it, LiteLLM's config and OpenCode's entries made from it."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from conftest import DEFAULTS, MINE, SETTINGS

from modelhearth import ExpertCache, GatewayModel, SettingsError, VllmModel, load_settings
from modelhearth._engines import engine_for
from modelhearth._models import (
    CHINA_PROVIDERS,
    FP8_OR_BETTER,
    litellm_config,
    opencode_config,
    read_models,
)
from modelhearth.cli import main

REVISION = "0" * 40
# The least a local model needs
LOCAL_X = (f'[[model]]\nname = "local/x"\nengine = "vllm"\nrepo = "org/X-1B"\nrevision = "{REVISION}"\n'
           'served_names = ["x"]\ncontext = 1\noutput = 1\n')
LOCAL = LOCAL_X.replace('"local/x"', '"local/qwen4-35b-a3b"')
CLOUD = ('[[model]]\nname = "cloud/glm-5.3"\ntitle = "GLM 5.3"\nopenrouter = "z-ai/glm-5.3"\nopen_weights = true\n'
         'context = 1000000\noutput = 32000\n')


def models(tmp_path: Path, text: str) -> tuple[tuple[GatewayModel, ...], list[str]]:
    path = tmp_path / "models.toml"
    path.write_text(text, encoding="utf-8")
    problems: list[str] = []
    return read_models(path, problems.append), problems


def test_the_default_list_has_one_model_on_either_engine() -> None:
    """One entry describes a local model, how its engine serves it included. Basalt's comes first: the default."""
    s = load_settings()
    assert s.litellm.models_file == DEFAULTS.parent / "models.toml"
    assert [(m.name, m.engine, m.context, m.output) for m in s.litellm.models] == [
        ("local/qwen4-35b-a3b", "basalt", 131072, 32768), ("local/qwen4-35b-a3b-vllm", "vllm", 131072, 32768)]
    assert s.local_model == s.litellm.models[0]
    b = s.litellm.models[0].basalt
    assert b is not None
    assert (b.repo, b.file, b.served_name, b.kv, b.max_running, b.vision, b.args) == (
        "jesdga/Qwen4-35B-A3B-Basalt", "Qwen4-35B-A3B-NVFP4.basalt", "qwen4", "nvfp4", 4, False, ())
    vm = s.litellm.models[1].vllm
    assert vm is not None and vm.args[0] == "--trust-remote-code"
    assert vm == VllmModel("local-inference-lab/Qwen4-35B-A3B-NVFP4", "2dcbb0bfb2aa3144d979d588ed01c97732aa5bee",
                           "Qwen4-35B-A3B-NVFP4", ("qwen4", "qwen4-35b-a3b"), 1400000000, 2048, False, vm.args,
                           ExpertCache(56, 96, "auto"))


def test_the_least_a_local_model_needs(tmp_path: Path) -> None:
    found, problems = models(tmp_path, LOCAL_X)
    assert problems == []
    assert found[0].vllm == VllmModel("org/X-1B", REVISION, "X-1B", ("x",))
    found, problems = models(tmp_path, LOCAL_X + 'folder = "x-old"\nvision = true\n[model.expert_cache]\n'
                                                 'active = 8\nslots = 16\nhost_rows = 256\n')
    assert problems == []
    assert found[0].vllm is not None and (found[0].vllm.folder, found[0].vllm.vision) == ("x-old", True)
    assert found[0].vllm.expert_cache == ExpertCache(8, 16, 256)


def test_several_local_models_and_the_one_in_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    image = f"registry.example/vllm@sha256:{'a' * 64}"
    (tmp_path / "models.toml").write_text(LOCAL + f'image = "{image}"\n' + LOCAL_X + CLOUD, encoding="utf-8")
    mine = tmp_path / "config.toml"
    mine.write_text("", encoding="utf-8")
    first = load_settings(mine)   # none named: the first one
    assert first.local_model is not None and first.local_model.name == "local/qwen4-35b-a3b"
    # LiteLLM offers the one that runs, not the other
    assert [m.name for m in first.offered] == ["local/default", "local/qwen4-35b-a3b", "cloud/glm-5.3"]
    engine = engine_for(first)
    assert engine is not None and engine.image == image
    assert engine.image_setting == "local/qwen4-35b-a3b's image in the model list"

    mine.write_text('[model]\nuse = "local/x"\n', encoding="utf-8")
    other = load_settings(mine)
    assert [m.name for m in other.offered] == ["local/default", "local/x", "cloud/glm-5.3"]
    engine = engine_for(other)
    assert engine is not None and engine.served_name == "x"
    assert (engine.image, engine.image_setting) == (other.vllm.image.pinned, "vllm.image")

    monkeypatch.setenv("MODELHEARTH_MODEL_USE", "cloud/glm-5.3")
    with pytest.raises(SettingsError, match="MODELHEARTH_MODEL_USE is cloud/glm-5.3, which isn't a local model in"):
        load_settings(mine)


def test_a_model_list_beside_the_config_replaces_the_default() -> None:
    s = load_settings(MINE)
    assert s.litellm.models_file == SETTINGS / "models.toml"
    assert [m.name for m in s.litellm.models] == ["local/qwen4-35b-a3b", "cloud/deepseek-v4.1-flash",
                                                  "cloud/deepseek-v4-pro-0813", "cloud/glm-5.3"]
    model = s.litellm.model("cloud/glm-5.3")
    assert model is not None and model.openrouter == "z-ai/glm-5.3" and model.open_weights


def test_a_config_without_one_keeps_the_default(tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text('[wsl]\nmemory = "8GB"\n', encoding="utf-8")
    assert load_settings(tmp_path / "config.toml").litellm.models_file == DEFAULTS.parent / "models.toml"


def test_a_key_may_only_name_models_in_the_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = tmp_path / "config.toml"
    mine.write_text('[litellm.keys.openwebui]\nmodels = ["local/qwen4-35b-a3b", "cloud/glm-5.3"]\n',
                    encoding="utf-8")
    with pytest.raises(SettingsError) as e:
        load_settings(mine)
    assert e.value.problems == [f"litellm.keys.openwebui.models names cloud/glm-5.3, which "
                                f"{DEFAULTS.parent / 'models.toml'} doesn't define"]
    # Named by its environment variable when that set it
    monkeypatch.setenv("MODELHEARTH_LITELLM_KEYS_OPENWEBUI_MODELS", "cloud/glm-5.3")
    with pytest.raises(SettingsError) as e:
        load_settings()
    assert e.value.problems[0].startswith("MODELHEARTH_LITELLM_KEYS_OPENWEBUI_MODELS names cloud/glm-5.3, which")
    (tmp_path / "models.toml").write_text(LOCAL + CLOUD, encoding="utf-8")
    assert load_settings(mine).litellm.client("openwebui") is not None


def test_every_cloud_model_gets_the_privacy_filters() -> None:
    s = load_settings(MINE)
    config = json.loads(litellm_config(s.litellm.models))
    entries = {e["model_name"]: e for e in config["model_list"]}
    local = entries.pop("local/qwen4-35b-a3b")
    assert local["litellm_params"]["model"] == "hosted_vllm/qwen4"
    assert local["model_info"] == {"max_input_tokens": 131072, "max_output_tokens": 32768}
    assert len(entries) == 3
    for entry in entries.values():
        params = entry["litellm_params"]
        assert params["model"].startswith("openrouter/")
        assert params["api_key"] == "os.environ/OPENROUTER_API_KEY"
        assert params["extra_body"]["provider"] == {"data_collection": "deny", "quantizations": list(FP8_OR_BETTER),
                                                    "ignore": list(CHINA_PROVIDERS)}
        assert entry["model_info"] == {"disable_background_health_check": True, "max_input_tokens": 1000000,
                                       "max_output_tokens": 32000}
    assert config["general_settings"] == {"master_key": "os.environ/LITELLM_MASTER_KEY",
                                          "database_url": "os.environ/DATABASE_URL"}


def test_a_closed_model_gets_no_quantization_filter(tmp_path: Path) -> None:
    found, problems = models(tmp_path, '[[model]]\nname = "cloud/gpt-6"\nopenrouter = "openai/gpt-6"\n'
                                       'context = 400000\noutput = 128000\n')
    assert problems == []
    provider = json.loads(litellm_config(found))["model_list"][0]["litellm_params"]["extra_body"]["provider"]
    assert provider == {"data_collection": "deny", "ignore": list(CHINA_PROVIDERS)}


def test_a_list_without_the_local_model_is_cloud_only(tmp_path: Path) -> None:
    found, problems = models(tmp_path, CLOUD)
    assert problems == [] and [m.cloud for m in found] == [True]


@pytest.mark.parametrize(("text", "problem"), [
    ('[[model]]\nname = "local/x"\ncontext = 1\noutput = 1\n', "set either engine = \"vllm\""),
    ('[[model]]\nname = "cloud/x"\nengine = "vllm"\nopenrouter = "a/b"\ncontext = 1\noutput = 1\n', "set either"),
    (LOCAL_X.replace("local/x", "cloud/x"), "a model with an engine is named local/"),
    ('[[model]]\nname = "local/x"\nopenrouter = "a/b"\ncontext = 1\noutput = 1\n', "a cloud model is named cloud/"),
    ('[[model]]\nname = "cloud/x"\nopenrouter = "no-slash"\ncontext = 1\noutput = 1\n', "an id like"),
    (LOCAL_X.replace("local/x", "x"), "name must be <local|cloud>/"),
    (LOCAL_X.replace("context = 1\n", ""), "context must be a whole number"),
    (LOCAL_X.replace("output = 1\n", ""), "output must be a whole number"),
    (LOCAL_X.replace('repo = "org/X-1B"\n', ""), "repo must be the model's Hugging Face repo"),
    (LOCAL_X.replace('"org/X-1B"', '"X-1B"'), "repo must be"),
    (LOCAL_X.replace(REVISION, "main"), "all 40 characters"),
    (LOCAL_X.replace('["x"]', "[]"), "served_names must list"),
    (LOCAL_X.replace('["x"]', '"x"'), "served_names must list"),
    (LOCAL_X + 'folder = "a/b"\n', "folder must be a folder name"),
    (LOCAL_X + "kv_cache_bytes = 0\n", "kv_cache_bytes must be a whole number above 0"),
    (LOCAL_X + 'max_batched_tokens = "2048"\n', "max_batched_tokens must be"),
    (LOCAL_X + 'vision = "off"\n', "vision is true or false"),
    (LOCAL_X + 'args = "--x"\n', "args must list"),
    (LOCAL_X + "args = [1]\n", "args must list"),
    (LOCAL_X + 'vllm_args = ["--x"]\n', "vllm_args is called args now"),
    (LOCAL_X.replace('engine = "vllm"', "vllm = true"), 'engine = "vllm" replaces vllm = true'),
    (LOCAL_X.replace('"vllm"', '"llama.cpp"'), "engine = \"basalt\", not 'llama.cpp'"),
    (LOCAL_X + 'image = "vllm/vllm-openai:latest"\n', "image must be the engine's image with its digest"),
    (LOCAL_X + "expert_cache = true\n", "expert_cache must be a table with active, slots and host_rows"),
    (LOCAL_X + "[model.expert_cache]\nactive = 8\n", "slots must be a whole number above 0"),
    (LOCAL_X + "[model.expert_cache]\nactive = 8\nslots = 9\nhost_rows = 300\n", 'host_rows must be "auto"'),
    (LOCAL_X + "[model.expert_cache]\nactive = 8\nslots = 9\nbank = 1\n", "unknown bank"),
    ('[[model]]\nname = "cloud/x"\nopenrouter = "a/b"\ncontext = 1\noutput = 1\nrepo = "a/b"\n',
     "a cloud model has no repo"),
    ('[[model]]\nname = "cloud/x"\nopenrouter = "a/b"\ncontext = 0\noutput = 1\n', "context must be a whole number"),
    ('[[model]]\nname = "cloud/x"\nopenrouter = "a/b"\ncontext = 1\noutput = 1\nprice = 3\n', "unknown price"),
    (LOCAL_X.replace("local/x", "local/default"), "local/default is the gateway's name for the local model in use"),
    (LOCAL + LOCAL, "defines local/qwen4-35b-a3b twice"),
    (LOCAL + LOCAL_X.replace("org/", "other/"), "are different models in the same folder, X-1B"),
    ('model = "x"\n', "must be a list of [[model]] tables"),
    ('[other]\n', "only [[model]] tables belong here"),
    ("[[model\n", "isn't valid TOML"),
])
def test_a_bad_model_list_is_a_problem(tmp_path: Path, text: str, problem: str) -> None:
    _, problems = models(tmp_path, text)
    assert any(problem in p for p in problems), problems


def test_a_missing_model_list_is_a_problem(tmp_path: Path) -> None:
    problems: list[str] = []
    assert read_models(tmp_path / "models.toml", problems.append) == ()
    assert problems and problems[0].startswith("can't read")


def test_opencode_entries_carry_the_limits() -> None:
    s = load_settings(MINE)
    data = json.loads(opencode_config(s.litellm.models, "http://localhost:4000/v1"))
    provider = data["providers"]["litellm"]
    assert provider["settings"] == {"baseURL": "http://localhost:4000/v1", "apiKey": "{env:LITELLM_API_KEY}"}
    assert provider["models"]["local/qwen4-35b-a3b"] == {"name": "Qwen4 35B-A3B (local, via LiteLLM)",
                                                         "limit": {"context": 131072, "output": 32768}}
    assert provider["models"]["cloud/glm-5.3"]["limit"] == {"context": 1000000, "output": 32000}
    assert data["model"] == "litellm/local/qwen4-35b-a3b"


def opencode(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(["--config", str(MINE), "opencode", *argv], out=out, err=io.StringIO())
    return code, out.getvalue()


def test_the_opencode_command_writes_a_key_s_models(tmp_path: Path) -> None:
    code, text = opencode("--key", "brother")
    assert code == 0
    assert list(json.loads(text)["providers"]["litellm"]["models"]) == ["local/qwen4-35b-a3b"]
    code, text = opencode()
    assert code == 0 and len(json.loads(text)["providers"]["litellm"]["models"]) == 5   # and local/default
    path = tmp_path / "opencode" / "opencode.json"
    code, text = opencode("--key", "opencode", "--out", str(path))
    assert code == 0 and "wrote" in text and "4 models" in text
    raw = path.read_bytes()
    assert b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf") and b"sk-" not in raw
    err = io.StringIO()
    code = main(["--config", str(MINE), "opencode", "--key", "nobody"],
                out=io.StringIO(), err=err)
    assert code == 1 and err.getvalue().startswith("FAIL 'nobody' is not a client key (litellm.keys has openwebui")
