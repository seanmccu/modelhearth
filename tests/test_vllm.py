"""vLLM through modelhearth: its compose service, start with the startup milestones and the VRAM guard, stop,
restart, status, test, the activity view, and the benchmarks."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from itertools import islice
from pathlib import Path

import pytest
from stackworld import SERVED, SETTINGS, VLLM_PINNED, World, cloud_only, lines, make, no_expert_cache

from modelhearth import ModelhearthError, NotRunning, _vllm
from modelhearth._compose import render
from modelhearth._server import split_log

PROM = """# HELP x
vllm:num_requests_running{{model="qwen4"}} {running}
vllm:num_requests_waiting{{model="qwen4"}} 0
vllm:request_success_total{{finished_reason="stop"}} {done}
vllm:request_success_total{{finished_reason="length"}} 0
vllm:request_prompt_tokens_sum {ptok}
vllm:request_prefill_kv_computed_tokens_sum {computed}
vllm:request_prefill_time_seconds_sum {pre_t}
vllm:request_generation_tokens_sum {gtok}
vllm:request_decode_time_seconds_sum {dec_t}
vllm:time_to_first_token_seconds_sum {pre_t}
vllm:time_to_first_token_seconds_count {done}
vllm:generation_tokens_total {live_gtok}
vllm:prompt_tokens_total {live_ptok}
vllm:kv_cache_usage_perc 0.07
"""


def prom(running: int = 0, done: int = 0, ptok: int = 0, computed: int = 0, pre_t: float = 0, gtok: int = 0,
         dec_t: float = 0, live_ptok: int = 0, live_gtok: int = 0) -> str:
    """Counters: the request_* sums grow when a request finishes, the *_tokens_total ones as it runs."""
    return PROM.format(running=running, done=done, ptok=ptok, computed=computed, pre_t=pre_t, gtok=gtok, dec_t=dec_t,
                       live_ptok=live_ptok, live_gtok=live_gtok)


def booting(tmp_path: Path, **kw: object) -> tuple[World, object]:
    world = World()
    world.vllm_up = False
    world.boot_after = 4
    for k, v in kw.items():
        setattr(world, k, v)
    return world, make(tmp_path, world)


def test_the_compose_service() -> None:
    data = json.loads(render(SETTINGS, {}, "", "k$y"))
    vllm = data["services"]["model"]
    assert vllm["image"] == VLLM_PINNED and vllm["profiles"] == ["gpu"]
    assert vllm["ports"] == ["127.0.0.1:8000:8000", "[::1]:8000:8000"]   # loopback only, never the tailnet
    assert sorted(m.split(":")[0] for m in vllm["volumes"]) == ["models", "vllm-cache", "vllm-ext"]
    assert vllm["deploy"]["resources"]["reservations"]["devices"][0]["capabilities"] == ["gpu"]
    command = vllm["command"]
    assert command[0] == f"/models/{SERVED.folder}"
    assert command[command.index("--served-model-name") + 1:][:2] == list(SERVED.served_names)
    assert f"--kv-cache-memory={SERVED.kv_cache_bytes}" in command
    assert "--language-model-only" in command   # vision = false
    assert command[-2:] == ["--api-key", "k$$y"]
    assert data["services"]["litellm"]["environment"]["MODEL_API_KEY"] == "k$$y"
    env = vllm["environment"]
    assert SERVED.expert_cache is not None
    assert env["PAPE_EXPERT_CACHE_HOST_ROWS"] == str(256 - SERVED.expert_cache.active + 6)   # auto
    # A connection Open WebUI's database keeps from before may name the service vllm
    assert vllm["networks"] == {"default": {"aliases": ["vllm"]}}
    assert "--api-key" not in json.loads(render(SETTINGS, {}, "", None))["services"]["model"]["command"]


# vLLM's command before the model's own flags moved into the model list: the default must give the same
OLD_COMMAND = [
    "/models/Qwen4-35B-A3B-NVFP4", "--served-model-name", "qwen4", "qwen4-35b-a3b", "--trust-remote-code",
    "--max-model-len", "131072", "--kv-cache-dtype", "nvfp4", "--kv-cache-memory=1400000000",
    "--gpu-memory-utilization", "0.9", "--engram-config", '{"disk_offload": true}', "--cpu-offload-gb", "20",
    "--cpu-offload-params", "experts", "--speculative-config",
    '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}', "--max-num-seqs", "2",
    "--max-num-batched-tokens", "2048", "--language-model-only", "--compilation-config",
    '{"cudagraph_capture_sizes":[1,2,3,4]}', "--reasoning-parser", "qwen4", "--enable-auto-tool-choice",
    "--tool-call-parser", "qwen4", "--enable-prompt-tokens-details", "--enable-sleep-mode", "--worker-extension-cls",
    "pape_vllm_ext.extension.PapeExtension"]


def flag_values(command: list[str]) -> list[tuple[str, ...]]:
    """Each flag with the values after it, in order of the flags: vLLM doesn't care where a flag is."""
    groups: list[list[str]] = [[command[0]]]
    for word in command[1:]:
        if word.startswith("--"):
            groups.append([word])
        else:
            groups[-1].append(word)
    return sorted(tuple(g) for g in groups)


@pytest.mark.parametrize("models", ["stack", "settings"])
def test_the_default_model_list_gives_the_same_command_as_before(models: str) -> None:
    """The vLLM entry in src/modelhearth/defaults/models.toml (no config.toml) and the one beside the test config.toml,
    which copies it."""
    from modelhearth import load_settings
    settings = SETTINGS if models == "settings" else load_settings(
        environ={"MODELHEARTH_MODEL_USE": "local/qwen4-35b-a3b-vllm"})
    assert _vllm.expert_cache(settings)
    assert flag_values(_vllm.args(settings, None)) == flag_values(OLD_COMMAND)


def test_without_the_expert_cache_vllm_runs_plain() -> None:
    settings = no_expert_cache()
    data = json.loads(render(settings, {}, "", None))["services"]["model"]
    assert "--worker-extension-cls" not in data["command"]
    assert "--reasoning-parser" in data["command"]   # the model's own flags stay
    assert data["environment"] == {"VLLM_WSL2_ENABLE_PIN_MEMORY": "1"}
    assert sorted(m.split(":")[0] for m in data["volumes"]) == ["models", "vllm-cache"]
    assert "no expert cache" in _vllm.launched(settings, None)
    # A cloud-only stack's vLLM service (never started) has no command
    assert "command" not in json.loads(render(cloud_only(), {}, "", None))["services"]["model"]


def test_without_the_expert_cache_start_needs_no_extension_volume(tmp_path: Path) -> None:
    world = World()
    world.vllm_up, world.boot_after = False, 4
    stack = make(tmp_path, world, no_expert_cache())
    world.volumes.discard("modelhearth_vllm-ext")
    world.ext_head = "0" * 40   # would fail the extension check, which is skipped
    report = stack.start(skip={"openwebui"})
    assert report.ok, "\n".join(lines(report))


def test_start_reports_the_milestones_until_ready(tmp_path: Path) -> None:
    world, stack = booting(tmp_path)
    report = stack.start(skip={"openwebui"})
    text = "\n".join(lines(report))
    assert report.ok, text
    ups = [c for c in world.calls if "up" in c and "model" in c]
    assert len(ups) == 1
    assert "VRAM in use before start: 400 MiB" in text
    assert "launched (context 131072, bank 56 slots, host rows 206" in text
    assert "extension loaded" in text and "loading model (experts go to pinned host RAM)" in text
    assert "Model loading took 18.2 GiB" in text
    assert "ready on http://localhost:8000/v1" in text
    assert text.count("extension loaded") == 1   # each log line once, though the log is read again and again
    # LiteLLM starts while vLLM boots: its section comes before the wait
    assert text.index("Starting Postgres and LiteLLM") < text.index("Waiting for vLLM")
    # A second start leaves the running vLLM alone
    again = stack.start(skip={"openwebui", "litellm"})
    assert again.ok and any("already running on" in line for line in lines(again))
    assert len([c for c in world.calls if "up" in c and "model" in c]) == 1


def test_the_milestones_start_at_this_run(tmp_path: Path) -> None:
    world, stack = booting(tmp_path, boot_after=3)
    world.started_at = "2026-12-11T07:30:20.458986289Z"   # a container started again keeps its earlier runs' log
    assert stack.start(skip={"openwebui", "litellm"}).ok
    assert world.log_since[0] == "2026-12-11T07:30:20.458986289Z"
    world2, stack2 = booting(tmp_path / "never", boot_after=3)   # Docker's zero time: from the start
    assert stack2.start(skip={"openwebui", "litellm"}).ok
    assert world2.log_since[0] == "1970-01-01T00:00:00Z"


def test_start_shows_a_status_line_while_it_waits(tmp_path: Path) -> None:
    world, stack = booting(tmp_path, boot_after=8, wsl=True)
    report = stack.start(skip={"openwebui", "litellm"})
    text = "\n".join(lines(report))
    assert report.ok, text
    assert "| VRAM 0.4/15.9 GiB | RAM used 24 GiB" in text
    assert world.spawned and world.spawned[0][-1] == "exec -a modelhearth-keep-wsl-up sleep infinity"
    assert "WSL stays up without a window" in text
    stack.start(skip={"openwebui", "litellm"})
    assert len(world.spawned) == 1   # one keep-alive, not one per start
    kept = stack.stop(skip={"openwebui"})
    assert kept.ok and world.keep_alive   # Open WebUI still runs, so WSL must stay up
    stopped = stack.stop()
    assert stopped.ok and not world.keep_alive and "WSL may shut down" in "\n".join(lines(stopped))


def test_the_vram_guard(tmp_path: Path) -> None:
    world, stack = booting(tmp_path, vram=[9000, 9000, 9000, 900])
    report = stack.start(skip={"openwebui", "litellm"})
    text = "\n".join(lines(report))
    assert report.ok and "waiting for VRAM: 9000 MiB in use, need < 1600" in text
    assert "VRAM in use before start: 900 MiB" in text

    world, stack = booting(tmp_path / "2", vram=[9000])
    report = stack.start(skip={"openwebui", "litellm"})
    assert not report.ok and any("giving up: 9000 MiB" in line for line in lines(report))
    assert not any("up" in c and "model" in c for c in world.calls)


def test_start_needs_the_model_and_the_extension_in_their_volumes(tmp_path: Path) -> None:
    world, stack = booting(tmp_path)
    world.volumes.discard("modelhearth_models")
    with pytest.raises(ModelhearthError, match="no volume modelhearth_models yet: modelhearth setup downloads them"):
        stack.start(skip={"openwebui", "litellm"})
    world.volumes.add("modelhearth_models")
    world.model_in_volume = False
    with pytest.raises(ModelhearthError, match="isn't in the volume modelhearth_models"):
        stack.start(skip={"openwebui", "litellm"})
    world.model_in_volume = True
    world.ext_head = "0123456789ab" + "0" * 28
    with pytest.raises(ModelhearthError,
                       match=r"at 0123456789ab, vllm.extension.commit is 5ea32b949052: run modelhearth "):
        stack.start(skip={"openwebui", "litellm"})


def test_a_container_that_dies_shows_its_last_lines(tmp_path: Path) -> None:
    world, stack = booting(tmp_path, vllm_dies=True)
    report = stack.start(skip={"openwebui", "litellm"})
    text = "\n".join(lines(report))
    assert not report.ok and "the container stopped. Its last log lines:" in text and "model log line" in text


def test_a_failed_docker_call_while_booting_is_not_a_stopped_container(tmp_path: Path) -> None:
    world, stack = booting(tmp_path, boot_after=6)
    world.inspect_failures = 2   # as when WSL is busy loading the model
    report = stack.start(skip={"openwebui", "litellm"})
    text = "\n".join(lines(report))
    assert report.ok and "the container stopped" not in text and "ready on http://localhost:8000" in text, text


def test_start_refuses_a_second_vllm(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world)   # something else answers on :8000
    report = stack.start(skip={"openwebui", "litellm"})
    assert not report.ok and any("something else answers" in line for line in lines(report))
    assert not any("up" in c and "model" in c for c in world.calls)


def test_start_names_an_older_container_on_the_port_and_starts_litellm_anyway(tmp_path: Path) -> None:
    # Once, after a reboot, Docker started the vLLM container from before modelhearth again. It held port 8000
    # (still loading, so nothing answered yet), vLLM's start failed and LiteLLM never came up.
    world, stack = booting(tmp_path, on_8000=["vllm"])
    world.created.add("model")   # this stack's container, stopped
    report = stack.start(skip={"openwebui"})
    text = "\n".join(lines(report))
    assert not report.ok and "the container vllm, not this stack's, holds port 8000" in text, text
    assert "docker update --restart=no vllm, then docker stop vllm" in text
    assert "litellm" in world.running and not any("up" in c and "model" in c for c in world.calls)
    assert text.index("Starting Postgres and LiteLLM") < text.index("the container vllm")   # LiteLLM first
    # Once it answers, status says it isn't this stack's
    world.vllm_up = True
    world.boot_after = None
    vllm = {s.part.value: s for s in stack.status()}["model"]
    assert (vllm.state, vllm.detail) == ("running", "not this stack's container (modelhearth start says which)")


def test_a_container_from_before_the_rename_goes_first(tmp_path: Path) -> None:
    """The service was called vllm: its container would keep the GPU and the port."""
    world, stack = booting(tmp_path)
    world.created.add("vllm")
    world.running.add("vllm")
    report = stack.start(skip={"openwebui", "litellm"})
    text = "\n".join(lines(report))
    assert report.ok and "removed the container of the part's old name, vllm" in text, text
    assert "vllm" not in world.created and "model" in world.running
    removed = next(i for i, c in enumerate(world.calls) if c[:3] == ("docker", "rm", "--force"))
    assert removed < next(i for i, c in enumerate(world.calls) if "up" in c)

    world.created.add("vllm")
    world.running.add("vllm")
    assert stack.stop(skip={"openwebui", "litellm"}).ok and not world.running


def test_the_key_file_is_also_read_where_it_was_before(tmp_path: Path) -> None:
    stack = make(tmp_path, World())
    assert stack._model_key() is None
    (tmp_path / "vllm").mkdir()
    (tmp_path / "vllm" / "api_key").write_text("old\n")
    assert stack._model_key() == "old"
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "api_key").write_text("new\n")
    assert stack._model_key() == "new"


def test_restart_status_and_test(tmp_path: Path) -> None:
    world, stack = booting(tmp_path)
    statuses = {s.part.value: s for s in stack.status()}
    assert statuses["model"].state == "missing"
    assert stack.start(skip={"openwebui", "litellm"}).ok
    vllm = {s.part.value: s for s in stack.status()}["model"]
    assert (vllm.state, vllm.detail) == ("running", "local/qwen4-35b-a3b on vLLM")

    tested = stack.test(skip={"openwebui", "litellm"})
    text = "\n".join(lines(tested))
    assert tested.ok, text
    assert "model list includes qwen4" in text and "chat completion (8 tokens)" in text
    assert f"running the pinned image {SETTINGS.vllm.image.digest}" in text

    report = stack.restart("model")
    assert report.ok, lines(report)
    assert any(c[-2:] == ("stop", "model") for c in world.calls)
    assert any("--force-recreate" in c for c in world.calls)

    stack.stop(skip={"openwebui", "litellm"})
    assert {s.part.value: s for s in stack.status()}["model"].state == "stopped"
    failed = stack.test(skip={"openwebui", "litellm"})
    assert not failed.ok and any("not answering" in line for line in lines(failed))


def test_logs(tmp_path: Path) -> None:
    world, stack = booting(tmp_path)
    assert list(stack.logs("model", tail=5)) == ["model log line"]
    assert any(c[-3:] == ("--tail", "5", "model") for c in world.calls)


def test_activity(tmp_path: Path) -> None:
    world, stack = booting(tmp_path)
    assert stack.start(skip={"openwebui", "litellm"}).ok
    world.metrics = [prom(), prom(running=1), prom(running=1, live_ptok=800),
                     prom(done=1, ptok=3200, computed=800, pre_t=1.0, gtok=440, dec_t=5.0, live_ptok=800,
                          live_gtok=440)]
    world.boot_log.append("2026-12-11T10:02:00Z INFO 1.2.3.4 - \"POST /v1/chat/completions HTTP/1.1\" 404")
    out = [line.split("] ", 1)[1] for line in islice(stack.logs("model", activity=True), 7)]
    assert out[0].startswith("monitoring vLLM on http://localhost:8000")
    assert "request started  (running 1, waiting 0)" in out
    assert any(line.startswith("  prefilling at") for line in out)
    assert ("done (1 req): prompt 3,200 tok (2,400 from prefix cache), prefill 800 tok/s, first token 1.0s | "
            "output 440 tok, decode 88 tok/s") in out
    assert "!! POST /v1/chat/completions -> HTTP 404  (unknown model name or wrong URL path?)" in out


def test_activity_shows_the_hit_rate_and_an_empty_bank() -> None:
    view = _vllm.Activity(_vllm.parse_metrics(prom()), 0.0)
    assert view.update(_vllm.parse_metrics(prom(running=1)), 61.0, lambda: ("84%", 56))[-1] == \
        "expert cache hit rate 84%, bank 56 slots"
    view.update(_vllm.parse_metrics(prom(running=1)), 62.0, lambda: (None, None))
    assert "expert bank is EMPTY" in view.update(_vllm.parse_metrics(prom(running=1)), 130.0, lambda: (None, 0))[-1]


def test_milestones() -> None:
    m = _vllm.VllmMilestones()
    assert m.feed("(EngineCore pid=7) INFO 12-11 10:00:00 [x.py:1] expert cache layout enabled") == ["extension loaded"]
    assert m.feed("Capturing CUDA graphs (decode): 40%|####") == [] and m.phase == "capturing CUDA graphs 40%"
    assert m.feed("ERROR 12-11 10:00:00 [x.py:1] CUDA out of memory") == ["!! CUDA out of memory"]
    assert m.feed("Loading safetensors checkpoint shards: 3/7") == [] and m.phase == "loading weights 3/7"
    kv = "(EngineCore pid=7) INFO 12-11 10:00:00 [x.py:1] GPU KV cache size: 140,008 tokens"
    assert m.feed(kv) == ["GPU KV cache size: 140,008 tokens"] and m.phase == "warming up"
    assert split_log("a\rb\n\nc\n") == ["a", "b", "c"]


def test_bench(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world)
    result = stack.bench("all")
    assert result.report_path is not None and result.report_path.parent == tmp_path / "benchmarks"
    text = result.report_path.read_text()
    assert "--- decode, run 2 (warm)" in text and "SUMMARY decode_single_avg=" in text
    assert "SUMMARY prefill_16k_avg=" in text and "engine.hit_rate=0.84" in text
    assert "NVIDIA GeForce RTX 5070 Ti" in text and "bank_active=56" in text
    assert "decode_2stream=" in text and "decode_4stream=" in text and set(result.at_once_tok_s) == {2, 4}
    assert len(result.decode_tok_s) == 4 and result.prefill_tok_s and result.vram_mib == 400
    assert result.cache["bank_slots"] == 56

    world.vllm_up = False
    with pytest.raises(NotRunning, match="vLLM is not ready"):
        stack.bench("decode")



@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="needs a POSIX sh")
@pytest.mark.parametrize("layout", ["detached", "loose", "packed", "missing"])
def test_the_extension_head_resolves_without_git(tmp_path: Path, layout: str) -> None:
    commit = "5ea32b9490524517bf4b0f3fbc9941d49f39028b"
    git = tmp_path / ".git"
    git.mkdir()
    if layout == "detached":
        (git / "HEAD").write_text(commit + "\n")
    elif layout == "loose":
        (git / "HEAD").write_text("ref: refs/heads/main\n")
        (git / "refs" / "heads").mkdir(parents=True)
        (git / "refs" / "heads" / "main").write_text(commit + "\n")
    elif layout == "packed":
        (git / "HEAD").write_text("ref: refs/heads/main\n")
        (git / "packed-refs").write_text("# pack-refs with: peeled fully-peeled sorted \n"
                                         f"{'1' * 40} refs/heads/main-old\n{commit} refs/heads/main\n")
    out = subprocess.run(["sh", "-c", _vllm.ext_head_script(str(tmp_path))], capture_output=True, text=True,
                         check=False).stdout
    assert out.strip() == ("" if layout == "missing" else commit)
