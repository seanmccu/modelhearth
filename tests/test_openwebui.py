"""Open WebUI as a container of the compose project: the compose service, start, status, test,
backup and restore, against the fake computer in stackworld; and the Python that runs in its image, run
here against temporary folders."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from stackworld import OWUI_PINNED, SETTINGS, World, lines, make, wsl_path

from modelhearth import ModelhearthError, _openwebui
from modelhearth._compose import render


def text(report: object) -> str:
    return "\n".join(lines(report))


def started(tmp_path: Path, world: World | None = None) -> tuple[World, object]:
    world = world or World()
    stack = make(tmp_path, world)
    report = stack.start(skip={"model"})
    assert report.ok, text(report)
    return world, stack


# The compose service


def test_the_compose_service() -> None:
    data = json.loads(render(SETTINGS, {}, "", None, owui_secret="s$cret", owui_key="sk-owui"))
    owui = data["services"]["openwebui"]
    assert owui["image"] == OWUI_PINNED
    assert owui["ports"] == ["127.0.0.1:3000:8080", "[::1]:3000:8080"]   # loopback only
    assert owui["volumes"] == ["openwebui:/app/backend/data"] and "openwebui" in data["volumes"]
    env = owui["environment"]
    assert env["OPENAI_API_BASE_URL"] == "http://litellm:4000/v1" and env["OPENAI_API_KEY"] == "sk-owui"
    assert env["WEBUI_SECRET_KEY"] == "s$$cret"   # compose must not interpolate it
    assert env["DEFAULT_MODEL_PARAMS"] == '{"function_calling":"native"}'
    assert env["ENABLE_WEB_SEARCH"] == "True" and env["WEB_SEARCH_ENGINE"] == "duckduckgo"
    assert "profiles" not in owui and "depends_on" not in owui   # a part of its own: starts without LiteLLM


def test_without_a_litellm_key_it_talks_to_vllm() -> None:
    env = _openwebui.environment(SETTINGS, secret_key="s", litellm_key=None, model_key=None)
    assert env["OPENAI_API_BASE_URL"] == "http://model:8000/v1" and env["OPENAI_API_KEY"] == "none"


def test_model_defaults() -> None:
    d = _openwebui.model_defaults("legacy")
    assert d["DEFAULT_MODEL_PARAMS"] == '{"function_calling":"legacy"}'
    meta = json.loads(d["DEFAULT_MODEL_METADATA"])
    assert meta == {"capabilities": {"web_search": True}, "defaultFeatureIds": ["web_search"]}


# Start, restart, status, stop


def test_start_makes_the_secret_key_and_waits_until_it_answers(tmp_path: Path) -> None:
    world, stack = started(tmp_path)
    report_text = text(stack.start(skip={"model", "litellm"}))
    assert "already running on http://localhost:3000" in report_text
    secret = (tmp_path / "openwebui" / "secret_key").read_text().strip()
    assert len(secret) > 30
    ups = [c for c in world.calls if "up" in c and "openwebui" in c]
    assert len(ups) == 1
    restart = stack.restart("openwebui")
    assert restart.ok and "ready on http://localhost:3000" in text(restart)
    assert any("--force-recreate" in c and "openwebui" in c for c in world.calls)
    assert (tmp_path / "openwebui" / "secret_key").read_text().strip() == secret   # never changes


def test_start_shows_the_logs_of_a_container_that_stops(tmp_path: Path) -> None:
    world = World()
    world.owui_dies = True
    report = make(tmp_path, world).start(skip={"model"})
    assert not report.ok and "Open WebUI's container stopped" in text(report) and "openwebui log line" in text(report)


def test_start_refuses_a_second_open_webui(tmp_path: Path) -> None:
    world = World()
    world.owui_other = True
    report = make(tmp_path, world).start(skip={"model"})
    assert not report.ok and "something else answers on http://localhost:3000" in text(report)
    assert not any("up" in c and "openwebui" in c for c in world.calls)


def test_status_and_stop(tmp_path: Path) -> None:
    world = World()
    stack = make(tmp_path, world)
    assert {s.part.value: s for s in stack.status()}["openwebui"].state == "missing"
    world.owui_other = True
    other = {s.part.value: s for s in stack.status()}["openwebui"]
    assert other.state == "running" and "not this stack's container" in other.detail
    world.owui_other = False
    assert stack.start(skip={"model"}).ok
    assert {s.part.value: s for s in stack.status()}["openwebui"].state == "running"
    assert stack.stop(skip={"model", "litellm"}).ok
    assert any(c[-2:] == ("stop", "openwebui") for c in world.calls)
    assert {s.part.value: s for s in stack.status()}["openwebui"].state == "stopped"
    assert "litellm" in world.running   # only what was asked


# Test


def test_test_checks_health_image_network_and_connections(tmp_path: Path) -> None:
    world, stack = started(tmp_path)
    report = stack.test(skip={"model", "litellm"})
    t = text(report)
    assert report.ok, t
    assert "Open WebUI health" in t and f"running the pinned image {SETTINGS.openwebui.image.digest}" in t
    assert "reaches LiteLLM at http://litellm:4000 on the project's network" in t
    assert "connections: http://litellm:4000/v1" in t


def test_test_fails_on_a_connection_the_container_cant_reach(tmp_path: Path) -> None:
    world, stack = started(tmp_path)
    world.owui_urls = ["http://localhost:4000/v1"]
    world.owui_reaches_litellm = False
    t = text(stack.test(skip={"model", "litellm"}))
    assert "FAIL can't reach LiteLLM at http://litellm:4000" in t
    assert "its connection http://localhost:4000/v1 points at localhost" in t


# Backup and restore


def test_backup_stops_open_webui_and_starts_it_again(tmp_path: Path) -> None:
    world, stack = started(tmp_path, World(wsl=True))
    world.calls.clear()
    path = stack.backup(tmp_path / "zips")
    assert path.parent == tmp_path / "zips" and path.name.startswith("openwebui-") and path.suffix == ".zip"
    run, script = world.python[-1]
    assert "modelhearth_openwebui:/data:ro" in run
    assert f"{wsl_path(str(tmp_path / 'zips'))}:/backup" in run   # the folder as WSL sees it
    secret = (tmp_path / "openwebui" / "secret_key").read_text().strip()
    assert repr(secret) in script and secret not in " ".join(run)   # the key goes on stdin, never the command line
    order = [c for c in world.calls if "openwebui" in c or (c[-1] == "-" and "python3" in c)]
    assert order[0][-2:] == ("stop", "openwebui") and "python3" in order[1] and "up" in order[-1]


def test_backup_without_data(tmp_path: Path) -> None:
    with pytest.raises(ModelhearthError, match="no Open WebUI data yet"):
        make(tmp_path, World()).backup(tmp_path)


def test_restore_backs_up_first_and_keeps_the_secret_key(tmp_path: Path) -> None:
    world, stack = started(tmp_path)
    archive = tmp_path / "old.zip"
    with zipfile.ZipFile(archive, "w") as z:   # as Windows PowerShell's Compress-Archive writes them
        z.writestr("data\\webui.db", b"sqlite")
        z.writestr(".webui_secret_key", "restored-secret\n")
    world.volumes.add("modelhearth_openwebui")
    world.python.clear()
    before = stack.restore(archive)
    assert before is not None and before.name.endswith("-before-restore.zip")
    kinds = ["backup" if "'w'" in s else "restore" if "shutil.rmtree" in s else "fix" for _, s in world.python]
    assert kinds == ["backup", "restore", "fix"]
    assert (tmp_path / "openwebui" / "secret_key").read_text().strip() == "restored-secret"
    with pytest.raises(ModelhearthError, match="not an Open WebUI backup"):
        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("notes.txt", "x")
        stack.restore(bad)


# Migrate


# The Python that runs in Open WebUI's image, run here


def run_script(script: str) -> str:
    done = subprocess.run([sys.executable, "-"], input=script, capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.mark.parametrize("schema", ["key-value", "json"])
def test_the_connection_fix(tmp_path: Path, schema: str) -> None:
    db = sqlite3.connect(tmp_path / "webui.db")
    urls = ["http://localhost:4000/v1", "http://127.0.0.1:8000/v1", "https://openrouter.ai/api/v1"]
    if schema == "key-value":
        db.execute("create table config (key text, value text, updated_at text)")
        db.execute("insert into config values ('openai.api_base_urls', ?, '')", (json.dumps(urls),))
        db.execute("insert into config values ('openai.api_keys', '[\"sk-1\"]', '')")
    else:
        db.execute("create table config (id integer, data text, version integer)")
        db.execute("insert into config values (1, ?, 0)", (json.dumps({"openai": {"api_base_urls": urls}}),))
    db.commit()
    db.close()
    assert run_script(_openwebui.connection_fix_script(SETTINGS, str(tmp_path))) == "2"
    db = sqlite3.connect(tmp_path / "webui.db")
    if schema == "key-value":
        stored = json.loads(db.execute("select value from config where key = 'openai.api_base_urls'").fetchone()[0])
        assert db.execute("select value from config where key = 'openai.api_keys'").fetchone()[0] == '["sk-1"]'
    else:
        stored = json.loads(db.execute("select data from config").fetchone()[0])["openai"]["api_base_urls"]
    assert stored == ["http://litellm:4000/v1", "http://model:8000/v1", "https://openrouter.ai/api/v1"]
    db.close()


def test_backup_and_restore_scripts_round_trip(tmp_path: Path) -> None:
    data, backups = tmp_path / "data", tmp_path / "backups"
    (data / "cache").mkdir(parents=True)
    (data / "cache" / "big.bin").write_bytes(b"x")
    (data / "uploads").mkdir()
    (data / "uploads" / "a.txt").write_text("upload")
    (data / "webui.db").write_bytes(b"db")
    backups.mkdir()
    run_script(_openwebui.backup_script("b.zip", "secret", str(data), str(backups)))
    with zipfile.ZipFile(backups / "b.zip") as z:
        assert sorted(z.namelist()) == [".webui_secret_key", "data/uploads/a.txt", "data/webui.db"]
        z_secret = z.read(".webui_secret_key").decode()
    assert z_secret == "secret" and _openwebui.secret_in(backups / "b.zip") == "secret"
    # A restore replaces everything, and skips names that would land outside the data folder
    (data / "stale.txt").write_text("old")
    with zipfile.ZipFile(backups / "b.zip", "a") as z:
        z.writestr("data/../escaped.txt", "no")
    assert run_script(_openwebui.restore_script("b.zip", str(data), str(backups))) == "2"
    assert sorted(p.relative_to(data).as_posix() for p in data.rglob("*") if p.is_file()) == \
        ["uploads/a.txt", "webui.db"]
    assert not (tmp_path / "escaped.txt").exists()
