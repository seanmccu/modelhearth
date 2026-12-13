"""Open WebUI as a container of the compose project modelhearth (it replaced openwebui.ps1
and the backup and restore scripts): its environment, its backups' format, and the Python run in its image for
backups, restores and the move from the PowerShell version. Those scripts go to the container on stdin, never on its
command line, so the secret key in a backup stays out of process lists."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping
from pathlib import Path

from . import _vllm
from ._settings import Settings

CONTAINER_PORT = 8080
DATA = "/app/backend/data"            # in the container; the volume openwebui
SECRET_ENTRY = ".webui_secret_key"    # a backup's secret key, where the PowerShell scripts put it
SKIPPED = "cache"                     # models Open WebUI downloads again; left out of backups


def model_defaults(function_calling: str) -> dict[str, str]:
    """Open WebUI's global model defaults (Admin Panel > Settings > Models), seeded into its database on the first
    run only: how models call tools (native: the model calls search_web and fetch_url itself) and web search on in
    every chat."""
    return {"DEFAULT_MODEL_PARAMS": json.dumps({"function_calling": function_calling}, separators=(",", ":")),
            "DEFAULT_MODEL_METADATA": json.dumps({"capabilities": {"web_search": True},
                                                  "defaultFeatureIds": ["web_search"]}, separators=(",", ":"))}


def environment(settings: Settings, *, secret_key: str, litellm_key: str | None,
                vllm_key: str | None) -> dict[str, str]:
    """The container's environment. Open WebUI reads the connection and the defaults on its first run only; after
    that its database wins (Admin Panel > Settings). Without a LiteLLM key for it, it talks to vLLM directly."""
    o = settings.openwebui
    if litellm_key:
        base, key = f"http://litellm:{settings.litellm.port}/v1", litellm_key
    else:
        base, key = f"http://vllm:{_vllm.CONTAINER_PORT}/v1", vllm_key or "none"
    return {"WEBUI_SECRET_KEY": secret_key, "OPENAI_API_BASE_URL": base, "OPENAI_API_KEY": key,
            "ENABLE_OLLAMA_API": "False", "ENABLE_WEB_SEARCH": "True", "WEB_SEARCH_ENGINE": o.web_search_engine,
            **model_defaults(o.function_calling)}


def moves(settings: Settings) -> dict[str, str]:
    """The addresses the PowerShell version's Open WebUI used for LiteLLM and vLLM, and the ones a container uses."""
    out = {}
    for host in ("localhost", "127.0.0.1"):
        out[f"http://{host}:{settings.litellm.port}"] = f"http://litellm:{settings.litellm.port}"
        out[f"http://{host}:{settings.vllm.port}"] = f"http://vllm:{_vllm.CONTAINER_PORT}"
    return out


def connection_fix_script(settings: Settings, data: str = DATA) -> str:
    """Python for the image: the connections Open WebUI's database keeps (openai.api_base_urls) that point at
    localhost, as the PowerShell version reached LiteLLM and vLLM, point at the services on the project's network
    instead. Works with the key/value config table (0.14) and the older single JSON document. Prints how many."""
    return f"""import json, os, sqlite3
moves = json.loads({json.dumps(json.dumps(moves(settings)))})
def fix(urls):
    global n
    out = []
    for u in urls:
        for old, new in moves.items():
            if u == old or u.startswith(old + '/'):
                u = new + u[len(old):]
                n += 1
                break
        out.append(u)
    return out
n = 0
path = os.path.join({data!r}, 'webui.db')
if os.path.exists(path):
    db = sqlite3.connect(path)
    cols = [r[1] for r in db.execute('pragma table_info(config)')]
    if 'key' in cols:
        row = db.execute("select value from config where key = 'openai.api_base_urls'").fetchone()
        if row:
            urls = json.dumps(fix(json.loads(row[0])))
            db.execute("update config set value = ? where key = 'openai.api_base_urls'", (urls,))
    elif 'data' in cols:
        for rid, data in db.execute('select id, data from config').fetchall():
            d = json.loads(data)
            if isinstance(d.get('openai'), dict) and 'api_base_urls' in d['openai']:
                d['openai']['api_base_urls'] = fix(d['openai']['api_base_urls'])
                db.execute('update config set data = ? where id = ?', (json.dumps(d), rid))
    db.commit()
print(n)
"""


def check_script(litellm_port: int) -> str:
    """Python for `docker exec` in the running container: whether it reaches LiteLLM on the project's network, and
    the connections its database keeps (URLs only, never the keys). Prints one JSON line."""
    return f"""import json, os, sqlite3, urllib.request
out = {{'litellm': '', 'urls': []}}
try:
    out['litellm'] = str(urllib.request.urlopen('http://litellm:{litellm_port}/health/liveliness', timeout=10).status)
except Exception as e:
    out['litellm'] = type(e).__name__ + ': ' + str(e)[:100]
path = '{DATA}/webui.db'
if os.path.exists(path):
    db = sqlite3.connect('file:' + path + '?mode=ro', uri=True)
    cols = [r[1] for r in db.execute('pragma table_info(config)')]
    if 'key' in cols:
        row = db.execute("select value from config where key = 'openai.api_base_urls'").fetchone()
        out['urls'] = json.loads(row[0]) if row else []
    elif 'data' in cols:
        row = db.execute('select data from config order by id desc').fetchone()
        out['urls'] = json.loads(row[0]).get('openai', {{}}).get('api_base_urls', []) if row else []
print(json.dumps(out))
"""


def backup_script(name: str, secret_key: str | None, data: str = "/data", backups: str = "/backup") -> str:
    """Python for the image, with the volume at /data and the backups folder at /backup: writes NAME there, a zip in
    the PowerShell scripts' format (data/..., without the cache, and the secret key as .webui_secret_key)."""
    secret = f"z.writestr({SECRET_ENTRY!r}, {secret_key!r})\n" if secret_key else ""
    return f"""import os, zipfile
root = os.path.normpath({data!r})
out = os.path.join({backups!r}, {name!r})
z = zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED)
for here, dirs, files in os.walk(root):
    if here == root:
        dirs[:] = [d for d in dirs if d != {SKIPPED!r}]
    for f in files:
        p = os.path.join(here, f)
        z.write(p, 'data/' + os.path.relpath(p, root).replace(os.sep, '/'))
{secret}z.close()
os.chmod(out, 0o600)
"""


def restore_script(name: str, data: str = "/data", backups: str = "/backup") -> str:
    """Python for the image, with the volume at /data and the zip's folder at /backup: empties /data, then unpacks the
    zip's data/ into it. Backups from Windows PowerShell may use \\ in their names; anything that would land outside
    /data is skipped."""
    return f"""import os, shutil, zipfile
root = os.path.normpath({data!r})
for entry in os.listdir(root):
    p = os.path.join(root, entry)
    shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
z = zipfile.ZipFile(os.path.join({backups!r}, {name!r}))
n = 0
for info in z.infolist():
    name = info.filename.replace(chr(92), '/')
    if not name.startswith('data/') or name.endswith('/'):
        continue
    target = os.path.normpath(os.path.join(root, *name[5:].split('/')))
    if not target.startswith(root + os.sep):
        continue
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with z.open(info) as src, open(target, 'wb') as dst:
        shutil.copyfileobj(src, dst)
    n += 1
print(n)
"""


def entries(zip_path: Path) -> Mapping[str, zipfile.ZipInfo]:
    """A backup's entries by their name with / (Windows PowerShell writes \\)."""
    with zipfile.ZipFile(zip_path) as z:
        return {i.filename.replace("\\", "/"): i for i in z.infolist()}


def secret_in(zip_path: Path) -> str | None:
    """The secret key a backup holds, or None."""
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.filename.replace("\\", "/") == SECRET_ENTRY:
                return z.read(info).decode("utf-8").strip() or None
    return None
