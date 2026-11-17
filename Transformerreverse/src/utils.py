import datetime as _dt
import hashlib
import json
import subprocess

import numpy as np

from . import config as C


def now():
    return _dt.datetime.now().isoformat(timespec="seconds")


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=C.ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "no-git"


def git_dirty():
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src", "idea.md"], cwd=C.ROOT,
                             capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return True


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return None if np.isnan(x) else float(x)
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(obj), indent=2))


def log_run(what, details):
    """Append one line to runs.md (idea.md §10.3)."""
    if not C.RUN_LOG.exists():
        C.RUN_LOG.write_text("# Run log\n\n| when | git | what | details |\n|---|---|---|---|\n")
    with open(C.RUN_LOG, "a") as f:
        f.write(f"| {now()} | {git_sha()[:8]} | {what} | {details} |\n")
