"""Atomic, never-overwrite storage helpers."""
import datetime as _dt
import hashlib
import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Any


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def to_jsonable(x: Any) -> Any:
    if hasattr(x, "model_dump"):
        return to_jsonable(x.model_dump())
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)


def atomic_write_text(path: Path, text: str, overwrite: bool = True) -> bool:
    """Write via temp file + os.replace (atomic on the same filesystem).
    overwrite=False -> refuse if the target exists (returns False)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and path.exists():
        return False
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if not overwrite:
            # link() fails if target exists -> no race between two writers
            try:
                os.link(tmp, path)
            except FileExistsError:
                return False
            finally:
                os.unlink(tmp)
        else:
            os.replace(tmp, path)
        return True
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_json(path: Path, obj: Any, overwrite: bool = True) -> bool:
    return atomic_write_text(path, json.dumps(to_jsonable(obj), ensure_ascii=False, indent=1), overwrite)


def write_new_json(path: Path, obj: Any) -> None:
    """Never overwrite: raises if the file already exists."""
    if not atomic_write_json(path, obj, overwrite=False):
        raise FileExistsError(f"refusing to overwrite {path}")


def read_json(path: Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl_new(path: Path, rows) -> None:
    text = "".join(json.dumps(to_jsonable(r), ensure_ascii=False) + "\n" for r in rows)
    if not atomic_write_text(path, text, overwrite=False):
        raise FileExistsError(f"refusing to overwrite {path}")


def slurm_info() -> dict:
    keys = ["SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NODELIST",
            "SLURM_JOB_PARTITION", "SLURM_STEP_ID", "CUDA_VISIBLE_DEVICES", "CT_GPU_JOB"]
    info = {k: os.environ.get(k) for k in keys}
    info["hostname"] = socket.gethostname()
    info["pid"] = os.getpid()
    return info
