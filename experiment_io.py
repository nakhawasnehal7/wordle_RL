"""Portable, non-overwriting experiment bundles and environment metadata."""
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def new_run_dir(base="results", name="experiment"):
    path = Path(base) / (name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=False)
    return path


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def metadata(settings, players=None):
    packages = {}
    for name in ["numpy", "pandas", "matplotlib", "streamlit", "torch", "transformers", "accelerate"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    root = Path(__file__).resolve().parent
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".txt") and "results" not in p.parts}
    player_info = {}
    for name, player in (players or {}).items():
        fields = ["alpha", "gamma", "eps_start", "eps_end", "seed", "episodes", "algo", "lr",
                  "clip", "epochs", "minibatches", "lam", "ent_start", "ent_end", "rs"]
        player_info[name] = {"class": type(player).__name__,
                             "quantized": getattr(player, "quantized", None),
                             "model_id": getattr(player, "model_id", None),
                             "model_revision": getattr(getattr(getattr(player, "model", None), "config", None), "_commit_hash", None),
                             "parameters": {key: getattr(player, key) for key in fields if hasattr(player, key)}}
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "settings": settings,
            "python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "machine": platform.machine(), "packages": packages, "source_and_data_sha256": hashes,
            "players": player_info}


def write_bundle(path, results, table, settings, players=None, evaluation_words=None):
    path = Path(path)
    # Refuse to silently replace evidence from a previous evaluation.
    with (path / "games.json").open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=json_default)
    manifest = metadata(settings, players)
    manifest["evaluation_words"] = list(evaluation_words or [])
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2, default=json_default), encoding="utf-8")
    table.to_csv(path / "summary.csv")
    (path / "requirements-observed.txt").write_text("\n".join(f"{k}=={v}" for k, v in manifest["packages"].items()) + "\n")
    return path
