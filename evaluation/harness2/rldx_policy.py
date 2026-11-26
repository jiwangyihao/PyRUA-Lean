"""Operator-pinned RLDX policy for the two experiment capture arms.

The node's existing model-manifest.json is a list of installed repository
records. Bind its non-support checkpoint record to the resolved operator path,
check every recorded file identity/size, hash ordinary (non-LFS) metadata, and
bind the safetensors index to the recorded shards. Large LFS weights retain the
installation manifest's integrity evidence; this is not a new full weight hash.
Nothing in the environment or a bridge request selects the checkpoint or mode.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re


RLDX_LIMITS = {"max_chunks": 40, "action_steps_per_chunk": 8, "settle_patience": 999}


def primitive_mode(value):
    if not isinstance(value, str) or value not in ("no-vla", "full"):
        raise ValueError("primitives must be no-vla or full")
    return value


def validate_profile(profile):
    if not isinstance(profile, dict) or set(profile) != {"model_manifest_sha256", *RLDX_LIMITS}:
        raise ValueError("RLDX profile must bind the model manifest and historical limits")
    digest = profile["model_manifest_sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("RLDX profile lacks a lowercase SHA256 manifest identity")
    if any(type(profile[key]) is not int or profile[key] != value for key, value in RLDX_LIMITS.items()):
        raise ValueError("RLDX profile differs from the historical execution limits")
    return dict(profile)


def pinned_model(primitives, model_path, manifest_path):
    primitive_mode(primitives)
    if primitives == "no-vla":
        if model_path is not None or manifest_path is not None:
            raise ValueError("RLDX paths require explicit --primitives full opt-in")
        return None, None
    if not model_path or not manifest_path:
        raise ValueError("Full primitives require --vla-model-path and --vla-manifest")
    root = Path(model_path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("RLDX model path must be a checkpoint directory")
    data = Path(manifest_path).expanduser().resolve(strict=True).read_bytes()
    records = json.loads(data)
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("RLDX manifest must contain installed repository records")
    matches = [row for row in records if row.get("support_only") is False
               and isinstance(row.get("path"), str) and Path(row["path"]).is_absolute()
               and Path(row["path"]).resolve() == root]
    if len(matches) != 1:
        raise ValueError("RLDX manifest does not uniquely bind the resolved checkpoint root")
    files = matches[0].get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("RLDX manifest has no checkpoint file identities")
    names = set()
    for row in files:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            raise ValueError("Invalid RLDX manifest file identity")
        name = row["path"]
        relative = Path(name)
        if (not name or relative.is_absolute() or ".." in relative.parts
                or relative.as_posix() != name or name in names):
            raise ValueError("RLDX manifest file identity is not a unique relative path")
        size, digest, lfs_digest = row.get("bytes"), row.get("sha256"), row.get("upstream_lfs_sha256")
        if (type(size) is not int or size < 0 or not isinstance(digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or (lfs_digest is not None and lfs_digest != digest)):
            raise ValueError("Invalid RLDX manifest file size or integrity identity")
        installed = root / relative
        if not installed.is_file() or installed.stat().st_size != size:
            raise ValueError(f"RLDX installed file identity/size mismatch: {name}")
        if lfs_digest is None and hashlib.sha256(installed.read_bytes()).hexdigest() != digest:
            raise ValueError(f"RLDX installed metadata digest mismatch: {name}")
        names.add(name)
    if not {"config.json", "model.safetensors.index.json"} <= names:
        raise ValueError("RLDX manifest lacks checkpoint configuration or shard index")
    index = json.loads((root / "model.safetensors.index.json").read_bytes())
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if (not isinstance(weights, dict) or not weights
            or any(not isinstance(name, str) or not name.endswith(".safetensors") or name not in names
                   for name in weights.values())):
        raise ValueError("RLDX shard index references unrecorded checkpoint files")
    return root, {"model_manifest_sha256": hashlib.sha256(data).hexdigest(), **RLDX_LIMITS}


def apply_profile(profile):
    profile = validate_profile(profile)
    environment = {"RLDX_" + key.upper(): str(profile[key]) for key in RLDX_LIMITS}
    os.environ.update(environment)
    return environment


def negotiated_profile(response, primitives):
    primitive_mode(primitives)
    if not isinstance(response, dict):
        raise ValueError("Bridge primitive negotiation requires a response object")
    if primitives == "no-vla":
        if (response.get("primitives", "no-vla") != "no-vla"
                or response.get("no_vla", True) is not True
                or response.get("vla_enabled", False) is not False or "rldx_profile" in response):
            raise ValueError("Bridge returned unsolicited full primitives or RLDX profile")
        return None
    if (response.get("primitives") != "full" or response.get("no_vla") is not False
            or response.get("vla_enabled") is not True):
        raise ValueError("Bridge did not agree to explicit full primitives")
    return validate_profile(response.get("rldx_profile"))
