"""Recording-only binding to the operator's verified Pi0.5 and SAM3 installation.

Hash the original manifest bytes, validate every recorded path/size and published
integrity identity, and stream-check metadata. Large published weight files keep
the installer's verified SHA256 evidence; boot never allocates or rehashes them.
No ambient environment variable or host request chooses either checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


PI05_REPO = "RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT"
PI05_REVISION = "6222623f635769bfc73c9472e29fab9b7fd8e027"
SAM3_REPO = "facebook/sam3"
SAM3_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
_METADATA_LIMIT = 16 * 1024 * 1024


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_libero_profile(profile):
    if (not isinstance(profile, dict)
            or set(profile) != {"model_manifest_sha256", "pi05_revision", "sam3_revision"}
            or not _sha256(profile["model_manifest_sha256"])
            or profile["pi05_revision"] != PI05_REVISION
            or profile["sam3_revision"] != SAM3_REVISION):
        raise ValueError("Pi0.5 profile must bind a lowercase manifest SHA256 and both pinned revisions")
    return dict(profile)


def _relative_path(name):
    if not isinstance(name, str) or not name:
        raise ValueError("Manifest file identity must be a relative path")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name or name == ".":
        raise ValueError("Manifest file identity must be a normalized relative path")
    return path


def _installed_resource(records, repo, revision):
    matches = [row for row in records if row.get("repo_id") == repo]
    if len(matches) != 1 or matches[0].get("revision") != revision or matches[0].get("status") != "verified":
        raise ValueError("LIBERO manifest must uniquely bind both verified pinned repositories")
    row = matches[0]
    directory = row.get("local_directory")
    if not isinstance(directory, str) or not Path(directory).is_absolute():
        raise ValueError("Verified resource requires an absolute local_directory")
    declared_root = Path(directory)
    root = declared_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Verified resource is not a checkpoint directory")
    files = row.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Verified resource has no file identities")
    names = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Invalid verified file record")
        relative = _relative_path(item.get("path"))
        name = relative.as_posix()
        size, digest = item.get("size"), item.get("sha256")
        expected = item.get("expected_sha256")
        blob = item.get("upstream_git_blob_id")
        if (name in names or item.get("status") != "verified"
                or type(size) is not int or size < 0
                or type(item.get("expected_size")) is not int or item["expected_size"] != size
                or not _sha256(digest) or (expected is not None and expected != digest)
                or (blob is not None and (not isinstance(blob, str) or re.fullmatch(r"[0-9a-f]{40}", blob) is None))):
            raise ValueError("Invalid verified file size or SHA metadata")
        declared_path = declared_root / relative
        for key in ("local_path", "expected_local_path"):
            if key == "expected_local_path" and key not in item:
                continue
            if item.get(key) != str(declared_path):
                raise ValueError("Verified file local path does not match its resource mapping")
        installed = declared_path.resolve(strict=True)
        if not installed.is_relative_to(root) or not installed.is_file() or installed.stat().st_size != size:
            raise ValueError("Installed file path/size differs from the verified manifest")
        weight = relative.suffix in {".safetensors", ".pt"}
        if weight and expected is None:
            raise ValueError("Checkpoint weight lacks a published SHA256 identity")
        if not weight or size <= _METADATA_LIMIT:
            actual = hashlib.sha256()
            git_blob = hashlib.sha1(f"blob {size}\0".encode()) if expected is None and blob is not None else None
            with installed.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    actual.update(chunk)
                    if git_blob is not None:
                        git_blob.update(chunk)
            if actual.hexdigest() != digest or (git_blob is not None and git_blob.hexdigest() != blob):
                raise ValueError("Installed metadata digest differs from the verified manifest")
        names.add(name)
    return root, names


def pinned_libero(manifest_path):
    if not manifest_path:
        raise ValueError("LIBERO full primitives require --vla-manifest")
    data = Path(manifest_path).expanduser().resolve(strict=True).read_bytes()
    manifest = json.loads(data)
    records = manifest.get("resources") if isinstance(manifest, dict) else None
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("LIBERO manifest must contain verified resource records")
    pi05, pi05_files = _installed_resource(records, PI05_REPO, PI05_REVISION)
    sam3, sam3_files = _installed_resource(records, SAM3_REPO, SAM3_REVISION)
    if pi05 == sam3 or pi05.is_relative_to(sam3) or sam3.is_relative_to(pi05):
        raise ValueError("Pi0.5 and SAM3 must have distinct checkpoint roots")
    if not {"metadata.pt", "physical-intelligence/libero/norm_stats.json"} <= pi05_files:
        raise ValueError("Pi0.5 checkpoint lacks metadata or LIBERO normalization data")
    index_name = "model.safetensors.index.json"
    if index_name in pi05_files:
        index = json.loads((pi05 / index_name).read_bytes())
        weights = index.get("weight_map") if isinstance(index, dict) else None
        if (not isinstance(weights, dict) or not weights
                or any(not isinstance(key, str) or not key for key in weights)
                or any(not isinstance(name, str) or not name.endswith(".safetensors") or name not in pi05_files
                       for name in weights.values())
                or set(weights.values()) != {name for name in pi05_files if name.endswith(".safetensors")}):
            raise ValueError("Pi0.5 shard index does not exactly map the recorded weight files")
    elif {name for name in pi05_files if name.endswith(".safetensors")} != {"model.safetensors"}:
        raise ValueError("Pi0.5 checkpoint lacks an unambiguous weight file or shard index")
    if "sam3.pt" not in sam3_files:
        raise ValueError("SAM3 checkpoint lacks the verified sam3.pt weight")
    profile = validate_libero_profile({"model_manifest_sha256": hashlib.sha256(data).hexdigest(),
                                      "pi05_revision": PI05_REVISION, "sam3_revision": SAM3_REVISION})
    return profile, {"PI05_CHECKPOINT_PATH": str(pi05), "SAM3_CHECKPOINT_PATH": str(sam3 / "sam3.pt")}
