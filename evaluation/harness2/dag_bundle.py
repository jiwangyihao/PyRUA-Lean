#!/usr/bin/env python3
"""Pack a tested controller release; stage its exact bytes directly on a DAG host.

`pack` emits a private tar.gz, an inspectable .manifest.json and .sha256 sidecars.
Only software inventories, released products and the unchanged Phase-A receipt
cross this boundary. No HOME, installed model gateway, run logs, credentials,
Python environment, simulator assets or sandbox settings are copied.

Copy this file separately as the stdlib-only bootstrap. Before executing it on
the target, check its SHA256 against pack's bootstrap_sha256 over a trusted
channel; pass the independently pinned manifest_sha256 to `stage`. Stage needs
Python >=3.10, a native standalone CPython 3.10.21 base, and a new absolute root
outside /tmp. It invokes the transported production stage_runtime.py, offline
when a wheelhouse was supplied. It does not grant Stage B or start any service.

The resulting layout is source/, coordinator/, peers/, tools/, wheels/ and
study/{release,source-phase-a.json,runtime,target-stage.json}. Driver imports use
PYTHONPATH=<root>/source/src:<root>/coordinator:<root>/source/evaluation/harness2.
The host-driver Python must separately provide mcp>=1.30,<2, uvicorn, httpx,
numpy and pillow; simulator/RPent dependencies and assets stay target-local.
"""
from __future__ import annotations

import argparse
import email.parser
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import socket
import stat
import subprocess
import sys
import tarfile
import zipfile


SCHEMA = "pyrualean-harness2-dag-bundle-v1"
MANIFEST = "transport-manifest.json"
BOOTSTRAP = "source/evaluation/harness2/dag_bundle.py"
PRODUCTS = ("dsh-code-evolution", "dsh-ptc-system1", "dsh-pyrualean")
MAX_FILES = 150000
MAX_BYTES = 2 * 1024**3
MAX_MANIFEST = 32 * 1024**2
MAX_PACKAGES = 4096
DENIED_PARTS = {".git", ".ssh", ".omp", ".npm-cache", ".npm-logs", "__pycache__"}
DENIED_FILES = {".npmrc", ".pypirc", ".netrc", "auth.json", "credentials.json",
                "catalog.db", "bearer.token", "capability", "token.db", "tokens.db"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def relative_name(name: str) -> PurePosixPath:
    if (not isinstance(name, str) or not name or "\\" in name
            or any(ord(c) < 32 for c in name) or len(name) > 4096):
        raise ValueError("Invalid transport path")
    parts = name.split("/")
    if len(parts) > 64 or any(part in ("", ".", "..") for part in parts):
        raise ValueError("Transport path must be canonical and relative")
    if ":" in parts[0] or any(part in DENIED_PARTS for part in parts):
        raise ValueError("Private state is not transportable")
    if any(part.lower() in DENIED_FILES or part == ".env" or part.startswith(".env.") for part in parts):
        raise ValueError("Credential/configuration state is not transportable")
    return PurePosixPath(name)


def owned_source(path: Path, root: Path) -> Path:
    """Reject traversal, links and devices before opening an allowlisted source."""
    relative = path.relative_to(root)
    relative_name(relative.as_posix())
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected nonsymlink regular software input: {relative}")
    return path


def link_destination(name: str, target: str) -> str:
    if (not isinstance(target, str) or not target or target.startswith("/") or "\\" in target
            or any(ord(c) < 32 for c in target)):
        raise ValueError("Invalid transport symlink")
    destination = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
    if relative_name(destination).parts[0] != "peers":
        raise ValueError("Transport symlink escapes the peer inventory")
    if target != posixpath.relpath(destination, posixpath.dirname(name)):
        raise ValueError("Transport symlink target must be canonical")
    return destination


class Inventory:
    """Manifest files once; tar writing rehashes the bytes actually emitted."""
    def __init__(self):
        self.entries = {}
        self.sources = {}
        self.total = 0

    def add_file(self, name: str, path: Path, *, root: Path):
        path = owned_source(path, root)
        mode = 0o700 if path.stat().st_mode & 0o111 else 0o600
        entry = {"path": name, "type": "file", "size": path.stat().st_size,
                 "sha256": sha256(path), "mode": mode}
        self._add(entry, path)

    def add_bytes(self, name: str, content: bytes):
        self._add({"path": name, "type": "file", "size": len(content), "mode": 0o600,
                   "sha256": hashlib.sha256(content).hexdigest()}, content)

    def add_link(self, name: str, destination: str):
        target = posixpath.relpath(destination, posixpath.dirname(name))
        link_destination(name, target)
        self._add({"path": name, "type": "symlink", "target": target, "mode": 0o700}, None)

    def _add(self, entry, source):
        relative_name(entry["path"])
        if entry["path"] in self.entries:
            if self.entries[entry["path"]] != entry:
                raise ValueError("Conflicting transport entry: " + entry["path"])
            return
        self.total += entry.get("size", 0)
        if self.total > MAX_BYTES or len(self.entries) >= MAX_FILES:
            raise ValueError("Software transport inventory exceeds its bound")
        self.entries[entry["path"]] = entry
        self.sources[entry["path"]] = source


def inventory_digest(source_paths, entries) -> str:
    if (not isinstance(source_paths, list) or not source_paths
            or len(set(source_paths)) != len(source_paths)):
        raise ValueError("Invalid tested source inventory")
    value = hashlib.sha256()
    for name in sorted(source_paths, key=PurePosixPath):
        relative_name(name)
        entry = entries.get("source/" + name, {})
        if entry.get("type") != "file":
            raise ValueError("Tested source is absent from the transport")
        value.update(name.encode() + b"\0" + bytes.fromhex(entry["sha256"]))
    return value.hexdigest()


def source_inventory(inventory: Inventory, repo: Path, source_files) -> list[str]:
    paths = []
    for path in source_files(repo):
        name = path.relative_to(repo).as_posix()
        if "node_modules" in path.relative_to(repo).parts:
            raise ValueError("Installed modules cannot be source inputs")
        inventory.add_file("source/" + name, path, root=repo)
        paths.append(name)
    # Packaging metadata refers to these software documents; no documentation or
    # evidence directory is traversed. The digest inventory above is unchanged.
    extras = [repo / "README.md"]
    for product in PRODUCTS:
        extras.extend(repo / "packages" / product / name for name in ("README.md", "LICENSE", "NOTICE"))
    for path in extras:
        inventory.add_file("source/" + path.relative_to(repo).as_posix(), path, root=repo)
    return paths


def release_inventory(inventory: Inventory, release: Path, expected_manifest: str):
    manifest = owned_source(release / "SHA256SUMS", release)
    if sha256(manifest) != expected_manifest:
        raise ValueError("Phase-A release manifest mismatch")
    seen, packages = set(), set()
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        relative = relative_name(name)
        if (not re.fullmatch(r"[0-9a-f]{64}", expected) or len(relative.parts) < 3
                or relative.parts[0] != "packages" or relative.parts[1] not in PRODUCTS or name in seen):
            raise ValueError("Invalid release manifest entry")
        seen.add(name)
        packages.add(relative.parts[1])
        destination = "study/release/" + name
        inventory.add_file(destination, release / name, root=release)
        if inventory.entries[destination]["sha256"] != expected:
            raise ValueError("Phase-A release byte mismatch")
    if packages != set(PRODUCTS):
        raise ValueError("Incomplete three-product release")
    inventory.add_file("study/release/SHA256SUMS", manifest, root=release)


def check_phase_a(root: Path, repo: Path, gate):
    phase_path = root / "phase-a.json"
    phase = gate.private_json(phase_path)
    if phase.get("passed") is not True or phase.get("source_sha256") != gate.source_digest(repo):
        raise ValueError("Phase A has not passed for the current source tree")
    results = phase["results"]
    for key in (*PRODUCTS, "python", "gateway", "coordinator"):
        if results.get(key, {}).get("exit_code") != 0:
            raise ValueError("Missing successful Phase-A result: " + key)
    for product in PRODUCTS:
        if results.get("builds", {}).get(product, {}).get("exit_code") != 0:
            raise ValueError("Missing successful Phase-A build: " + product)

    def check_result(value):
        if "exit_code" not in value:
            for child in value.values():
                check_result(child)
            return
        log = owned_source(Path(value["log"]), root / "build")
        if value["exit_code"] != 0 or sha256(log) != value["sha256"]:
            raise ValueError("Phase-A result log mismatch")

    check_result(results)
    verification_path = root / "runtime/verification.json"
    if sha256(verification_path) != phase["verification_sha256"]:
        raise ValueError("Controller runtime receipt differs from Phase A")
    verification = gate.verify_runtime(root / "runtime", phase["release_manifest_sha256"])
    return phase, verification


def coordinator_inventory(inventory: Inventory, coordinator: Path, phase):
    # Only source packages: not RPent/assets, old checkout, scheduler or any
    # hidden bridge/runtime state beside this checkout.
    files = [coordinator / "pyproject.toml"]
    for directory in ("pyrualean_coordinator", "reproduction"):
        files.extend(sorted((coordinator / directory).glob("*.py")))
    for path in files:
        inventory.add_file("coordinator/" + path.relative_to(coordinator).as_posix(), path, root=coordinator)
    result = phase["results"]["coordinator"]
    source_hashes = parse_json(Path(result["log"]).read_bytes())
    bound = {}
    for name, expected in source_hashes.items():
        relative_name(name)
        if name.startswith("pyrualean/"):
            destination = "source/src/" + name
        elif name.startswith("licenses/PyRUA-Lean/"):
            destination = "source/" + name.removeprefix("licenses/PyRUA-Lean/")
        elif name.startswith(("reproduction/", "pyrualean_coordinator/")):
            destination = "coordinator/" + name
        else:
            raise ValueError("Unexpected Phase-A coordinator source")
        if inventory.entries.get(destination, {}).get("sha256") != expected:
            raise ValueError("Coordinator source differs from Phase A: " + name)
        bound[destination] = expected
    if not bound:
        raise ValueError("Empty Phase-A coordinator source inventory")
    return {"phase_a_inventory_sha256": result["sha256"], "phase_a_files": bound}


class Peers:
    """Rebuild the installed dependency graph, never recursively dereference it.

    One copy per resolved installed package preserves peer contexts and native
    binaries. Every edge becomes a relative link inside peers/. In particular,
    this keeps official Landlock/native-loader artifacts unchanged; .bin shell
    wrappers with controller paths are replaced by links to declared bin files.
    """
    def __init__(self, inventory: Inventory, modules: Path):
        self.inventory = inventory
        self.modules = modules.resolve(strict=True)
        self.packages = {}
        self.queue = []
        self.metadata = []
        self.link_names = set()

    def resolve(self, start: Path, name: str, *, optional=False):
        parts = relative_name(name).parts
        if len(parts) > (2 if name.startswith("@") else 1):
            raise ValueError("Invalid npm dependency name")
        for parent in (start, *start.parents):
            if not parent.is_relative_to(self.modules.parent):
                break
            candidate = parent / "node_modules" / name
            if candidate.exists() or candidate.is_symlink():
                resolved = candidate.resolve(strict=True)
                if not resolved.is_relative_to(self.modules) or not resolved.is_dir():
                    raise ValueError("Installed npm dependency escapes the approved peer tree")
                return resolved
        if not optional:
            raise ValueError(f"Missing installed runtime dependency {name} from {start}")
        return None

    def register(self, package: Path) -> str:
        package = package.resolve(strict=True)
        if not package.is_relative_to(self.modules):
            raise ValueError("Installed package is outside the approved peer tree")
        if package not in self.packages:
            if len(self.packages) >= MAX_PACKAGES:
                raise ValueError("Installed dependency graph exceeds its bound")
            meta = parse_json(owned_source(package / "package.json", package).read_bytes())
            name = meta["name"]
            relative_name(name)
            if name.startswith("@oh-my-pi/"):
                raise ValueError("Controller OMP modules must not enter the runtime transport")
            identity = hashlib.sha256(package.relative_to(self.modules).as_posix().encode()).hexdigest()[:24]
            destination = f"peers/store/{identity}/node_modules/{name}"
            self.packages[package] = (destination, meta)
            self.queue.append(package)
        return self.packages[package][0]

    def link(self, directory: str, name: str, package: Path):
        destination = self.register(package)
        self.link_names.add(name)
        path = directory + "/" + name
        if path != destination:
            self.inventory.add_link(path, destination)
        meta = self.packages[package][1]
        bins = meta.get("bin", {})
        if isinstance(bins, str):
            bins = {meta["name"].split("/")[-1]: bins}
        for executable, relative in bins.items():
            if len(relative_name(executable).parts) != 1:
                raise ValueError("Invalid npm bin name")
            relative = relative.removeprefix("./")
            relative_name(relative)
            target = package / relative
            if not target.resolve(strict=True).is_relative_to(package):
                raise ValueError("npm bin escapes its package")
            self.inventory.add_link(directory + "/.bin/" + executable, destination + "/" + relative)

    def add_shared_lookup(self):
        # pnpm's virtual store has one fallback node_modules. A generic loader's
        # own require() uses it even when the *caller* declares the optional peer.
        # Expose only names and exact targets already in the reachable graph.
        shared = self.modules / ".pnpm/node_modules"
        if not shared.is_dir():
            return
        if not shared.resolve(strict=True).is_relative_to(self.modules):
            raise ValueError("Shared dependency lookup escapes the approved peer tree")
        for name in sorted(self.link_names):
            installed = shared / name
            if installed.is_dir():
                registered = self.packages.get(installed.resolve(strict=True))
                if registered is not None:
                    self.inventory.add_link("peers/store/node_modules/" + name, registered[0])

    def add_products(self, repo: Path):
        for product in PRODUCTS:
            installed = repo / "packages" / product / "node_modules"
            # Explicitly installed top-level runtime peers include the overlay's
            # optional plugins, which need not be JS imports in the product.
            for path in sorted(installed.iterdir()):
                if path.name.startswith(".") or path.name == "@types":
                    continue
                members = sorted(path.iterdir()) if path.name.startswith("@") else [path]
                for member in members:
                    name = member.relative_to(installed).as_posix()
                    self.link(f"peers/packages/{product}/node_modules", name, member.resolve(strict=True))
        while self.queue:
            package = self.queue.pop()
            destination, meta = self.packages[package]
            self.copy_package(package, destination)
            required = set(meta.get("dependencies", {}))
            optional = set(meta.get("optionalDependencies", {}))
            for name in meta.get("peerDependencies", {}):
                if meta.get("peerDependenciesMeta", {}).get(name, {}).get("optional"):
                    optional.add(name)
                else:
                    required.add(name)
            directory = destination.rsplit("/node_modules/", 1)[0] + "/node_modules"
            for name in sorted(required | optional):
                resolved = self.resolve(package, name, optional=name in optional)
                if resolved is not None:
                    self.link(directory, name, resolved)
            self.metadata.append({"name": meta["name"], "version": meta["version"], "root": destination})
        self.add_shared_lookup()
        names = {entry["name"] for entry in self.metadata}
        if not {"@deepseek-ai/dsh", "@deepseek-ai/cordis-plugin-loader",
                "@deepseek-ai/dsh-experimental-ptc-runtime-python", "@deepseek-ai/dsh-ptc-runtime-node"} <= names:
            raise ValueError("Official DSH loader/PTC dependencies are incomplete")
        return sorted(self.metadata, key=lambda entry: entry["root"])

    def copy_package(self, package: Path, destination: str):
        for directory, dirs, files in os.walk(package, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in {"node_modules", ".git", "__pycache__"})
            for name in [*dirs, *sorted(files)]:
                path = Path(directory) / name
                target = destination + "/" + path.relative_to(package).as_posix()
                if path.is_symlink():
                    resolved = path.resolve(strict=True)
                    if not resolved.is_relative_to(package):
                        raise ValueError("Package content link escapes its package")
                    self.inventory.add_link(target, destination + "/" + resolved.relative_to(package).as_posix())
                    if name in dirs:
                        dirs.remove(name)
                elif path.is_file():
                    self.inventory.add_file(target, path, root=package)
                elif not path.is_dir():
                    raise ValueError("Special file in installed software package")


def wheel_inventory(inventory: Inventory, directory: Path, required) -> dict:
    """Pin every supplied wheel, including transitives; never copy cache contents."""
    wheels, pins = {}, []
    for path in sorted(directory.glob("*.whl")):
        owned_source(path, directory)
        with zipfile.ZipFile(path) as archive:
            metadata = [entry for entry in archive.infolist() if entry.filename.endswith(".dist-info/METADATA")]
            if len(metadata) != 1 or metadata[0].file_size > 1024**2:
                raise ValueError("Wheel has ambiguous or oversized metadata")
            value = email.parser.BytesParser().parsebytes(archive.read(metadata[0]))
        name = re.sub(r"[-_.]+", "-", value.get("Name", "")).lower()
        version = value.get("Version", "")
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)
                or not re.fullmatch(r"[A-Za-z0-9.!+_-]+", version) or name in wheels):
            raise ValueError("Wheelhouse requires one exact wheel per distribution")
        destination = "wheels/" + path.name
        inventory.add_file(destination, path, root=directory)
        wheels[name] = version
        pins.append(f"{name}=={version} --hash=sha256:{inventory.entries[destination]['sha256']}")
    if any(wheels.get(name) != version for name, version in required.items()):
        raise ValueError("Wheelhouse does not contain all pinned PTC distributions")
    inventory.add_bytes("wheels/requirements.txt", ("\n".join(sorted(pins)) + "\n").encode())
    return wheels


def validate_manifest(manifest) -> dict:
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unknown transport manifest schema")
    files = manifest.get("files")
    if not isinstance(files, list) or not 0 < len(files) <= MAX_FILES:
        raise ValueError("Invalid transport inventory size")
    entries, total, directories = {}, 0, set()
    for entry in files:
        path = relative_name(entry["path"])
        if path.parts[0] not in {"source", "coordinator", "peers", "tools", "wheels", "study"}:
            raise ValueError("Unknown transport tree")
        if path.parts[0] == "study" and not (entry["path"].startswith("study/release/")
                                                 or entry["path"] == "study/source-phase-a.json"):
            raise ValueError("Runtime capabilities/evidence cannot be transported")
        if entry["path"] in entries:
            raise ValueError("Duplicate transport entry")
        if entry.get("mode") not in (0o600, 0o700):
            raise ValueError("Transport permissions must be owner-private")
        if entry["type"] == "file":
            if (type(entry.get("size")) is not int or not 0 <= entry["size"] <= MAX_BYTES
                    or not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", ""))):
                raise ValueError("Invalid file size or checksum")
            total += entry["size"]
        elif entry["type"] == "symlink" and path.parts[0] == "peers":
            link_destination(entry["path"], entry["target"])
        else:
            raise ValueError("Only peer links and regular software files are allowed")
        entries[entry["path"]] = entry
        directories.update(parent.as_posix() for parent in path.parents if parent != PurePosixPath("."))
    if total > MAX_BYTES or directories & entries.keys():
        raise ValueError("Oversized inventory or file/link used as a directory")
    for name, entry in entries.items():
        if entry["type"] != "symlink":
            continue
        target = link_destination(name, entry["target"])
        visited = {name}
        for _ in range(64):
            parts = PurePosixPath(target).parts
            for index in range(1, len(parts) + 1):
                prefix = "/".join(parts[:index])
                link = entries.get(prefix, {})
                if link.get("type") == "symlink":
                    if prefix in visited:
                        raise ValueError("Cyclic transport symlink")
                    visited.add(prefix)
                    target = link_destination(prefix, link["target"])
                    if index < len(parts):
                        target += "/" + "/".join(parts[index:])
                    break
            else:
                if target not in entries and target not in directories:
                    raise ValueError("Dangling transport symlink")
                break
        else:
            raise ValueError("Transport symlink chain exceeds its bound")
    if inventory_digest(manifest["source_files"], entries) != manifest["source_sha256"]:
        raise ValueError("Transport source digest mismatch")
    for field, name in (("bootstrap_sha256", BOOTSTRAP),
                        ("release_manifest_sha256", "study/release/SHA256SUMS"),
                        ("source_phase_a_sha256", "study/source-phase-a.json")):
        if entries.get(name, {}).get("sha256") != manifest.get(field):
            raise ValueError("Manifest binding mismatch: " + field)
    for name in ("node", "uv"):
        if entries.get("tools/" + name, {}).get("sha256") != manifest["tools"][name]["sha256"]:
            raise ValueError("Tool binary binding mismatch")
    for name, expected in manifest["coordinator"]["phase_a_files"].items():
        if entries.get(name, {}).get("sha256") != expected:
            raise ValueError("Coordinator Phase-A binding mismatch")
    return entries


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, count):
        value = self.stream.read(count)
        self.hash.update(value)
        return value


def write_archive(path: Path, manifest, inventory: Inventory) -> bytes:
    raw = json_bytes(manifest)
    if len(raw) > MAX_MANIFEST:
        raise ValueError("Transport manifest exceeds its bound")
    validate_manifest(manifest)
    with path.open("xb") as destination, tarfile.open(fileobj=destination, mode="w:gz") as archive:
        header = tarfile.TarInfo(MANIFEST)
        header.mode, header.size = 0o600, len(raw)
        archive.addfile(header, io.BytesIO(raw))
        for entry in manifest["files"]:
            header = tarfile.TarInfo(entry["path"])
            header.mode = entry["mode"]
            if entry["type"] == "symlink":
                header.type, header.linkname = tarfile.SYMTYPE, entry["target"]
                archive.addfile(header)
            else:
                header.size = entry["size"]
                source = inventory.sources[entry["path"]]
                with io.BytesIO(source) if isinstance(source, bytes) else source.open("rb") as stream:
                    reader = HashingReader(stream)
                    archive.addfile(header, reader)
                    if reader.hash.hexdigest() != entry["sha256"] or stream.read(1):
                        raise ValueError("Software source changed during packing: " + entry["path"])
    return raw


def extract_bundle(bundle: Path, expected_manifest: str, out: Path, *, bootstrap: Path):
    """Validate the entire header/link graph before creating a private output.

    Never call tar.extract/extractall: owners, devices, hardlinks, sparse files,
    directory modes and arbitrary symlink traversal are not transport features.
    """
    if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest):
        raise ValueError("A trusted manifest SHA256 is required")
    if (not out.is_absolute() or out.resolve() != out or out.is_relative_to(Path("/tmp"))
            or out.exists() or out.is_symlink()):
        raise ValueError("Use a new canonical absolute output outside /tmp")
    with tarfile.open(bundle, "r:*") as archive:
        first = archive.next()
        if (first is None or first.name != MANIFEST or not first.isreg() or first.issparse()
                or not 0 < first.size <= MAX_MANIFEST):
            raise ValueError("Bundle must start with a regular bounded manifest")
        raw = archive.extractfile(first).read()
        if hashlib.sha256(raw).hexdigest() != expected_manifest:
            raise ValueError("Pinned transport manifest mismatch")
        manifest = parse_json(raw)
        entries = validate_manifest(manifest)
        if sha256(bootstrap) != manifest["bootstrap_sha256"]:
            raise ValueError("Standalone bootstrap differs from the pinned source")
        members, seen = [], set()
        while (member := archive.next()) is not None:
            relative_name(member.name)
            entry = entries.get(member.name)
            if entry is None or member.name in seen:
                raise ValueError("Unmanifested or duplicate archive member")
            if member.mode != entry["mode"] or member.issparse():
                raise ValueError("Archive member metadata mismatch")
            if entry["type"] == "file":
                if not member.isreg() or member.size != entry["size"]:
                    raise ValueError("Archive file type/size mismatch")
            elif not member.issym() or member.linkname != entry["target"] or member.size:
                raise ValueError("Archive symlink mismatch")
            seen.add(member.name)
            members.append(member)
        if seen != entries.keys():
            raise ValueError("Archive omits manifested files")
        out.mkdir(mode=0o700, parents=True)
        for member in members:
            entry = entries[member.name]
            target = out / member.name
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if entry["type"] == "symlink":
                continue
            with archive.extractfile(member) as source, target.open("xb") as destination:
                value, size = hashlib.sha256(), 0
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    value.update(block)
                    size += len(block)
                    destination.write(block)
            if value.hexdigest() != entry["sha256"] or size != entry["size"]:
                raise ValueError("Archive content checksum mismatch: " + member.name)
            target.chmod(entry["mode"])
        for member in members:
            if entries[member.name]["type"] == "symlink":
                (out / member.name).symlink_to(entries[member.name]["target"])
        with (out / MANIFEST).open("xb") as stream:
            stream.write(raw)
        (out / MANIFEST).chmod(0o600)
    return manifest


def load_gate(source: Path):
    path = source / "evaluation/harness2/round2_gate.py"
    spec = importlib.util.spec_from_file_location("dag_bundle_source_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pack(args):
    repo = Path(__file__).resolve().parents[2]
    gate = load_gate(repo)
    from stage_runtime import DISTRIBUTIONS

    phase_root = args.phase_a_root.resolve(strict=True)
    coordinator = args.coordinator.resolve(strict=True)
    phase, verification = check_phase_a(phase_root, repo, gate)
    inventory = Inventory()
    source_paths = source_inventory(inventory, repo, gate.source_files)
    if inventory_digest(source_paths, inventory.entries) != phase["source_sha256"]:
        raise ValueError("Source changed after Phase A")
    release_inventory(inventory, phase_root / "release", phase["release_manifest_sha256"])
    inventory.add_file("study/source-phase-a.json", phase_root / "phase-a.json", root=phase_root)
    coordinator_metadata = coordinator_inventory(inventory, coordinator, phase)
    peers = Peers(inventory, repo / "packages/dsh-pyrualean/node_modules").add_products(repo)
    tools = {}
    for name in ("node", "uv"):
        binary = getattr(args, name).resolve(strict=True)
        inventory.add_file("tools/" + name, binary, root=binary.parent)
        if inventory.entries["tools/" + name]["mode"] != 0o700:
            raise ValueError("Tool binary is not executable: " + name)
        tools[name] = {"sha256": inventory.entries["tools/" + name]["sha256"]}
    if tools["node"]["sha256"] != verification["node_sha256"]:
        raise ValueError("Selected Node differs from the Phase-A-tested binary")
    wheels = wheel_inventory(inventory, args.wheelhouse.resolve(strict=True), DISTRIBUTIONS) if args.wheelhouse else None
    manifest = {"schema": SCHEMA, "source_files": source_paths, "source_sha256": phase["source_sha256"],
                "release_manifest_sha256": phase["release_manifest_sha256"],
                "source_phase_a_sha256": inventory.entries["study/source-phase-a.json"]["sha256"],
                "phase_a_role": "controller source receipt; not target verification",
                "phase_a_execution_host": phase.get("host", "not recorded by source receipt"),
                "packing_host": socket.gethostname(), "packing_platform": list(os.uname()),
                "bootstrap_sha256": inventory.entries[BOOTSTRAP]["sha256"], "tools": tools,
                "coordinator": coordinator_metadata, "peer_packages": peers,
                "python": {"base": "target-local standalone CPython 3.10.21", "wheels": wheels,
                           "host_driver_prerequisites": ["mcp>=1.30,<2", "uvicorn", "httpx", "numpy", "pillow"]},
                "files": sorted(inventory.entries.values(), key=lambda item: item["path"])}
    out = args.out.absolute()
    sidecar, checksums = Path(str(out) + ".manifest.json"), Path(str(out) + ".sha256")
    if any(path.exists() or path.is_symlink() for path in (out, sidecar, checksums)):
        raise FileExistsError("Bundle and sidecars must be new")
    if any(out.resolve().is_relative_to(root) for root in (repo, coordinator, phase_root)):
        raise ValueError("Write transport artifacts outside their immutable input trees")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    raw = write_archive(out, manifest, inventory)
    # Check source membership too: an added deployment file must not evade the
    # emission-time file hashes. No builds, tests or model calls happen here.
    if gate.source_digest(repo) != phase["source_sha256"]:
        raise ValueError("Source inventory changed while packing")
    with sidecar.open("xb") as stream:
        stream.write(raw)
    archive_sha, manifest_sha = sha256(out), hashlib.sha256(raw).hexdigest()
    with checksums.open("x") as stream:
        stream.write(f"{archive_sha}  {out.name}\n{manifest_sha}  {sidecar.name}\n"
                     f"{manifest['bootstrap_sha256']}  dag_bundle.py\n")
    print(json.dumps({"bundle": str(out), "bundle_sha256": archive_sha, "manifest": str(sidecar),
                      "manifest_sha256": manifest_sha, "bootstrap": str(Path(__file__).resolve()),
                      "bootstrap_sha256": manifest["bootstrap_sha256"], "source_sha256": phase["source_sha256"],
                      "files": len(inventory.entries), "uncompressed_bytes": inventory.total,
                      "peer_packages": len(peers), "offline_wheels": wheels}, indent=2))


def stage(args):
    out = args.out
    manifest = extract_bundle(args.bundle.resolve(strict=True), args.manifest_sha256, out,
                              bootstrap=Path(__file__).resolve())
    source, study = out / "source", out / "study"
    gate = load_gate(source)
    observed_paths = [path.relative_to(source).as_posix() for path in gate.source_files(source)]
    if observed_paths != manifest["source_files"] or gate.source_digest(source) != manifest["source_sha256"]:
        raise ValueError("Extracted source tree differs from Phase A")
    phase = gate.private_json(study / "source-phase-a.json")
    if (phase.get("passed") is not True or phase.get("source_sha256") != manifest["source_sha256"]
            or phase.get("release_manifest_sha256") != manifest["release_manifest_sha256"]):
        raise ValueError("Extracted controller Phase-A receipt mismatch")
    release_inventory(Inventory(), study / "release", manifest["release_manifest_sha256"])
    command = [sys.executable, "-I", "-B", str(source / "evaluation/harness2/stage_runtime.py"),
               "--release", str(study / "release"), "--release-manifest-sha256", manifest["release_manifest_sha256"],
               "--peer-packages", str(out / "peers/packages"), "--node", str(out / "tools/node"),
               "--uv", str(out / "tools/uv"), "--python-base", str(args.python_base.resolve(strict=True)),
               "--out", str(study / "runtime")]
    if manifest["python"]["wheels"] is not None:
        command.extend(["--wheelhouse", str(out / "wheels")])
    elif not args.allow_online_wheels:
        raise ValueError("No offline wheelhouse; explicitly allow online wheel installation or repack")
    subprocess.run(command, check=True, cwd=source, env={"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"})
    verification = gate.verify_runtime(study / "runtime", manifest["release_manifest_sha256"])
    receipt = {"schema": "pyrualean-harness2-dag-target-stage-v1", "target_host": socket.gethostname(),
               "target_platform": list(os.uname()), "root": str(out), "source": str(source),
               "study": str(study), "manifest_sha256": args.manifest_sha256,
               "source_sha256": manifest["source_sha256"], "source_phase_a_sha256": manifest["source_phase_a_sha256"],
               "phase_a_role": manifest["phase_a_role"], "phase_a_execution_host": manifest["phase_a_execution_host"],
               "packing_host": manifest["packing_host"], "stage_runtime_argv": command,
               "controller_verification_sha256": phase["verification_sha256"],
               "target_verification_sha256": sha256(study / "runtime/verification.json"),
               "node_sha256": verification["node_sha256"], "uv_sha256": manifest["tools"]["uv"]["sha256"],
               "model_calls": 0, "simulator_calls": 0, "stage_b_authorized": False}
    with (study / "target-stage.json").open("xb") as stream:
        stream.write(json_bytes(receipt))
    print(json.dumps({"root": str(out), "source": str(source), "coordinator": str(out / "coordinator"),
                      "study": str(study), "runtime": str(study / "runtime"),
                      "target_stage": str(study / "target-stage.json"),
                      "pythonpath": os.pathsep.join(map(str, (source / "src", out / "coordinator", source / "evaluation/harness2")))}, indent=2))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    packing = sub.add_parser("pack", help="Package the exact Phase-A-tested controller release")
    packing.add_argument("--phase-a-root", type=Path, required=True)
    packing.add_argument("--coordinator", type=Path, required=True)
    packing.add_argument("--node", type=Path, required=True)
    packing.add_argument("--uv", type=Path, required=True)
    packing.add_argument("--wheelhouse", type=Path, help="Flat directory of pinned wheels, including all transitives")
    packing.add_argument("--out", type=Path, required=True)
    staging = sub.add_parser("stage", help="Safely extract and invoke real target-native production staging")
    staging.add_argument("--bundle", type=Path, required=True)
    staging.add_argument("--manifest-sha256", required=True)
    staging.add_argument("--python-base", type=Path, required=True)
    staging.add_argument("--out", type=Path, required=True)
    staging.add_argument("--allow-online-wheels", action="store_true")
    args = parser.parse_args()
    (pack if args.operation == "pack" else stage)(args)


if __name__ == "__main__":
    main()
