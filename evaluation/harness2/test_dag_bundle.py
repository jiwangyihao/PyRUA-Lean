"""Focused transport tests; no staging probes, model calls or simulator runs."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from types import SimpleNamespace
import zipfile

import pytest

import dag_bundle as bundle
from round2_gate import source_files


@pytest.fixture
def work():
    # Production staging explicitly rejects /tmp (the sandbox hides that tree).
    with tempfile.TemporaryDirectory(prefix="harness2-bundle-test-", dir="/var/tmp") as directory:
        yield Path(directory)


def software(path, content=b"software", mode=0o600):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(mode)
    return path


def transport_fixture(work):
    inventory = bundle.Inventory()
    bootstrap = software(work / "bootstrap.py", b"# transport bootstrap bytes\n")
    inventory.add_file(bundle.BOOTSTRAP, bootstrap, root=work)
    inventory.add_bytes("study/release/SHA256SUMS", b"release inventory\n")
    inventory.add_bytes("study/source-phase-a.json", b"controller receipt bytes\n")
    inventory.add_bytes("tools/node", b"node bytes")
    inventory.add_bytes("tools/uv", b"uv bytes")
    source_paths = ["evaluation/harness2/dag_bundle.py"]
    entries = inventory.entries
    manifest = {"schema": bundle.SCHEMA, "source_files": source_paths,
                "source_sha256": bundle.inventory_digest(source_paths, entries),
                "bootstrap_sha256": entries[bundle.BOOTSTRAP]["sha256"],
                "release_manifest_sha256": entries["study/release/SHA256SUMS"]["sha256"],
                "source_phase_a_sha256": entries["study/source-phase-a.json"]["sha256"],
                "tools": {name: {"sha256": entries["tools/" + name]["sha256"]} for name in ("node", "uv")},
                "coordinator": {"phase_a_files": {}}, "files": list(entries.values())}
    return inventory, manifest, bootstrap


def archive_bytes(path, manifest, inventory, *, change=None, extra=None):
    """Make deliberately invalid archives without invoking the production writer."""
    raw = bundle.json_bytes(manifest)
    with tarfile.open(path, "w:gz") as archive:
        header = tarfile.TarInfo(bundle.MANIFEST)
        header.mode, header.size = 0o600, len(raw)
        archive.addfile(header, io.BytesIO(raw))
        for entry in manifest["files"]:
            header = tarfile.TarInfo(entry["path"])
            header.mode = entry["mode"]
            if entry["type"] == "symlink":
                header.type, header.linkname = tarfile.SYMTYPE, entry["target"]
                data = None
            else:
                source = inventory.sources[entry["path"]]
                data = source if isinstance(source, bytes) else source.read_bytes()
                header.size = len(data)
            if change is not None:
                data = change(header, data)
            archive.addfile(header, None if data is None else io.BytesIO(data))
        if extra is not None:
            archive.addfile(extra)
    return hashlib.sha256(raw).hexdigest()


def test_round_trip_regular_files_and_internal_peer_links(work):
    inventory, manifest, bootstrap = transport_fixture(work)
    inventory.add_bytes("peers/store/context/node_modules/example/package.json", b"{}")
    inventory.add_link("peers/packages/dsh-pyrualean/node_modules/example",
                       "peers/store/context/node_modules/example")
    manifest["files"] = list(inventory.entries.values())
    archive = work / "bundle.tar.gz"
    raw = bundle.write_archive(archive, manifest, inventory)
    out = work / "target"
    observed = bundle.extract_bundle(archive, hashlib.sha256(raw).hexdigest(), out, bootstrap=bootstrap)
    assert observed == manifest
    assert (out / bundle.BOOTSTRAP).read_bytes() == bootstrap.read_bytes()
    link = out / "peers/packages/dsh-pyrualean/node_modules/example"
    assert link.is_symlink()
    assert (link / "package.json").read_bytes() == b"{}"
    assert not (out / "study/runtime").exists()
    assert not (out / "study/stage-b.json").exists()
    assert (out.stat().st_mode & 0o777) == 0o700
    assert ((out / "study/source-phase-a.json").stat().st_mode & 0o777) == 0o600


def test_pinned_manifest_and_bootstrap_are_checked_before_extraction(work):
    inventory, manifest, bootstrap = transport_fixture(work)
    archive = work / "bundle.tar.gz"
    raw = bundle.write_archive(archive, manifest, inventory)
    with pytest.raises(ValueError, match="Pinned transport manifest"):
        bundle.extract_bundle(archive, "0" * 64, work / "bad-manifest", bootstrap=bootstrap)
    other = software(work / "other.py", b"different bootstrap")
    with pytest.raises(ValueError, match="Standalone bootstrap"):
        bundle.extract_bundle(archive, hashlib.sha256(raw).hexdigest(), work / "bad-bootstrap", bootstrap=other)
    assert not (work / "bad-manifest").exists()
    assert not (work / "bad-bootstrap").exists()


def test_source_digest_binding_is_checked_even_with_matching_manifest_hash(work):
    inventory, manifest, bootstrap = transport_fixture(work)
    manifest["source_sha256"] = "0" * 64
    archive = work / "bundle.tar.gz"
    pinned = archive_bytes(archive, manifest, inventory)
    with pytest.raises(ValueError, match="source digest mismatch"):
        bundle.extract_bundle(archive, pinned, work / "target", bootstrap=bootstrap)
    assert not (work / "target").exists()


@pytest.mark.parametrize("field", ["bootstrap_sha256", "source_phase_a_sha256", "release_manifest_sha256"])
def test_receipt_release_and_bootstrap_bindings_cannot_disagree(work, field):
    _, manifest, _ = transport_fixture(work)
    manifest[field] = "f" * 64
    with pytest.raises(ValueError, match="Manifest binding mismatch"):
        bundle.validate_manifest(manifest)


def test_tool_binary_bindings_cannot_disagree(work):
    _, manifest, _ = transport_fixture(work)
    manifest["tools"]["node"]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Tool binary binding mismatch"):
        bundle.validate_manifest(manifest)


@pytest.mark.parametrize("name", ["../outside", "/outside", "source/../outside", "source//file", "source/./file", "source\\file"])
def test_noncanonical_archive_members_are_rejected(work, name):
    inventory, manifest, bootstrap = transport_fixture(work)
    archive = work / "bundle.tar.gz"
    extra = tarfile.TarInfo(name)
    extra.mode = 0o600
    pinned = archive_bytes(archive, manifest, inventory, extra=extra)
    with pytest.raises(ValueError):
        bundle.extract_bundle(archive, pinned, work / "target", bootstrap=bootstrap)
    assert not (work / "target").exists()
    assert not (work / "outside").exists()


@pytest.mark.parametrize("target", ["/outside", "../../outside", "../../source/private"])
def test_escaping_peer_links_are_rejected(work, target):
    inventory, manifest, bootstrap = transport_fixture(work)
    manifest["files"].append({"path": "peers/link", "type": "symlink", "target": target, "mode": 0o700})
    archive = work / "bundle.tar.gz"
    pinned = archive_bytes(archive, manifest, inventory)
    with pytest.raises(ValueError):
        bundle.extract_bundle(archive, pinned, work / "target", bootstrap=bootstrap)
    assert not (work / "target").exists()


@pytest.mark.parametrize("target", ["./item", "directory/../item", "directory//item", "item/"])
def test_noncanonical_peer_link_targets_are_rejected(target):
    with pytest.raises(ValueError, match="target must be canonical"):
        bundle.link_destination("peers/container/link", target)


def test_symlink_ancestor_and_cycles_are_rejected(work):
    _, manifest, _ = transport_fixture(work)
    manifest["files"].extend([
        {"path": "peers/link", "type": "symlink", "target": "other", "mode": 0o700},
        {"path": "peers/other", "type": "symlink", "target": "link", "mode": 0o700},
    ])
    with pytest.raises(ValueError, match="Cyclic"):
        bundle.validate_manifest(manifest)
    manifest["files"].append({"path": "peers/link/file", "type": "file", "size": 0,
                              "mode": 0o600, "sha256": hashlib.sha256(b"").hexdigest()})
    with pytest.raises(ValueError, match="used as a directory"):
        bundle.validate_manifest(manifest)


def test_archive_hardlinks_and_unmanifested_files_are_rejected(work):
    inventory, manifest, bootstrap = transport_fixture(work)

    def hardlink(header, data):
        if header.name == "tools/node":
            header.type, header.linkname, header.size = tarfile.LNKTYPE, "tools/uv", 0
            return None
        return data

    archive = work / "hardlink.tar.gz"
    pinned = archive_bytes(archive, manifest, inventory, change=hardlink)
    with pytest.raises(ValueError, match="type/size mismatch"):
        bundle.extract_bundle(archive, pinned, work / "hardlink-output", bootstrap=bootstrap)
    extra = tarfile.TarInfo("source/unlisted.py")
    extra.mode = 0o600
    archive = work / "extra.tar.gz"
    pinned = archive_bytes(archive, manifest, inventory, extra=extra)
    with pytest.raises(ValueError, match="Unmanifested"):
        bundle.extract_bundle(archive, pinned, work / "extra-output", bootstrap=bootstrap)
    assert not (work / "hardlink-output").exists()
    assert not (work / "extra-output").exists()


def test_archive_payload_corruption_is_rejected(work):
    inventory, manifest, bootstrap = transport_fixture(work)

    def corrupt(header, data):
        return b"X" * len(data) if header.name == "tools/node" else data

    archive = work / "bundle.tar.gz"
    pinned = archive_bytes(archive, manifest, inventory, change=corrupt)
    with pytest.raises(ValueError, match="content checksum mismatch"):
        bundle.extract_bundle(archive, pinned, work / "target", bootstrap=bootstrap)
    assert not (work / "target/study/runtime").exists()


def test_source_inventory_tracks_new_deployment_code_without_private_state(work):
    repo = work / "source"
    for name in ("pyproject.toml", "LICENSE", "NOTICE", "README.md"):
        software(repo / name)
    for product in bundle.PRODUCTS:
        for name in ("package.json", "tsconfig.json", "cordis.patch.yml", "README.md", "LICENSE", "NOTICE"):
            software(repo / "packages" / product / name)
    for name in ("dag_bundle.py", "dag_gateway.py", "test_dag_bundle.py"):
        software(repo / "evaluation/harness2" / name)
    software(repo / "evaluation/harness2/model/cordis.patch.yml")
    software(repo / "evaluation/harness2/model/node_modules/auth.json", b"not software")
    software(repo / ".git/config", b"not software")
    software(repo / "evaluation/harness2/run/private.json", b"not software")
    inventory = bundle.Inventory()
    paths = bundle.source_inventory(inventory, repo, source_files)
    assert "evaluation/harness2/dag_bundle.py" in paths
    assert "evaluation/harness2/dag_gateway.py" in paths
    assert "evaluation/harness2/test_dag_bundle.py" in paths
    assert "evaluation/harness2/model/cordis.patch.yml" in paths
    assert not any("node_modules" in name or ".git/" in name or "/run/" in name for name in inventory.entries)


def test_stale_source_receipt_is_rejected_before_release_or_dependency_work(work):
    phase = {"passed": True, "source_sha256": "0" * 64}
    gate = SimpleNamespace(private_json=lambda _: phase, source_digest=lambda _: "1" * 64)
    with pytest.raises(ValueError, match="current source tree"):
        bundle.check_phase_a(work / "phase", work / "repo", gate)


def test_inventory_hash_uses_the_gate_path_order(work):
    inventory = bundle.Inventory()
    paths = ["tests/a.py", "tests/a/fixture.py"]
    for name in paths:
        inventory.add_bytes("source/" + name, name.encode())
    expected = hashlib.sha256()
    for name in sorted(paths, key=Path):
        expected.update(name.encode() + b"\0" + bytes.fromhex(inventory.entries["source/" + name]["sha256"]))
    assert bundle.inventory_digest(paths, inventory.entries) == expected.hexdigest()


def test_private_and_escaped_software_inputs_are_not_followed(work):
    inventory = bundle.Inventory()
    source = work / "source"
    source.mkdir()
    external = software(work / "external.py")
    (source / "linked.py").symlink_to(external)
    with pytest.raises(ValueError, match="nonsymlink"):
        inventory.add_file("source/linked.py", source / "linked.py", root=source)
    private = software(source / "auth.json")
    with pytest.raises(ValueError, match="state is not transportable"):
        inventory.add_file("source/auth.json", private, root=source)


def test_peer_graph_deduplicates_context_and_keeps_native_binary(work):
    modules = work / "product/node_modules"
    package = modules / ".pnpm/example/node_modules/example"
    software(package / "package.json", json.dumps({"name": "example", "version": "1.0.0", "bin": {"example": "bin.js"}}).encode())
    software(package / "bin.js", b"#!/usr/bin/env node\n", 0o700)
    software(package / "native/landlock", b"native software bytes", 0o700)
    inventory = bundle.Inventory()
    peers = bundle.Peers(inventory, modules)
    peers.link("peers/packages/one/node_modules", "example", package)
    peers.link("peers/packages/two/node_modules", "example", package)
    assert len(peers.packages) == 1
    destination = peers.register(package)
    peers.copy_package(package, destination)
    assert inventory.entries[destination + "/native/landlock"]["mode"] == 0o700
    assert inventory.entries["peers/packages/one/node_modules/.bin/example"]["type"] == "symlink"
    outside = work / "outside"
    outside.mkdir()
    (modules / "escaped").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes the approved peer tree"):
        peers.resolve(package, "escaped")
    assert peers.resolve(package, "missing-optional", optional=True) is None
    with pytest.raises(ValueError, match="Missing installed runtime dependency"):
        peers.resolve(package, "missing-required")


def test_dynamic_loader_uses_only_the_tested_shared_version(work):
    modules = work / "original/node_modules"
    virtual = modules / ".pnpm"
    shared = virtual / "node_modules"
    shared.mkdir(parents=True)
    inventory = bundle.Inventory()
    peers = bundle.Peers(inventory, modules)
    def package(name, label, script):
        p = virtual / label / "node_modules" / name
        software(p / "package.json", json.dumps({"name": name, "version": "1.0.0"}).encode())
        software(p / "index.js", script.encode())
        return p
    driver = package("dynamic-loader", "driver", "module.exports = require('platform-impl')")
    selected = package("platform-impl", "selected", "module.exports = 'shared'")
    private = package("platform-impl", "private", "module.exports = 'private'")
    unused = package("unrelated", "unrelated", "throw Error('not transported')")
    (shared / "platform-impl").symlink_to(selected)
    (shared / "unrelated").symlink_to(unused)
    for name, p in (("dynamic-loader", driver), ("platform-impl", selected)):
        peers.link("peers/packages/app/node_modules", name, p)
    peers.link("peers/packages/other/node_modules", "platform-impl", private)
    for p, (destination, _) in peers.packages.items():
        peers.copy_package(p, destination)
    peers.add_shared_lookup()
    tree = work / "relocated"
    for name, entry in inventory.entries.items():
        dest = tree / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if entry["type"] == "symlink":
            dest.symlink_to(entry["target"])
        else:
            shutil.copyfile(inventory.sources[name], dest)
    script = "const [app,other]=process.argv.slice(1);console.log(JSON.stringify([require(app+'/dynamic-loader'),require(other+'/platform-impl')]))"
    result = subprocess.run(["node", "-e", script, str(tree / "peers/packages/app/node_modules"),
                             str(tree / "peers/packages/other/node_modules")], check=True, capture_output=True, text=True)
    assert json.loads(result.stdout) == ["shared", "private"]
    assert not (tree / "peers/store/node_modules/unrelated").exists()


def make_wheel(directory, name, version):
    path = directory / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}-{version}.dist-info/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    return path


def test_offline_wheels_pin_roots_and_transitives_without_cache_files(work):
    wheelhouse = work / "wheelhouse"
    wheelhouse.mkdir()
    root = make_wheel(wheelhouse, "root_package", "1.2.3")
    child = make_wheel(wheelhouse, "child", "4.5.6")
    software(wheelhouse / "cache/auth.json", b"not a wheel")
    inventory = bundle.Inventory()
    pins = bundle.wheel_inventory(inventory, wheelhouse, {"root-package": "1.2.3"})
    assert pins == {"root-package": "1.2.3", "child": "4.5.6"}
    requirements = inventory.sources["wheels/requirements.txt"].decode()
    assert f"root-package==1.2.3 --hash=sha256:{bundle.sha256(root)}" in requirements
    assert f"child==4.5.6 --hash=sha256:{bundle.sha256(child)}" in requirements
    assert len(inventory.entries) == 3
    with pytest.raises(ValueError, match="all pinned PTC distributions"):
        bundle.wheel_inventory(bundle.Inventory(), wheelhouse, {"root-package": "9.9.9"})


def test_duplicate_wheel_versions_are_rejected(work):
    make_wheel(work, "example", "1.0")
    make_wheel(work, "example", "2.0")
    with pytest.raises(ValueError, match="one exact wheel"):
        bundle.wheel_inventory(bundle.Inventory(), work, {"example": "1.0"})
