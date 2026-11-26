#!/usr/bin/env python3
"""Stage and locally verify a fresh, manifested Harness 2 runtime.

No simulator, provider, credential store, or agent loop is started. Release files
are copied only from a caller-pinned SHA256SUMS manifest; installed peer trees are
linked read-only by convention. A pre-existing output root is always refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


PACKAGES = {"dsh-pyrualean", "dsh-code-evolution", "dsh-ptc-system1"}
DISTRIBUTIONS = {"numpy": "1.26.4", "pillow": "12.3.0", "opencv-python": "4.11.0.86",
                 "scipy": "1.15.3", "scikit-image": "0.25.2"}
PYTHON_PROBE = """import sys,platform,importlib.metadata as m,json
print(json.dumps({"version":platform.python_version(),"implementation":platform.python_implementation(),
"prefix":sys.prefix,"base_prefix":sys.base_prefix,
"packages":{d.metadata["Name"].lower():d.version for d in m.distributions()}}))
"""
NODE_PROBE = """import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {realpathSync,readFileSync} from 'node:fs';
import {join} from 'node:path';
const root=realpathSync(process.argv[1]);
const [major,minor]=process.versions.node.split('.').map(Number);
if(major<24 || major===24&&minor<9) throw new Error('Node >=24.9 is required');
const modulePath=join(root,'packages/dsh-pyrualean/lib/variants.js');
const {deploymentRoot,pythonExecutable}=await import(pathToFileURL(modulePath).href);
if(deploymentRoot()!==root) throw new Error('Actual product deploymentRoot did not find the staged manifest');
if(pythonExecutable('reg-py-json')!==join(root,'python/libs/bin/python3')) throw new Error('Actual Python executable binding disagrees');
const require=createRequire(join(root,'packages/dsh-pyrualean/package.json'));
const peers={};
for(const name of ['@deepseek-ai/dsh-sdk-client','@deepseek-ai/dsh-ptc-runtime-node','@deepseek-ai/dsh-experimental-ptc-runtime-python']){
 const metadata=require(name+'/package.json');
 if(metadata.version!=='0.2.2-rc.1') throw new Error('Unexpected peer version: '+name);
 peers[name]={version:metadata.version,path:require.resolve(name+'/package.json')};
}
// Exercise the same calling package as the real SDK host. Resolving metadata,
// or opening the .node file directly, does not exercise optional-peer lookup.
let caller=require;
for(const name of ['@deepseek-ai/dsh-sdk-client','@deepseek-ai/dsh','@deepseek-ai/dsh-app-boot','@deepseek-ai/cordis-plugin-loader']){
 caller=createRequire(caller.resolve(name+'/package.json'));
}
const native=caller('node-addon-require-builtin');
const binding=native.getBindingInfo();
if(typeof native.requireBuiltin!=='function' || binding.product!=='require-builtin') throw new Error('Official host native loader is unavailable');
console.log(JSON.stringify({node:process.versions.node,deploymentRoot:deploymentRoot(),pythonExecutable:pythonExecutable('reg-py-json'),peers,
 nativeLoader:{product:binding.product,backend:binding.backend,abi:binding.abi,source:binding.bindingSource}}));
"""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def probe_python(binary):
    result = subprocess.run([str(binary), "-I", "-B", "-c", PYTHON_PROBE],
                            check=True, capture_output=True, text=True, env={})
    return json.loads(result.stdout)


def stage(args):
    os.umask(0o077)
    release = args.release.resolve(strict=True)
    peer_packages = args.peer_packages.resolve(strict=True)
    source_base = args.python_base.resolve(strict=True) if args.python_base is not None else None
    wheelhouse = getattr(args, "wheelhouse", None)
    wheelhouse = wheelhouse.resolve(strict=True) if wheelhouse is not None else None
    requested_out = args.out.absolute()
    if requested_out.exists() or requested_out.is_symlink():
        raise FileExistsError("Output root must be new and nonexistent")
    out = requested_out.resolve()
    if out.is_relative_to(Path("/tmp")):
        raise ValueError("Use a sandbox-visible root outside /tmp, such as /var/tmp")
    inputs = {"release": release, "peer-packages": peer_packages}
    if source_base is not None:
        inputs["python-base"] = source_base
    if wheelhouse is not None:
        inputs["wheelhouse"] = wheelhouse
        requirements = wheelhouse / "requirements.txt"
        if requirements.is_symlink() or not requirements.is_file():
            raise ValueError("Offline wheelhouse requires a regular, hash-pinned requirements.txt")
    for name, source in inputs.items():
        if out.is_relative_to(source) or source.is_relative_to(out):
            raise ValueError(f"Output root overlaps immutable input: {name}")
    manifest_bytes = (release / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != args.release_manifest_sha256:
        raise ValueError("Published release checksum-manifest digest mismatch")
    files, package_names, seen = [], set(), set()
    for line in manifest_bytes.decode("utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        relative = Path(name)
        if (not re.fullmatch(r"[0-9a-f]{64}", expected) or relative.is_absolute()
                or ".." in relative.parts or len(relative.parts) < 3
                or relative.parts[0] != "packages" or relative.parts[1] not in PACKAGES
                or relative in seen):
            raise ValueError("Invalid or duplicate release manifest entry")
        source = release / relative
        if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(release):
            raise ValueError(f"Release entry is not an owned regular file: {relative}")
        seen.add(relative)
        files.append((relative, expected))
        package_names.add(relative.parts[1])
    if "dsh-pyrualean" not in package_names:
        raise ValueError("Release does not contain dsh-pyrualean")
    peer_trees = {}
    for package in sorted(package_names):
        peer_tree = (peer_packages / package / "node_modules").resolve(strict=True)
        if not peer_tree.is_dir():
            raise ValueError(f"Missing installed peer tree for {package}")
        if out.is_relative_to(peer_tree) or peer_tree.is_relative_to(out):
            raise ValueError(f"Output root overlaps immutable peer tree: {package}")
        peer_trees[package] = peer_tree
    out.mkdir(mode=0o700, parents=True)
    out = out.resolve(strict=True)
    child_env = {"PATH": os.defpath, "HOME": str(out / "home"),
                 "UV_CACHE_DIR": str(out / "uv-cache"), "UV_LINK_MODE": "copy"}
    (out / "home").mkdir(mode=0o700)
    for relative, expected in files:
        target = out / relative
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copy2(release / relative, target)
        if sha256(target) != expected:
            raise ValueError(f"Staged release file digest mismatch: {relative}")
    for package, peer_tree in peer_trees.items():
        (out / "packages" / package / "node_modules").symlink_to(peer_tree, target_is_directory=True)
    (out / "bin").mkdir(mode=0o700)
    shutil.copy2(args.node.resolve(strict=True), out / "bin/node")
    uv = args.uv.resolve(strict=True)
    if args.python_base is None:
        download = out / "python-download"
        subprocess.run([str(uv), "python", "install", "--install-dir", str(download), "3.10.21"],
                       check=True, env=child_env)
        candidates = list(download.glob("*/bin/python3"))
        if len(candidates) != 1:
            raise ValueError("Expected one freshly installed standalone Python")
        source_base = candidates[0].parent.parent
    base_probe = probe_python(source_base / "bin/python3")
    if base_probe["version"] != "3.10.21" or base_probe["implementation"] != "CPython":
        raise ValueError("The standalone base must be CPython 3.10.21")
    if Path(base_probe["prefix"]).resolve() != Path(base_probe["base_prefix"]).resolve():
        raise ValueError("Supply a standalone base, not an old virtual environment")
    base, libs = out / "python/base", out / "python/libs"
    base.parent.mkdir(mode=0o700)
    shutil.copytree(source_base, base, symlinks=True)
    subprocess.run([str(base / "bin/python3"), "-m", "venv", "--without-pip", str(libs)],
                   check=True, env=child_env)
    install = [str(uv), "pip", "install", "--python", str(libs / "bin/python3")]
    if wheelhouse is None:
        install.extend(f"{name}=={version}" for name, version in DISTRIBUTIONS.items())
    else:
        child_env["UV_OFFLINE"] = "1"
        install.extend(["--no-index", "--find-links", str(wheelhouse), "--require-hashes",
                        "--only-binary", ":all:", "--requirement", str(requirements)])
    subprocess.run(install, check=True, env=child_env)
    observed = probe_python(libs / "bin/python3")
    if (observed["version"] != "3.10.21" or observed["implementation"] != "CPython"
            or Path(observed["prefix"]).resolve() != libs
            or Path(observed["base_prefix"]).resolve() != base
            or any(observed["packages"].get(name) != version for name, version in DISTRIBUTIONS.items())):
        raise ValueError("Observed Python runtime does not satisfy the product contract")
    provenance = {"schema": "pyrualean-python-provenance-v1", "version": observed["version"],
                  "implementation": observed["implementation"], "base_prefix": observed["base_prefix"],
                  "libs": {"prefix": observed["prefix"], "distributions": observed["packages"]}}
    write_json(out / "python/provenance.json", provenance)
    manifest = {"schema": "native-atomic-deployment-v1",
                "source_release_manifest_sha256": args.release_manifest_sha256,
                "files": [{"path": str(relative), "type": "file", "sha256": expected}
                          for relative, expected in files]}
    write_json(out / "manifest.json", manifest)
    # Verify the files as read by a fresh process, not merely the in-memory values.
    if json.loads((out / "python/provenance.json").read_text())["libs"]["distributions"] != observed["packages"]:
        raise ValueError("Written Python provenance inventory disagrees")
    written = json.loads((out / "manifest.json").read_text())
    for entry in written["files"]:
        if entry["type"] != "file" or sha256(out / entry["path"]) != entry["sha256"]:
            raise ValueError("Written deployment manifest failed its file verification")
    resolved = subprocess.run([str(out / "bin/node"), "--input-type=module", "--eval", NODE_PROBE, str(out)],
                              check=True, capture_output=True, text=True, env=child_env, cwd=out)
    verification = {"schema": "pyrualean-harness2-staging-verification-v1", "root": str(out),
                    "release_manifest_sha256": args.release_manifest_sha256, "verified_release_files": len(files),
                    "manifest_sha256": sha256(out / "manifest.json"),
                    "python_provenance_sha256": sha256(out / "python/provenance.json"),
                    "node_sha256": sha256(out / "bin/node"), "python": observed,
                    "actual_product_resolution": json.loads(resolved.stdout),
                    "model_calls": 0, "simulator_calls": 0}
    write_json(out / "verification.json", verification)
    print(json.dumps({"runtime": str(out), "packages": str(out / "packages"),
                      "node": str(out / "bin/node"), "verification": str(out / "verification.json")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="Release root containing packages/ and SHA256SUMS")
    parser.add_argument("--release-manifest-sha256", required=True)
    parser.add_argument("--peer-packages", type=Path, required=True, help="Installed package directories containing node_modules")
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--uv", type=Path, required=True)
    parser.add_argument("--python-base", type=Path, help="Optional read-only standalone CPython 3.10.21; otherwise downloaded into the fresh root")
    parser.add_argument("--wheelhouse", type=Path,
                        help="Offline wheels plus hash-pinned requirements.txt; never uses an index")
    parser.add_argument("--out", type=Path, required=True, help="New, nonexistent root outside /tmp")
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
