"""Static coordinator bundle regressions; copy into a fresh reproduction package.

Run as reproduction.test_sdk_snapshot_sources after applying coordinator.patch.
No compiler, bundle worker, simulator, model or remote process is executed.
"""
import argparse
import contextlib
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

# This file also runs as a stdlib unittest in a staged coordinator checkout.
# A missing optional checkout may skip; a broken dependency or explicit path may not.
COORDINATOR = os.environ.get('PYRUALEAN_COORDINATOR_ROOT')
if COORDINATOR:
    coordinator_path = Path(COORDINATOR).resolve(strict=True)
    if not (coordinator_path / 'reproduction/atomic_controller.py').is_file():
        raise ValueError('PYRUALEAN_COORDINATOR_ROOT does not contain the coordinator sources')
    sys.path.insert(0, str(coordinator_path))
try:
    from reproduction import atomic_controller as controller
except ModuleNotFoundError as error:
    if COORDINATOR or error.name != 'reproduction':
        raise
    raise unittest.SkipTest('Set PYRUALEAN_COORDINATOR_ROOT or PYTHONPATH to the DAGroup-coder checkout') from error
if COORDINATOR and not Path(controller.__file__).resolve().is_relative_to(coordinator_path):
    raise ImportError('Another coordinator shadows PYRUALEAN_COORDINATOR_ROOT')


class SnapshotSourcePreflightTests(unittest.TestCase):
    """Source-only fixtures: no source imports, compiler runs or bundle writes."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='snapshot-sources-test-')
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.package = self.base / 'PyRUA-Lean/src/pyrualean'
        self.package.mkdir(parents=True)
        self.shim = self.base / 'reproduction/sdk_ptc_surface.py'
        self.shim.parent.mkdir()
        self.shim.write_text('from pyrualean.sdk_ptc_surface import SdkPtcSurface, HostControlServer\n')
        self.files = {'reproduction/sdk_ptc_surface.py': self.shim}
        self.module('__init__.py', {})
        self.module('sdk_ptc_surface.py', {
            'SdkPtcSurface': ('observe_snapshot', 'program_begin', 'program_end',
                              'execute_tool', 'stop_admission', 'drain', 'close'),
            'HostControlServer': ('handle_request', 'start', 'close'),
        })
        self.module('snapshots.py', {'SnapshotCache': ('after_action', 'capture_final', 'observe', 'close')})
        self.module('robot_service.py', {'RobotSurface': ('observe_snapshot',)})

    def module(self, name, definitions):
        # Bodies intentionally raise: the preflight must inspect AST only.
        text = ''.join('class ' + class_name + ':\n' + ''.join(
            '    def ' + method + '(self):\n'
            '        raise AssertionError("static source fixture must never execute")\n'
            for method in methods) for class_name, methods in definitions.items())
        path = self.package / name
        path.write_text(text)
        self.files['pyrualean/' + name] = path
        return path

    def test_complete_matching_source_manifest_passes_without_importing(self):
        before = dict(self.files)
        controller.validate_sdk_snapshot_sources(self.files)
        self.assertEqual(self.files, before)

    def test_new_host_requires_each_snapshot_source_in_the_bundle(self):
        for name in ('sdk_ptc_surface.py', 'snapshots.py', 'robot_service.py', '__init__.py'):
            with self.subTest(source=name):
                files = dict(self.files)
                del files['pyrualean/' + name]
                with self.assertRaisesRegex(ValueError, 'snapshot source bundle is incomplete'):
                    controller.validate_sdk_snapshot_sources(files)

    def test_present_but_old_robot_service_fails_closed(self):
        self.module('robot_service.py', {'RobotSurface': ('execute_tool',)})
        with self.assertRaisesRegex(ValueError, 'source mismatch.*robot_service'):
            controller.validate_sdk_snapshot_sources(self.files)

    def test_individual_modules_from_another_package_tree_are_not_a_matching_bundle(self):
        other = self.base / 'installed-package/robot_service.py'
        other.parent.mkdir()
        other.write_text(self.files['pyrualean/robot_service.py'].read_text())
        self.files['pyrualean/robot_service.py'] = other
        with self.assertRaisesRegex(ValueError, 'one matching staged pyrualean package'):
            controller.validate_sdk_snapshot_sources(self.files)

    def test_legacy_and_unrelated_manifests_do_not_require_snapshot_feature(self):
        controller.validate_sdk_snapshot_sources({})
        self.shim.write_text('from .native_ptc import NativeRobotSurface\n')
        controller.validate_sdk_snapshot_sources({'reproduction/sdk_ptc_surface.py': self.shim})

    def test_build_rejects_missing_sources_before_compiler_or_bundle_creation(self):
        from pyrualean_coordinator import bundle, profiles

        files = dict(self.files)
        del files['pyrualean/snapshots.py']
        pool = {'nodes': [{'runtimes': {controller.RUNTIME: {'compiler_python': '/unused/compiler'}}}]}
        for operation, harness in (('build', 'dsh-sdk'), ('prepare-sdk', None)):
            with self.subTest(operation=operation, harness=harness):
                args = argparse.Namespace(pool=self.base / 'pool.json', root=self.base / 'new-build',
                                          frozen_bindings=None, operation=operation, harness=harness, mode='ptc')
                with patch.object(controller, 'load', return_value=pool), patch.object(
                        profiles, 'source_manifest', return_value=dict(files)), patch.object(
                        bundle, 'build_bundle') as package, patch.object(controller.subprocess, 'run') as compiler:
                    with self.assertRaisesRegex(ValueError, 'snapshot source bundle is incomplete'):
                        controller.build(args)
                compiler.assert_not_called()
                package.assert_not_called()
                self.assertFalse((args.root / 'build').exists())

    def test_same_current_shim_manifest_does_not_gate_non_sdk_builds(self):
        from pyrualean_coordinator import bundle, profiles

        files = dict(self.files)
        del files['pyrualean/snapshots.py']
        pool = {'nodes': [{'runtimes': {controller.RUNTIME: {'compiler_python': '/unused/compiler'}}}]}
        for harness in (None, 'codex', 'deepseek', 'omp'):
            with self.subTest(harness=harness):
                root = self.base / ('build-' + str(harness))
                root.mkdir()
                args = argparse.Namespace(pool=self.base / 'pool.json', root=root,
                                          frozen_bindings=None, operation='build', harness=harness)
                with patch.object(controller, 'load', return_value=pool), patch.object(
                        profiles, 'source_manifest', return_value=dict(files)), patch.object(
                        bundle, 'build_bundle', return_value={'sha256': 'fixture'}) as package, patch.object(
                        controller.subprocess, 'run', return_value=Mock(stdout=b'fixture-bytecode\n')) as compiler, contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(controller.build(args), 0)
                compiler.assert_called_once()
                package.assert_called_once()
                receipt = controller.load(root / 'build/receipt.json')
                self.assertIn('reproduction/sdk_ptc_surface.py', receipt['worker_files'])
                self.assertNotIn('pyrualean/snapshots.py', receipt['worker_files'])


    def test_sdk_modes_select_only_their_own_transport_policy(self):
        from pyrualean_coordinator import bundle, profiles

        pool = {'nodes': [{'runtimes': {controller.RUNTIME: {'compiler_python': '/unused/compiler'}}}]}
        for mode in ('ptc', 'pyrua'):
            for operation in ('build', 'prepare-sdk'):
                with self.subTest(mode=mode, operation=operation):
                    root = self.base / (operation + '-' + mode)
                    root.mkdir()
                    args = argparse.Namespace(pool=self.base / 'pool.json', root=root,
                                              frozen_bindings=None, operation=operation,
                                              harness='dsh-sdk', mode=mode)
                    with patch.object(controller, 'load', return_value=pool), patch.object(
                            profiles, 'source_manifest', return_value=dict(self.files)) as manifest, patch.object(
                            bundle, 'build_bundle', return_value={'sha256': 'fixture'}), patch.object(
                            controller.subprocess, 'run', return_value=Mock(stdout=b'fixture-bytecode\n')), contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(controller.build(args), 0)
                    if mode == 'ptc':
                        manifest.assert_called_once_with(controller.REPO, provider='nv', sdk_snapshot=True)
                    else:
                        manifest.assert_called_once_with(controller.REPO, provider='nv')

    def test_frozen_sdk_pyrua_rejects_nonlegacy_mcp_without_using_ptc_pin(self):
        from pyrualean_coordinator import bundle, profiles

        self.module('mcp_server.py', {'OtherTransport': ('execute_tool',)})
        selected = {name: str(path) for name, path in self.files.items()}
        binding = {'schema': 'pyrua-atomic-fresh-bindings-v1', 'worker_files': selected,
                   'worker_update': {'worker_files': selected}}
        pool = {'nodes': [{'runtimes': {controller.RUNTIME: {'compiler_python': '/unused/compiler'}}}]}
        args = argparse.Namespace(pool=self.base / 'pool.json', root=self.base / 'frozen-pyrua',
                                  frozen_bindings=self.base / 'binding.json', operation='build',
                                  harness='dsh-sdk', mode='pyrua')
        with patch.object(controller, 'load', side_effect=lambda path: pool if path == args.pool else binding), patch.object(
                profiles, 'validate_sdk_source_pins') as ptc_pin, patch.object(
                bundle, 'build_bundle') as package, patch.object(controller.subprocess, 'run') as compiler:
            with self.assertRaisesRegex(ValueError, 'SDK pyrua requires the pinned legacy MCP source'):
                controller.build(args)
        ptc_pin.assert_not_called()
        compiler.assert_not_called()
        package.assert_not_called()


class StagedSdkSourceTests(unittest.TestCase):
    """Run in the actual fresh workspace, without mocking its source manifest."""

    @classmethod
    def setUpClass(cls):
        from pyrualean_coordinator import profiles

        here = Path(__file__).resolve()
        if here.parent.name == 'reproduction':
            cls.root = here.parents[1]
            if Path.cwd().resolve() != cls.root or any(not Path(m.__file__).resolve().is_relative_to(cls.root)
                                                        for m in (controller, profiles)):
                raise AssertionError('Run staged verification from FRESH with its own coordinator modules')
        else:
            # Exercise the exact same bundle/pin checks in project-root pytest,
            # without modifying the coordinator's embedded legacy robot checkout.
            temp = tempfile.TemporaryDirectory(prefix='sdk-snapshot-stage-')
            cls.addClassCleanup(temp.cleanup)
            cls.root = Path(temp.name)
            next_root = here.parents[2]
            package = cls.root / 'PyRUA-Lean'
            shutil.copytree(next_root / 'src/pyrualean', package / 'src/pyrualean',
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for license_file in ('LICENSE', 'NOTICE'):
                shutil.copyfile(next_root / license_file, package / license_file)
            shutil.copytree(Path(controller.__file__).resolve().parent, cls.root / 'reproduction',
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            repo_patch = patch.object(controller, 'REPO', cls.root)
            repo_patch.start()
            cls.addClassCleanup(repo_patch.stop)
        # The staged tests deliberately exercise the staged tree, not an ambient override.
        env_patch = patch.dict(os.environ, PYRUALEAN_SDK_PTC_SOURCE_ROOT=str(cls.root / 'PyRUA-Lean'))
        env_patch.start()
        cls.addClassCleanup(env_patch.stop)
        cls.profiles = profiles
        cls.files = profiles.source_manifest(cls.root, provider='nv', sdk_snapshot=True)

    def test_real_manifest_accepts_exact_next_mcp_and_owned_surface(self):
        controller.validate_sdk_snapshot_sources(self.files)
        self.profiles.validate_sdk_source_pins(self.files)
        self.assertEqual(self.files['pyrualean/sdk_ptc_surface.py'].resolve().parent,
                         self.root / 'PyRUA-Lean/src/pyrualean')

    def test_sdk_pin_rejects_any_other_mcp_or_owned_surface(self):
        for name in ('pyrualean/mcp_server.py', 'pyrualean/sdk_ptc_surface.py'):
            with self.subTest(source=name):
                changed = dict(self.files)
                changed[name] = self.files['pyrualean/robot_service.py']
                with self.assertRaisesRegex(ValueError, 'pinned next MCP.*owned SdkPtcSurface'):
                    self.profiles.validate_sdk_source_pins(changed)

    def test_non_sdk_manifest_retains_the_exact_legacy_mcp_pin(self):
        self.assertEqual(self.profiles.MCP_SERVER_SHA256,
                         '9d324bc727aa3a3d4d685355775dd21394fa0e7793c3e20c83725693d899b6a2')
        with self.assertRaisesRegex(ValueError, 'pinned cancellation-safe-v3 MCP source'):
            self.profiles.source_manifest(self.root, provider='nv')


    def test_actual_sdk_pyrua_build_rejects_the_ptc_staged_transport(self):
        from pyrualean_coordinator import bundle

        with tempfile.TemporaryDirectory(prefix='sdk-pyrua-pin-test-') as temporary:
            root = Path(temporary)
            pool = {'nodes': [{'runtimes': {controller.RUNTIME: {'compiler_python': '/unused/compiler'}}}]}
            args = argparse.Namespace(pool=root / 'pool.json', root=root,
                                      frozen_bindings=None, operation='prepare-sdk',
                                      harness='dsh-sdk', mode='pyrua')
            with patch.object(controller, 'load', return_value=pool), patch.object(
                    bundle, 'build_bundle') as package, patch.object(controller.subprocess, 'run') as compiler:
                with self.assertRaisesRegex(ValueError, 'pinned cancellation-safe-v3 MCP source'):
                    controller.build(args)
            compiler.assert_not_called()
            package.assert_not_called()


if __name__ == "__main__":
    unittest.main()
