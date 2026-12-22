import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
NATIVE_IMAGE = 'vllm/vllm-openai@sha256:5b98bd1ff3a05d6769438a24fdf2b700a6a97fd34a2981379d49f8b28c65e903'
PATCHED_IMAGE = 'inkling-2-mini-rtx5090:c2dc759f'
NATIVE_CACHE = 'inkling-2-mini-fc6955592'
PATCHED_CACHE = 'inkling-2-mini-cache'


class SetupTests(unittest.TestCase):
    def test_runtime_selectors_keep_existing_images_and_caches(self):
        for selectors, expected in (
            ((None, '', 'v2', 'native'), ['v2', NATIVE_IMAGE, NATIVE_CACHE]),
            (('v1', 'november'), ['v1', PATCHED_IMAGE, PATCHED_CACHE]),
        ):
            for selector in selectors:
                with self.subTest(selector=selector):
                    env = {'PATH': os.environ['PATH'], 'HOME': '/nonexistent'}
                    if selector is not None:
                        env['INKLING_RUNTIME'] = selector
                    result = subprocess.run(
                        ['bash', '-ec', 'source ./config.sh; printf "%s %s %s" "$INKLING_RUNTIME" "$IMAGE" "$CACHE_VOLUME"'],
                        cwd=ROOT, env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.split(), expected)

    def test_unknown_runtime_is_rejected_with_version_choices(self):
        result = subprocess.run(['bash', '-ec', 'source ./config.sh'], cwd=ROOT,
                                env={'PATH': os.environ['PATH'], 'HOME': '/nonexistent', 'INKLING_RUNTIME': 'v3'},
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('INKLING_RUNTIME must be v1 or v2', result.stderr)

    def test_install_builds_only_v1(self):
        with tempfile.TemporaryDirectory() as directory:
            docker = Path(directory) / 'docker'
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$DOCKER_LOG"\n')
            docker.chmod(0o700)
            log = Path(directory) / 'docker.log'
            env = {'PATH': directory + ':' + os.environ['PATH'], 'HOME': directory,
                   'MODEL_DIR': directory, 'DOCKER_LOG': str(log)}
            for runtime, cache in [('v1', PATCHED_CACHE), ('v2', NATIVE_CACHE)]:
                with self.subTest(runtime=runtime):
                    log.write_text('')
                    result = subprocess.run([ROOT / 'install.sh'], env={**env, 'INKLING_RUNTIME': runtime},
                                            capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    commands = log.read_text().splitlines()
                    builds = [command for command in commands if command.startswith('build ')]
                    if runtime == 'v1':
                        self.assertEqual(len(builds), 1)
                        self.assertIn(f'-t {PATCHED_IMAGE} ', builds[0])
                    else:
                        self.assertEqual(builds, [])
                    self.assertIn(f'volume create {cache}', commands)

    def test_native_install_cannot_overwrite_rollback_tag(self):
        result = subprocess.run(['bash', '-ec', 'source ./config.sh'], cwd=ROOT,
                                env={**os.environ, 'INKLING_RUNTIME': 'native',
                                     'IMAGE': 'inkling-2-mini-rtx5090:c2dc759f'},
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('IMAGE', result.stderr)

    def test_interrupted_repair_invalidates_marker(self):
        hub = Mock()
        hub.snapshot_download.side_effect = OSError('download interrupted')
        spec = importlib.util.spec_from_file_location('fetch_model', ROOT / 'scripts/fetch_model.py')
        fetch = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, huggingface_hub=hub):
            spec.loader.exec_module(fetch)
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / '.installed-revision'
            marker.write_text('same-revision\n')
            with self.assertRaises(OSError):
                fetch.main('test/repo', 'same-revision', directory)
            self.assertFalse(marker.exists())

    def test_unsupported_draft_width_fails_before_download(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([ROOT / 'serve.sh'], env={**os.environ, 'MODEL_DIR': directory,
                                    'DSPARK_TOKENS': '4'}, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('0 or 7', result.stderr)

    def test_marker_alone_is_not_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            revision = subprocess.check_output(['bash', '-c', 'source ./config.sh; printf %s "$MODEL_REVISION"'], cwd=ROOT)
            (Path(directory) / '.installed-revision').write_bytes(revision)
            result = subprocess.run([ROOT / 'serve.sh'], env={**os.environ, 'MODEL_DIR': directory,
                                    'IMAGE': ''}, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Incomplete checkpoint', result.stderr)

    def test_serve_only_reaps_exact_orphan_ids_and_uses_runtime_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            revision = subprocess.check_output(['bash', '-c', 'source ./config.sh; printf %s "$MODEL_REVISION"'], cwd=ROOT)
            (path / '.installed-revision').write_bytes(revision)
            for name in ('config.json', 'model.safetensors.index.json'):
                (path / name).write_text('{}')
            for name, size in [('model-00001-of-00001.safetensors', 19526019168), ('mtp.safetensors', 635801416)]:
                with (path / name).open('wb') as f:
                    f.truncate(size)
            for exe, body in {
                'curl': 'exit 1', 'nvidia-smi': 'echo 32000', 'ps': 'exit 1',
                'docker': '''case "$1" in
                    image) echo vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e ;;
                    ps)
                        echo "$FAKE_ID inkling-2-mini-8031-$DEAD_PID $DEAD_PID"
                        echo "$OTHER_ID unrelated $DEAD_PID"
                        echo "$LIVE_ID inkling-2-mini-8031-$LIVE_PID $LIVE_PID"
                        case "$*" in
                            *inkling.lifecycle-id*) token=managed ;;
                        esac
                        echo "$MANAGED_ID inkling-2-mini-8031-$DEAD_PID $DEAD_PID $token" ;;
                    rm) echo "$*" >&2 ;;
                    run) echo "$*" ;;
                esac''',
            }.items():
                (path / exe).write_text('#!/bin/sh\n' + body + '\n')
                (path / exe).chmod(0o700)
            dead_pid = '2147483647'  # Above Linux's maximum allocatable PID.
            self.assertFalse(Path(f'/proc/{dead_pid}').exists())
            env = {'MODEL_DIR': directory, 'HOME': directory, 'PATH': directory + ':' + os.environ['PATH'],
                   'FAKE_ID': 'a' * 64, 'OTHER_ID': 'b' * 64, 'LIVE_ID': 'c' * 64, 'MANAGED_ID': 'd' * 64,
                   'DEAD_PID': dead_pid, 'LIVE_PID': str(os.getpid())}
            for runtime, override in [('', ''), ('native', ''), ('november', ''), ('v1', ''), ('v2', '2048')]:
                with self.subTest(runtime=runtime, override=override):
                    settings = {**env, 'INKLING_RUNTIME': runtime, 'MAX_NUM_BATCHED_TOKENS': override}
                    result = subprocess.run([ROOT / 'serve.sh'], env=settings,
                                            capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr.strip(), 'rm -f ' + env['FAKE_ID'])
                    self.assertIn(f'--max-num-batched-tokens {override or "1024"} ', result.stdout)
                    image, cache = (PATCHED_IMAGE, PATCHED_CACHE) if runtime in ('v1', 'november') else (NATIVE_IMAGE, NATIVE_CACHE)
                    self.assertIn(f' {image} ', result.stdout)
                    self.assertIn(f'-v {cache}:/root/.cache ', result.stdout)

            token = 'e' * 32
            result = subprocess.run([ROOT / 'serve.sh'], env={**env, 'INKLING_LIFECYCLE_ID': token},
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, '')
            self.assertIn(f'--label inkling.lifecycle-id={token}', result.stdout)
