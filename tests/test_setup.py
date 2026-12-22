import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class SetupTests(unittest.TestCase):
    def test_native_image_uses_pinned_digest_and_separate_cache(self):
        def runtime(name):
            return subprocess.check_output(
                ['bash', '-ec', 'source ./config.sh; printf "%s %s" "$IMAGE" "$CACHE_VOLUME"'],
                cwd=ROOT, env={'PATH': os.environ['PATH'], 'HOME': '/nonexistent', 'INKLING_RUNTIME': name},
                text=True).split()

        native, cache = runtime('native')
        legacy, old_cache = runtime('november')
        self.assertEqual(native, 'vllm/vllm-openai@sha256:5b98bd1ff3a05d6769438a24fdf2b700a6a97fd34a2981379d49f8b28c65e903')
        self.assertEqual(legacy, 'inkling-2-mini-rtx5090:c2dc759f')
        self.assertNotEqual(cache, old_cache)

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
            for runtime, override in [('', ''), ('native', ''), ('november', ''), ('native', '2048')]:
                settings = {**env, 'INKLING_RUNTIME': runtime, 'MAX_NUM_BATCHED_TOKENS': override}
                result = subprocess.run([ROOT / 'serve.sh'], env=settings,
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr.strip(), 'rm -f ' + env['FAKE_ID'])
                self.assertIn(f'--max-num-batched-tokens {override or "1024"} ', result.stdout)
                image = 'inkling-2-mini-rtx5090:' if runtime == 'november' else 'vllm/vllm-openai@sha256:'
                self.assertIn(image, result.stdout)

            token = 'e' * 32
            result = subprocess.run([ROOT / 'serve.sh'], env={**env, 'INKLING_LIFECYCLE_ID': token},
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, '')
            self.assertIn(f'--label inkling.lifecycle-id={token}', result.stdout)
