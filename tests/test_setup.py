import importlib.util
import os
from pathlib import Path
import socket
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
V1_BASE_IMAGE = 'vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e'
GROUPED_IMAGE = 'inkling-2-mini-rtx5090:fc6955592-cta192-6abd1175'
GROUPED_CACHE = 'inkling-2-mini-fc6955592-cta192'
GROUPED_DIGEST = '6abd1175bd1c0ccb3b235b1e111d39cc1b5ac596316c97822ced9868a3470758'


class SetupTests(unittest.TestCase):
    def test_runtime_selectors_keep_existing_images_and_caches(self):
        for selectors, expected in (
            (('v2', 'native'), ['v2', NATIVE_IMAGE, NATIVE_CACHE]),
            ((None, '', 'v3', 'v2-grouped'), ['v3', GROUPED_IMAGE, GROUPED_CACHE]),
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
                                env={'PATH': os.environ['PATH'], 'HOME': '/nonexistent', 'INKLING_RUNTIME': 'unknown'},
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('INKLING_RUNTIME', result.stderr)
        for choice in ('v1', 'v2', 'v3'):
            self.assertIn(choice, result.stderr)

    def test_install_builds_only_patched_runtimes(self):
        with tempfile.TemporaryDirectory() as directory:
            docker = Path(directory) / 'docker'
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$DOCKER_LOG"\n')
            docker.chmod(0o700)
            preflight = Path(directory) / 'python3'
            preflight.write_text('#!/bin/sh\ntest "$3" = --preflight\n')
            preflight.chmod(0o700)
            log = Path(directory) / 'docker.log'
            env = {'PATH': directory + ':' + os.environ['PATH'], 'HOME': directory,
                   'MODEL_DIR': directory, 'DOCKER_LOG': str(log)}
            for runtime, cache in [(None, GROUPED_CACHE), ('v3', GROUPED_CACHE), ('v1', PATCHED_CACHE),
                                   ('v2', NATIVE_CACHE), ('native', NATIVE_CACHE)]:
                with self.subTest(runtime=runtime):
                    log.write_text('')
                    runtime_env = {'INKLING_RUNTIME': runtime} if runtime is not None else {}
                    result = subprocess.run([ROOT / 'install.sh'], env={**env, **runtime_env},
                                            capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    commands = log.read_text().splitlines()
                    builds = [command for command in commands if command.startswith('build ')]
                    if runtime == 'v1':
                        self.assertEqual(len(builds), 1)
                        self.assertIn(f'-t {PATCHED_IMAGE} ', builds[0])
                        self.assertIn('PATCH=patch_sm120.py', builds[0])
                    elif cache == GROUPED_CACHE:
                        self.assertEqual(len(builds), 1)
                        self.assertIn(f'-t {GROUPED_IMAGE} ', builds[0])
                        self.assertIn(f'BASE_IMAGE={NATIVE_IMAGE}', builds[0])
                        self.assertIn('PATCH=patch_grouped.py', builds[0])
                        self.assertIn(f'inkling.planner-sha256={GROUPED_DIGEST}', builds[0])
                    else:
                        self.assertEqual(builds, [])
                        self.assertIn(f'pull {NATIVE_IMAGE}', commands)
                    self.assertIn(f'volume create {cache}', commands)

    def test_native_install_cannot_overwrite_rollback_tag(self):
        result = subprocess.run(['bash', '-ec', 'source ./config.sh'], cwd=ROOT,
                                env={**os.environ, 'INKLING_RUNTIME': 'native',
                                     'IMAGE': 'inkling-2-mini-rtx5090:c2dc759f'},
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('IMAGE', result.stderr)

    def test_grouped_image_and_existing_profiles_are_isolated(self):
        for runtime, override in (
            ('v3', {'IMAGE': PATCHED_IMAGE}), ('v1', {'IMAGE': GROUPED_IMAGE}),
            ('v3', {'CACHE_VOLUME': NATIVE_CACHE}), ('v3', {'CACHE_VOLUME': PATCHED_CACHE}),
            ('v2', {'CACHE_VOLUME': GROUPED_CACHE}), ('v1', {'CACHE_VOLUME': GROUPED_CACHE}),
        ):
            with self.subTest(runtime=runtime, override=override):
                result = subprocess.run(['bash', '-ec', 'source ./config.sh'], cwd=ROOT, capture_output=True,
                                        text=True, env={'PATH': os.environ['PATH'], 'HOME': '/nonexistent',
                                                        'INKLING_RUNTIME': runtime, **override})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(next(iter(override)), result.stderr)

    def test_interrupted_repair_invalidates_marker(self):
        hub = Mock()
        hub.snapshot_download.side_effect = OSError('download interrupted')
        spec = importlib.util.spec_from_file_location('fetch_model', ROOT / 'scripts/fetch_model.py')
        fetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fetch)
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / '.installed-revision'
            marker.write_text('same-revision\n')
            with patch.dict(sys.modules, huggingface_hub=hub), self.assertRaises(OSError):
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


class ServePreflightTests(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        directory = Path(fixture.name)
        revision = subprocess.check_output(
            ['bash', '-c', 'source ./config.sh; printf %s "$MODEL_REVISION"'], cwd=ROOT,
            env={'PATH': os.environ['PATH']},
        )
        (directory / '.installed-revision').write_bytes(revision)
        for name in ('config.json', 'model.safetensors.index.json'):
            (directory / name).write_text('{}')
        scripts = {
            'stat': """case "$3" in
                */model-00001-of-00001.safetensors) echo 19526019168 ;;
                */mtp.safetensors) echo 635801416 ;;
                *) exit 1 ;;
            esac""",
            'nvidia-smi': 'echo gpu >> "$CALLS"; echo 32000',
            'docker': """echo "$1" >> "$CALLS"
                case "$1" in
                    image) echo "sha256:$FAKE_ID $FAKE_BASE $FAKE_GROUPED" ;;
                    ps)
                        echo "$FAKE_ID inkling-2-mini-$PORT-$DEAD_PID $DEAD_PID"
                        echo "$OTHER_ID unrelated $DEAD_PID"
                        echo "$LIVE_ID inkling-2-mini-$PORT-$LIVE_PID $LIVE_PID"
                        case "$*" in
                            *inkling.lifecycle-id*) token=managed ;;
                        esac
                        echo "$MANAGED_ID inkling-2-mini-$PORT-$DEAD_PID $DEAD_PID $token" ;;
                    rm) echo "$*" >&2 ;;
                    run) echo "$*" ;;
                esac""",
        }
        for name, body in scripts.items():
            script = directory / name
            script.write_text('#!/bin/sh\n' + body + '\n')
            script.chmod(0o700)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        self.calls = directory / 'calls.log'
        self.calls.touch()
        self.env = {
            'MODEL_DIR': str(directory), 'HOME': str(directory), 'CALLS': str(self.calls),
            'PATH': str(directory) + ':' + os.environ['PATH'], 'PORT': str(port),
            'FAKE_ID': 'a' * 64, 'OTHER_ID': 'b' * 64, 'LIVE_ID': 'c' * 64,
            'FAKE_BASE': NATIVE_IMAGE, 'FAKE_GROUPED': GROUPED_DIGEST,
            'MANAGED_ID': 'd' * 64, 'LIVE_PID': str(os.getpid()),
            'DEAD_PID': '2147483647',  # Above Linux's maximum allocatable PID.
        }

    def run_serve(self, **overrides):
        self.calls.write_text('')
        return subprocess.run([ROOT / 'serve.sh'], env={**self.env, **overrides},
                              capture_output=True, text=True, timeout=5)

    def test_relative_model_directory_binds_the_checked_local_files(self):
        root = Path(self.env['MODEL_DIR'])
        result = subprocess.run([ROOT / 'serve.sh'], cwd=root.parent, env={**self.env, 'MODEL_DIR': root.name},
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'-v {root.resolve()}:/models/Inkling-2-Mini:ro ', result.stdout)

    def test_default_launch_verifies_base_and_planner_then_runs_inspected_id(self):
        for base, digest in [('', GROUPED_DIGEST), (NATIVE_IMAGE, ''), (NATIVE_IMAGE, 'bad')]:
            with self.subTest(base=base, digest=digest):
                result = self.run_serve(FAKE_BASE=base, FAKE_GROUPED=digest)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.calls.read_text().split(), ['image'])
        result = self.run_serve()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f' sha256:{self.env["FAKE_ID"]} /models/Inkling-2-Mini ', result.stdout)
        self.assertIn(f'-v {GROUPED_CACHE}:/root/.cache ', result.stdout)
        self.assertIn('--max-num-batched-tokens 1024 ', result.stdout)
        self.assertIn('runtime=v3 ', result.stdout)
        self.assertIn('--kv-cache-dtype fp8 ', result.stdout)
        self.assertIn('"num_speculative_tokens":7', result.stdout)

    def test_invalid_settings_fail_before_docker(self):
        for setting, value in (
            ('MAX_MODEL_LEN', '0'), ('MAX_MODEL_LEN', '1.5K'), ('MAX_MODEL_LEN', '-2'),
            ('MAX_NUM_SEQS', '1.5'), ('MAX_NUM_SEQS', '0'),
            ('MAX_NUM_BATCHED_TOKENS', 'bad'), ('MAX_NUM_BATCHED_TOKENS', '3'),
            ('GPU_UTIL', 'nan'), ('GPU_UTIL', 'inf'), ('GPU_UTIL', '0'), ('GPU_UTIL', '1.1'),
            ('MIN_FREE_MIB', '-1'), ('MIN_FREE_MIB', '32769'), ('MIN_FREE_MIB', '8.5'),
            ('SERVED_MODEL_ID', ''), ('SERVED_MODEL_ID', ' \t'),
            ('BIND_ADDRESS', 'localhost'), ('BIND_ADDRESS', '[127.0.0.1]'),
            ('BIND_ADDRESS', '[::1'), ('BIND_ADDRESS', '127.0.0.1:8000'),
        ):
            with self.subTest(setting=setting, value=value):
                result = self.run_serve(**{setting: value})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(setting, result.stderr)
                self.assertEqual(self.calls.read_text(), '')

    def test_occupied_non_http_listener_is_detected_on_requested_address(self):
        with socket.socket() as listener:
            listener.bind(('127.0.0.2', 0))
            listener.listen()
            port = str(listener.getsockname()[1])
            for host in ('127.0.0.2', '0.0.0.0'):
                with self.subTest(host=host):
                    result = self.run_serve(BIND_ADDRESS=host, PORT=port)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f'Cannot bind {host}:{port}', result.stderr)
                    self.assertEqual(self.calls.read_text().split(), ['image', 'ps', 'rm'])

            result = self.run_serve(BIND_ADDRESS='127.0.0.1', PORT=port)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'-p 127.0.0.1:{port}:8000 ', result.stdout)

    def test_ipv6_publish_address_is_normalized_and_checked(self):
        try:
            with socket.socket(socket.AF_INET6) as listener:
                listener.bind(('::1', 0))
                listener.listen()
                port = str(listener.getsockname()[1])
                result = self.run_serve(BIND_ADDRESS='[::1]', PORT=port)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f'Cannot bind [::1]:{port}', result.stderr)
                self.assertEqual(self.calls.read_text().split(), ['image', 'ps', 'rm'])
        except OSError as error:
            self.skipTest(f'IPv6 loopback unavailable: {error}')

        for address in ('::1', '[::1]'):
            with self.subTest(address=address):
                result = self.run_serve(BIND_ADDRESS=address, PORT=port)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f'-p [::1]:{port}:8000 ', result.stdout)

    def test_runtime_defaults_and_exact_orphan_cleanup(self):
        self.assertFalse(Path(f"/proc/{self.env['DEAD_PID']}").exists())
        for runtime, override in [('native', ''), ('november', ''), ('v1', ''), ('v2', '2048')]:
            with self.subTest(runtime=runtime, override=override):
                v1 = runtime in ('v1', 'november')
                result = self.run_serve(INKLING_RUNTIME=runtime, MAX_NUM_BATCHED_TOKENS=override,
                                        FAKE_BASE=V1_BASE_IMAGE if v1 else '', FAKE_GROUPED='')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stderr.strip(), 'rm -f ' + self.env['FAKE_ID'])
                self.assertIn(f'--max-num-batched-tokens {override or "1024"} ', result.stdout)
                self.assertIn('image=sha256:' + self.env['FAKE_ID'], result.stdout)
                self.assertEqual('Recheck cached tool replay' in result.stdout, override == '2048')
                self.assertIn('--kv-cache-dtype fp8 ', result.stdout)
                self.assertIn('"num_speculative_tokens":7', result.stdout)
                image, cache = ('sha256:' + self.env['FAKE_ID'], PATCHED_CACHE) if v1 else (NATIVE_IMAGE, NATIVE_CACHE)
                self.assertIn(f' {image} ', result.stdout)
                self.assertIn(f'-v {cache}:/root/.cache ', result.stdout)

    def test_managed_launch_keeps_pid_and_accepts_workload_overrides(self):
        token = 'e' * 32
        env = {**self.env, 'INKLING_LIFECYCLE_ID': token, 'MAX_MODEL_LEN': '20.5k',
               'MAX_NUM_SEQS': '1024', 'MAX_NUM_BATCHED_TOKENS': '1K', 'GPU_UTIL': '9e-1',
               'MIN_FREE_MIB': '08000', 'KV_CACHE_DTYPE': 'auto', 'DSPARK_TOKENS': '0',
               'SERVED_MODEL_ID': 'experiment'}
        with subprocess.Popen([ROOT / 'serve.sh'], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as process:
            try:
                stdout, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
        self.assertEqual(process.returncode, 0, stderr)
        self.assertEqual(stderr, '')
        self.assertEqual(self.calls.read_text().split(), ['image', 'gpu', 'run'])
        for argument in (
            f"--name inkling-2-mini-{env['PORT']}-{process.pid}",
            f'--label inkling.client-pid={process.pid}',
            f'--label inkling.lifecycle-id={token}', '--max-model-len 20.5k',
            '--max-num-seqs 1024', '--max-num-batched-tokens 1K',
            '--gpu-memory-utilization 9e-1', '--kv-cache-dtype auto', '--served-model-name experiment',
        ):
            self.assertIn(f'{argument} ', stdout.rstrip() + ' ')
        self.assertNotIn('--speculative-config', stdout)
