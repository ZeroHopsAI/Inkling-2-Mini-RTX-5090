import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest


PROJECT = Path(__file__).resolve().parents[1]
PORT = "18331"


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("start.sh", "stop.sh", "config.sh", "lifecycle.py"):
            if (PROJECT / name).exists():
                shutil.copy2(PROJECT / name, self.root)
        self.pid_file = self.root / f"server-{PORT}.pid"
        self.docker_calls = self.root / "docker-calls"
        self.env = {**os.environ, "PORT": PORT, "PATH": f"{self.root}:{os.environ['PATH']}",
                    "STARTUP_POLLS": "1", "STOP_TIMEOUT": "1", "BIND_ADDRESS": "127.0.0.1",
                    "SERVED_MODEL_ID": "fixture"}
        self.script("docker", '''#!/bin/sh
printf '%s\n' "$*" >> "$(dirname "$0")/docker-calls"
for arg do target=$arg; done
printf 'Error: No such object: %s\n' "$target" >&2
exit 1
''')
        self.script("curl", "#!/bin/sh\nexit 1\n")
        self.script("serve.sh", "#!/bin/sh\nexit 77\n")

    def script(self, name, content):
        path = self.root / name
        path.write_text(content)
        path.chmod(0o700)

    def run_script(self, name, *, timeout=15, **overrides):
        return subprocess.run([self.root / name], cwd=self.root, env={**self.env, **overrides},
                              capture_output=True, text=True, timeout=timeout)

    def starter(self, **overrides):
        child = subprocess.Popen([self.root / "start.sh"], cwd=self.root, env={**self.env, **overrides},
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(child.communicate, timeout=10)
        self.addCleanup(child.terminate)
        return child

    def wait_for_file(self, name):
        path = self.root / name
        deadline = time.monotonic() + 5
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(path.exists(), f"fixture did not create {name}")

    def unrelated_process(self):
        child = subprocess.Popen(["sleep", "30"], start_new_session=True)
        reaper = threading.Thread(target=child.wait, daemon=True)
        reaper.start()
        self.addCleanup(reaper.join, 2)
        self.addCleanup(child.kill)
        return child

    def fake_server(self, curl_ready=True):
        self.script("serve.sh", '''#!/bin/bash
exec docker run --rm --name "inkling-2-mini-$PORT-$$" \\
  --label "inkling.port=$PORT" --label "inkling.client-pid=$$" \\
  --label "inkling.lifecycle-id=$INKLING_LIFECYCLE_ID" dummy-image
''')
        self.script("docker", '''#!/usr/bin/env python3
from datetime import datetime, timezone
import json, os, signal, sys, time
from pathlib import Path
root = Path(__file__).parent
state = root / 'fake-container'
if sys.argv[1] == 'run':
    if state.exists():
        sys.exit('fixture GPU already occupied')
    (root / f'launched-{os.getpid()}').touch()
    name = sys.argv[sys.argv.index('--name') + 1]
    labels = dict(sys.argv[i + 1].split('=', 1) for i, arg in enumerate(sys.argv) if arg == '--label')
    created = os.environ.get('FAKE_CREATED', datetime.now(timezone.utc).isoformat())
    binding = {'HostIp': os.environ['BIND_ADDRESS'].strip('[]'),
               'HostPort': os.environ.get('PUBLISHED_PORT', os.environ['PORT'])}
    data = {'Id': 'a' * 64, 'Name': '/' + name, 'Created': created,
            'State': {'Running': True}, 'Config': {'Labels': labels},
            'NetworkSettings': {'Ports': {'8000/tcp': [binding]}}}
    pending = root / 'fake-container.tmp'
    def publish():
        pending.write_text(json.dumps(data))
        pending.replace(state)
    if 'CREATE_ON_TERM' in os.environ:
        def finish(*_):
            publish()
            sys.exit(0)
        signal.signal(signal.SIGTERM, finish)
    publish()
    time.sleep(30)
    sys.exit(0)
with (root / 'docker-calls').open('a') as calls:
    print(*sys.argv[1:], file=calls)
if sys.argv[1] == 'image':
    print("sha256:" + "e" * 64)
    sys.exit(0)
if sys.argv[1] == 'ps':
    print('c' * 64, f"inkling-2-mini-{os.environ['PORT']}-2147483647", '2147483647')
    sys.exit(0)
if sys.argv[1] == os.environ.get('HANG_DOCKER'):
    time.sleep(30)
if sys.argv[1] == os.environ.get('FAIL_DOCKER'):
    if os.environ.get('GONE_ON_FAILURE') == '1':
        state.unlink()
    sys.exit(f'fixture {sys.argv[1]} failed')
if sys.argv[1] == 'inspect' and state.exists():
    data = json.loads(state.read_text())
    if sys.argv[-1] in (data['Name'][1:], data['Id']):
        print('true' if '-f' in sys.argv else json.dumps([data]))
        sys.exit(0)
if sys.argv[1] in ('stop', 'rm') and state.exists():
    data = json.loads(state.read_text())
    if sys.argv[-1] == data['Id']:
        if sys.argv[1] == 'stop' and 'REPLACEMENT_RECORD' in os.environ:
            (root / f"server-{os.environ['PORT']}.pid").write_text(os.environ['REPLACEMENT_RECORD'])
        if sys.argv[1] == 'rm':
            state.unlink()
        else:
            data['State']['Running'] = False
            state.write_text(json.dumps(data))
        sys.exit(0)
print(f'Error: No such object: {sys.argv[-1]}', file=sys.stderr)
sys.exit(1)
''')
        if curl_ready:
            self.script("curl", '''#!/usr/bin/env python3
import os, sys
from pathlib import Path
if not Path('fake-container').exists():
    sys.exit(1)
url = sys.argv[-1]
with Path('probes').open('a') as probes:
    print(url, file=probes)
if url.endswith('/health'):
    print()
    print(os.environ.get('HEALTH_STATUS', '200'), end='')
    sys.exit(0)
if url.endswith('/v1/models'):
    if 'MODEL_GATE' in os.environ:
        Path(os.environ['PROBE_TAG']).touch()
        if not Path(os.environ['MODEL_GATE']).exists():
            sys.exit(1)
    print(os.environ.get('MODELS_REPLY', '{"data":[{"id":"fixture"}]}'))
    print('200', end='')
    sys.exit(0)
sys.exit(1)
''')
        self.addCleanup(self.cleanup_fake_server)

    def cleanup_fake_server(self):
        # The fake launcher records every spawned PID independently of lifecycle cleanup.
        for entry in self.root.glob("launched-*"):
            pid = int(entry.name.removeprefix("launched-"))
            try:
                with_pidfd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if os.fsencode(self.root / "docker") in cmdline:
                    signal.pidfd_send_signal(with_pidfd, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                pass
            finally:
                os.close(with_pidfd)

    def test_start_replaces_legacy_pid_without_touching_its_process(self):
        child = self.unrelated_process()
        self.pid_file.write_text(f"{child.pid}\n")
        self.fake_server()

        result = self.run_script("start.sh", STARTUP_POLLS="3")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ready on port", result.stdout)
        self.assertIsNone(child.poll())
        self.assertTrue((self.root / "fake-container").exists())
        self.assertNotEqual(self.pid_file.read_text().split()[0], str(child.pid))

    def fail_publication(self):
        self.script("fail-publish", '''#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
import lifecycle

replace = os.replace
failed = False
def fail_replace(source, target):
    global failed
    if Path(target).suffix != '.pid':
        return replace(source, target)
    if failed and 'RECOVER_PUBLICATION' in os.environ:
        return replace(source, target)
    deadline = time.monotonic() + 5
    while not Path('fake-container').exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    if not Path('fake-container').exists():
        raise RuntimeError('fixture never created its container')
    failed = True
    raise OSError('fixture publication failed')

lifecycle.os.replace = fail_replace
lifecycle.DOCKER_TIMEOUT = 0.3
sys.argv = [sys.argv[0], 'start', str(Path.cwd()), os.environ['PORT'], 'fixture']
sys.exit(lifecycle.main())
''')

    def test_start_rolls_back_detached_child_when_record_publication_fails(self):
        self.fake_server()
        self.fail_publication()
        failed = self.run_script("fail-publish")

        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertIn("fixture publication failed", failed.stderr)
        self.assertFalse(self.pid_file.exists())
        self.assertFalse((self.root / "fake-container").exists())
        entry, = self.root.glob("launched-*")
        try:
            fd = os.pidfd_open(int(entry.name.removeprefix("launched-")))
        except ProcessLookupError:
            pass
        else:
            self.addCleanup(os.close, fd)
            self.assertTrue(select.select([fd], [], [], 2)[0], "detached child survived failed publication")

    def test_start_retains_recovery_record_when_publication_and_rollback_fail(self):
        self.fake_server()
        self.fail_publication()
        failed = self.run_script("fail-publish", HANG_DOCKER="inspect", RECOVER_PUBLICATION="1")
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertIn("fixture publication failed", failed.stderr)
        self.assertIn("timed out", failed.stderr)
        state = self.root / "fake-container"
        labels = json.loads(state.read_text())["Config"]["Labels"]
        pid, token, _ = self.pid_file.read_text().split()
        self.assertEqual((pid, token), (labels["inkling.client-pid"], labels["inkling.lifecycle-id"]))

        stopped = self.run_script("stop.sh")
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertFalse(state.exists())
        self.assertFalse(self.pid_file.exists())

    def test_startup_timeout_cleans_up_its_own_launch(self):
        self.fake_server(curl_ready=False)

        result = self.run_script("start.sh", STARTUP_POLLS="2")

        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(list(self.root.glob("launched-*")), "timeout did not exercise a launched client")
        self.assertFalse(self.pid_file.exists())
        self.assertFalse((self.root / "fake-container").exists())
        self.assertIn(f"stop -t 1 {'a' * 64}", self.docker_calls.read_text())

    def test_start_rejects_wrong_or_malformed_model_listing(self):
        self.fake_server()
        for reply in ('{"data":[{"id":"fixture-other"}]}', '{"data":[null]}', 'not json'):
            with self.subTest(reply=reply):
                result = self.run_script("start.sh", STARTUP_POLLS="2", MODELS_REPLY=reply)
                self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
                self.assertIn("fixture", result.stderr)
                self.assertFalse(self.pid_file.exists())
                self.assertFalse((self.root / "fake-container").exists())

    def test_start_checks_health_and_model_at_the_requested_published_address(self):
        self.fake_server()
        probes = self.root / "probes"
        for address, host in (("192.0.2.10", "192.0.2.10"), ("0.0.0.0", "127.0.0.1"),
                              ("[::]", "[::1]"), ("[2001:db8::10]", "[2001:db8::10]")):
            with self.subTest(address=address):
                probes.unlink(missing_ok=True)
                started = self.run_script("start.sh", STARTUP_POLLS="3", BIND_ADDRESS=address,
                                          MODELS_REPLY='{"data":[{"id":"other"},{"id":"fixture"}]}')
                self.assertEqual(started.returncode, 0, started.stderr)
                self.assertEqual(set(probes.read_text().splitlines()),
                                 {f"http://{host}:{PORT}/health", f"http://{host}:{PORT}/v1/models"})
                stopped = self.run_script("stop.sh")
                self.assertEqual(stopped.returncode, 0, stopped.stderr)

    def test_start_rejects_a_container_published_on_another_port(self):
        self.fake_server()
        result = self.run_script("start.sh", STARTUP_POLLS="2", PUBLISHED_PORT="18332")
        self.assertEqual(result.returncode, 1, (result.stdout, result.stderr))
        self.assertFalse((self.root / "probes").exists())
        self.assertFalse(self.pid_file.exists())

    def test_two_starters_wait_for_the_same_model_without_relaunching(self):
        self.fake_server()
        first = self.starter(STARTUP_POLLS="8", MODEL_GATE="model-ready", PROBE_TAG="first-probe")
        self.wait_for_file("first-probe")
        record = self.pid_file.read_text()
        second = self.starter(STARTUP_POLLS="8", MODEL_GATE="model-ready", PROBE_TAG="second-probe")
        self.wait_for_file("second-probe")
        self.assertIsNone(first.poll())
        self.assertIsNone(second.poll())
        self.assertEqual(self.pid_file.read_text(), record)

        (self.root / "model-ready").touch()

        for starter in (first, second):
            output, error = starter.communicate(timeout=10)
            self.assertEqual(starter.returncode, 0, error)
            self.assertIn("ready on port", output)
        self.assertEqual(len(list(self.root.glob("launched-*"))), 1)

    def test_repeated_start_rejects_incompatible_request_without_touching_launch(self):
        self.fake_server()
        first = self.starter(STARTUP_POLLS="10", MODEL_GATE="model-ready", PROBE_TAG="first-probe")
        self.wait_for_file("first-probe")
        record = self.pid_file.read_text()
        for overrides in ({"SERVED_MODEL_ID": "different"}, {"BIND_ADDRESS": "0.0.0.0"},
                          {"HEALTH_STATUS": "302"}):
            with self.subTest(overrides=overrides):
                repeated = self.run_script("start.sh", **overrides)
                self.assertEqual(repeated.returncode, 1, (repeated.stdout, repeated.stderr))
                self.assertIsNone(first.poll())
                self.assertEqual(self.pid_file.read_text(), record)
                self.assertEqual(len(list(self.root.glob("launched-*"))), 1)
                self.assertNotIn("stop -t", self.docker_calls.read_text())
                self.assertNotIn("rm -f", self.docker_calls.read_text())

        (self.root / "model-ready").touch()
        _, error = first.communicate(timeout=10)
        self.assertEqual(first.returncode, 0, error)

    def test_running_profile_rejects_overrides_and_accepts_explicit_defaults(self):
        self.fake_server()
        first = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertEqual(first.returncode, 0, first.stderr)
        record = self.pid_file.read_text()
        for key, value in (("INKLING_RUNTIME", "v1"), ("INKLING_RUNTIME", "native"),
                           ("MAX_NUM_BATCHED_TOKENS", "2048"),
                           ("DSPARK_TOKENS", "0"), ("MAX_NUM_SEQS", "0"),
                           ("KV_CACHE_DTYPE", "auto"), ("MAX_MODEL_LEN", "4096"),
                           ("GPU_UTIL", ".8"), ("MODEL_DIR", "/another"), ("CACHE_VOLUME", "other")):
            with self.subTest(key=key):
                result = self.run_script("start.sh", **{key: value})
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("settings", result.stderr)
                self.assertEqual(self.pid_file.read_text(), record)
        same = self.run_script("start.sh", INKLING_RUNTIME="v3", DSPARK_TOKENS="7",
                               MAX_NUM_BATCHED_TOKENS="1024", MAX_NUM_SEQS="4", KV_CACHE_DTYPE="fp8")
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertEqual(self.pid_file.read_text(), record)
        self.assertNotIn("stop -t", self.docker_calls.read_text())

    def test_compatible_relative_and_absolute_directories_reuse_the_instance(self):
        self.fake_server()
        (self.root / "weights").mkdir()
        first = self.run_script("start.sh", STARTUP_POLLS="3", MODEL_DIR="weights")
        self.assertEqual(first.returncode, 0, first.stderr)
        record = self.pid_file.read_text()
        same = self.run_script("start.sh", MODEL_DIR=str(self.root / "weights"))
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertEqual(self.pid_file.read_text(), record)

    def test_repeated_start_validates_and_compares_canonical_bind_address(self):
        self.fake_server()
        first = self.run_script("start.sh", STARTUP_POLLS="3", BIND_ADDRESS="::1")
        self.assertEqual(first.returncode, 0, first.stderr)
        record = self.pid_file.read_text()
        same = self.run_script("start.sh", BIND_ADDRESS="[0:0:0:0:0:0:0:1]")
        self.assertEqual(same.returncode, 0, same.stderr)
        changed = self.run_script("start.sh", BIND_ADDRESS="127.0.0.1")
        self.assertIn("settings", changed.stderr)
        for invalid in ("[127.0.0.1]", "fe80::1%eth0"):
            result = self.run_script("start.sh", BIND_ADDRESS=invalid)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("BIND_ADDRESS", result.stderr)
        self.assertEqual(self.pid_file.read_text(), record)
        self.assertNotIn("stop -t", self.docker_calls.read_text())

    def test_stop_interrupts_both_starters_without_disturbing_replacement(self):
        self.fake_server()
        (self.root / "ready-curl").write_text((self.root / "curl").read_text())
        (self.root / "ready-curl").chmod(0o700)
        self.script("curl", '''#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
if tag := os.environ.get('BLOCK_PROBE'):
    if sys.argv[-1].endswith('/v1/models'):
        Path(tag).touch()
        deadline = time.monotonic() + 10
        while not Path('probe-release').exists() and time.monotonic() < deadline:
            time.sleep(0.01)
os.execv('./ready-curl', sys.argv)
''')
        old = self.starter(BLOCK_PROBE="probe-entered", STARTUP_POLLS="3")
        try:
            self.wait_for_file("probe-entered")
            previous = self.pid_file.read_text()
            duplicate = self.starter(BLOCK_PROBE="duplicate-probe", STARTUP_POLLS="3")
            self.wait_for_file("duplicate-probe")
            self.assertEqual(self.pid_file.read_text(), previous)
            self.assertEqual(len(list(self.root.glob("launched-*"))), 1)
            stopped = self.run_script("stop.sh", timeout=2)
            self.assertEqual(stopped.returncode, 0, stopped.stderr)
            started = self.run_script("start.sh", STARTUP_POLLS="3")
            self.assertIn("ready on port", started.stdout)
            replacement = self.pid_file.read_text()
            self.assertNotEqual(previous, replacement)
            fd = os.pidfd_open(int(replacement.split()[0]))
            self.addCleanup(os.close, fd)

            (self.root / "probe-release").touch()
            old.communicate(timeout=10)
            duplicate.communicate(timeout=10)

            self.assertEqual(old.returncode, 1)
            self.assertEqual(duplicate.returncode, 1)
            self.assertEqual(self.pid_file.read_text(), replacement)
            self.assertFalse(select.select([fd], [], [], 0)[0], "old waiter killed replacement")
            self.assertTrue((self.root / "fake-container").exists())
        finally:
            (self.root / "probe-release").touch()
            old.communicate(timeout=10)

    def test_stop_terminates_only_the_matched_client_and_container(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertIn("ready on port", started.stdout)
        pid = int(self.pid_file.read_text().split()[0])
        fd = os.pidfd_open(pid)
        self.addCleanup(os.close, fd)

        stopped = self.run_script("stop.sh")

        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertTrue(select.select([fd], [], [], 2)[0], "matched client is still alive")
        self.assertFalse((self.root / "fake-container").exists())
        self.assertFalse(self.pid_file.exists())
        self.assertIn(f"stop -t 1 {'a' * 64}", self.docker_calls.read_text())

    def test_gateway_stop_uses_labeled_foreground_id_and_ignores_absent_container(self):
        self.fake_server()
        pid = "2456"
        state = self.root / "fake-container"
        command = [sys.executable, self.root / "lifecycle.py", "stop-foreground", PORT, pid]
        labels = {"inkling.port": PORT, "inkling.client-pid": pid}
        container = {"Id": "c" * 64, "Name": f"/inkling-2-mini-{PORT}-{pid}",
                     "Config": {"Labels": labels}, "State": {"Running": True}}

        def stop():
            return subprocess.run(command, env=self.env, cwd=self.root, capture_output=True, timeout=5)

        self.assertEqual(stop().returncode, 0)
        for different in ({"inkling.port": "1"}, {"inkling.client-pid": "123"}, {"inkling.lifecycle-id": "d" * 32}):
            with self.subTest(different=different):
                state.write_text(json.dumps({**container, "Config": {"Labels": {**labels, **different}}}))
                self.assertNotEqual(stop().returncode, 0)
                self.assertNotIn("stop -t", self.docker_calls.read_text())

        state.write_text(json.dumps(container))
        self.assertEqual(stop().returncode, 0)
        self.assertEqual(stop().returncode, 0)
        self.assertFalse(json.loads(state.read_text())["State"]["Running"])
        calls = self.docker_calls.read_text().splitlines()
        self.assertEqual([line for line in calls if line.startswith("stop ")], [f"stop -t 30 {'c' * 64}"])

    def test_stop_leaves_a_same_name_container_with_a_different_launch_token(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertIn("ready on port", started.stdout)
        state = self.root / "fake-container"
        data = json.loads(state.read_text())
        token = self.pid_file.read_text().split()[1]
        data["Config"]["Labels"]["inkling.lifecycle-id"] = "0" * 32 if token != "0" * 32 else "1" * 32
        state.write_text(json.dumps(data))

        stopped = self.run_script("stop.sh")

        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertTrue(state.exists())
        self.assertNotIn("stop -t", self.docker_calls.read_text())
        self.assertNotIn("rm -f", self.docker_calls.read_text())
        self.assertFalse(self.pid_file.exists())

    def test_matching_container_survives_backward_clock_at_start_and_is_cleaned_on_stop(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3", FAKE_CREATED="2000-01-01T00:00:00.123456789Z")
        self.assertIn("ready on port", started.stdout, started.stderr)

        stopped = self.run_script("stop.sh")

        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertFalse((self.root / "fake-container").exists())
        self.assertFalse(self.pid_file.exists())

    def test_unreadable_process_identity_blocks_start_but_does_not_block_owned_container_cleanup(self):
        child = self.unrelated_process()
        self.fake_server()
        token = "d" * 32
        record = f"{child.pid} {token} 1\n"
        self.pid_file.write_text(record)
        state = self.root / "fake-container"
        state.write_text(json.dumps({
            "Id": "a" * 64, "Name": f"/inkling-2-mini-{PORT}-{child.pid}",
            "Created": "2000-01-01T00:00:00Z", "State": {"Running": True},
            "Config": {"Labels": {"inkling.port": PORT, "inkling.client-pid": str(child.pid),
                                  "inkling.lifecycle-id": token}},
        }))
        self.script("unreadable-environ", '''#!/usr/bin/env python3
import os, sys
from pathlib import Path
import lifecycle

read_bytes = Path.read_bytes
def deny_environ(path):
    if str(path) == f"/proc/{os.environ['UNREADABLE_PID']}/environ":
        raise PermissionError('fixture environ unreadable')
    return read_bytes(path)

Path.read_bytes = deny_environ
sys.argv = [sys.argv[0], os.environ['ACTION'], str(Path.cwd()), os.environ['PORT'], 'fixture']
sys.exit(lifecycle.main())
''')

        started = self.run_script("unreadable-environ", ACTION="start", UNREADABLE_PID=str(child.pid))
        self.assertEqual(started.returncode, 1, started.stderr)
        self.assertIn("fixture environ unreadable", started.stderr)
        self.assertEqual(self.pid_file.read_text(), record)
        self.assertTrue(state.exists())
        self.assertFalse(self.docker_calls.exists())

        stopped = self.run_script("unreadable-environ", ACTION="stop", UNREADABLE_PID=str(child.pid))
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertIsNone(child.poll())
        self.assertFalse(state.exists())
        self.assertFalse(self.pid_file.exists())

    def test_real_serve_labels_managed_launch_without_sweeping_unowned_containers(self):
        self.fake_server()
        shutil.copy2(PROJECT / "serve.sh", self.root)
        model = self.root / "model"
        model.mkdir()
        self.env.update(MODEL_DIR=str(model), INKLING_RUNTIME="native", IMAGE="")
        (model / ".installed-revision").write_text("ed40e7da625f594fc9c4990f5f66be24873c22d7")
        for name in ("config.json", "model.safetensors.index.json"):
            (model / name).write_text("{}")
        self.script("stat", '''#!/bin/sh
case "$3" in
  */mtp.safetensors) printf '635801416\n' ;;
  */model-00001-of-00001.safetensors) printf '19526019168\n' ;;
esac
''')
        self.script("nvidia-smi", "#!/bin/sh\nprintf '32768\\n'\n")

        result = self.run_script("start.sh", STARTUP_POLLS="3")

        self.assertIn("ready on port", result.stdout, result.stderr)
        labels = json.loads((self.root / "fake-container").read_text())["Config"]["Labels"]
        self.assertEqual(labels.get("inkling.lifecycle-id"), self.pid_file.read_text().split()[1])
        self.assertNotIn(f"rm -f {'c' * 64}", self.docker_calls.read_text())

    def test_stop_reclaims_the_matching_container_after_its_client_exits(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertIn("ready on port", started.stdout)
        pid = int(self.pid_file.read_text().split()[0])
        with_pidfd = os.pidfd_open(pid)
        self.addCleanup(os.close, with_pidfd)
        signal.pidfd_send_signal(with_pidfd, signal.SIGKILL)
        self.assertTrue(select.select([with_pidfd], [], [], 2)[0])

        stopped = self.run_script("stop.sh")

        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertFalse((self.root / "fake-container").exists())
        self.assertFalse(self.pid_file.exists())

    def test_start_reclaims_the_prior_orphan_before_publishing_a_new_launch(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertIn("ready on port", started.stdout)
        previous = self.pid_file.read_text()
        with_pidfd = os.pidfd_open(int(previous.split()[0]))
        self.addCleanup(os.close, with_pidfd)
        signal.pidfd_send_signal(with_pidfd, signal.SIGKILL)
        self.assertTrue(select.select([with_pidfd], [], [], 2)[0])

        failed = self.run_script("start.sh", FAIL_DOCKER="inspect")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("fixture inspect failed", failed.stderr)
        self.assertEqual(self.pid_file.read_text(), previous)

        restarted = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertIn("ready on port", restarted.stdout, restarted.stderr)
        self.assertNotEqual(self.pid_file.read_text(), previous)

    def test_stop_rechecks_for_container_created_as_client_exits(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3", CREATE_ON_TERM="1")
        self.assertIn("ready on port", started.stdout)
        state = self.root / "fake-container"
        state.unlink()

        stopped = self.run_script("stop.sh")

        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertFalse(state.exists())
        self.assertFalse(self.pid_file.exists())
        self.assertIn(f"rm -f {'a' * 64}", self.docker_calls.read_text())

    def test_stop_propagates_docker_errors_and_keeps_record_for_retry(self):
        for action in ("inspect", "stop", "rm"):
            with self.subTest(action=action):
                self.fake_server()
                started = self.run_script("start.sh", STARTUP_POLLS="3")
                self.assertIn("ready on port", started.stdout)
                record = self.pid_file.read_text()

                failed = self.run_script("stop.sh", FAIL_DOCKER=action)

                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(f"fixture {action} failed", failed.stderr)
                self.assertEqual(self.pid_file.read_text(), record)
                self.assertTrue((self.root / "fake-container").exists())
                retry = self.run_script("stop.sh")
                self.assertEqual(retry.returncode, 0, retry.stderr)
                self.assertFalse(self.pid_file.exists())

    def test_hung_docker_calls_time_out_and_keep_record_for_retry(self):
        self.fake_server()
        self.script("short-stop", '''#!/usr/bin/env python3
import os, sys
from pathlib import Path
import lifecycle

lifecycle.DOCKER_TIMEOUT = 0.3
sys.argv = [sys.argv[0], 'stop', str(Path.cwd()), os.environ['PORT']]
sys.exit(lifecycle.main())
''')
        started = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertEqual(started.returncode, 0, started.stderr)
        record = self.pid_file.read_text()
        for action in ("inspect", "stop", "rm"):
            with self.subTest(action=action):
                failed = self.run_script("short-stop", HANG_DOCKER=action, STOP_TIMEOUT="0")
                self.assertEqual(failed.returncode, 1, failed.stderr)
                self.assertIn(f"docker {action}", failed.stderr)
                self.assertIn("timed out", failed.stderr)
                self.assertEqual(self.pid_file.read_text(), record)
                self.assertTrue((self.root / "fake-container").exists())

        retry = self.run_script("stop.sh")
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertFalse(self.pid_file.exists())
        repeated = self.run_script("stop.sh")
        self.assertEqual(repeated.returncode, 0, repeated.stderr)

    def test_restart_preserves_previous_startup_log(self):
        self.fake_server()
        log = self.root / f"server-{PORT}.log"
        log.write_text("previous startup diagnostic\n")

        result = self.run_script("start.sh", STARTUP_POLLS="3")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(log.with_suffix(".log.previous").read_text(), "previous startup diagnostic\n")
        self.assertEqual(log.read_text(), "")

    def test_stop_tolerates_failed_mutation_only_when_exact_id_is_gone(self):
        for action in ("stop", "rm"):
            with self.subTest(action=action):
                self.fake_server()
                started = self.run_script("start.sh", STARTUP_POLLS="3")
                self.assertIn("ready on port", started.stdout)

                stopped = self.run_script("stop.sh", FAIL_DOCKER=action, GONE_ON_FAILURE="1")

                self.assertEqual(stopped.returncode, 0, stopped.stderr)
                self.assertFalse(self.pid_file.exists())
                self.assertIn(f"inspect --type container {'a' * 64}", self.docker_calls.read_text())

    def test_stop_leaves_same_name_container_with_wrong_or_missing_token(self):
        for token in ("b" * 32, None):
            with self.subTest(token=token):
                self.fake_server()
                started = self.run_script("start.sh", STARTUP_POLLS="3")
                self.assertIn("ready on port", started.stdout)
                state = self.root / "fake-container"
                data = json.loads(state.read_text())
                labels = data["Config"]["Labels"]
                if token is None:
                    labels.pop("inkling.lifecycle-id")
                else:
                    labels["inkling.lifecycle-id"] = token
                state.write_text(json.dumps(data))

                stopped = self.run_script("stop.sh")

                self.assertEqual(stopped.returncode, 0, stopped.stderr)
                self.assertTrue(state.exists())
                self.assertFalse(self.pid_file.exists())
                state.unlink()

    def test_stop_preserves_a_rewritten_record_even_with_same_pid(self):
        self.fake_server()
        started = self.run_script("start.sh", STARTUP_POLLS="3")
        self.assertIn("ready on port", started.stdout)
        pid, token, launched = self.pid_file.read_text().split()
        replacement = f"{pid} {token[::-1]} {launched}\n"

        stopped = self.run_script("stop.sh", REPLACEMENT_RECORD=replacement)

        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertEqual(self.pid_file.read_text(), replacement)

    def test_exited_launch_reports_its_log_and_clears_the_record(self):
        self.script("serve.sh", "#!/bin/sh\nprintf 'fixture startup diagnostic\\n' >&2\nexit 77\n")

        result = self.run_script("start.sh", STARTUP_POLLS="3")

        self.assertEqual(result.returncode, 1)
        self.assertIn("fixture startup diagnostic", result.stderr)
        self.assertFalse(self.pid_file.exists())

    def test_invalid_port_never_spawns_a_client_or_creates_state(self):
        self.fake_server()

        result = self.run_script("start.sh", PORT="not-a-port")

        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(list(self.root.glob("launched-*")))
        self.assertFalse(list(self.root.glob("server-*")))

    def test_stop_does_not_signal_pid_with_mismatched_launch_token(self):
        child = self.unrelated_process()
        self.pid_file.write_text(f"{child.pid} {'b' * 32} {time.time_ns() // 1000}\n")

        result = self.run_script("stop.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(child.poll())
        self.assertFalse(self.pid_file.exists())
        if self.docker_calls.exists():
            self.assertNotIn("stop -t", self.docker_calls.read_text())
            self.assertNotIn("rm -f", self.docker_calls.read_text())

    def test_stop_discards_legacy_pid_without_touching_process_or_docker(self):
        child = self.unrelated_process()
        self.pid_file.write_text(f"{child.pid}\n")

        result = self.run_script("stop.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(child.poll(), "legacy PID caused stop to signal an unrelated process")
        self.assertFalse(self.pid_file.exists())
        self.assertFalse(self.docker_calls.exists())


if __name__ == "__main__":
    unittest.main()
