import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fetch_model", ROOT / "scripts/fetch_model.py")
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)

FILES = {
    "config.json": b'{"a": 1}',
    "tiktoken/tokenizer.model": b"tokenizer",
    "model.safetensors": b"weights",
    "mtp.safetensors": b"draft",
}
MANIFEST = {
    name: (len(data), hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
           if name == "config.json" else hashlib.sha256(data).hexdigest())
    for name, data in FILES.items()
}


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name)
        self.marker = self.target / ".installed-revision"
        manifest_patch = patch.object(fetch, "MANIFEST", MANIFEST)
        manifest_patch.start()
        self.addCleanup(manifest_patch.stop)

    def write(self, name, data):
        path = self.target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_complete_checkpoint_is_verified_without_hub_or_cache(self):
        for name, data in FILES.items():
            self.write(name, data)
        with patch.object(fetch, "download_client", side_effect=AssertionError("unexpected Hub access")):
            fetch.main(*fetch.PIN, self.target)
        self.assertEqual(self.marker.read_text(), fetch.PIN[1] + "\n")

    def test_same_size_corruption_and_missing_nested_tokenizer_fail_verification(self):
        self.write("config.json", b'{"a": 2}')
        self.write("model.safetensors", b"WEIGHTS")
        self.write("mtp.safetensors", FILES["mtp.safetensors"])
        self.assertEqual(fetch.verification_errors(self.target, MANIFEST), {
            "config.json": "Checksum mismatch",
            "tiktoken/tokenizer.model": "Missing file or incorrect size",
            "model.safetensors": "Checksum mismatch",
        })

    def test_stages_only_bad_files_and_preserves_good_weights(self):
        self.write("config.json", b'{"a": 2}')
        self.write("model.safetensors", FILES["model.safetensors"])
        self.write("mtp.safetensors", FILES["mtp.safetensors"])
        self.marker.write_text(fetch.PIN[1])
        original_weights = (self.target / "model.safetensors").stat()

        def download(repo, *, revision, local_dir, allow_patterns, **kwargs):
            self.assertFalse(self.marker.exists())
            self.assertEqual((repo, revision), fetch.PIN)
            self.assertEqual(Path(local_dir).parent, self.target)
            for name in allow_patterns:
                path = Path(local_dir) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(FILES[name])

        hub = Mock()
        hub.snapshot_download.side_effect = download
        with patch.object(fetch, "download_client", return_value=hub):
            fetch.main(*fetch.PIN, self.target)
        self.assertEqual(hub.snapshot_download.call_count, 1)
        self.assertCountEqual(hub.snapshot_download.call_args.kwargs["allow_patterns"],
                              ["tiktoken/tokenizer.model", "config.json"])
        self.assertFalse(fetch.verification_errors(self.target, MANIFEST))
        self.assertEqual((self.target / "model.safetensors").stat().st_mtime_ns, original_weights.st_mtime_ns)
        self.assertEqual(self.marker.read_text(), fetch.PIN[1] + "\n")

    def test_corrupt_download_leaves_previous_files_and_no_staging_debris(self):
        self.write("config.json", b"existing file")
        for name in ("model.safetensors", "mtp.safetensors"):
            self.write(name, FILES[name])

        def partial(repo, *, local_dir, **kwargs):
            (Path(local_dir) / "config.json").write_bytes(FILES["config.json"])
            # The tokenizer is missing from this supposedly completed download.

        hub = Mock()
        hub.snapshot_download.side_effect = partial
        with patch.object(fetch, "download_client", return_value=hub), self.assertRaisesRegex(SystemExit, "tokenizer"):
            fetch.main(*fetch.PIN, self.target)
        self.assertEqual((self.target / "config.json").read_bytes(), b"existing file")
        self.assertCountEqual((path.name for path in self.target.iterdir()),
                              ["config.json", "model.safetensors", "mtp.safetensors"])

    def test_interrupted_pinned_repair_leaves_marker_invalidated(self):
        self.marker.write_text(fetch.PIN[1])
        hub = Mock()
        hub.snapshot_download.side_effect = OSError("download interrupted")
        with patch.object(fetch, "download_client", return_value=hub), self.assertRaisesRegex(OSError, "interrupted"):
            fetch.main(*fetch.PIN, self.target)
        self.assertFalse(self.marker.exists())

    def test_interrupt_during_read_only_verification_preserves_valid_marker(self):
        for name, data in FILES.items():
            self.write(name, data)
        self.marker.write_text(fetch.PIN[1] + "\n")
        with patch.object(fetch, "matches_digest", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            fetch.main(*fetch.PIN, self.target)
        self.assertEqual(self.marker.read_text(), fetch.PIN[1] + "\n")

    def test_failed_marker_replace_cleans_temporary_file(self):
        with patch.object(Path, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                fetch.publish_marker(self.target, fetch.PIN[1])
        self.assertEqual(list(self.target.iterdir()), [])

    def test_preflight_budgets_full_replacement_before_hashing(self):
        self.write("config.json", FILES["config.json"])
        self.write("model.safetensors", b"x")
        needed = sum(size for name, (size, _) in MANIFEST.items() if name != "config.json")
        with patch.object(fetch.shutil, "disk_usage", return_value=Mock(free=needed - 1)), \
                patch.object(fetch, "matches_digest", side_effect=AssertionError("unexpected hashing")):
            with self.assertRaisesRegex(SystemExit, f"need {needed} bytes"):
                fetch.preflight(self.target, MANIFEST, None)

    def test_preflight_accounts_for_shared_docker_filesystem(self):
        needed = sum(size for size, _ in MANIFEST.values())
        with patch.object(fetch.shutil, "disk_usage", return_value=Mock(free=needed)):
            with self.assertRaisesRegex(SystemExit, "No space available for Docker"):
                fetch.preflight(self.target, MANIFEST, self.target)

    def test_missing_image_needs_room_beyond_checkpoint(self):
        needed = sum(size for size, _ in MANIFEST.values())
        with patch.object(fetch.shutil, "disk_usage", return_value=Mock(free=needed + 1)):
            with self.assertRaisesRegex(SystemExit, "Docker"):
                fetch.preflight(self.target, MANIFEST, self.target)

    def test_same_size_bad_file_space_is_checked_before_download(self):
        for name, data in FILES.items():
            self.write(name, data)
        self.write("model.safetensors", b"WEIGHTS")
        with patch.object(fetch.shutil, "disk_usage", return_value=Mock(free=0)), \
                patch.object(fetch, "download_client", side_effect=AssertionError("unexpected Hub access")):
            with self.assertRaisesRegex(SystemExit, "Insufficient checkpoint space"):
                fetch.main(*fetch.PIN, self.target)


class InstallerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.env = {
            "HOME": str(self.root),
            "MODEL_DIR": str(self.root),
            "PATH": str(self.root) + ":" + os.environ["PATH"],
            "DOCKER_LOG": str(self.root / "docker.log"),
        }

    def executable(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o700)

    def test_preflight_failure_stops_before_pull(self):
        self.executable("docker", 'echo "$1" >> "$DOCKER_LOG"')
        self.executable("python3", 'case "$3" in --preflight) exit 1 ;; esac; exit 99')
        result = subprocess.run([ROOT / "install.sh"], env=self.env, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertEqual((self.root / "docker.log").read_text(), "info\n")

    def test_verify_mode_reports_missing_files_without_docker(self):
        self.executable("docker", 'echo "$1" >> "$DOCKER_LOG"; exit 1')
        result = subprocess.run([ROOT / "install.sh", "--verify"], env=self.env,
                                capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("config.json", result.stderr)
        self.assertIn("tiktoken/tokenizer.model", result.stderr)
        self.assertIn("mtp.safetensors", result.stderr)
        self.assertFalse((self.root / "docker.log").exists())

    def test_installers_for_same_directory_serialize_through_volume_creation(self):
        self.executable("docker", '''
echo "$INSTALLER $1" >> "$DOCKER_LOG"
if [ "$INSTALLER $1" = "first pull" ]; then
    read -r release < "$HOME/release"
fi
''')
        flock = shutil.which("flock")
        self.executable("flock", f'''
touch "$HOME/$INSTALLER.locking"
exec "{flock}" "$@"
''')
        os.mkfifo(self.root / "release")
        self.executable("python3", "exit 0")
        first = subprocess.Popen([ROOT / "install.sh"], env={**self.env, "INSTALLER": "first"},
                                 stdout=subprocess.DEVNULL, start_new_session=True)
        try:
            self.wait_for(lambda: "first pull\n" in (self.root / "docker.log").read_text())
            second = subprocess.Popen([ROOT / "install.sh"], env={**self.env, "INSTALLER": "second"},
                                      stdout=subprocess.DEVNULL, start_new_session=True)
            try:
                self.wait_for((self.root / "second.locking").exists)
                self.assertEqual((self.root / "docker.log").read_text(), "first info\nfirst pull\n")
                with (self.root / "release").open("w") as pipe:
                    pipe.write("continue\n")
                self.assertEqual(first.wait(timeout=5), 0)
                self.assertEqual(second.wait(timeout=5), 0)
            finally:
                self.stop_process(second)
        finally:
            self.stop_process(first)
        commands = ["info", "pull", "run", "build", "volume"]
        self.assertEqual((self.root / "docker.log").read_text().splitlines(),
                         [f"{name} {command}" for name in ("first", "second") for command in commands])

    def wait_for(self, condition):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                if condition():
                    return
            except FileNotFoundError:
                pass
            time.sleep(0.01)
        self.fail("Installer did not reach expected step")

    @staticmethod
    def stop_process(process):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
