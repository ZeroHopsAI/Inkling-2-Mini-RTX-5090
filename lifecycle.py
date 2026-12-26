#!/usr/bin/env python3
"""Linux background launcher; the foreground serve.sh remains directly runnable."""

from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
import fcntl
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
import uuid


INSTANCE_ENV = "INKLING_LIFECYCLE_ID"
DOCKER_TIMEOUT = 10


@dataclass(frozen=True)
class Instance:
    pid: int
    token: str
    launched_us: int  # Retained for record compatibility, not used to verify ownership.

    @classmethod
    def parse(cls, raw):
        match = re.fullmatch(r"([1-9][0-9]{0,9}) ([0-9a-f]{32}) ([0-9]{1,20})\n", raw)
        if match and int(match[1]) <= 2**31 - 1:
            return cls(int(match[1]), match[2], int(match[3]))
        return None

    def encode(self):
        return f"{self.pid} {self.token} {self.launched_us}\n"


def exited(pidfd, timeout_ms=0):
    poller = select.poll()
    poller.register(pidfd, select.POLLIN)
    return bool(poller.poll(timeout_ms))


@contextmanager
def verified_pidfd(instance, *, allow_unreadable=False, settings=None):
    """Pin the kernel process reference *before* validating its identity."""
    if instance is None:
        yield None
        return
    try:
        fd = os.pidfd_open(instance.pid)
    except ProcessLookupError:
        yield None
        return
    try:
        if exited(fd):
            yield None
            return
        try:
            env = Path(f"/proc/{instance.pid}/environ").read_bytes().split(b"\0")
            matches = (f"{INSTANCE_ENV}={instance.token}".encode() in env
                       and os.getsid(instance.pid) == instance.pid and not exited(fd))
            if matches and settings and f"INKLING_LAUNCH_SETTINGS={settings}".encode() not in env:
                raise RuntimeError("The running instance has different or unknown settings. "
                                   "Stop it before changing the launch configuration.")
        except (FileNotFoundError, ProcessLookupError):
            matches = False
        except PermissionError:
            if not allow_unreadable and not exited(fd):
                raise
            matches = False
        yield fd if matches else None
    finally:
        os.close(fd)


class Lifecycle:
    def __init__(self, directory, port):
        self.directory = directory
        self.port = port
        self.log = directory / f"server-{port}.log"
        self.record = directory / f"server-{port}.pid"
        self.lockfile = directory / f"server-{port}-lock.pid"

    @contextmanager
    def locked(self):
        # Never unlink the lock: blocked clients may already hold its inode open.
        with self.lockfile.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def read_record(self):
        try:
            return self.record.read_text(encoding="ascii", errors="replace")
        except FileNotFoundError:
            return ""

    def current(self):
        return Instance.parse(self.read_record())

    def publish(self, instance):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as pending:
            try:
                pending.write(instance.encode())
                pending.flush()
                os.replace(pending.name, self.record)
            finally:
                Path(pending.name).unlink(missing_ok=True)

    @staticmethod
    def docker(*args, grace=0):
        try:
            return subprocess.run(["docker", *args], capture_output=True, text=True,
                                  timeout=DOCKER_TIMEOUT + grace)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"docker {args[0]} {args[-1]} timed out") from error

    @staticmethod
    def inspect(target):
        result = Lifecycle.docker("inspect", "--type", "container", target)
        if result.returncode:
            if result.returncode == 1 and result.stderr.strip() in (
                f"Error: No such object: {target}",
                f"Error: No such container: {target}",
                f"Error response from daemon: No such container: {target}",
            ):
                return None
            raise RuntimeError(f"docker inspect {target} failed: {result.stderr.strip() or result.returncode}")
        try:
            data, = json.loads(result.stdout)
            if not re.fullmatch(r"[0-9a-f]{64}", data["Id"]) or not isinstance(data["Name"], str):
                raise ValueError("invalid container identity")
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid docker inspect response for {target}: {error}") from error
        return data

    def container(self, pid, token):
        name = f"inkling-2-mini-{self.port}-{pid}"
        data = self.inspect(name)
        if data is None:
            return None
        try:
            labels = data["Config"]["Labels"] or {}
            if (data["Name"] != f"/{name}" or labels.get("inkling.port") != self.port
                    or labels.get("inkling.client-pid") != str(pid)
                    or labels.get("inkling.lifecycle-id") != token):
                if token is None:
                    raise RuntimeError(f"Refusing to stop unrelated container {name}")
                return None
            if not isinstance(data["State"]["Running"], bool):
                raise ValueError("invalid running state")
            return data
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise RuntimeError(f"Invalid docker inspect response for {name}: {error}") from error

    def cleanup(self, instance, fd):
        timeout = os.environ.get("STOP_TIMEOUT", "30")
        container = self.container(instance.pid, instance.token)
        if container is not None and container["State"]["Running"]:
            self.docker_mutate("stop", "-t", timeout, container["Id"])
        if fd is not None:
            if not exited(fd):
                with suppress(ProcessLookupError):
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                if not exited(fd, 10000):
                    with suppress(ProcessLookupError):
                        signal.pidfd_send_signal(fd, signal.SIGKILL)
                    if not exited(fd, 2000):
                        raise RuntimeError(f"Client {instance.pid} did not exit")
            # The daemon may create a container while the verified client is exiting.
            late = self.container(instance.pid, instance.token)
            if late is not None and (container is None or late["Id"] != container["Id"]):
                if late["State"]["Running"]:
                    self.docker_mutate("stop", "-t", timeout, late["Id"])
                self.docker_mutate("rm", "-f", late["Id"])
        if container is not None:
            self.docker_mutate("rm", "-f", container["Id"])

    def stop_foreground(self, pid):
        if not re.fullmatch(r"[1-9][0-9]{0,9}", pid) or int(pid) > 2**31 - 1:
            raise ValueError(f"Invalid client PID: {pid}")
        container = self.container(pid, None)
        if container is not None and container["State"]["Running"]:
            self.docker_mutate("stop", "-t", "30", container["Id"])
        return 0

    def stop(self, expected=None):
        with self.locked():
            record = self.read_record()
            instance = Instance.parse(record)
            if expected is not None and instance != expected:
                return 0
            if instance is not None:
                # An unverifiable client is never signalled; Docker ownership is independent.
                with verified_pidfd(instance, allow_unreadable=True) as fd:
                    self.cleanup(instance, fd)
            if self.read_record() == record:
                self.record.unlink(missing_ok=True)
        return 0

    @staticmethod
    def docker_mutate(*args):
        grace = max(0, int(args[2])) if args[0] == "stop" else 0
        result = Lifecycle.docker(*args, grace=grace)
        if result.returncode:
            message = f"docker {args[0]} {args[-1]} failed: {result.stderr.strip() or result.returncode}"
            # --rm can win the race with either stop or rm. Confirm by immutable ID.
            try:
                if Lifecycle.inspect(args[-1]) is None:
                    return
            except RuntimeError as error:
                raise RuntimeError(f"{message}; {error}") from error
            raise RuntimeError(message)

    def launch(self, previous_record):
        token = uuid.uuid4().hex
        launched_us = time.time_ns() // 1000
        with suppress(FileNotFoundError):
            self.log.replace(self.log.with_suffix(".log.previous"))
        with self.log.open("w") as log:
            process = subprocess.Popen([self.directory / "serve.sh"], stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                       env={**os.environ, INSTANCE_ENV: token})
        instance = Instance(process.pid, token, launched_us)
        try:
            self.publish(instance)
        except (Exception, KeyboardInterrupt) as publish_error:
            try:
                # The record may not exist. Reap the child we own before checking Docker.
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
                self.cleanup(instance, None)
                if self.current() == instance:
                    self.record.unlink(missing_ok=True)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired, KeyboardInterrupt) as cleanup_error:
                message = f"{publish_error}; rollback for client {instance.pid} failed: {cleanup_error}"
                try:
                    if self.read_record() == previous_record:
                        self.publish(instance)
                except (OSError, KeyboardInterrupt) as recovery_error:
                    message += f"; could not write recovery record: {recovery_error}"
                raise RuntimeError(message) from cleanup_error
            raise
        return instance, process

    def running_on(self, instance, bind):
        container = self.container(instance.pid, instance.token)
        if container is None or not container["State"]["Running"]:
            return None
        try:
            bindings = container["NetworkSettings"]["Ports"]["8000/tcp"] or ()
            for binding in bindings:
                if binding["HostIp"] == str(bind) and binding["HostPort"] == self.port:
                    return container["Id"]
        except (KeyError, TypeError):
            pass
        return None

    @staticmethod
    def probe(url):
        try:
            result = subprocess.run(["curl", "-q", "-sf", "--noproxy", "*", "--max-time", "2",
                                     "--write-out", "\n%{http_code}", url],
                                    stdout=subprocess.PIPE, timeout=3)
        except subprocess.TimeoutExpired:
            return None
        body, _, status = result.stdout.rpartition(b"\n")
        if result.returncode == 0 and re.fullmatch(rb"2[0-9]{2}", status):
            return body
        return None

    def model_ready(self, url, model):
        if self.probe(f"{url}/health") is None:
            return False
        listing = self.probe(f"{url}/v1/models")
        if listing is None:
            return False
        try:
            models = json.loads(listing)["data"]
        except (ValueError, KeyError, TypeError):
            return False
        return isinstance(models, list) and any(
            isinstance(entry, dict) and entry.get("id") == model for entry in models
        )

    def wait_for_ready(self, instance, model, bind, polls, *, process=None, fd=None):
        host = bind
        if bind.is_unspecified:
            host = ip_address("127.0.0.1" if bind.version == 4 else "::1")
        authority = f"[{host}]" if host.version == 6 else str(host)
        url = f"http://{authority}:{self.port}"

        def client_exited():
            return process.poll() is not None if process is not None else exited(fd)

        for poll in range(polls):
            if self.current() != instance:
                failure = "Startup interrupted"
                break
            if client_exited():
                failure = "Server exited before becoming ready"
                with self.locked():
                    if self.current() == instance:
                        subprocess.run(["tail", "-n", "80", self.log], stdout=sys.stderr)
                break
            container_id = self.running_on(instance, bind)
            if (container_id is not None and self.model_ready(url, model)
                    and self.running_on(instance, bind) == container_id):
                with self.locked():
                    if self.current() == instance and not client_exited():
                        print(f"[inkling] {model} ready on port {self.port} (pid {instance.pid}); log: {self.log}")
                        return 0
                failure = "Startup interrupted"
                break
            if poll + 1 < polls:
                time.sleep(1)
        else:
            failure = f"Startup timed out waiting for {model!r} at {url} (bind address {bind})"
        print(f"[inkling] {failure}; inspect {self.log}", file=sys.stderr)
        return 1

    def start(self, model):
        polls = int(os.environ.get("STARTUP_POLLS", "900"))
        if polls < 1:
            raise ValueError("STARTUP_POLLS must be positive")
        address = os.environ.get("BIND_ADDRESS") or "127.0.0.1"
        bind = ip_address(address[1:-1] if address.startswith("[") and address.endswith("]") else address)
        instance = process = None
        status = 1
        try:
            with ExitStack() as stack:
                with self.locked():
                    record = self.read_record()
                    instance = Instance.parse(record)
                    fd = stack.enter_context(verified_pidfd(instance, settings=os.getenv("INKLING_LAUNCH_SETTINGS")))
                    if fd is None:
                        if instance is not None:
                            self.cleanup(instance, None)
                        instance, process = self.launch(record)
                if fd is not None:
                    return self.wait_for_ready(instance, model, bind, polls, fd=fd)

            status = self.wait_for_ready(instance, model, bind, polls, process=process)
            return status
        finally:
            if process is not None and instance is not None and status != 0:
                self.stop(expected=instance)
                process.poll()


def main():
    try:
        action, *args = sys.argv[1:]
        if action == "stop-foreground":
            directory = Path(__file__).parent
            port, *args = args
        elif action in ("start", "stop"):
            directory, port, *args = args
        else:
            raise ValueError(f"Unknown action: {action}")
        if not re.fullmatch(r"[1-9][0-9]{0,4}", port) or int(port) > 65535:
            raise ValueError(f"Invalid port: {port}")
        lifecycle = Lifecycle(Path(directory), port)
        if action == "stop-foreground":
            pid, = args
            return lifecycle.stop_foreground(pid)
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise RuntimeError("The background launcher requires Linux pidfd support and Python 3.9+")
        return lifecycle.start(*args) if action == "start" else lifecycle.stop()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"[inkling] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
