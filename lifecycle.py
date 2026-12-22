#!/usr/bin/env python3
"""Linux background launcher; the foreground serve.sh remains directly runnable."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import fcntl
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
def verified_pidfd(instance, *, allow_unreadable=False):
    """Pin the kernel process reference *before* validating its identity."""
    fd = None
    if instance is not None:
        try:
            fd = os.pidfd_open(instance.pid)
        except ProcessLookupError:
            pass
    if fd is None:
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
    def inspect(target):
        result = subprocess.run(["docker", "inspect", "--type", "container", target],
                                capture_output=True, text=True)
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

    def container(self, instance):
        name = f"inkling-2-mini-{self.port}-{instance.pid}"
        data = self.inspect(name)
        if data is None or data["Name"] != f"/{name}":
            return None
        try:
            labels = data["Config"]["Labels"]
            if labels is None:
                return None
            if (labels.get("inkling.port") != self.port
                    or labels.get("inkling.client-pid") != str(instance.pid)
                    or labels.get("inkling.lifecycle-id") != instance.token):
                return None
            if not isinstance(data["State"]["Running"], bool):
                raise ValueError("invalid running state")
            return data
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise RuntimeError(f"Invalid docker inspect response for {name}: {error}") from error

    def cleanup(self, instance, fd):
        timeout = os.environ.get("STOP_TIMEOUT", "30")
        container = self.container(instance)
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
            late = self.container(instance)
            if late is not None and (container is None or late["Id"] != container["Id"]):
                if late["State"]["Running"]:
                    self.docker_mutate("stop", "-t", timeout, late["Id"])
                self.docker_mutate("rm", "-f", late["Id"])
        if container is not None:
            self.docker_mutate("rm", "-f", container["Id"])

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
        result = subprocess.run(["docker", *args], capture_output=True, text=True)
        if result.returncode:
            message = f"docker {args[0]} {args[-1]} failed: {result.stderr.strip() or result.returncode}"
            # --rm can win the race with either stop or rm. Confirm by immutable ID.
            try:
                if Lifecycle.inspect(args[-1]) is None:
                    return
            except RuntimeError as error:
                raise RuntimeError(f"{message}; {error}") from error
            raise RuntimeError(message)

    def start(self, model):
        polls = int(os.environ.get("STARTUP_POLLS", "900"))
        with self.locked():
            previous = self.current()
            with verified_pidfd(previous) as fd:
                if fd is not None:
                    print(f"[inkling] Already running or starting on port {self.port}")
                    return 0
            if previous is not None:
                self.cleanup(previous, None)
            token = uuid.uuid4().hex
            launched_us = time.time_ns() // 1000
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
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as cleanup_error:
                    raise RuntimeError(f"{publish_error}; rollback for client {instance.pid} failed: "
                                       f"{cleanup_error}") from cleanup_error
                raise

        ready = False
        try:
            for _ in range(polls):
                if process.poll() is not None:
                    failure = "Server exited before becoming ready"
                    with self.locked():
                        if self.current() == instance:
                            subprocess.run(["tail", "-n", "80", self.log], stdout=sys.stderr)
                    break
                container = self.container(instance)
                if container and container["State"]["Running"] and all(
                    subprocess.run(["curl", "-sf", "--max-time", "2", f"http://127.0.0.1:{self.port}{path}"],
                                   stdout=subprocess.DEVNULL).returncode == 0
                    for path in ("/health", "/v1/models")
                ):
                    with self.locked():
                        if self.current() == instance and process.poll() is None:
                            ready = True
                            print(f"[inkling] {model} ready on port {self.port} (pid {instance.pid}); log: {self.log}")
                            return 0
                    failure = "Startup interrupted"
                    break
                time.sleep(1)
            else:
                failure = "Startup timed out"
            print(f"[inkling] {failure}; inspect {self.log}", file=sys.stderr)
            return 1
        finally:
            if not ready:
                self.stop(expected=instance)
                process.poll()


def main():
    action, directory, port, *args = sys.argv[1:]
    try:
        if not re.fullmatch(r"[1-9][0-9]{0,4}", port) or int(port) > 65535:
            raise ValueError(f"Invalid port: {port}")
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise RuntimeError("The background launcher requires Linux pidfd support and Python 3.9+")
        lifecycle = Lifecycle(Path(directory), port)
        return lifecycle.start(*args) if action == "start" else lifecycle.stop()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"[inkling] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
