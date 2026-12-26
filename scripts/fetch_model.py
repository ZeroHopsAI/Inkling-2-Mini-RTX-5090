"""Install or verify the pinned snapshot. Only downloading requires huggingface_hub."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import import_module
import os
from pathlib import Path
import shutil
import stat
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

PIN = ("thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7")
# Allow the compressed layers (about 10 GB) and the unpacked image to coexist.
IMAGE_BUDGET = 48 << 30

# https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7?recursive=true
# Git blob OIDs for ordinary files, LFS SHA-256 OIDs for large files.
MANIFEST = {
    ".gitattributes": (1570, "52373fe24473b1aa44333d318f578ae6bf04b49b"),
    "README.md": (54831, "93b9f80e70b2b321b24860d76f57673aad34402b"),
    "chat_template.jinja": (6868, "cae99e08917fe3d9ff21551a7c9a835981c69032"),
    "config.json": (2722, "e6c170c3fb666c50e3b509493b6b7a8f948b7d15"),
    "generation_config.json": (98, "1b5d49d129001d2be58c2f254bfae3221eab6d96"),
    "hf_quant_config.json": (67924, "ec915fa4d2b07bfe26240f71e981d34778022baf"),
    "model-00001-of-00001.safetensors": (
        19526019168, "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
    ),
    "model.safetensors.index.json": (109300, "3b835a38066039133931b604a0734dfae89a644e"),
    "mtp.safetensors": (635801416, "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"),
    "processor_config.json": (461, "0e6df76a75a15f8af795dc08346dad6741f6421e"),
    "special_tokens_map.json": (529, "e4fe9735b528be1c630eb832d655fc8c4c2c309f"),
    "tiktoken/tokenizer.model": (3386494, "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8"),
    "tokenizer.json": (26178678, "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
    "tokenizer_config.json": (13235, "abf8fb60451e6c33d2cfa3c4dfab9f8c1e7516aa"),
}


def matches_size(path, size):
    try:
        info = path.stat()
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size == size


def matches_digest(path, size, expected):
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
    if len(expected) == 40:
        digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def verification_errors(target, manifest):
    errors = {}
    for name, (size, digest) in manifest.items():
        path = target / name
        if not matches_size(path, size):
            errors[name] = "Missing file or incorrect size"
        elif not matches_digest(path, size, digest):
            errors[name] = "Checksum mismatch"
    return errors


def require_verified(errors):
    if errors:
        raise SystemExit("\n".join(f"{reason}: {name}" for name, reason in errors.items()))


def require_space(target, needed):
    free = shutil.disk_usage(target).free
    if free < needed:
        raise SystemExit(f"Insufficient checkpoint space at {target}: need {needed} bytes, have {free}")


def preflight(target, manifest, docker_root, *, image_present=False):
    needed = sum(size for name, (size, _) in manifest.items() if not matches_size(target / name, size))
    require_space(target, needed)
    if docker_root:
        try:
            storage = docker_root.stat()
            free = shutil.disk_usage(docker_root).free
        except OSError as error:
            print(f"Cannot check Docker storage at {docker_root}: {error}", file=sys.stderr)
            return
        if storage.st_dev == target.stat().st_dev:
            free -= needed
        if free <= 0 or (not image_present and free < IMAGE_BUDGET):
            raise SystemExit(f"No space available for Docker at {docker_root} within the install budget "
                             f"({free} bytes free after checkpoint, allow 48 GiB for a missing image)")


def publish_marker(target, revision):
    marker = target / ".installed-revision"
    with NamedTemporaryFile(mode="w", dir=target, prefix=".installed-revision.", delete=False) as handle:
        pending = Path(handle.name)
        try:
            handle.write(revision + "\n")
            handle.close()
            pending.chmod(0o644)
            pending.replace(marker)
        finally:
            pending.unlink(missing_ok=True)


def download_client():
    # Supplied by the pinned container. Offline verification has no Hub dependency.
    return import_module("huggingface_hub")


def install_pinned(repo, revision, target):
    errors = verification_errors(target, MANIFEST)
    if errors:
        # A failed read-only check must not disable an otherwise valid installation.
        (target / ".installed-revision").unlink(missing_ok=True)
        require_space(target, sum(MANIFEST[name][0] for name in errors))
        print(f"Downloading {len(errors)} files from {repo}@{revision}", flush=True)
        with TemporaryDirectory(dir=target, prefix=".repair-") as directory:
            stage = Path(directory)
            download_client().snapshot_download(repo, revision=revision, local_dir=stage, max_workers=4,
                                                allow_patterns=list(errors), force_download=True)
            require_verified(verification_errors(stage, {name: MANIFEST[name] for name in errors}))
            for name in errors:
                destination = target / name
                destination.parent.mkdir(exist_ok=True, parents=True)
                (stage / name).replace(destination)
    return len(MANIFEST)


def main(repo, revision, directory):
    target = Path(directory)
    with locked_directory(target):
        if (repo, revision) == PIN:
            count = install_pinned(repo, revision, target)
        else:
            hub = download_client()
            (target / ".installed-revision").unlink(missing_ok=True)
            hub.snapshot_download(repo, revision=revision, local_dir=target, max_workers=4)
            info = hub.HfApi().model_info(repo, revision=revision, files_metadata=True)
            if info.sha != revision or not info.siblings:
                raise SystemExit("Downloaded revision does not match the pin")
            manifest = {
                file.rfilename: (file.size, file.lfs.sha256 if file.lfs else file.blob_id)
                for file in info.siblings
            }
            require_verified(verification_errors(target, manifest))
            count = len(manifest)
        publish_marker(target, revision)
    print(f"Checked {count} files.")


@contextmanager
def locked_directory(path):
    # Also held by the container, even if the host installer exits early.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--docker-root", type=Path)
    parser.add_argument("--image-present", action="store_true")
    parser.add_argument("repo")
    parser.add_argument("revision")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.preflight or args.verify:
        if (args.repo, args.revision) != PIN:
            parser.error("No offline manifest for this model revision")
        if not args.directory.is_dir():
            raise SystemExit(f"Checkpoint directory does not exist: {args.directory}")
        with locked_directory(args.directory):
            if args.preflight:
                preflight(args.directory, MANIFEST, args.docker_root, image_present=args.image_present)
            else:
                require_verified(verification_errors(args.directory, MANIFEST))
                print(f"Verified {len(MANIFEST)} files at {args.repo}@{args.revision}.")
    else:
        main(args.repo, args.revision, args.directory)
