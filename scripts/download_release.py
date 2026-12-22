# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from optparse import OptionParser
from typing import Tuple

import requests
from urllib3.exceptions import HTTPError as Urllib3Error

GITHUB_API_URL = "https://api.github.com/repos/xlsynth/xlsynth/releases"
# TODO(cdleary): add releases that cover the intersections of architecture and OS
SUPPORTED_PLATFORMS = {
    "ubuntu2004": ".so",
    "ubuntu2204": ".so",
    "rocky8": ".so",
    "arm64": ".dylib",  # implicitly MacOS
    "x64": ".so",
}

DEFAULT_BINARIES = [
    "block_to_verilog_main",
    "dslx_interpreter_main",
    "ir_converter_main",
    "codegen_main",
    "opt_main",
    "check_ir_equivalence_main",
    "dslx_fmt",
    "typecheck_main",
    "prove_quickcheck_main",
    "delay_info_main",
]


def get_headers():
    """
    Returns a dictionary of HTTP headers to use in requests.
    If the GH_PAT environment variable is set, it adds the token for authentication.
    """
    gh_pat = os.getenv("GH_PAT")
    if gh_pat:
        return {"Authorization": f"token {gh_pat}"}
    return {}


class InvalidChecksum(ValueError):
    """The release checksum is malformed or does not match the downloaded bytes."""


def fetch_with_retries(description, max_attempts, fetch):
    """Retry the entire fetch, including streamed reads and integrity checks."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    delay = 1
    for attempt in range(1, max_attempts + 1):
        try:
            return fetch()
        except (
            requests.exceptions.RequestException,
            Urllib3Error,
            InvalidChecksum,
        ) as e:
            if attempt == max_attempts:
                raise
            print(
                f"Attempt {attempt}/{max_attempts} failed for {description}: {e}. Retrying in {delay}s."
            )
            time.sleep(delay)
            delay = min(2 * delay, 60)


def get_latest_release(max_attempts):
    print("Discovering the latest release version...")
    print("PAT present? ", os.getenv("GH_PAT") is not None)
    url = f"{GITHUB_API_URL}/latest"

    def fetch_tag():
        with requests.get(url, headers=get_headers(), timeout=60) as response:
            response.raise_for_status()
            return response.json()["tag_name"]

    latest_version = fetch_with_retries(url, max_attempts, fetch_tag)
    print(f"Latest version discovered: {latest_version}")
    return latest_version


def parse_xlsynth_release_tag(tag: str) -> Tuple[int, int, int, int]:
    """
    Parses a version tag like 'v0.0.219' or 'v0.0.219-1' into a tuple (0, 0, 219, 0) or (0, 0, 219, 1).
    """
    assert tag.startswith("v"), f"expected tag to start with 'v', got: {tag}"
    main_and_patch2 = tag[1:].split("-")
    main_parts = main_and_patch2[0].split(".")
    assert (
        len(main_parts) == 3
    ), f"expected semantic version 'vX.Y.Z' or 'vX.Y.Z-N', got: {tag}"
    major, minor, patch = main_parts
    patch2 = int(main_and_patch2[1]) if len(main_and_patch2) > 1 else 0
    return (int(major), int(minor), int(patch), patch2)


def file_sha256(artifact_path: str) -> str:
    hasher = hashlib.sha256()
    with open(artifact_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def high_integrity_download(
    base_url,
    filename,
    target_dir,
    max_attempts,
    is_binary=False,
    platform=None,
    output_filename=None,
):
    print(f"Starting download of {filename}...")
    start_time = time.time()

    artifact_url = f"{base_url}/{filename}"
    sha256_url = artifact_url + ".sha256"
    target_filename = output_filename or filename
    if (
        output_filename is None
        and is_binary
        and platform
        and filename.endswith(f"-{platform}")
    ):
        target_filename = filename[: -(len(platform) + 1)]
    # Install a DSO unpacked. Other gzip assets, such as the stdlib tarball,
    # keep their release format.
    is_gz_dso = target_filename.endswith((".dylib.gz", ".so.gz"))
    if is_gz_dso:
        target_filename = target_filename[:-3]
    target_path = os.path.join(target_dir, target_filename)

    headers = {"Accept-Encoding": "identity", **get_headers()}

    def fetch_and_install():
        with requests.get(sha256_url, stream=True, headers=headers, timeout=60) as r:
            r.raise_for_status()
            # A sidecar contains one digest and a filename. Read the full
            # response within a small bound, including on older urllib3.
            payload = r.raw.read(4097)
            if len(payload) > 4096 or r.raw.length_remaining:
                raise InvalidChecksum(
                    f"Incomplete or oversized SHA-256 response for {filename}"
                )
        fields = payload.split(None, 1)
        if not fields or not re.fullmatch(rb"[0-9a-fA-F]{64}", fields[0]):
            raise InvalidChecksum(f"Missing or malformed SHA-256 for {filename}")
        expected = fields[0].decode("ascii").lower()

        # A release DSO's published checksum covers the compressed file.
        if os.path.exists(target_path) and (
            is_gz_dso or file_sha256(target_path) == expected
        ):
            print(f"Skipping download of {filename}; reusing {target_path}")
            return

        # Stage on the destination filesystem so installation is a single rename.
        with tempfile.TemporaryDirectory(
            dir=os.path.dirname(os.path.abspath(target_path))
        ) as temp_dir:
            artifact_path = os.path.join(temp_dir, "download")
            with requests.get(
                artifact_url, stream=True, headers=headers, timeout=60
            ) as r:
                r.raise_for_status()
                with open(artifact_path, "wb") as f:
                    shutil.copyfileobj(r.raw, f)
            actual = file_sha256(artifact_path)
            if actual != expected:
                raise InvalidChecksum(
                    f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
                )

            if is_gz_dso:
                unpacked_path = os.path.join(temp_dir, "unpacked")
                with gzip.open(artifact_path, "rb") as fin, open(
                    unpacked_path, "wb"
                ) as fout:
                    shutil.copyfileobj(fin, fout)
                artifact_path = unpacked_path

            if is_binary:
                os.chmod(artifact_path, 0o755)
            os.replace(artifact_path, target_path)

        elapsed_time = time.time() - start_time
        file_size = os.path.getsize(target_path) / (1024 * 1024)  # Size in MiB
        print(
            f"Downloaded {target_filename}: {file_size:.2f} MiB in {elapsed_time:.2f} seconds"
        )

    fetch_with_retries(filename, max_attempts, fetch_and_install)


def ensure_versioned_dso_alias(output_dir: str, version: str, platform: str) -> None:
    """Creates the versioned DSO filename expected by linked binaries.

    Release assets are named like `libxls-ubuntu2004.so`, but binaries may
    record a versioned SONAME such as `libxls-v0.45.0-ubuntu2004.so`. Keep the
    downloaded artifact name stable and add a platform-suffixed compatibility
    symlink next to it.
    """
    lib_suffix = SUPPORTED_PLATFORMS[platform]
    unversioned_filename = f"libxls-{platform}{lib_suffix}"
    versioned_filename = f"libxls-{version}-{platform}{lib_suffix}"
    unversioned_path = os.path.join(output_dir, unversioned_filename)
    versioned_path = os.path.join(output_dir, versioned_filename)

    if not os.path.exists(unversioned_path):
        raise FileNotFoundError(
            f"Cannot create DSO alias; missing downloaded DSO: {unversioned_path}"
        )

    if os.path.lexists(versioned_path):
        try:
            if os.path.samefile(versioned_path, unversioned_path):
                print(f"DSO compatibility alias already exists: {versioned_filename}")
                return
        except FileNotFoundError:
            pass

        if os.path.islink(versioned_path):
            os.remove(versioned_path)
        else:
            raise FileExistsError(
                f"Cannot create DSO alias; {versioned_path} already exists and does not point to {unversioned_path}"
            )

    os.symlink(unversioned_filename, versioned_path)
    print(
        f"Created DSO compatibility alias: {versioned_filename} -> {unversioned_filename}"
    )


def ensure_macos_arm64_dso_alias(output_dir: str) -> None:
    """Creates the conventional macOS libxls.dylib alias for arm64 downloads."""
    unversioned_filename = "libxls-arm64.dylib"
    conventional_filename = "libxls.dylib"
    unversioned_path = os.path.join(output_dir, unversioned_filename)
    conventional_path = os.path.join(output_dir, conventional_filename)

    if not os.path.exists(unversioned_path):
        raise FileNotFoundError(
            f"Cannot create macOS DSO alias; missing downloaded DSO: {unversioned_path}"
        )

    if os.path.lexists(conventional_path):
        try:
            if os.path.samefile(conventional_path, unversioned_path):
                print(
                    "macOS DSO compatibility alias already exists: "
                    f"{conventional_filename}"
                )
                return
        except FileNotFoundError:
            pass

        if os.path.islink(conventional_path):
            os.remove(conventional_path)
        else:
            raise FileExistsError(
                "Cannot create macOS DSO alias; "
                f"{conventional_path} already exists and does not point to "
                f"{unversioned_path}"
            )

    os.symlink(unversioned_filename, conventional_path)
    print(
        "Created macOS DSO compatibility alias: "
        f"{conventional_filename} -> {unversioned_filename}"
    )


def fix_macos_arm64_dso_install_name(output_dir: str) -> None:
    """Rewrites the downloaded arm64 dylib id to its absolute local path."""
    dso_path = os.path.join(output_dir, "libxls-arm64.dylib")
    if not os.path.exists(dso_path):
        raise FileNotFoundError(
            f"Cannot fix macOS install-name; missing downloaded DSO: {dso_path}"
        )

    if sys.platform != "darwin":
        print(
            "Skipping macOS install-name fix for libxls-arm64.dylib because "
            f"this host is {sys.platform}, not darwin"
        )
        return

    install_name_tool = shutil.which("install_name_tool")
    if install_name_tool is None:
        raise RuntimeError(
            "Cannot fix macOS install-name for libxls-arm64.dylib: "
            "install_name_tool was not found on PATH"
        )

    install_name = os.path.realpath(dso_path)
    print(f"Fixing macOS DSO install-name: {install_name}")
    subprocess.check_call([install_name_tool, "-id", install_name, dso_path])


def main():
    parser = OptionParser()
    parser.add_option(
        "-v", "--version", dest="version", help="Specify release version (e.g., v0.0.0)"
    )
    parser.add_option(
        "-o", "--output", dest="output_dir", help="Output directory for artifacts"
    )
    parser.add_option(
        "-p",
        "--platform",
        dest="platform",
        help=f"Target platform (one of: {', '.join(SUPPORTED_PLATFORMS.keys())})",
    )
    parser.add_option(
        "-d",
        "--dso",
        dest="dso",
        help="Download the DSO library (default)",
        action="store_true",
        default=True,
    )
    parser.add_option(
        "--no-dso",
        dest="dso",
        help="Do not download the DSO library",
        action="store_false",
    )
    default_binaries_csv = ",".join(DEFAULT_BINARIES)
    parser.add_option(
        "-b",
        "--binaries",
        dest="binaries",
        help=(
            "Binaries to download, comma separated (default: "
            f"{default_binaries_csv})"
        ),
        default=default_binaries_csv,
    )
    parser.add_option(
        "--max_attempts",
        dest="max_attempts",
        help="Maximum number of attempts to download",
        type="int",
        default=10,
    )

    (options, args) = parser.parse_args()

    if args:
        parser.error("No positional arguments are allowed.")

    if not options.platform:
        parser.error(
            f"-p/--platform flag is required. Supported platforms: {', '.join(SUPPORTED_PLATFORMS.keys())}"
        )

    if options.platform not in SUPPORTED_PLATFORMS:
        parser.error(
            f"Unsupported platform '{options.platform}'. Supported platforms: {', '.join(SUPPORTED_PLATFORMS.keys())}"
        )

    version = (
        options.version if options.version else get_latest_release(options.max_attempts)
    )

    # If output_dir is not provided, use the version as the directory name in CWD.
    output_dir = options.output_dir if options.output_dir else version

    base_url = f"https://github.com/xlsynth/xlsynth/releases/download/{version}"
    ver_tuple = parse_xlsynth_release_tag(version)

    binary_names = [b.strip() for b in options.binaries.split(",")]
    if any(not binary for binary in binary_names):
        parser.error("Binaries list must not contain empty entries.")

    # Tuples of `(artifact_to_download, is_binary)` -- if it's noted to be a binary it is marked
    # as executable.
    artifacts = [(f"{binary}-{options.platform}", True) for binary in binary_names]

    if options.dso:
        # lib suffix (.so, .dylib, etc.) depends on the platform
        lib_suffix = SUPPORTED_PLATFORMS[options.platform]
        dso_name = f"libxls-{options.platform}{lib_suffix}"
        # As of v0.0.219, dynamic libraries are gzipped in the release assets.
        if ver_tuple >= (0, 0, 219):
            dso_name += ".gz"
        artifacts.append((dso_name, False))

    os.makedirs(output_dir, exist_ok=True)

    for filename, is_binary in artifacts:
        high_integrity_download(
            base_url,
            filename,
            output_dir,
            options.max_attempts,
            is_binary,
            options.platform,
        )

    if options.dso:
        ensure_versioned_dso_alias(output_dir, version, options.platform)
        if options.platform == "arm64":
            ensure_macos_arm64_dso_alias(output_dir)
            fix_macos_arm64_dso_install_name(output_dir)

    # Download and extract dslx_stdlib.tar.gz
    stdlib_filename = "dslx_stdlib.tar.gz"
    high_integrity_download(
        base_url,
        stdlib_filename,
        output_dir,
        options.max_attempts,
        is_binary=False,
    )
    shutil.unpack_archive(os.path.join(output_dir, stdlib_filename), output_dir)


if __name__ == "__main__":
    main()
