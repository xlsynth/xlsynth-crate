#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Install the verified Linux x86-64 Slang release for Docker and CI."""

import argparse
from pathlib import Path
import shutil
import tarfile
import tempfile

import download_and_verify


ARCHIVE = "slang-linux-x86_64.tar.gz"
URL = "https://github.com/MikePopoloski/slang/releases/download/v12.2/" + ARCHIVE
DIGEST = Path(__file__).with_name(ARCHIVE + ".sha256")


def install(directory: Path) -> None:
    """Verify the cached or downloaded archive before extracting only Slang."""
    archive = directory / ARCHIVE
    download_and_verify.ensure_verified_artifact(
        "tar-gz",
        URL,
        archive,
        DIGEST.read_text().strip(),
        attempts=5,
        timeout_seconds=60,
    )
    with tempfile.TemporaryDirectory(dir=str(directory)) as tmp:
        binary = Path(tmp) / "slang"
        with tarfile.open(str(archive), "r:gz") as release:
            member = release.getmember("slang")
            if not member.isfile():
                raise ValueError("Expected a regular file named slang")
            with release.extractfile(member) as source, binary.open("wb") as output:
                shutil.copyfileobj(source, output)
        error = download_and_verify.validate_artifact(binary, "elf")
        if error:
            raise ValueError(error)
        binary.chmod(0o755)
        binary.replace(directory / "slang")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    install(parser.parse_args().directory)
