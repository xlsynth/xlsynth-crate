# SPDX-License-Identifier: Apache-2.0

"""Retry APT downloads on Ubuntu CI runners, switching mirrors on stalls."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


APT_CONFIG = """\
Acquire::ForceIPv4 "true";
Acquire::Retries "5";
Acquire::http::Timeout "30";
Acquire::https::Timeout "30";
Acquire::http::Pipeline-Depth "0";
APT::Update::Error-Mode "any";
"""
ARCHIVE = "https://archive.ubuntu.com/ubuntu"
AZURE = "http://azure.archive.ubuntu.com/ubuntu"
MIRROR_LISTS = ("apt-mirrors.txt", "apt-mirrors-security.txt")
REGIONAL = r"(?:azure|[a-z0-9-]+\.ec2)"
REGIONAL_ARCHIVE = re.compile(rf"http://{REGIONAL}\.archive\.ubuntu\.com/ubuntu")
UBUNTU_URL = re.compile(
    rf"http://(?:(?:[a-z]{{2}}|{REGIONAL})\.)?(?:archive|security)\.ubuntu\.com/ubuntu"
)


def configure_apt(apt_dir):
    """Set network defaults and avoid slow Azure HTTP in hosted mirror lists."""
    config = apt_dir / "apt.conf.d" / "99ci-retries"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(APT_CONFIG)
    for name in MIRROR_LISTS:
        path = apt_dir / name
        if path.is_file() and not (apt_dir / (name + ".ci-primary")).exists():
            path.write_text(path.read_text().replace(AZURE, ARCHIVE))


def use_fallback_mirror(apt_dir):
    """Switch HTTP Ubuntu mirrors together, preserving the original files."""
    parts = apt_dir / "sources.list.d"
    paths = [apt_dir / name for name in ("sources.list", *MIRROR_LISTS)]
    paths.extend(parts.glob("*.list"))
    paths.extend(parts.glob("*.sources"))
    sources = {path: path.read_text() for path in paths if path.is_file()}
    mirror = os.environ.get("CI_APT_FALLBACK_MIRROR")
    if not mirror:
        regional = any(REGIONAL_ARCHIVE.search(text) for text in sources.values())
        mirror = ARCHIVE if regional else AZURE

    print(f"Switching Ubuntu apt sources to fallback mirror: {mirror}", file=sys.stderr)
    for path, text in sources.items():
        updated = UBUNTU_URL.sub(lambda _: mirror, text)
        if updated != text:
            backup = path.with_name(path.name + ".ci-primary")
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text(updated)


def ubuntu_only_options(apt_dir):
    """Use the hosted runner's Ubuntu sources without disabling other feeds globally."""
    # Ubuntu 22.04 uses sources.list. Newer images use a deb822 fragment.
    for path in (apt_dir / "sources.list.d/ubuntu.sources", apt_dir / "sources.list"):
        if path.is_file() and path.stat().st_size:
            return [
                "-o",
                f"Dir::Etc::sourcelist={path}",
                "-o",
                "Dir::Etc::sourceparts=-",
            ]
    raise FileNotFoundError(f"No Ubuntu APT sources found in {apt_dir}")


def run_with_retries(apt_dir, apt, args):
    """Bound downloads, but never interrupt dpkg while installing packages."""
    attempts = int(os.environ.get("CI_APT_ATTEMPTS") or 4)
    fallback_attempt = int(os.environ.get("CI_APT_FALLBACK_ATTEMPT") or 3)
    delay = float(os.environ.get("CI_APT_RETRY_DELAY_SECONDS") or 10)
    timeout = os.environ.get("CI_APT_DOWNLOAD_TIMEOUT_SECONDS") or "90"
    install = args[0] == "install"
    # GNU timeout signals the whole process group, including APT's fetch workers.
    download = ["timeout", timeout + "s"] + apt if timeout != "0" else apt

    def attempt():
        if install and timeout != "0":
            status = subprocess.call(download + ["--download-only"] + args)
            if status:
                return status
            return subprocess.call(apt + ["--no-download"] + args)
        return subprocess.call(download + args)

    for number in range(1, attempts + 1):
        if number == fallback_attempt:
            use_fallback_mirror(apt_dir)
            fallback_attempt = None  # Switch at most once, even on another timeout.
            # Package URLs must come from indexes for the new mirror.
            if install and subprocess.call(download + ["update"]):
                print("Mirror refresh failed, retrying once", file=sys.stderr)
                time.sleep(delay)
                if subprocess.call(download + ["update"]):
                    return 1

        print(
            f"apt attempt {number}/{attempts}: apt-get {' '.join(args)}",
            file=sys.stderr,
        )
        status = attempt()
        if status == 0:
            return 0
        if number == attempts:
            break
        if status == 124 and fallback_attempt is not None:
            print(
                f"apt download exceeded {timeout}s, switching mirrors", file=sys.stderr
            )
            fallback_attempt = number + 1
        else:
            time.sleep(delay)
    print(f"apt-get {' '.join(args)} failed after {attempts} attempts", file=sys.stderr)
    return 1


def main(argv=None, apt_dir=Path("/etc/apt")):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="CI_APT_DOWNLOAD_TIMEOUT_SECONDS defaults to 90. Set to 0 to disable.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--ubuntu-only",
        action="store_true",
        help="Skip third-party feeds on hosted runners.",
    )
    parser.add_argument("command", choices=["update", "install"])
    parser.add_argument(
        "packages", nargs=argparse.REMAINDER, help="apt-get install arguments"
    )
    options = parser.parse_args(argv)
    if options.command == "update":
        if options.packages:
            parser.error("update takes no arguments")
        args = ["update"]
    else:
        if not options.packages:
            parser.error("install requires package arguments")
        args = ["install", "-y"] + options.packages

    try:
        apt = ["apt-get"]
        if options.ubuntu_only:
            apt.extend(ubuntu_only_options(apt_dir))
        if not os.environ.get("DEBIAN_FRONTEND"):
            os.environ["DEBIAN_FRONTEND"] = "noninteractive"
        configure_apt(apt_dir)
        return run_with_retries(apt_dir, apt, args)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
