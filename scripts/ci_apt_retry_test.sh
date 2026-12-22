#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Exercise the real retry and source-rewrite logic without root or a network.
set -euo pipefail
unset CI_APT_ATTEMPTS CI_APT_FALLBACK_ATTEMPT CI_APT_FALLBACK_MIRROR
export CI_APT_RETRY_DELAY_SECONDS=0 CI_APT_DOWNLOAD_TIMEOUT_SECONDS=90
# shellcheck source=scripts/ci_apt_retry.sh
source "$(dirname "${BASH_SOURCE[0]}")/ci_apt_retry.sh"
apt_dir=$(mktemp -d)
trap 'rm -rf "$apt_dir"' EXIT

# Simulate the first download timing out. An untimed call must only install
# cached packages, even when a mirror switch requires a fresh index first.
calls=()
timeout() {
  calls+=("timeout $*")
  if [ "${#calls[@]}" -eq 1 ]; then
    return 124
  fi
}
apt-get() {
  calls+=("apt-get $*")
}

archive=https://archive.ubuntu.com/ubuntu
echo 'deb http://azure.archive.ubuntu.com/ubuntu/ focal main' >"$apt_dir/sources.list"
main install --no-install-recommends cmake
diff -u <(printf '%s\n' "${calls[@]}") - <<'EXPECTED'
timeout 90s apt-get --download-only install -y --no-install-recommends cmake
timeout 90s apt-get update
timeout 90s apt-get --download-only install -y --no-install-recommends cmake
apt-get --no-download install -y --no-install-recommends cmake
EXPECTED
grep -Fxq "deb $archive/ focal main" "$apt_dir/sources.list"

# On Jammy keep the same source selection across a timed-out download,
# the fallback index refresh, and installation from the package cache.
calls=()
echo 'deb http://azure.archive.ubuntu.com/ubuntu/ jammy main' >"$apt_dir/sources.list"
main --ubuntu-only install valgrind
ubuntu_apt="apt-get -o Dir::Etc::sourcelist=$apt_dir/sources.list -o Dir::Etc::sourceparts=-"
diff -u <(printf '%s\n' "${calls[@]}") - <<EXPECTED
timeout 90s $ubuntu_apt --download-only install -y valgrind
timeout 90s $ubuntu_apt update
timeout 90s $ubuntu_apt --download-only install -y valgrind
$ubuntu_apt --no-download install -y valgrind
EXPECTED

calls=()
echo 'http://us-east-1.ec2.archive.ubuntu.com/ubuntu' >"$apt_dir/apt-mirrors.txt"
echo 'http://us-west-2.ec2.archive.ubuntu.com/ubuntu' >"$apt_dir/apt-mirrors-security.txt"
mkdir "$apt_dir/sources.list.d"
echo 'URIs: https://packages.microsoft.com/ubuntu/24.04/prod' >"$apt_dir/sources.list.d/vendor.sources"
echo 'URIs: http://security.ubuntu.com/ubuntu/' >"$apt_dir/sources.list.d/ubuntu.sources"
main update
diff -u <(printf '%s\n' "${calls[@]}") - <<'EXPECTED'
timeout 90s apt-get update
timeout 90s apt-get update
EXPECTED
grep -Fxq "$archive" "$apt_dir/apt-mirrors.txt"
grep -Fxq "$archive" "$apt_dir/apt-mirrors-security.txt"
grep -Fxq "URIs: $archive/" "$apt_dir/sources.list.d/ubuntu.sources"
grep -Fxq 'URIs: https://packages.microsoft.com/ubuntu/24.04/prod' "$apt_dir/sources.list.d/vendor.sources"

# Newer runners put Ubuntu and vendor feeds side by side. Prefer the Ubuntu
# file even when the legacy sources.list still exists.
calls=()
download_timeout=0 main --ubuntu-only update
diff -u <(printf '%s\n' "${calls[@]}") - <<EXPECTED
apt-get -o Dir::Etc::sourcelist=$apt_dir/sources.list.d/ubuntu.sources -o Dir::Etc::sourceparts=- update
EXPECTED

# A failed final download must never fall through to the installation.
calls=()
if CI_APT_ATTEMPTS=1 main install cmake; then
  echo 'Expected the download to fail' >&2
  exit 1
fi
[ "${#calls[@]}" -eq 1 ]

# Never silently fall back to every feed if the runner's layout changes.
calls=()
: >"$apt_dir/sources.list"
: >"$apt_dir/sources.list.d/ubuntu.sources"
if main --ubuntu-only update; then
  echo 'Expected missing Ubuntu sources to fail' >&2
  exit 1
fi
[ "${#calls[@]}" -eq 0 ]
