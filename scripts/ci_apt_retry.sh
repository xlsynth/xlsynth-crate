#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

apt_dir=/etc/apt
download_timeout="${CI_APT_DOWNLOAD_TIMEOUT_SECONDS:-90}"

usage() {
  cat >&2 <<'EOF'
usage:
  ci_apt_retry.sh [--ubuntu-only] update
  ci_apt_retry.sh [--ubuntu-only] install [apt-get install args...]

Retry apt-get on failure. Switch Ubuntu mirrors on a slow download or repeated
failures. CI_APT_DOWNLOAD_TIMEOUT_SECONDS sets the per-attempt download limit
(default 90, 0 disables the limit).
Use --ubuntu-only on hosted Ubuntu runners to skip third-party package feeds.
EOF
}

configure_apt() {
  mkdir -p "${apt_dir}/apt.conf.d"
  cat >"${apt_dir}/apt.conf.d/99ci-retries" <<'EOF'
Acquire::ForceIPv4 "true";
Acquire::Retries "5";
Acquire::http::Timeout "30";
Acquire::https::Timeout "30";
Acquire::http::Pipeline-Depth "0";
APT::Update::Error-Mode "any";
EOF

  # Hosted runners can select the failing Azure HTTP endpoint for package
  # downloads even after fetching indexes from the HTTPS archive fallback.
  # Use that HTTPS archive consistently within the runner's mirror lists.
  local mirror_list
  for mirror_list in "${apt_dir}"/apt-mirrors{,-security}.txt; do
    if [ -f "${mirror_list}" ] && [ ! -f "${mirror_list}.ci-primary" ]; then
      sed -i \
        's|http://azure.archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' \
        "${mirror_list}"
    fi
  done
}

use_fallback_mirror() {
  local sources=(
    "${apt_dir}/sources.list" "${apt_dir}"/sources.list.d/*.{list,sources}
    "${apt_dir}"/apt-mirrors{,-security}.txt
  )
  local regional='(azure|[a-z0-9-]+[.]ec2)'
  # Leave HTTPS and third-party sources alone, even when falling back to Azure.
  local ubuntu_url="http://(([a-z]{2}|${regional})[.])?(archive|security)[.]ubuntu[.]com/ubuntu"
  local fallback_mirror="${CI_APT_FALLBACK_MIRROR:-}"
  if [ -z "${fallback_mirror}" ]; then
    # The focal container starts on Azure and hosted runners can use regional
    # EC2 mirrors. Both can keep transferring data too slowly for CI.
    if grep -qsE "http://${regional}[.]archive[.]ubuntu[.]com/ubuntu" "${sources[@]}"; then
      fallback_mirror=https://archive.ubuntu.com/ubuntu
    else
      fallback_mirror=http://azure.archive.ubuntu.com/ubuntu
    fi
  fi

  echo "Switching Ubuntu apt sources to fallback mirror: ${fallback_mirror}" >&2
  local path
  for path in "${sources[@]}"; do
    [ -f "${path}" ] || continue
    grep -qE "${ubuntu_url}" "${path}" || continue
    cp -n "${path}" "${path}.ci-primary" 2>/dev/null || true
    sed -Ei "s~${ubuntu_url}~${fallback_mirror}~g" "${path}"
  done
}

apt_download() {
  # APT's own timeout only detects inactivity. Bound even a steady trickle,
  # but never terminate dpkg while it is unpacking or configuring packages.
  timeout "${download_timeout}s" "${apt_command[@]}" "$@"
}

apt_attempt() {
  if [ "${download_timeout}" = 0 ]; then
    "${apt_command[@]}" "$@"
  elif [ "$1" = install ]; then
    apt_download --download-only "$@" || return $?
    "${apt_command[@]}" --no-download "$@"
  else
    apt_download "$@"
  fi
}

refresh_sources_after_fallback() {
  local delay_seconds="${CI_APT_RETRY_DELAY_SECONDS:-10}"

  if apt_download update; then
    return 0
  fi
  echo "apt-get update failed after fallback mirror switch; retrying once" >&2
  sleep "${delay_seconds}"
  apt_download update
}

run_with_retries() {
  local attempts="${CI_APT_ATTEMPTS:-4}"
  local fallback_attempt="${CI_APT_FALLBACK_ATTEMPT:-3}"
  local delay_seconds="${CI_APT_RETRY_DELAY_SECONDS:-10}"
  local status

  local attempt=1
  local fallback_enabled=0
  while [ "${attempt}" -le "${attempts}" ]; do
    if [ "${attempt}" -eq "${fallback_attempt}" ] && [ "${fallback_enabled}" -eq 0 ]; then
      use_fallback_mirror
      fallback_enabled=1
      if [ "$1" = install ]; then
        refresh_sources_after_fallback || return 1
      fi
    fi

    echo "apt attempt ${attempt}/${attempts}: apt-get $*" >&2
    if apt_attempt "$@"; then
      return 0
    else
      status=$?
    fi

    if [ "${attempt}" -eq "${attempts}" ]; then
      echo "apt-get $* failed on attempt ${attempt}/${attempts}" >&2
      return 1
    fi

    attempt=$((attempt + 1))
    if [ "${status}" -eq 124 ] && [ "${fallback_enabled}" -eq 0 ]; then
      echo "apt download exceeded ${download_timeout}s; switching mirrors immediately" >&2
      fallback_attempt="${attempt}"
    else
      sleep "${delay_seconds}"
    fi
  done
}

main() {
  local apt_command=(apt-get)
  if [ "${1:-}" = --ubuntu-only ]; then
    shift
    # Hosted runners keep Ubuntu's mirrors in sources.list on 22.04 and
    # ubuntu.sources on newer images. Select that file for this invocation
    # without disabling vendor feeds for later steps.
    local sources="${apt_dir}/sources.list.d/ubuntu.sources"
    if [ ! -s "$sources" ]; then
      sources="${apt_dir}/sources.list"
    fi
    if [ ! -s "$sources" ]; then
      echo "No Ubuntu APT sources found in ${apt_dir}" >&2
      return 1
    fi
    apt_command+=(-o "Dir::Etc::sourcelist=$sources" -o Dir::Etc::sourceparts=-)
  fi

  if [ "$#" -lt 1 ]; then
    usage
    exit 2
  fi

  export DEBIAN_FRONTEND="${DEBIAN_FRONTEND:-noninteractive}"
  configure_apt

  local subcommand="$1"
  shift
  case "${subcommand}" in
    update)
      if [ "$#" -ne 0 ]; then
        usage
        exit 2
      fi
      run_with_retries update
      ;;
    install)
      if [ "$#" -eq 0 ]; then
        usage
        exit 2
      fi
      run_with_retries install -y "$@"
      ;;
    *)
      usage
      exit 2
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
