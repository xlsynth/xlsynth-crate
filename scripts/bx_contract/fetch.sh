#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

src=$PWD
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"

fetch() {
    local file=${1##*/}
    curl --fail --silent --show-error --location --retry 3 "$1" -o "$file"
    echo "$2  $file" | sha256sum --check
}

if [[ $1 == lean ]]; then
    tag=$(cut -d: -f2 "$src/xlsynth-lean/lean/lean-toolchain")
    dir=lean-${tag#v}-linux
    fetch "https://github.com/leanprover/lean4/releases/download/$tag/$dir.zip" \
        3013aba02bb8bf31b1cf8c9d956d60fb95bb1c10920dfe91abcaa59cb461ddac
    unzip -q "$dir.zip"
    mv "$dir" /opt/lean
    "$XLSYNTH_LEAN" --version
    exit
fi
[[ $1 == driver ]]

rust() {
    local dir=$1-nightly-x86_64-unknown-linux-gnu
    fetch "https://static.rust-lang.org/dist/2026-12-03/$dir.tar.xz" "$2"
    tar xf "$dir.tar.xz"
    "$dir/install.sh" --prefix=/opt/rust --disable-ldconfig
}
rust rustc 9328ddb8d8b0437cad04d43f56d705f3da4f210240ee0e0b7cd077690ea12f0c
rust rust-std 8d356671c3c5a54a3778eed0b22632c3b09a56867f48a04959f2124ec5b8d279
rust cargo f3ea36de9f7a9edc9802ee495c3302e9ec2c0079e8d1998c8a3183a3c4192d12

archive=protoc-29.1-linux-x86_64.zip
fetch "https://github.com/protocolbuffers/protobuf/releases/download/v29.1/$archive" \
    "$(cat "$src/scripts/$archive.sha256")"
unzip -q "$archive" -d /opt/protoc

tag=$(python3 "$src/scripts/get_required_libxls_dso_and_tools_release_tag.py")
release=https://github.com/xlsynth/xlsynth/releases/download/$tag
fetch "$release/libxls-ubuntu2004.so.gz" \
    234c3071a96edc964e250c7f219e2806a64bfd7b3f7fcbeab54c51ce0d552249
fetch "$release/dslx_stdlib.tar.gz" \
    b36658ad2d4c32af608fe794f6723ab9f34a28cc74e8024ce9b2e0f44fe881eb
mkdir /opt/xls
gzip -dc libxls-ubuntu2004.so.gz > "$XLS_DSO_PATH"
tar xf dslx_stdlib.tar.gz -C /opt/xls
