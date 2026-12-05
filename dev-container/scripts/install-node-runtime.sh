#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Pyright's Python wheel contains its JavaScript; only the Node runtime is needed.
# Keep the release and architecture-specific checksums together when updating Node.
readonly NODE_VERSION=24.22.3
readonly NODE_SOURCE_SHA256=48ca3aa8a9b02133356922ef4fc80200e00598c80a4ef446f7c39a459222593d
case "${1:-}" in
    amd64)
        node_arch=x64
        node_sha256=4f2b175a6d53a5c617a80dba2676238a0688cef28c6da4eba35c7d844e66fcfb
        ;;
    arm64)
        node_arch=arm64
        node_sha256=6e51a2ada00f0011cc266f65d98922b403d7ad88f809ca2aa615a5fe1ce6e86c
        ;;
    *)
        echo "Usage: ${0##*/} {amd64|arm64}" >&2
        exit 1
        ;;
esac

node_download_dir=$(mktemp -d)
trap 'rm -rf "${node_download_dir}"' EXIT
node_release="node-v${NODE_VERSION}-linux-${node_arch}"
node_archive="${node_download_dir}/${node_release}.tar.xz"
curl -fsSL --retry 5 --retry-delay 3 \
    "https://nodejs.org/dist/v${NODE_VERSION}/${node_release}.tar.xz" \
    -o "${node_archive}"
printf '%s  %s\n' "${node_sha256}" "${node_archive}" | sha256sum --check --status
# Extract only the runtime and its license, leaving npm and Corepack out of the image.
tar -xJf "${node_archive}" -C "${node_download_dir}" \
    "${node_release}/bin/node" "${node_release}/LICENSE"
install -Dm755 "${node_download_dir}/${node_release}/bin/node" /usr/local/bin/node
install -Dm644 "${node_download_dir}/${node_release}/LICENSE" \
    /usr/local/share/doc/nodejs/LICENSE
printf '%s  node-v%s.tar.xz\n' "${NODE_SOURCE_SHA256}" "${NODE_VERSION}" \
    > /usr/local/share/doc/nodejs/source.sha256
test "$(node --version)" = "v${NODE_VERSION}"
