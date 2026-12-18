#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

shca_library_path() {
    ldconfig -p | awk '$1 == "libshca.so" && !found { print $NF; found = 1 }'
}

rocky_yum() {
    local mirror="${ROCSHMEM_CI_ROCKY_REPO:-}" directory repo
    local -a yum_options=(--setopt=install_weak_deps=False)
    if [[ -n "$mirror" ]]; then
        echo "Rocky Linux yum mirror: $mirror"
        for directory in BaseOS AppStream extras PowerTools; do
            repo="${directory,,}"
            yum_options+=(
                "--setopt=$repo.mirrorlist="
                "--setopt=$repo.metalink="
                "--setopt=$repo.baseurl=${mirror%/}/$directory/x86_64/os/"
            )
        done
    fi
    yum "${yum_options[@]}" "$@"
}

ensure_rocky_packages() {
    rpm -q "$@" >/dev/null || rocky_yum install -y "$@"
}

prepare_environment() {
    # shellcheck source=/dev/null
    source /etc/os-release
    [[ "$ID" == rocky && "$VERSION_ID" == 8.6 ]] || {
        echo "ERROR: expected Rocky Linux 8.6, got $ID $VERSION_ID" >&2; return 1;
    }

    if [[ "${1:-}" == mlx5 ]]; then
        ensure_rocky_packages rdma-core rdma-core-devel libibverbs-utils
        return
    fi

    # SHCA supplies its own verbs development files.
    if ! rpm -q --quiet shca-tools; then
        : "${SHCA_TOOLS_RPM_BASE_URL:?missing repository variable SHCA_TOOLS_RPM_BASE_URL}"
        local shca_rpm=/tmp/shca-tools-0.0.1_rocky8.10-1.x86_64.rpm
        local shca_rpm_url="${SHCA_TOOLS_RPM_BASE_URL%/}/${shca_rpm##*/}"
        ensure_rocky_packages ca-certificates curl
        curl --silent --show-error --fail --location --retry 3 --proto '=http,https' \
            --proto-redir '=http,https' --output "$shca_rpm" -- "$shca_rpm_url"
        # Only the RPM tested on Rocky 8.6 may bypass its 8.10 install scripts.
        printf '%s  %s\n' 612619ad3f57f7be31117c3c926ccecde1a447e3cf9d466d1506e31cec8241d1 "$shca_rpm" |
            sha256sum --check
        ensure_rocky_packages \
            libev libnl3 libnl3-cli libnl3-devel libuv libwebsockets mosquitto tcp_wrappers-libs
        rocky_yum remove -y --setopt=clean_requirements_on_remove=False \
            libibverbs libibumad librdmacm infiniband-diags libibverbs-utils rdma-core-devel
        rpm -ivh --nopre --nopost "$shca_rpm"
    fi

    local shca_library shca_dependencies
    ldconfig
    shca_library="$(shca_library_path)"
    if [[ ! -s /usr/include/infiniband/shca_dv.h || ! -s "$shca_library" ]]; then
        echo 'ERROR: SHCA development header or libshca.so is missing' >&2
        return 1
    fi
    shca_dependencies="$(ldd "$shca_library")"
    if grep -F 'not found' <<< "$shca_dependencies"; then
        echo 'ERROR: SHCA shared library dependencies are missing' >&2
        return 1
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -Eeuo pipefail
    case "${1:-build}" in
        build)
            prepare_environment
            ensure_rocky_packages git ca-certificates binutils numactl-devel tar gzip
            export USER=root
            set +u
            # shellcheck disable=SC1091
            source /opt/dtk/env.sh
            set -u
            python3 -c 'import yaml' 2>/dev/null || python3 -m pip install pyyaml
            ;;
        mlx5)
            prepare_environment mlx5
            ensure_rocky_packages openssh-clients openssh-server iproute procps-ng numactl-libs tar gzip
            ;;
        *) echo "Usage: bash $0 [build|mlx5]" >&2; exit 2 ;;
    esac
fi
