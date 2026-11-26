#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -Eeuo pipefail

validate_run_package() {
    local installer="$1" destination="$2" payload_line package_root
    local -a required_files=(
        lib/librocshmem.a
        lib/cmake/rocshmem/rocshmem-config.cmake
        bin/rocshmem_functional_tests
        share/rocshmem/run_ctest.sh
    )
    test -s "$installer" && test -x "$installer" || return 1
    payload_line="$(awk '/^# __ROCSHMEM_TGZ_BELOW__$/ { print NR + 1; exit }' "$installer")"
    [[ "$payload_line" =~ ^[0-9]+$ ]] || {
        echo 'ERROR: RUN installer payload is missing' >&2; return 1;
    }
    tail -n +"$payload_line" "$installer" | gzip -t || return 1
    sh "$installer" --help || return 1

    # Inspect the payload directly so package validation does not edit login profiles.
    package_root="${installer##*/}"
    package_root="${package_root%.run}/opt/rocshmem"
    mkdir -- "$destination"
    tail -n +"$payload_line" "$installer" |
        tar -xzf - -C "$destination" -- "${required_files[@]/#/$package_root/}" || return 1
    destination="$destination/$package_root"
    test -s "$destination/lib/librocshmem.a" &&
        test -s "$destination/lib/cmake/rocshmem/rocshmem-config.cmake" &&
        test -x "$destination/bin/rocshmem_functional_tests" &&
        test -x "$destination/share/rocshmem/run_ctest.sh"
}

package_image_id() {
    local image="$1" id
    # The DTK toolchain is baked into this image, so a locally cached tag is
    # not trustworthy: any job with access to this Docker daemon could have
    # re-tagged it. Always fetch from the registry before packaging and then
    # build from the resolved image ID (content-addressed), never from the tag.
    echo "Pulling build image: $image" >&2
    docker pull "$image" >&2 || return 1
    id="$(docker image inspect --format '{{.Id}}' "$image")" || return 1
    [[ -n "$id" ]] || return 1
    printf '%s\n' "$id"
}

build_package() (
    [[ "$(uname -m)" == x86_64 ]]

    local dtk_dir dtk_version_text work_dir source_dir source_sha output_dir shca_library
    work_dir="$(mktemp -d)"
    trap 'rm -rf -- "$work_dir"' EXIT
    output_dir="${ROCSHMEM_PACKAGE_OUTPUT:-}"
    [[ -z "$output_dir" ]] || output_dir="$(realpath -m -- "$output_dir")"

    if [[ -n "${ROCSHMEM_PACKAGE_BUNDLE:-}" ]]; then
        # Keep git metadata for version detection while building from the submitted snapshot.
        source_dir="$work_dir/source"
        git clone -- "$ROCSHMEM_PACKAGE_BUNDLE" "$source_dir"
        git -C "$source_dir" remote remove origin
    else
        source_dir="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
    fi
    source_sha="$(git -C "$source_dir" rev-parse HEAD)"
    [[ "$source_sha" == "${ROCSHMEM_PACKAGE_SHA:-$source_sha}" ]] || {
        echo 'ERROR: source commit does not match ROCSHMEM_PACKAGE_SHA' >&2; return 1;
    }

    dtk_dir="$(readlink -f /opt/dtk)"
    dtk_version_text="$(head -n 1 /opt/dtk/.dtk_version)"
    if [[ ! "$dtk_version_text" =~ ^DTK-([0-9]{2})\.([0-9]{2})([^0-9]|$) ]]; then
        echo "ERROR: invalid DTK version in /opt/dtk/.dtk_version: $dtk_version_text" >&2
        return 1
    fi
    export ROCSHMEM_PACKAGE_DTK_VERSION="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
    echo "Detected DTK version: $ROCSHMEM_PACKAGE_DTK_VERSION"
    export USER=root
    set +u
    # shellcheck disable=SC1091
    source /opt/dtk/env.sh
    set -u
    [[ "$(readlink -f "$(command -v hipcc)")" == "$dtk_dir/"* ]] || {
        echo 'ERROR: hipcc does not resolve to the DTK in /opt/dtk' >&2; return 1;
    }
    export PATH="/opt/dtk/llvm/bin:/opt/dtk/bin:/opt/mpi/bin:${PATH}"
    command -v llvm-ar
    /opt/mpi/bin/mpicxx --version
    export LD_LIBRARY_PATH="/opt/mpi/lib:/opt/hwloc/lib:${LD_LIBRARY_PATH:-}"
    shca_library="$(ldconfig -p | awk '$1 == "libshca.so" && !found { print $NF; found = 1 }')"
    if [[ ! -s /usr/include/infiniband/shca_dv.h || ! -s "$shca_library" ]] || ! python3 -c 'import yaml'; then
        echo 'ERROR: build dependencies missing; run bash prepare_env.sh first' >&2
        return 1
    fi

    mkdir "$work_dir/build"
    cd "$work_dir/build"
    export ASAN=OFF BUILD_TYPE=Release INSTALL_PREFIX=/opt/rocshmem TZ=UTC-8
    DESTDIR="$work_dir/install" bash "$source_dir/scripts/build_configs/gda_mlx5_shca"
    grep -qx 'USE_GDA:BOOL=ON' CMakeCache.txt
    grep -qx 'GDA_MLX5:BOOL=ON' CMakeCache.txt
    grep -qx 'GDA_SHCA:BOOL=ON' CMakeCache.txt

    local upstream_version expected_filename
    upstream_version="$(sed -n 's/^set(CPACK_PACKAGE_VERSION "\([^"]*\)")$/\1/p' CPackConfig.cmake)"
    expected_filename="$(sed -n 's/^set(CPACK_PACKAGE_FILE_NAME "\([^"]*\)")$/\1/p' CPackConfig.cmake)"
    [[ -n "$upstream_version" && -n "$expected_filename" ]] || {
        echo 'ERROR: generated CPack package identity is missing' >&2; return 1;
    }
    expected_filename+='.run'
    test -s MakeRunPackage.cmake
    test -s rocshmem.run.stub
    # The project's post-build hook appends its installer stub to the TGZ.
    cpack --config "$PWD/CPackConfig.cmake" -G TGZ \
        -D "CPACK_POST_BUILD_SCRIPTS=$PWD/MakeRunPackage.cmake" \
        -D CPACK_PACKAGING_INSTALL_PREFIX=/opt/rocshmem \
        -D CPACK_INCLUDE_TOPLEVEL_DIRECTORY=ON \
        -D CPACK_MONOLITHIC_INSTALL=ON \
        -D CPACK_STRIP_FILES=OFF \
        -B "$work_dir/package"

    local run_files installer
    shopt -s nullglob
    run_files=("$work_dir/package/"*.run)
    [[ "${#run_files[@]}" -eq 1 ]] || { echo 'ERROR: expected one monolithic RUN'; return 1; }
    installer="${run_files[0]}"
    [[ "$(basename "$installer")" == "$expected_filename" ]]
    validate_run_package "$installer" "$work_dir/inspect"

    mkdir "$work_dir/artifacts"
    install -m 0755 "$installer" "$work_dir/artifacts/$expected_filename"
    {
        printf 'commit=%s\nrun_id=%s\nrun_attempt=%s\n' \
            "$source_sha" "${GITHUB_RUN_ID:-}" "${GITHUB_RUN_ATTEMPT:-}"
        printf 'package_format=run\npackage_filename=%s\nupstream_version=%s\n' "$expected_filename" "$upstream_version"
        printf 'dtk_version=%s\ndtk_directory=%s\n' "$ROCSHMEM_PACKAGE_DTK_VERSION" "$dtk_dir"
        printf 'build_timezone=UTC+08:00\n'
        printf 'build_config=scripts/build_configs/gda_mlx5_shca\nstrip=OFF\narchitecture=%s\n' "$(uname -m)"
        cat /etc/os-release
        hipcc --version
        /opt/mpi/bin/mpiexec --version
        cmake --version
        rpm -q shca-tools
        sha256sum /usr/include/infiniband/shca_dv.h "$shca_library"
    } > "$work_dir/artifacts/build-info.txt"
    cd "$work_dir/artifacts"
    sha256sum ./*.run > SHA256SUMS
    sha256sum --check SHA256SUMS
    if [[ -z "$output_dir" ]]; then
        mkdir -p "$source_dir/build"
        output_dir="$(mktemp -d "$source_dir/build/packages.XXXXXX")"
    else
        mkdir -- "$output_dir"
    fi
    cp -- ./*.run SHA256SUMS build-info.txt "$output_dir/"
    printf 'Package directory: %s\n' "$output_dir"
)

# Allow the focused local tests to load helpers without starting CI or Docker.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

if [[ "$#" -eq 0 ]]; then
    if [[ ! -f /.dockerenv && ! -f /run/.containerenv && -z "${KUBERNETES_SERVICE_HOST:-}" ]]; then
        echo 'ERROR: run bash build_package.sh inside the DTK container' >&2
        exit 1
    fi
    build_package
    exit 0
fi

if [[ "${1:-}" == __ci_build ]]; then
    : "${KUBERNETES_SERVICE_HOST:?expected a build pod}"
    : "${MN_STAGE:?}" "${ROCSHMEM_PACKAGE_SHA:?}"
    # Keep the build output on shared storage before Kubernetes can rotate its logs.
    (
        bash "$MN_STAGE/prepare_env.sh"
        ROCSHMEM_PACKAGE_BUNDLE="$MN_STAGE/source.bundle" \
            ROCSHMEM_PACKAGE_OUTPUT=/tmp/rocshmem-run-artifacts \
            bash "$MN_STAGE/build_package.sh"
        package_stage="$(mktemp -d "$MN_STAGE/.packages.XXXXXX")"
        cp -R /tmp/rocshmem-run-artifacts/. "$package_stage/"
        mv -T "$package_stage" "$MN_STAGE/packages"
    ) 2>&1 | tee -- "$MN_STAGE/build.log"
    exit 0
fi

if [[ "$#" -ne 1 || "$1" != --docker ]]; then
    echo "Usage: bash $0 [--docker]" >&2
    exit 2
fi

for required in ROCSHMEM_CI_IMAGE PIP_INDEX_URL \
    ROCSHMEM_PACKAGE_SHA \
    ROCSHMEM_PACKAGE_ROOT \
    GITHUB_RUN_ID GITHUB_RUN_ATTEMPT; do
    [[ -n "${!required:-}" ]] || { echo "ERROR: missing ${required}" >&2; exit 1; }
done
[[ "$(hostname)" == github-nmz1 ]]
[[ "$ROCSHMEM_PACKAGE_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git rev-parse HEAD)" == "$ROCSHMEM_PACKAGE_SHA" ]]
[[ "$(git rev-parse --is-shallow-repository)" == false ]]
mkdir -p "$ROCSHMEM_PACKAGE_ROOT/logs"
exec > >(tee "$ROCSHMEM_PACKAGE_ROOT/logs/package.log") 2>&1

# Same primary-node lock as the existing two-node CI / Mooncake jobs.
exec 9>/tmp/mooncake-hcu-cross-node.lock
flock -w 900 9 || { echo 'ERROR: timed out waiting for nmz1 CI lock'; exit 1; }
task_dir="$(mktemp -d "${RUNNER_TEMP:-/tmp}/rocshmem-package.XXXXXX")"
container_name="rocshmem-run-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}-$$"
container_created=false
cleanup() {
    local rc=$?
    trap - EXIT
    if [[ "$container_created" == true ]]; then
        docker logs "$container_name" > "$ROCSHMEM_PACKAGE_ROOT/logs/container.log" 2>&1 || true
        docker rm -f "$container_name" || true
    fi
    # Only remove this invocation's known file and then its empty directory.
    rm -f -- "$task_dir/source.bundle" || true
    rmdir -- "$task_dir" || true
    echo "Packaging exit code: $rc"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git bundle create "$task_dir/source.bundle" HEAD
image_id="$(package_image_id "$ROCSHMEM_CI_IMAGE")"
docker image inspect --format '{{json .RepoDigests}}' "$image_id" > "$ROCSHMEM_PACKAGE_ROOT/logs/image-digests.json"
docker create --name "$container_name" --user root \
    --ulimit memlock=-1:-1 --shm-size=32g --privileged \
    --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri/ \
    --network=host --ipc=host --group-add video \
    -v /opt/hyhal:/opt/hyhal:ro \
    -e ROCSHMEM_CI_ROCKY_REPO -e SHCA_TOOLS_RPM_BASE_URL \
    -e ROCSHMEM_PACKAGE_BUNDLE=/tmp/rocshmem-source.bundle \
    -e ROCSHMEM_PACKAGE_OUTPUT=/tmp/rocshmem-run-artifacts \
    -e ROCSHMEM_PACKAGE_SHA \
    -e GITHUB_RUN_ID -e GITHUB_RUN_ATTEMPT -e PIP_INDEX_URL \
    "$image_id" tail -f /dev/null
container_created=true
docker start "$container_name"
docker cp "$task_dir/source.bundle" "$container_name:/tmp/rocshmem-source.bundle"
docker cp scripts/ci/build_package.sh "$container_name:/tmp/build_package.sh"
docker cp scripts/ci/prepare_env.sh "$container_name:/tmp/prepare_env.sh"
timeout --signal=TERM --kill-after=30s 6000s \
    docker exec "$container_name" bash -ec 'bash /tmp/prepare_env.sh && bash /tmp/build_package.sh'
mkdir -p "$ROCSHMEM_PACKAGE_ROOT/packages"
docker cp "$container_name:/tmp/rocshmem-run-artifacts/." "$ROCSHMEM_PACKAGE_ROOT/packages/"
printf 'image=%s\nimage_id=%s\n' "$ROCSHMEM_CI_IMAGE" "$image_id" >> "$ROCSHMEM_PACKAGE_ROOT/packages/build-info.txt"
cp "$ROCSHMEM_PACKAGE_ROOT/logs/image-digests.json" "$ROCSHMEM_PACKAGE_ROOT/packages/"
