#!/bin/bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
    cat << EOF
Usage: $(basename "$0") <label> --host <host_spec>

Labels:
  quick|smoke    Quick smoke tests (IPC + GDA)
  standard       Standard tests (IPC + GDA)
  pr             pr tests (IPC + GDA + RO)
  comprehensive  Comprehensive tests (IPC + GDA + RO)
  nightly        nightly tests (IPC + GDA + RO)
  full           Full tests (IPC + GDA + RO)

Options:
  --host         MPI host specification for GDA tests (required)
                 Example: --host host1,host2
  --limit-ranks <single,multi>
                 Set rank limits for single-host and multi-host tests
                 Example: --limit-ranks 4,8
  --topo         Topology config file for GDA backend (optional)
                 Forwarded to ranks via -x ROCSHMEM_TOPO_FILE_FORCE
                 Example: --topo path/to/topo.config
  --ib-gid-index IB GID index forwarded to ROCSHMEM_IB_GID_INDEX and
                 UCX_IB_GID_INDEX (optional, Default: 1)
                 Example: --ib-gid-index 3
  --extra-args   Additional MPI arguments(optional)
                 Example: --extra-args "-x PATH"

Environment Variables:
  ROCSHMEM_TEST_DIR          ctest directory (Default: /opt/rocshmem/bin/rocshmem)
  ROCSHMEM_TEST_LOG_DIR      Log directory for both ctest and per-test logs (Default: $(pwd)/test_logs)

Examples:
  $(basename "$0") quick --host host1,host2
  $(basename "$0") standard --host host1,host2
  $(basename "$0") quick --host host1,host2 --topo path/to/topo.config
  $(basename "$0") quick --host host1,host2 --ib-gid-index 3
  ROCSHMEM_TEST_LOG_DIR=/tmp/rocshmem_logs $(basename "$0") quick --host host1,host2
EOF
    exit 1
}

if [[ $# -lt 1 ]]; then
    usage
fi

LABEL=$(echo "$1" | tr '[:upper:]' '[:lower:]')
shift

# Validate label early to prevent path traversal in LOG_PREFIX
case "$LABEL" in
    quick|smoke|standard|pr|comprehensive|nightly|full) ;;
    *) echo "Error: Unknown label '$LABEL'" >&2; usage ;;
esac

HOST_SPEC=""
TOPO_FILE=""
IB_GID_INDEX=1
EXTRA_MPI_ARGS=""
SINGLE_RANK_LIMIT=""
MULTI_RANK_LIMIT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host)
            [[ -z "${2:-}" ]] && { echo "Error: --host requires an argument" >&2; usage; }
            HOST_SPEC="$2"
            shift 2
            ;;
        --limit-ranks)
            if [[ ! "${2:-}" =~ ^([1-9][0-9]*),([1-9][0-9]*)$ ]]; then
                echo "Error: --limit-ranks requires two positive integers, e.g. 4,8" >&2
                usage
            fi
            SINGLE_RANK_LIMIT="${BASH_REMATCH[1]}"
            MULTI_RANK_LIMIT="${BASH_REMATCH[2]}"
            shift 2
            ;;
        --topo)
            [[ -z "${2:-}" ]] && { echo "Error: --topo requires an argument" >&2; usage; }
            TOPO_FILE="$2"
            shift 2
            ;;
        --ib-gid-index)
            [[ -z "${2:-}" ]] && { echo "Error: --ib-gid-index requires an argument" >&2; usage; }
            IB_GID_INDEX="$2"
            shift 2
            ;;
        --extra-args)
            [[ -z "${2:-}" ]] && { echo "Error: --extra-args requires an argument" >&2; usage; }
            EXTRA_MPI_ARGS="$2"
            shift 2
            ;;
        *)
            echo "Error: Unknown option: $1" >&2
            usage
            ;;
    esac
done

if [[ -z "$HOST_SPEC" ]]; then
    echo "Error: --host is required (GDA tests need multi-node MPI)" >&2
    usage
fi

TEST_DIR=${ROCSHMEM_TEST_DIR:-/opt/rocshmem/bin/rocshmem}
LOG_DIR_ROOT=${ROCSHMEM_TEST_LOG_DIR:-$(pwd)/test_logs}
mkdir -p "$LOG_DIR_ROOT"
# Convert to absolute path: ctest --test-dir changes CWD, so test_wrapper.sh
# would resolve relative LOG_DIR against the install dir, not the caller's CWD
LOG_DIR_ROOT=$(cd "$LOG_DIR_ROOT" && pwd)

# Per-run subdirectory keyed by timestamp so different runs don't overwrite each other
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$LOG_DIR_ROOT/${LABEL}_${TIMESTAMP}"
mkdir -p "$LOG_DIR"
export ROCSHMEM_TEST_LOG_DIR="$LOG_DIR"
LOG_PREFIX="$LOG_DIR/${LABEL}_${TIMESTAMP}"

# Resolve --topo to an absolute path (MPI -x forwards to remote ranks with different CWD)
TOPO_PARAM=""
if [[ -n "$TOPO_FILE" ]]; then
    [[ -f "$TOPO_FILE" ]] || { echo "Error: topo file not found: $TOPO_FILE" >&2; exit 1; }
    TOPO_FILE=$(readlink -f "$TOPO_FILE")
    TOPO_PARAM="-x ROCSHMEM_TOPO_FILE_FORCE=$TOPO_FILE"
fi

echo "=========================================="
echo "rocSHMEM CTest Runner"
echo "Label: $LABEL"
echo "Test Dir: $TEST_DIR"
echo "Host Spec: $HOST_SPEC"
echo "Log Dir: $LOG_DIR"
[[ -n "$TOPO_FILE" ]] && echo "Topo File: $TOPO_FILE"
echo "Timestamp: $(date)"
echo "=========================================="

# MPI host spec (required for GDA multi-node tests)
HOST_PARAM="--host $HOST_SPEC"
IFS=',' read -r -a MPI_HOSTS <<< "$HOST_SPEC"

# IB GID index: forward via -x for multi-node propagation; shared by ROCSHMEM & UCX
# Validate to prevent MPI param injection (must be numeric)
[[ "$IB_GID_INDEX" =~ ^[0-9]+$ ]] || { echo "Error: --ib-gid-index must be numeric, got '$IB_GID_INDEX'" >&2; exit 1; }
IB_GID_PARAMS="-x ROCSHMEM_IB_GID_INDEX=$IB_GID_INDEX -x UCX_IB_GID_INDEX=$IB_GID_INDEX"

# Common MPI params shared by all backends
COMMON_MPI="--allow-run-as-root \
-x ROCSHMEM_HEAP_SIZE=10737418240 \
-x ROCSHMEM_MAX_NUM_CONTEXTS=64 \
-x ROCSHMEM_GDR_DISABLE_XDP=1 \
--mca coll_hcoll_enable 0 \
-x UCX_WARN_UNUSED_ENV_VARS=n \
-x ROCM_PATH -x LD_LIBRARY_PATH -x PATH \
$IB_GID_PARAMS \
--map-by numa \
$EXTRA_MPI_ARGS"

# Per-backend MPI params
MPI_PARAMS_IPC="$COMMON_MPI -x ROCSHMEM_BACKEND=ipc --mca pml ob1 --mca btl self,sm"
MPI_PARAMS_GDA="$COMMON_MPI -x ROCSHMEM_BACKEND=gda $HOST_PARAM $TOPO_PARAM"
MPI_PARAMS_RO="$COMMON_MPI -mca pml ucx -mca osc ucx -x ROCSHMEM_BACKEND=ro $HOST_PARAM"

# Label config: CTEST_LABEL, BACKENDS, EXTRA_ARGS array
parse_label() {
    CTEST_LABEL="$1"
    case "$1" in
        quick|smoke|standard)
            BACKENDS="ipc gda"; EXTRA_ARGS=(-R '_uuid$') ;;
        pr|comprehensive|nightly|full)
            # RO backend is not currently supported in the test matrix
            BACKENDS="ipc gda"; EXTRA_ARGS=(-R '_uuid$') ;;
        *)
            echo "Error: Unknown label '$1'" >&2; usage ;;
    esac
}

# Match longer numbers and equal-length numbers whose first differing digit is larger.
rank_exclusion() {
    local limit=$1 suffix="" digit i
    local pattern=""
    for ((i=${#limit}-1; i>=0; i--)); do
        digit=${limit:i:1}
        if ((digit < 9)); then
            pattern+="|${limit:0:i}[$((digit + 1))-9]$suffix"
        fi
        suffix+='[0-9]'
    done
    printf '_n([1-9]%s+%s)(_|$)' "$suffix" "$pattern"
}

# Run one backend: run_backend <backend> <mpi_params> <ctest_label> <extra_args...>
run_backend() {
    local backend=$1 mpi_params=$2 ctest_label=$3
    shift 3
    local -a extra=("$@")
    local excluded='^unit'
    if [[ -n "$SINGLE_RANK_LIMIT" ]]; then
        if [[ "$backend" != ipc && ${#MPI_HOSTS[@]} -gt 1 ]]; then
            excluded+="|$(rank_exclusion "$MULTI_RANK_LIMIT")"
        else
            excluded+="|$(rank_exclusion "$SINGLE_RANK_LIMIT")"
        fi
    fi
    extra+=(-E "$excluded")
    local log="${LOG_PREFIX}_${backend}_${ctest_label}.log"

    echo ""
    echo "====== [${backend^^}] Running ${ctest_label^} Tests ======"
    echo "[COMMAND] ROCSHMEM_TEST_MPI_PARAMS=\"$mpi_params\" ctest -L $ctest_label ${extra[*]} --test-dir $TEST_DIR --output-on-failure"

    local result=0
    ROCSHMEM_BACKEND="$backend" \
    ROCSHMEM_TEST_MPI_PARAMS="$mpi_params" \
        ctest -L "$ctest_label" "${extra[@]}" --test-dir "$TEST_DIR" --output-on-failure 2>&1 \
        | tee "$log" || result=$?

    if [[ $result -eq 0 ]]; then
        echo "✅ ${backend^^} ${ctest_label^} PASSED"
    else
        echo "❌ ${backend^^} ${ctest_label^} FAILED (exit code: $result)"
    fi
    return $result
}

# Print summary: print_summary <title> <name1> <result1> [name2 result2 ...]
print_summary() {
    local title=$1 overall=0; shift
    echo ""
    echo "=========================================="
    echo "Test Summary ($title)"
    echo "=========================================="
    while [[ $# -gt 0 ]]; do
        printf "%-14s: %s\n" "$1" "$([ $2 -eq 0 ] && echo '✅ PASSED' || echo '❌ FAILED')"
        [[ $2 -ne 0 ]] && overall=1
        shift 2
    done
    echo "=========================================="
    return $overall
}

parse_label "$LABEL"

echo ""
echo "[INFO] Running ${CTEST_LABEL^^} suite (backends: ${BACKENDS// /, })"
echo ""

declare -A MPI_PARAMS=( [ipc]="$MPI_PARAMS_IPC" [gda]="$MPI_PARAMS_GDA" [ro]="$MPI_PARAMS_RO" )
declare -A RESULTS

for be in $BACKENDS; do
    # run test
    run_backend "$be" "${MPI_PARAMS[$be]}" "$CTEST_LABEL" "${EXTRA_ARGS[@]}" || RESULTS[$be]=$?
    [[ -z "${RESULTS[$be]:-}" ]] && RESULTS[$be]=0
done

# Build summary args
SUMMARY_ARGS=""
for be in $BACKENDS; do
    SUMMARY_ARGS+=" ${be^^} ${RESULTS[$be]}"
done

print_summary "$CTEST_LABEL" $SUMMARY_ARGS
exit $?
