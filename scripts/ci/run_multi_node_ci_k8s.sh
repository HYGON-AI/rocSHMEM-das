#!/usr/bin/env bash
# rocSHMEM 双机 CI —— K8s 原生版 worker
#
# 与 run_multi_node_ci.sh 的区别：pod 本身就是那个"CI 容器"，因此不再
# docker run / docker cp，构建与测试直接在 pod 内执行。
#
# 环境变量（由 dispatcher 注入）：
#   NODE_RANK 本节点序号(0/1..)   MN_NAME job 名   MN_SUBDOMAIN headless svc 名
#   MN_NAMESPACE 命名空间        MN_SRC 源码 tar  MN_RUN_ID 运行号
#   MN_SUITE standard|full       MN_CARDS 本 pod 申请的卡数
set -Eeuo pipefail

: "${NODE_RANK:?}" "${MN_NAME:?}"
: "${MN_RUN_ID:?}" "${MN_SRC:?}" "${MY_POD_IP:?}"
MN_SUITE="${MN_SUITE:-standard}"
MN_CARDS="${MN_CARDS:-}"
# 共享暂存目录：放源码 tar、podIP 会合文件、ready/done/fail 标记、日志
STAGE="${MN_STAGE:-/ci_public/mn/rocshmem-${MN_RUN_ID}}"
SSH_PORT="${MN_SSH_PORT:-2222}"
GID_INDEX="${ROCSHMEM_CI_GID_INDEX:-3}"
H0="${MN_NAME}-w0"
H1="${MN_NAME}-w1"
IP0=""
IP1=""

log() { printf '[w%s %s] %s\n' "$NODE_RANK" "$(date -u +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*"; mkdir -p "$STAGE" 2>/dev/null && touch "$STAGE/fail" || true; exit 1; }

activate_dtk() {
    export USER=root
    set +u
    # shellcheck disable=SC1091
    source /opt/dtk/env.sh
    set -u
    export PATH="/opt/dtk/llvm/bin:/opt/dtk/bin:/opt/mpi/bin:${PATH}"
    export LD_LIBRARY_PATH="/opt/mpi/lib:/opt/hwloc/lib:${LD_LIBRARY_PATH:-}"
}

install_deps() {
    # shellcheck disable=SC1091
    source /etc/os-release
    if [[ "${ID:-}" == rocky ]]; then
        local -a opts=(--setopt=install_weak_deps=False)
        local directory repo
        if [[ -n "${ROCSHMEM_CI_ROCKY_REPO:-}" ]]; then
            echo "Rocky Linux yum mirror: $ROCSHMEM_CI_ROCKY_REPO"
            for directory in BaseOS AppStream extras PowerTools; do
                repo="${directory,,}"
                opts+=(
                    "--setopt=${repo}.mirrorlist="
                    "--setopt=${repo}.metalink="
                    "--setopt=${repo}.baseurl=${ROCSHMEM_CI_ROCKY_REPO%/}/${directory}/x86_64/os/"
                )
            done
        fi
        yum "${opts[@]}" install -y ca-certificates openssh-clients openssh-server \
            iproute procps-ng tar rdma-core rdma-core-devel libibverbs-utils numactl-devel
        rpm -q rdma-core rdma-core-devel libibverbs-utils >/dev/null
    else
        export DEBIAN_FRONTEND=noninteractive
        apt-get update
        apt-get install -y --no-install-recommends ca-certificates openssh-client \
            openssh-server iproute2 procps tar rdma-core libibverbs-dev ibverbs-utils libnuma-dev
    fi
    activate_dtk
    python3 -c 'import yaml' 2>/dev/null || python3 -m pip install pyyaml >/dev/null
}

# 只把本 pod 真正可见（/dev/dri/renderD* 已挂进来）的 GPU 写进 topology。
# 这样"申请 N 卡就用 N 卡"，一旦节点把未分配的卡也暴露进来会直接被断言拦住。
generate_topology() {
    local nic_name="$1" nic_index="$2"
    local dev bdf node_path gpu_id location_raw domain_raw location_id domain_id
    local bus device function
    declare -A visible=()
    for dev in /dev/dri/renderD*; do
        [[ -e "$dev" ]] || continue
        bdf="$(basename "$(readlink -f "/sys/class/drm/$(basename "$dev")/device" 2>/dev/null)" 2>/dev/null || true)"
        [[ -n "$bdf" ]] && visible["$bdf"]=1
    done
    [[ ${#visible[@]} -gt 0 ]] || die "pod 里看不到任何 /dev/dri/renderD* 设备"

    {
        for node_path in /sys/class/kfd/kfd/topology/nodes/*; do
            gpu_id="$(cat "${node_path}/gpu_id" 2>/dev/null || echo 0)"
            [[ "$gpu_id" != 0 ]] || continue
            location_raw="$(awk '$1 == "location_id" { print $2; exit }' "${node_path}/properties")"
            domain_raw="$(awk '$1 == "domain" { print $2; exit }' "${node_path}/properties")"
            [[ -n "$location_raw" ]] || continue
            domain_raw="${domain_raw:-0}"
            if [[ "$location_raw" == 0x* ]]; then location_id=$((location_raw)); else location_id=$((10#$location_raw)); fi
            if [[ "$domain_raw" == 0x* ]]; then domain_id=$((domain_raw)); else domain_id=$((10#$domain_raw)); fi
            bus=$(((location_id >> 8) & 0xff))
            device=$(((location_id >> 3) & 0x1f))
            function=$((location_id & 0x7))
            bdf="$(printf '%04x:%02x:%02x.%x' "$domain_id" "$bus" "$device" "$function")"
            [[ -n "${visible[$bdf]:-}" ]] || continue
            printf '%s %s %s\n' "$bdf" "$nic_name" "$nic_index"
        done
    } | sort -u > /home/topo.config

    local gpus
    gpus="$(wc -l < /home/topo.config)"
    cat /home/topo.config
    if [[ -n "$MN_CARDS" ]]; then
        [[ "$gpus" -eq "$MN_CARDS" ]] || \
            die "节点暴露了 ${gpus} 张卡，但本 pod 只申请了 ${MN_CARDS} 张（禁止超用，检查 device plugin / 卡请求数）"
    fi
    [[ "$gpus" -eq 8 || -n "$MN_CARDS" ]] || die "topology 期望 8 张卡，实际 ${gpus}"
    while read -r gpu_bdf cfg_nic cfg_index; do
        [[ -e "/sys/bus/pci/devices/${gpu_bdf}" ]] || die "topology 中的 GPU ${gpu_bdf} 不存在"
        [[ "$cfg_nic" == "$nic_name" && "$cfg_index" == "$nic_index" ]] || \
            die "topology 中的 NIC 配置异常: ${cfg_nic}/${cfg_index}"
    done < /home/topo.config
}

setup_ssh() {
    # 私钥只在 pod 本地生成，绝不写到共享存储；共享目录里只交换公钥。
    install -d -m 0700 /root/.ssh /work/ssh
    [[ -f /work/ssh/id_ed25519 ]] || ssh-keygen -q -t ed25519 -N '' -f /work/ssh/id_ed25519

    local i
    cp /work/ssh/id_ed25519.pub "$STAGE/.pub-${NODE_RANK}.tmp"
    mv "$STAGE/.pub-${NODE_RANK}.tmp" "$STAGE/pub-${NODE_RANK}"

    # 两台都就绪才算齐（NFS 上文件可见 != 写完，必须能解析指纹）
    for i in $(seq 1 120); do
        if [[ -s "$STAGE/pub-0" && -s "$STAGE/pub-1" ]] &&            ssh-keygen -lf "$STAGE/pub-0" >/dev/null 2>&1 &&            ssh-keygen -lf "$STAGE/pub-1" >/dev/null 2>&1; then
            break
        fi
        sleep 2
    done
    ssh-keygen -lf "$STAGE/pub-0" >/dev/null 2>&1 && ssh-keygen -lf "$STAGE/pub-1" >/dev/null 2>&1         || die "等不到双方可用的 ssh 公钥"

    install -m 0600 /work/ssh/id_ed25519 /root/.ssh/id_ed25519
    cat "$STAGE/pub-0" "$STAGE/pub-1" > /root/.ssh/authorized_keys
    chmod 0600 /root/.ssh/authorized_keys
    rm -f "$STAGE/pub-0" "$STAGE/pub-1"

    cat > /root/.ssh/config <<EOF
Host ${H0} ${H1}
    User root
    Port ${SSH_PORT}
    IdentityFile /root/.ssh/id_ed25519
    IdentitiesOnly yes
    BatchMode yes
    ConnectTimeout 10
    StrictHostKeyChecking accept-new
    CheckHostIP no
EOF
    chmod 0600 /root/.ssh/config
    command -v sshd >/dev/null
    # sshd 经 PAM 的 pam_limits 会把会话 memlock 重置回 64KB，会让经 ssh
    # 拉起的对端 rank 锁不住内存池，所以起 sshd 前先把这个模块注释掉。
    for pam in /etc/pam.d/sshd /etc/pam.d/sshd.d/*; do
        [[ -f "$pam" ]] || continue
        sed -i -E 's|^([[:space:]]*session[[:space:]]+.*pam_limits[.]so)|#|' "$pam" 2>/dev/null || true
    done
    ssh-keygen -A >/dev/null 2>&1
    install -d -m 0755 /run/sshd
    pkill -f "sshd -p ${SSH_PORT}" >/dev/null 2>&1 || true
    /usr/sbin/sshd -p "$SSH_PORT"
    log "sshd 已在 :${SSH_PORT} 启动（私钥仅在本 pod 内）"
}

setup_addressing() {
    # 不用集群 DNS 会合：同一 job 名重试时 headless Service 的 EndpointSlice 可能
    # 还留着上一轮 pod 的记录，head -1 会抓到旧 IP —— 后果是 ssh 连回自己、
    # 双机悄悄退化成单机。改成用共享目录交换各 rank 的真实 podIP。
    mkdir -p "$STAGE"
    printf '%s\n' "$MY_POD_IP" > "$STAGE/.ip-${NODE_RANK}.tmp"
    mv "$STAGE/.ip-${NODE_RANK}.tmp" "$STAGE/ip-${NODE_RANK}"
    local i ip0="" ip1=""
    for i in $(seq 1 120); do
        ip0="$(cat "$STAGE/ip-0" 2>/dev/null || true)"
        ip1="$(cat "$STAGE/ip-1" 2>/dev/null || true)"
        [[ -n "$ip0" && -n "$ip1" ]] && break
        sleep 2
    done
    [[ -n "$ip0" && -n "$ip1" ]] || die "等不到双方 podIP（ip-0=${ip0:-空} ip-1=${ip1:-空}）"
    [[ "$ip0" != "$ip1" ]] || die "两个 rank 落到同一 IP ${ip0}，双机会退化成单机"
    [[ "$MY_POD_IP" == "$ip0" || "$MY_POD_IP" == "$ip1" ]] || die "自身 IP ${MY_POD_IP} 不在会合结果中"
    IP0="$ip0"; IP1="$ip1"
    log "addressing: ${H0}=${ip0} ${H1}=${ip1} self=${MY_POD_IP}"

    grep -v -e " ${H0}\$" -e " ${H1}\$" /etc/hosts > /tmp/h.new 2>/dev/null || :
    printf '%s %s\n%s %s\n' "$ip0" "$H0" "$ip1" "$H1" >> /tmp/h.new
    cat /tmp/h.new > /etc/hosts || die "写 /etc/hosts 失败"
    rm -f /tmp/h.new

    # 注意 pipefail：最后一个 IB 口若非 ACTIVE，grep 返回 1 会让赋值整体失败
    NIC="$(for d in /sys/class/infiniband/*; do
              [[ -f "$d/ports/1/state" ]] || continue
              grep -q ACTIVE "$d/ports/1/state" && basename "$d"
           done | head -1 || true)"
    [[ -n "${NIC:-}" ]] || die "没有 ACTIVE 的 IB 口"
    NIC_INDEX="${NIC##*_}"
    log "NIC=${NIC} index=${NIC_INDEX}"
}

build() {
    log "构建开始"
    rm -rf /home/rocSHMEM-das /opt/rocshmem
    install -d /home/rocSHMEM-das
    tar -xf "$MN_SRC" -C /home/rocSHMEM-das
    install -d /home/rocSHMEM-das/build
    cd /home/rocSHMEM-das/build
    ../scripts/build_configs/gda_mlx5
    local rel
    for rel in bin share/rocshmem; do
        [[ -x "/opt/rocshmem/${rel}/rocshmem_functional_tests" ]] && {
            log "构建完成: /opt/rocshmem/${rel}/rocshmem_functional_tests"; return 0; }
    done
    die "rocshmem_functional_tests 未安装"
}

test_suite() {
    local binary
    for binary in /opt/rocshmem/bin/rocshmem_functional_tests /opt/rocshmem/share/rocshmem/rocshmem_functional_tests; do
        [[ -x "$binary" ]] && break
    done
    log "把主节点二进制同步到 ${H1}"
    scp -q "$binary" "${H1}:${binary}.new"
    ssh "${H1}" "install -m 0755 '${binary}.new' '${binary}' && rm -f '${binary}.new'"
    # 两节点必须跑同一份二进制，否则跨机结果不可信
    local mine theirs
    mine="$(sha256sum "$binary" | awk '{print $1}')"
    theirs="$(ssh "$H1" "sha256sum '$binary'" | awk '{print $1}')"
    [[ "$mine" == "$theirs" ]] || die "对端二进制 sha256 不一致（$mine vs $theirs）"
    log "两节点二进制一致（sha256=${mine:0:16}…）"

    # 库文件也要一致：两节点各自构建，版本漂移会让跨机结果不可信
    local libsum theirs_libsum
    libsum="$(find /opt/rocshmem -name '*.so*' -type f 2>/dev/null | sort | xargs -r sha256sum | sha256sum | awk '{print $1}')"
    theirs_libsum="$(ssh "$H1" "find /opt/rocshmem -name '*.so*' -type f 2>/dev/null | sort | xargs -r sha256sum | sha256sum | awk '{print \$1}'")"
    [[ -n "$libsum" && "$libsum" == "${theirs_libsum:-}" ]] ||         die "两节点 /opt/rocshmem 库文件不一致（${libsum:0:16} vs ${theirs_libsum:0:16}）"
    log "两节点库文件一致（sha256=${libsum:0:16}…）"

    # 关键校验：ssh 必须落到对端 pod，而不是连回自己（双机退化成单机的假通过）
    local peer_id
    peer_id="$(ssh "$H1" "cat /tmp/rank-id-1" 2>/dev/null || true)"
    [[ "$peer_id" == "$IP1" ]] || die "ssh ${H1} 落在 ${peer_id:-未知}，不是对端 pod（期望 ${IP1}）"
    log "ssh ${H1} 已确认落到对端 pod（${peer_id}）"

    log "跨机 mpirun 连通性检查"
    source /opt/dtk/env.sh
    /opt/mpi/bin/mpirun --host "${H0},${H1}" -np 2 --allow-run-as-root \
        --map-by ppr:1:node -x PATH -x LD_LIBRARY_PATH hostname || die "跨机 mpirun 失败"

    ulimit -l unlimited 2>/dev/null || true
    log "运行 ${MN_SUITE} 套件（memlock=$(ulimit -l)）"
    export ROCSHMEM_TEST_DIR=/opt/rocshmem/bin/rocshmem
    export ROCSHMEM_TEST_LOG_DIR=/patch/test_log
    mkdir -p /patch/test_log
    /opt/rocshmem/share/rocshmem/run_ctest.sh "$MN_SUITE" \
        --host "${H0},${H1}" --topo /home/topo.config --ib-gid-index "$GID_INDEX"
}

collect_logs() {
    local dst="$STAGE/logs-${NODE_RANK}"
    mkdir -p "$dst" 2>/dev/null || return 0
    cp -a /patch/test_log/. "$dst/" 2>/dev/null || true
    cp -a /tmp/*.log "$dst/" 2>/dev/null || true
    log "测试日志已归档到 ${dst}（$(find "$dst" -name '*.log' 2>/dev/null | wc -l) 个文件）"
}

main() {
    log "rank=${NODE_RANK} job=${MN_NAME} suite=${MN_SUITE} stage=${STAGE}"
    trap collect_logs EXIT
    rm -f "$STAGE/ready-${NODE_RANK}" 2>/dev/null || true
    printf '%s
' "$MY_POD_IP" > /tmp/rank-id-${NODE_RANK}
    # 等价于仓库 CI 的 docker run --ulimit memlock=-1:-1。必须在起 sshd 之前做，
    # 否则经 ssh 拉起的对端进程仍受默认 memlock 限制，rocSHMEM 会报
    # "Failed to lock memory pool ... 0x1008 rocm_memory_lock_to_fine_grain"。
    ulimit -l unlimited 2>/dev/null || log "WARN: 无法提升 memlock 上限"
    ulimit -n 65536 2>/dev/null || true
    log "ulimit: memlock=$(ulimit -l) nofile=$(ulimit -n)"
    setup_addressing
    install_deps
    generate_topology "$NIC" "$NIC_INDEX"
    setup_ssh
    build
    touch "$STAGE/ready-${NODE_RANK}"

    if [[ "$NODE_RANK" != "0" ]]; then
        log "构建完成，等待 rank0 发起测试"
        local i
        for i in $(seq 1 1440); do
            [[ -f "$STAGE/done" ]] && { log "对端测试通过"; exit 0; }
            [[ -f "$STAGE/fail" ]] && { log "对端测试失败"; exit 1; }
            sleep 10
        done
        die "等待 rank0 超时"
    fi

    local i
    for i in $(seq 1 1080); do
        [[ -f "$STAGE/ready-1" ]] && break
        [[ -f "$STAGE/fail" ]] && die "对端准备失败"
        sleep 10
    done
    [[ -f "$STAGE/ready-1" ]] || die "等对端就绪超时"

    if test_suite; then
        touch "$STAGE/done"
        log "双机 ${MN_SUITE} 套件通过"
    else
        touch "$STAGE/fail"
        die "测试失败"
    fi
}

main "$@"
