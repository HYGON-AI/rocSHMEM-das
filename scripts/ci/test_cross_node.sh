#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -Eeuo pipefail

# The GitHub runner schedules the job. Worker pods run the test path below.
if [[ "${1:-}" == dispatch && "${MN_CARDS:-}" == "4" ]]; then
    printf -v MN_CMD 'export %q; ' \
        "MN_STAGE=${MN_STAGE}" \
        "MN_SUITE=${MN_SUITE}" \
        "MN_PACKAGE_DIR=${MN_PACKAGE_DIR}" \
        "PIP_INDEX_URL=${PIP_INDEX_URL}" \
        "SHCA_TOOLS_RPM_BASE_URL=${SHCA_TOOLS_RPM_BASE_URL}" \
        "ROCSHMEM_CI_ROCKY_REPO=${ROCSHMEM_CI_ROCKY_REPO}" \
        "ROCSHMEM_CI_GID_INDEX=${ROCSHMEM_CI_GID_INDEX}" \
        "ROCSHMEM_CI_TEST_TIMEOUT=${ROCSHMEM_CI_TEST_TIMEOUT}"

    # MN_CMD is executed later inside each worker pod by mn-dispatch.py, so the
    # variables and quotes below must remain unexpanded and unescaped here.
    # shellcheck disable=SC2016,SC2089
    MN_CMD+='export MY_POD_IP="${MN_POD_IP:?}"; '
    # shellcheck disable=SC2016,SC2089
    MN_CMD+='exec bash "$MN_STAGE/test_cross_node.sh"'
    # shellcheck disable=SC2090
    export MN_CMD

    rc=0
    python3 /script/mn-dispatch.py || rc=$?

    for rank in 0 1; do
        if [[ -d "$MN_STAGE/logs-$rank" ]]; then
            cp -a "$MN_STAGE/logs-$rank" "$MN_LOG_DIR/"
        fi
    done

    exit "$rc"
fi
if [[ "${1:-}" == dispatch ]]; then
    exec python3 - <<'PYTHON'
"""多机 CI 调度器：在 ci-multinode 里创建两个 worker 的 Volcano Job，
等待完成，收集各 Pod 日志，清理，返回退出码。

测试模式固定使用两个节点，每节点默认 8 张卡（双机 16 卡）；可通过 MN_CARDS
覆盖（例如普通 PR CI 使用每节点 4 张卡，双机共 8 卡）。

环境变量：
  MN_CARDS              每个测试 worker 申请的卡数（由 workflow 从仓库变量传入，默认 8）
  CPU_KERNEL_NUM        每个测试 worker 的 CPU 请求和上限（未设置时分别为 32 和 64）
  TEST_MEMORY_REQUEST   每个测试 worker 的内存请求（默认 64Gi）
  TEST_MEMORY_LIMIT     每个测试 worker 的内存上限（默认 192Gi）
  TEST_RDMA_COUNT       每个测试 worker 的 RDMA 资源数（默认 1）
  MN_IMAGE              工作镜像
  MN_STAGE              本轮在共享存储上的暂存目录
  MN_LOG_DIR            调度器本地的日志目录
  MN_TIMEOUT            双机 worker 启动后的测试时限（默认 3600 秒）
  MN_PENDING_TIMEOUT    等待 worker 全部启动（排队等卡）的时限（未设置则不限制）
  MN_NAME               本轮唯一的 Volcano Job 名
  MN_NAMESPACE          目标命名空间（默认 ci-multinode）
"""
from http import HTTPStatus
import json
import os
from pathlib import Path
import re
import signal
import ssl
import sys
import time
import urllib.error
import urllib.request

API = os.environ.get("KUBE_API", "https://kubernetes.default.svc")
SA = "/var/run/secrets/kubernetes.io/serviceaccount"

NS = os.environ.get("MN_NAMESPACE", "ci-multinode")
NODE_SELECTOR = json.loads(os.environ.get("MN_NODE_SELECTOR") or
                           '{"ci.hygon.cn/hcu-model": "bw1100", "ci.hygon.cn/hcu-health": "ok"}')
HCU_RESOURCE = os.environ.get("MN_HCU_RESOURCE", "hygon.com/hcu")
RDMA_RESOURCE = os.environ.get("MN_RDMA_RESOURCE", "rdma/hca_shared_devices_a")
NODES = 2
CARDS = int(os.environ.get("MN_CARDS", "").strip() or "8")
CPU_KERNEL_NUM = os.environ.get("CPU_KERNEL_NUM", "").strip()
MEMORY_REQUEST = os.environ.get("TEST_MEMORY_REQUEST", "").strip() or "64Gi"
MEMORY_LIMIT = os.environ.get("TEST_MEMORY_LIMIT", "").strip() or "192Gi"
RDMA_COUNT = os.environ.get("TEST_RDMA_COUNT", "").strip() or "1"
IMAGE = os.environ.get("MN_IMAGE", "")
STAGE = os.environ.get("MN_STAGE", "")
TIMEOUT = int(os.environ.get("MN_TIMEOUT") or 3600)
PENDING_TIMEOUT = int(os.environ.get("MN_PENDING_TIMEOUT", "").strip() or "0")
NAME = os.environ.get("MN_NAME", "")
JOB_PATH = f"/apis/batch.volcano.sh/v1alpha1/namespaces/{NS}/jobs"
POD_PATH = f"/api/v1/namespaces/{NS}/pods"
WORKER_ENV = ("MN_STAGE", "MN_SUITE", "MN_PACKAGE_DIR", "PIP_INDEX_URL",
              "SHCA_TOOLS_RPM_BASE_URL", "ROCSHMEM_CI_ROCKY_REPO",
              "ROCSHMEM_CI_GID_INDEX", "ROCSHMEM_CI_TEST_TIMEOUT",
              "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")


def api(path, method="GET", body=None, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        API + path, data=data, method=method,
        headers={"Authorization": "Bearer " + (Path(SA) / "token").read_text().strip(),
                 "Accept": "application/json",
                 "Content-Type": "application/json"})
    try:
        return _do(req, raw)
    except urllib.error.HTTPError as e:
        # 把 apiserver 的错误体打出来，否则只看到 422/403 无法定位
        body = e.read().decode("utf-8", "replace")[:600]
        print("[dispatcher] API %s %s -> %s: %s" % (method, path, e.code, body), flush=True)
        raise


def _do(req, raw):
    with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context(cafile=os.path.join(SA, "ca.crt"))) as r:
        payload = r.read()
        if raw:
            return payload.decode("utf-8", "replace")
        return json.loads(payload or b"{}")


def task(i):
    task_spec = {
        "name": "w%d" % i,
        "replicas": 1,
        "template": {
            "metadata": {"labels": {"app": NAME}},
            "spec": {
                # worker 不需要访问 K8s API；不挂令牌，减少被测试代码利用的面
                "automountServiceAccountToken": False,
                "hostname": "%s-w%d" % (NAME, i),
                "hostNetwork": True,
                "dnsPolicy": "ClusterFirstWithHostNet",
                "restartPolicy": "Never",
                "nodeSelector": NODE_SELECTOR,
                "tolerations": [{"operator": "Exists"}],
                "affinity": {"podAntiAffinity": {
                    "requiredDuringSchedulingIgnoredDuringExecution": [{
                        "labelSelector": {"matchLabels": {"app": NAME}},
                        "topologyKey": "kubernetes.io/hostname",
                    }],
                }},
                "containers": [{
                    "name": "c",
                    "image": IMAGE,
                    "securityContext": {"privileged": True},
                    "env": [
                        {"name": "NODE_RANK", "value": str(i)},
                        {"name": "HSA_FORCE_FINE_GRAIN_PCIE", "value": "1"},
                        {"name": "MN_NAME", "value": NAME},
                        {"name": "MY_POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
                        {"name": "MN_CARDS", "value": str(CARDS)},
                    ] + [{"name": key, "value": os.environ.get(key, "")} for key in WORKER_ENV],
                    "command": ["bash", f"{STAGE}/test_cross_node.sh"],
                    "resources": {
                        "requests": {"cpu": CPU_KERNEL_NUM or "32", "memory": MEMORY_REQUEST,
                                     HCU_RESOURCE: str(CARDS),
                                     RDMA_RESOURCE: RDMA_COUNT},
                        "limits": {"cpu": CPU_KERNEL_NUM or "64", "memory": MEMORY_LIMIT,
                                   HCU_RESOURCE: str(CARDS),
                                   RDMA_RESOURCE: RDMA_COUNT},
                    },
                    "volumeMounts": [
                        {"name": "ci-public", "mountPath": "/ci_public"},
                        {"name": "shm", "mountPath": "/dev/shm"},
                    ],
                }],
                "volumes": [
                    {"name": "ci-public", "persistentVolumeClaim": {"claimName": "ci-public"}},
                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "32Gi"}},
                ],
            },
        },
    }
    return task_spec


def cleanup():
    try:
        api(f"{JOB_PATH}/{NAME}?propagationPolicy=Background", "DELETE")
        print(f"[dispatcher] 已删除 Volcano Job {NAME}", flush=True)
    except urllib.error.HTTPError as error:
        if error.code != HTTPStatus.NOT_FOUND:
            raise


def _on_signal(signum, _frame):
    raise SystemExit(128 + signum)


def container_resources(spec):
    return {container["name"]: container.get("resources", {}) for container in spec.get("containers", [])}


def pod_diagnostics(pod):
    status = pod["status"]
    return {
        "nodeName": pod.get("spec", {}).get("nodeName"),
        "resources": container_resources(pod.get("spec", {})),
        "phase": status.get("phase"),
        "reason": status.get("reason"),
        "message": status.get("message"),
        "conditions": status.get("conditions", []),
        "containers": [
            {"name": container["name"], "state": container.get("state", {})}
            for container in status.get("containerStatuses", [])
        ],
    }


def run_job():
    api(JOB_PATH, "POST", {
        "apiVersion": "batch.volcano.sh/v1alpha1", "kind": "Job",
        "metadata": {"name": NAME, "namespace": NS},
        "spec": {
            "minAvailable": NODES,
            "schedulerName": "volcano",
            "queue": os.environ.get("MN_QUEUE") or "ci-hcu",
            "tasks": [task(i) for i in range(NODES)],
        },
    })
    print("[dispatcher] submitted", flush=True)

    started_at = time.monotonic()
    deadline = None
    phase = ""
    ever_started = False
    states = []
    while deadline is None or time.monotonic() < deadline:
        st = api(f"{JOB_PATH}/{NAME}")
        phase = (st.get("status") or {}).get("state", {}).get("phase", "")
        pods = api(f"{POD_PATH}?labelSelector=app={NAME}")
        states = [(p["metadata"]["name"], p["status"].get("phase")) for p in pods.get("items", [])]
        if len(states) == NODES and all(ph in ("Running", "Succeeded", "Failed") for _, ph in states):
            if not ever_started:
                deadline = time.monotonic() + TIMEOUT
                print(f"[dispatcher] 两个 worker 已启动，测试执行时限 {TIMEOUT} 秒", flush=True)
            ever_started = True
        elif states and not ever_started and int(time.monotonic() - started_at) % 60 < 15:
            # 还没起来时，把调度器的拒绝原因带出来（是碎片化、还是节点不匹配）
            for p in pods.get("items", []):
                for cond in (p.get("status") or {}).get("conditions") or []:
                    if cond.get("type") == "PodScheduled" and cond.get("status") == "False":
                        print("[dispatcher] %s 未调度: %s %s"
                              % (p["metadata"]["name"], cond.get("reason"), (cond.get("message") or "")[:200]),
                              flush=True)
        print("[dispatcher] phase=%s pods=%s" % (phase, states), flush=True)
        if phase in ("Completed", "Failed", "Aborted") or any(ph == "Failed" for _, ph in states):
            break
        if not ever_started and PENDING_TIMEOUT > 0 and time.monotonic() - started_at > PENDING_TIMEOUT:
            print(f"[dispatcher] {PENDING_TIMEOUT} 秒内 worker 未全部启动", flush=True)
            break
        time.sleep(15)
    else:
        print(f"[dispatcher] 测试执行达到 {TIMEOUT} 秒时限", flush=True)

    rc = 0 if phase == "Completed" and all(ph == "Succeeded" for _, ph in states) and len(states) == NODES else 1
    pods = api(f"{POD_PATH}?labelSelector=app={NAME}")
    log_dir = Path(os.environ["MN_LOG_DIR"])
    for p in sorted(pods.get("items", []), key=lambda x: x["metadata"]["name"]):
        pn = p["metadata"]["name"]
        print("[log] ===== %s (%s)" % (pn, p["status"].get("phase")), flush=True)
        # Save termination details even if the kubelet cannot serve the log.
        diagnostics = pod_diagnostics(p)
        if rc != 0:
            print(f"[pod] {pn} {json.dumps(diagnostics)}", flush=True)
        try:
            (log_dir / f"{pn}.status.json").write_text(
                json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
            )
        except OSError as e:
            print(f"[pod] 保存 {pn} 状态失败: {e}", flush=True)
        try:
            # A byte limit can cut off the failure at the end of compiler output.
            log = api(f"{POD_PATH}/{pn}/log?container=c", raw=True)
            (log_dir / f"{pn}.log").write_text(log, encoding="utf-8")
            print("\n".join(log.splitlines()[-200:]), flush=True)
        except Exception as e:
            print("[log] 读取失败: %s" % e, flush=True)
            rc = 1

    print("[dispatcher] result phase=%s rc=%d" % (phase, rc), flush=True)
    return rc


def main():
    if not IMAGE or not STAGE or not NAME:
        sys.exit("MN_IMAGE / MN_STAGE / MN_NAME 必须设置")
    for name, value in (("CPU_KERNEL_NUM", CPU_KERNEL_NUM or "32"), ("TEST_RDMA_COUNT", RDMA_COUNT)):
        if not re.fullmatch(r"[1-9][0-9]*", value):
            sys.exit(f"{name} 必须是正整数，当前值为 {value!r}")
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    print(f"[dispatcher] job={NAME} nodes={NODES} cards/node={CARDS} image={IMAGE}", flush=True)
    try:
        return run_job()
    finally:
        cleanup()


if __name__ == "__main__":
    sys.exit(main())
PYTHON
fi


: "${NODE_RANK:?}" "${MN_NAME:?}"
: "${MN_STAGE:?}" "${MN_PACKAGE_DIR:?}" "${MY_POD_IP:?}"
MN_SUITE="${MN_SUITE:-standard}"
MN_CARDS="${MN_CARDS:-}"
# 共享暂存目录：放 podIP 会合文件、ready/done/fail 标记、日志
STAGE="$MN_STAGE"
GID_INDEX="${ROCSHMEM_CI_GID_INDEX:-3}"
H0="${MN_NAME}-w0"
H1="${MN_NAME}-w1"
IP1=""
TEST_TIMEOUT="${ROCSHMEM_CI_TEST_TIMEOUT:-16200}"

log() { printf '[w%s %s] %s\n' "$NODE_RANK" "$(date -u +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*"; exit 1; }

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
    bash "$STAGE/prepare_env.sh" mlx5
    activate_dtk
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

start_ci_sshd() {
    local sshd_bin port pid attempt scanned key_type key_data
    local -a ports=("${MN_SSH_PORT:-2222}" 32222 32223 32224 32225)
    sshd_bin="$(command -v sshd)"
    read -r key_type key_data _ < /work/ssh/host_ed25519.pub
    "$sshd_bin" -t -h /work/ssh/host_ed25519

    for port in "${ports[@]}"; do
        "$sshd_bin" -D -p "$port" -o "ListenAddress=$MY_POD_IP" \
            -o PidFile=/work/ssh/sshd.pid -h /work/ssh/host_ed25519 \
            -E /tmp/rocshmem-sshd.log &
        pid=$!
        for ((attempt = 0; attempt < 10; attempt++)); do
            kill -0 "$pid" 2>/dev/null || break
            scanned="$(ssh-keyscan -T 1 -p "$port" -t ed25519 "$MY_POD_IP" 2>/dev/null |
                awk '{ print $2, $3 }' || true)"
            if [[ "$scanned" == "$key_type $key_data" ]] && kill -0 "$pid" 2>/dev/null; then
                printf '%s %s %s\n' "$port" "$key_type" "$key_data" > "$STAGE/.ssh-${NODE_RANK}.tmp"
                mv -- "$STAGE/.ssh-${NODE_RANK}.tmp" "$STAGE/ssh-${NODE_RANK}"
                log "CI sshd 已验证监听 ${MY_POD_IP}:${port}"
                return
            fi
            sleep 0.2
        done
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        log "CI sshd 无法使用 ${MY_POD_IP}:${port}，尝试下一候选端口"
    done
    die "CI sshd 无可用端口（候选：${ports[*]}）"
}

setup_ssh() {
    # 私钥只在 pod 本地生成，绝不写到共享存储；共享目录里只交换公钥。
    install -d -m 0700 /root/.ssh /work/ssh
    [[ -f /work/ssh/id_ed25519 ]] || ssh-keygen -q -t ed25519 -N '' -f /work/ssh/id_ed25519

    local i port0 port1 type0 type1 key0 key1
    local host_key_name0 host_key_name1
    cp /work/ssh/id_ed25519.pub "$STAGE/.pub-${NODE_RANK}.tmp"
    mv "$STAGE/.pub-${NODE_RANK}.tmp" "$STAGE/pub-${NODE_RANK}"

    # 两台都就绪才算齐（NFS 上文件可见 != 写完，必须能解析指纹）
    for i in $(seq 1 300); do
        [[ ! -f "$STAGE/fail" ]] || die "对端准备失败"
        if [[ -s "$STAGE/pub-0" && -s "$STAGE/pub-1" ]] &&
            ssh-keygen -lf "$STAGE/pub-0" >/dev/null 2>&1 &&
            ssh-keygen -lf "$STAGE/pub-1" >/dev/null 2>&1; then
            break
        fi
        sleep 2
    done
    if ! ssh-keygen -lf "$STAGE/pub-0" >/dev/null 2>&1 ||
        ! ssh-keygen -lf "$STAGE/pub-1" >/dev/null 2>&1; then
        die "等不到双方可用的 ssh 公钥"
    fi

    install -m 0600 /work/ssh/id_ed25519 /root/.ssh/id_ed25519
    cat "$STAGE/pub-0" "$STAGE/pub-1" > /root/.ssh/authorized_keys
    chmod 0600 /root/.ssh/authorized_keys

    # sshd 经 PAM 的 pam_limits 会把会话 memlock 重置回 64KB，会让经 ssh
    # 拉起的对端 rank 锁不住内存池，所以起 sshd 前先把这个模块注释掉。
    for pam in /etc/pam.d/sshd /etc/pam.d/sshd.d/*; do
        [[ -f "$pam" ]] || continue
        sed -i -E 's|^([[:space:]]*session[[:space:]]+.*pam_limits[.]so)|#|' "$pam" 2>/dev/null || true
    done
    install -d -m 0755 /run/sshd
    ssh-keygen -q -t ed25519 -N '' -f /work/ssh/host_ed25519
    start_ci_sshd

    for i in {1..300}; do
        [[ ! -f "$STAGE/fail" ]] || die "对端 sshd 准备失败"
        [[ -s "$STAGE/ssh-0" && -s "$STAGE/ssh-1" ]] && break
        sleep 2
    done
    [[ -s "$STAGE/ssh-0" && -s "$STAGE/ssh-1" ]] || die "等不到双方 sshd 的端口和主机公钥"
    read -r port0 type0 key0 < "$STAGE/ssh-0"
    read -r port1 type1 key1 < "$STAGE/ssh-1"
    [[ "$port0" =~ ^[0-9]{1,5}$ && "$port1" =~ ^[0-9]{1,5}$ &&
        "$type0" == ssh-ed25519 && "$type1" == ssh-ed25519 && -n "$key0" && -n "$key1" ]] ||
        die "无效的 CI sshd 端口或主机公钥"
    host_key_name0="[$H0]:$port0"
    host_key_name1="[$H1]:$port1"
    if [[ "$port0" == 22 ]]; then host_key_name0="$H0"; fi
    if [[ "$port1" == 22 ]]; then host_key_name1="$H1"; fi
    printf '%s %s %s\n' "$host_key_name0" "$type0" "$key0" "$host_key_name1" "$type1" "$key1" \
        > /root/.ssh/rocshmem_known_hosts

    cat > /root/.ssh/config <<EOF
Host ${H0}
    Port ${port0}
Host ${H1}
    Port ${port1}
Host ${H0} ${H1}
    User root
    IdentityFile /root/.ssh/id_ed25519
    IdentitiesOnly yes
    BatchMode yes
    ConnectTimeout 10
    StrictHostKeyChecking yes
    UserKnownHostsFile /root/.ssh/rocshmem_known_hosts
    CheckHostIP no
EOF
    chmod 0600 /root/.ssh/config /root/.ssh/rocshmem_known_hosts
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
    local -a rank_ips=("$ip0" "$ip1")
    [[ "$MY_POD_IP" == "${rank_ips[$NODE_RANK]}" ]] || die "rank ${NODE_RANK} 的 IP 会合结果与本 pod 不符"
    IP1="$ip1"
    log "addressing: ${H0}=${ip0} ${H1}=${ip1} self=${MY_POD_IP}"

    grep -v -e " ${H0}\$" -e " ${H1}\$" /etc/hosts > /tmp/h.new 2>/dev/null || :
    printf '%s %s\n%s %s\n' "$ip0" "$H0" "$ip1" "$H1" >> /tmp/h.new
    cat /tmp/h.new > /etc/hosts || die "写 /etc/hosts 失败"
    rm -f /tmp/h.new

    # 注意 pipefail：最后一个 IB 口若非 ACTIVE，grep 返回 1 会让赋值整体失败
    NIC="$(for d in /sys/class/infiniband/*; do
              [[ -f "$d/ports/1/state" ]] || continue
              [[ "${d##*/}" == mlx5_* ]] || continue
              grep -q "^4: ACTIVE" "$d/ports/1/state" && basename "$d"
           done | head -1 || true)"
    [[ -n "${NIC:-}" ]] || die "没有 ACTIVE 的 MLX5 IB 口"
    NIC_INDEX="${NIC##*_}"
    local gid_type gid
    gid_type="$(cat "/sys/class/infiniband/$NIC/ports/1/gid_attrs/types/$GID_INDEX")"
    gid="$(cat "/sys/class/infiniband/$NIC/ports/1/gids/$GID_INDEX")"
    [[ "$gid_type" == "RoCE v2" && -n "$gid" && "$gid" != "0000:0000:0000:0000:0000:0000:0000:0000" ]] ||
        die "NIC=$NIC GID_INDEX=$GID_INDEX 没有有效的 RoCE v2 GID"
    log "NIC=${NIC} index=${NIC_INDEX} GID_INDEX=$GID_INDEX GID=$gid"
}

install_package() {
    local -a installers
    local package_stage package_name digest manifest_name
    shopt -s nullglob
    installers=("$MN_PACKAGE_DIR"/*.run)
    [[ "${#installers[@]}" -eq 1 ]] || die "需要且仅能有一个 CI RUN 安装包"
    package_name="${installers[0]##*/}"
    package_stage="$(mktemp -d /tmp/rocshmem-ci-install.XXXXXX)"
    cp "${installers[0]}" "$MN_PACKAGE_DIR/SHA256SUMS" "$package_stage/"
    read -r digest manifest_name < "$package_stage/SHA256SUMS"
    [[ "$digest" =~ ^[[:xdigit:]]{64}$ && "$manifest_name" == "./$package_name" ]] ||
        die "SHA256SUMS 里的文件名和 CI RUN 安装包不匹配"
    (cd "$package_stage" && sha256sum --check --strict SHA256SUMS)
    [[ ! -L /opt/rocshmem ]] || die "/opt/rocshmem 不能是符号链接"
    rm -rf -- /opt/rocshmem
    sh "$package_stage/$package_name" --prefix /opt/rocshmem
    test -x /opt/rocshmem/bin/rocshmem_functional_tests
    test -x /opt/rocshmem/share/rocshmem/run_ctest.sh
    log "已安装 $package_name"
}

test_suite() {
    local binary=/opt/rocshmem/bin/rocshmem_functional_tests
    local peer_id
    peer_id="$(ssh "$H1" "cat /tmp/rank-id-1")"
    [[ "$peer_id" == "$IP1" ]] || die "ssh ${H1} 落在 ${peer_id:-未知}，不是对端 pod（期望 ${IP1}）"
    log "ssh ${H1} 已确认落到对端 pod（${peer_id}）"
    local mine theirs
    mine="$(sha256sum "$binary" | awk '{print $1}')"
    theirs="$(ssh "$H1" 'sha256sum -- /opt/rocshmem/bin/rocshmem_functional_tests' | awk '{print $1}')"
    [[ "$mine" == "$theirs" ]] || die "对端二进制 sha256 不一致（$mine vs $theirs）"
    log "两节点二进制一致（sha256=${mine:0:16}…）"

    log "跨机 MPI rank 环境检查"
    # Pass a script path to PRRTE so the remote shell does not reparse its contents.
    local rank_check="$STAGE/mpi-rank-check.sh"
    cat > "$rank_check" <<'BASH'
host=$(hostname)
soft=$(ulimit -Sl)
hard=$(ulimit -Hl)
printf "MPI rank %s host=%s memlock soft=%s hard=%s (KiB if finite)\n" \
    "$OMPI_COMM_WORLD_RANK" "$host" "$soft" "$hard"
BASH
    /opt/mpi/bin/mpirun --host "${H0},${H1}" -np 2 --allow-run-as-root \
        --map-by ppr:1:node -x PATH -x LD_LIBRARY_PATH /bin/bash -e "$rank_check" ||
        die "跨机 MPI rank 环境检查失败"

    log "运行 ${MN_SUITE} 套件（memlock=$(ulimit -l)）"
    export ROCSHMEM_TEST_DIR=/opt/rocshmem/bin/rocshmem
    export ROCSHMEM_TEST_LOG_DIR=/patch/test_log
    mkdir -p /patch/test_log
    local cards="${MN_CARDS:-8}"
    local -a rank_limit=()
    if (( cards < 8 )); then
        # 每节点少于 8 卡时，单机用例限制为每节点卡数，跨机用例限制为双机总卡数。
        read -r -a rank_limit <<< "--limit-ranks ${cards},$((cards * 2))"
    fi
    timeout --signal=TERM --kill-after=30s "$TEST_TIMEOUT" \
        /opt/rocshmem/share/rocshmem/run_ctest.sh "$MN_SUITE" \
            --host "${H0},${H1}" --topo /home/topo.config --ib-gid-index "$GID_INDEX" \
            "${rank_limit[@]}"
}

collect_logs() {
    local dst="$STAGE/logs-${NODE_RANK}"
    if [[ -f /tmp/rocshmem-sshd.log ]]; then
        tail -n 30 /tmp/rocshmem-sshd.log || true
    fi
    mkdir -p "$dst" 2>/dev/null || return 0
    cp -a /patch/test_log/. "$dst/" 2>/dev/null || true
    cp -a /tmp/*.log "$dst/" 2>/dev/null || true
    log "测试日志已归档到 ${dst}（$(find "$dst" -name '*.log' 2>/dev/null | wc -l) 个文件）"
}

finish_worker() {
    local rc="$1"
    if (( rc != 0 )); then
        touch "$STAGE/fail" || true
    fi
    collect_logs
    exit "$rc"
}

main() {
    log "rank=${NODE_RANK} job=${MN_NAME} suite=${MN_SUITE} stage=${STAGE}"
    trap 'finish_worker "$?"' EXIT
    [[ "$NODE_RANK" == 0 || "$NODE_RANK" == 1 ]] || die "无效 rank：$NODE_RANK"
    printf '%s\n' "$MY_POD_IP" > "/tmp/rank-id-${NODE_RANK}"
    # 等价于仓库 CI 的 docker run --ulimit memlock=-1:-1。必须在起 sshd 之前做，
    # 否则经 ssh 拉起的对端进程仍受默认 memlock 限制，rocSHMEM 会报
    # "Failed to lock memory pool ... 0x1008 rocm_memory_lock_to_fine_grain"。
    ulimit -l unlimited 2>/dev/null || log "WARN: 无法提升 memlock 上限"
    ulimit -n 65536 2>/dev/null || true
    log "ulimit: memlock=$(ulimit -l) nofile=$(ulimit -n)"
    setup_addressing
    install_deps
    generate_topology "$NIC" "$NIC_INDEX"
    install_package
    setup_ssh
    touch "$STAGE/ready-${NODE_RANK}"

    if [[ "$NODE_RANK" != "0" ]]; then
        log "安装完成，等待 rank0 发起测试"
        local peer_deadline=$((SECONDS + TEST_TIMEOUT + 300))
        while (( SECONDS < peer_deadline )); do
            [[ -f "$STAGE/done" ]] && { log "对端测试通过"; exit 0; }
            [[ -f "$STAGE/fail" ]] && { log "对端测试失败"; exit 1; }
            sleep 10
        done
        die "等待 rank0 超时"
    fi

    local i
    for ((i = 0; i < 60; i++)); do
        [[ -f "$STAGE/ready-1" ]] && break
        [[ -f "$STAGE/fail" ]] && die "对端准备失败"
        sleep 10
    done
    [[ -f "$STAGE/ready-1" ]] || die "等对端就绪超时"

    test_suite
    touch "$STAGE/done"
    log "双机 ${MN_SUITE} 套件通过"
}

main "$@"
