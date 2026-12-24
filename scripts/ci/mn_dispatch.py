#!/usr/bin/env python3
"""多机 CI 调度器：在 ci-multinode 里创建 Volcano Job（N 个 1-replica task），
等待完成，收集各 Pod 日志，清理，返回退出码。

环境变量：
  MN_NODES              节点数（默认 2）
  MN_CARDS_PER_NODE     每节点卡数（默认 8）
  MN_IMAGE              工作镜像
  MN_CMD                每个节点执行的命令（bash -lc）
  MN_TIMEOUT            等待秒数（默认 3600）
  MN_NAME               Job 名（默认自动）
  MN_NAMESPACE          目标命名空间（默认 ci-multinode）
"""
import json
import os
import signal
import ssl
import sys
import time
import uuid
import urllib.error
import urllib.request

API = os.environ.get("KUBE_API", "https://kubernetes.default.svc")
SA = "/var/run/secrets/kubernetes.io/serviceaccount"
TOKEN = open(os.path.join(SA, "token")).read().strip()
CTX = ssl.create_default_context(cafile=os.path.join(SA, "ca.crt"))

NS = os.environ.get("MN_NAMESPACE", "ci-multinode")
# 下面三项与集群绑定，默认值是本集群（HYGON CI）的约定；换集群时在 workflow
# 里用环境变量覆盖即可，不需要改代码。
NODE_SELECTOR = json.loads(os.environ.get("MN_NODE_SELECTOR") or
                           '{"ci.hygon.cn/hcu-model": "bw1100", "ci.hygon.cn/hcu-health": "ok"}')
HCU_RESOURCE = os.environ.get("MN_HCU_RESOURCE", "hygon.com/hcu")
RDMA_RESOURCE = os.environ.get("MN_RDMA_RESOURCE", "rdma/hca_shared_devices_a")
# 可选：把 worker 限定在指定节点（逗号分隔的主机名，如 github-nmz1,github-nmz2）。
# 为空表示不限制，仅按 NODE_SELECTOR + 跨节点反亲和调度。
ALLOWED_NODES = [n.strip() for n in (os.environ.get("MN_ALLOWED_NODES") or "").split(",") if n.strip()]
# worker pod 规格：容器内 /dev/shm 是 memory-backed，会算进内存上限，所以两者一起看
W_CPU_REQ = os.environ.get("MN_WORKER_CPU_REQ", "64")
W_CPU_LIM = os.environ.get("MN_WORKER_CPU_LIM", "128")
W_MEM_REQ = os.environ.get("MN_WORKER_MEM_REQ", "128Gi")
W_MEM_LIM = os.environ.get("MN_WORKER_MEM_LIM", "512Gi")
W_SHM = os.environ.get("MN_WORKER_SHM", "64Gi")
NODES = int(os.environ.get("MN_NODES") or 2)
CARDS = int(os.environ.get("MN_CARDS_PER_NODE") or 8)
IMAGE = os.environ.get("MN_IMAGE", "")
CMD = os.environ.get("MN_CMD", "")
TIMEOUT = int(os.environ.get("MN_TIMEOUT") or 3600)
# 资源凑不齐时的快速失败时间：超过它就说明碎片化/节点不足，不必等到 TIMEOUT
PENDING_TIMEOUT = int(os.environ.get("MN_PENDING_TIMEOUT") or 600)
NAME = os.environ.get("MN_NAME", "mn-%s" % uuid.uuid4().hex[:16])
MASTER = "%s-w0.%s-headless.%s.svc.cluster.local" % (NAME, NAME, NS)


def api(path, method="GET", body=None, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        API + path, data=data, method=method,
        headers={"Authorization": "Bearer " + TOKEN,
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
    with urllib.request.urlopen(req, timeout=60, context=CTX) as r:
        payload = r.read()
        if raw:
            return payload.decode("utf-8", "replace")
        return json.loads(payload or b"{}")


# The ARC 16-card pool mounts its placement and workload lifecycle policy here.
if os.environ.get("MN_ARC_MANAGED") == "1":
    sys.path.insert(0, "/script")
    from arc_dispatch_policy import managed_api
    api = managed_api(api)


def task(i):
    return {
        "name": "w%d" % i,
        "replicas": 1,
        "template": {
            "metadata": {"labels": {"app": NAME}},
            "spec": {
                # worker 不需要访问 K8s API；不挂令牌，减少被测试代码利用的面
                "automountServiceAccountToken": False,
                "hostname": "%s-w%d" % (NAME, i),
                "subdomain": "%s-headless" % NAME,
                "hostNetwork": True,
                "dnsPolicy": "ClusterFirstWithHostNet",
                "restartPolicy": "Never",
                "nodeSelector": NODE_SELECTOR,
                "tolerations": [{"operator": "Exists"}],
                "affinity": {
                    # 每个 rank 独占一台节点
                    "podAntiAffinity": {
                        "requiredDuringSchedulingIgnoredDuringExecution": [{
                            "labelSelector": {"matchLabels": {"app": NAME}},
                            "topologyKey": "kubernetes.io/hostname",
                        }],
                    },
                    # 可选：限定在指定节点集合内（MN_ALLOWED_NODES）
                    **({"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
                        "nodeSelectorTerms": [{"matchExpressions": [{
                            "key": "kubernetes.io/hostname",
                            "operator": "In",
                            "values": ALLOWED_NODES,
                        }]}],
                    }}} if ALLOWED_NODES else {}),
                },
                "containers": [{
                    "name": "c",
                    "image": IMAGE,
                    "securityContext": {"privileged": True},
                    "env": [
                        {"name": "NODE_RANK", "value": str(i)},
                        {"name": "WORLD_NODES", "value": str(NODES)},
                        {"name": "MASTER_ADDR", "value": MASTER},
                        {"name": "NCCL_IB_HCA", "value": "mlx5_0"},
                        {"name": "HSA_FORCE_FINE_GRAIN_PCIE", "value": "1"},
                        {"name": "MN_NAME", "value": NAME},
                        {"name": "MY_POD_IP", "valueFrom": {"fieldRef": {"fieldPath": "status.podIP"}}},
                        {"name": "MN_SUBDOMAIN", "value": "%s-headless" % NAME},
                        {"name": "MN_NAMESPACE", "value": NS},
                        {"name": "MN_CARDS", "value": str(CARDS)},
                        {"name": "MN_RUN_ID", "value": os.environ.get("MN_RUN_ID", "")},
                        {"name": "MN_SUITE", "value": os.environ.get("MN_SUITE", "")},
                        {"name": "MN_SRC", "value": os.environ.get("MN_SRC", "")},
                    ],
                    "command": ["bash", "-lc", CMD],
                    "resources": {
                        "requests": {"cpu": W_CPU_REQ, "memory": W_MEM_REQ,
                                     HCU_RESOURCE: str(CARDS),
                                     RDMA_RESOURCE: "1"},
                        "limits": {"cpu": W_CPU_LIM, "memory": W_MEM_LIM,
                                   HCU_RESOURCE: str(CARDS),
                                   RDMA_RESOURCE: "1"},
                    },
                    "volumeMounts": [
                        {"name": "ci-public", "mountPath": "/ci_public"},
                        {"name": "shm", "mountPath": "/dev/shm"},
                    ],
                }],
                "volumes": [
                    {"name": "ci-public", "persistentVolumeClaim": {"claimName": "ci-public"}},
                    {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": W_SHM}},
                ],
            },
        },
    }


def cleanup():
    """删除 Volcano Job 与 Service；可重复调用。取消/超时/异常都要走到这里。"""
    try:
        api("/apis/batch.volcano.sh/v1alpha1/namespaces/%s/jobs/%s?propagationPolicy=Background" % (NS, NAME), "DELETE")
        print("[dispatcher] 已删除 Volcano Job %s" % NAME, flush=True)
    except Exception as e:
        print("[dispatcher] 删除 Job 失败: %s" % e, flush=True)
    try:
        api("/api/v1/namespaces/%s/services/%s-headless" % (NS, NAME), "DELETE")
    except Exception as e:
        print("[dispatcher] 删除 Service 失败: %s" % e, flush=True)


def _on_signal(signum, _frame):
    # GitHub 取消 job 时会给进程发 SIGTERM/T SIGINT：必须在这里回收，
    # 否则 Volcano Job 会继续占着两台整机（16 张卡）。
    print("[dispatcher] 收到信号 %d，开始回收资源" % signum, flush=True)
    cleanup()
    sys.exit(128 + signum)


def main():
    if not IMAGE or not CMD:
        sys.exit("MN_IMAGE / MN_CMD 必须设置")
    # 只支持"整机独占"的形态：每节点 8 卡、2 节点。
    # 设备插件会把整机 8 张卡全暴露给 pod，申请少于 8 卡会越界使用别人的卡。
    if NODES != 2 or CARDS != 8:
        sys.exit("只支持 2 节点 × 8 卡（整机独占）；当前 nodes=%d cards/node=%d" % (NODES, CARDS))
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    print("[dispatcher] job=%s nodes=%d cards/node=%d image=%s" % (NAME, NODES, CARDS, IMAGE), flush=True)

    api("/api/v1/namespaces/%s/services" % NS, "POST", {
        "apiVersion": "v1", "kind": "Service",
        "metadata": {"name": "%s-headless" % NAME, "namespace": NS},
        "spec": {"clusterIP": "None", "selector": {"app": NAME},
                 "ports": [{"name": "rdzv", "port": 29511}]},
    })
    api("/apis/batch.volcano.sh/v1alpha1/namespaces/%s/jobs" % NS, "POST", {
        "apiVersion": "batch.volcano.sh/v1alpha1", "kind": "Job",
        "metadata": {"name": NAME, "namespace": NS},
        "spec": {
            "minAvailable": NODES,
            "schedulerName": "volcano",
            "queue": os.environ.get("MN_QUEUE", "ci-hcu"),
            "tasks": [task(i) for i in range(NODES)],
        },
    })
    print("[dispatcher] submitted", flush=True)

    deadline = time.time() + TIMEOUT
    started_at = time.time()
    phase = ""
    ever_started = False
    while time.time() < deadline:
        st = api("/apis/batch.volcano.sh/v1alpha1/namespaces/%s/jobs/%s" % (NS, NAME))
        phase = (st.get("status") or {}).get("state", {}).get("phase", "")
        pods = api("/api/v1/namespaces/%s/pods?labelSelector=app=%s" % (NS, NAME))
        states = [(p["metadata"]["name"], p["status"].get("phase")) for p in pods.get("items", [])]
        if any(ph in ("Running", "Succeeded", "Failed") for _, ph in states):
            ever_started = True
        elif states and not ever_started and int(time.time() - started_at) % 60 < 15:
            # 还没起来时，把调度器的拒绝原因带出来（是碎片化、还是节点不匹配）
            for p in pods.get("items", []):
                for cond in (p.get("status") or {}).get("conditions") or []:
                    if cond.get("type") == "PodScheduled" and cond.get("status") == "False":
                        print("[dispatcher] %s 未调度: %s %s"
                              % (p["metadata"]["name"], cond.get("reason"), (cond.get("message") or "")[:200]),
                              flush=True)
        print("[dispatcher] phase=%s pods=%s" % (phase, states), flush=True)
        if phase in ("Completed", "Failed", "Aborted"):
            break
        # 一台都没起来：说明凑不齐两台整机（碎片化/节点不足），快速失败，
        # 不要挂在这里等到整体超时，也不要让任务无限 Pending。
        if not ever_started and time.time() - started_at > PENDING_TIMEOUT:
            print("[dispatcher] %d 秒内没有任何 worker 起来，判定资源不足（需要 %d 台各 %d 卡空闲的整机）"
                  % (PENDING_TIMEOUT, NODES, CARDS), flush=True)
            cleanup()
            sys.exit(2)
        time.sleep(15)

    rc = 0 if phase == "Completed" else 1
    pods = api("/api/v1/namespaces/%s/pods?labelSelector=app=%s" % (NS, NAME))
    for p in sorted(pods.get("items", []), key=lambda x: x["metadata"]["name"]):
        pn = p["metadata"]["name"]
        print("[log] ===== %s (%s)" % (pn, p["status"].get("phase")), flush=True)
        try:
            log = api("/api/v1/namespaces/%s/pods/%s/log?container=c&tailLines=200" % (NS, pn), raw=True)
            print(log, flush=True)
        except Exception as e:
            print("[log] 读取失败: %s" % e, flush=True)
            rc = 1

    cleanup()

    print("[dispatcher] result phase=%s rc=%d" % (phase, rc), flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
