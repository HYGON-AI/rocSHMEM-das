# 双机（2 节点 × 8 卡）CI 迁到 K8s 调度：落地指南

本文说明如何把现有的双机 CI（两台裸机 / docker 起容器）迁移到 K8s 里由 Volcano 调度。
代码见本 PR 的三个文件，本文补充**集群侧需要准备什么**、**怎么接**、**怎么验收**、**踩过的坑**。

## 1. 为什么不能直接用 ARC 做双机

ARC（Actions Runner Controller）的模型是「一个 GitHub job → 一个 EphemeralRunner Pod」，而 K8s 的 Pod 只能落在一台节点上。所以：

- 一个 runner 无法跨两台机器；
- 靠「两个 runner 靠 label 配对」也不行：两个 job 到达时间不可控、无法保证同时启动、也无法互换地址。

做法是把职责拆成两层：

```
GitHub job  runs-on: <dispatcher 池>
   └─ runner Pod（小，2C/4Gi，不申请卡）—— 只做调度客户端
        └─ Volcano Job（这才是双机）
             ├─ task w0: 1 replica, hcu=8, hostname=<job>-w0
             └─ task w1: 1 replica, hcu=8, hostname=<job>-w1
                minAvailable=2（gang）+ 跨节点反亲和 → 各自独占一台整机
```

## 2. 前置条件

| 项 | 要求 |
|---|---|
| K8s | 支持 Volcano（gang 调度）、`podgroups` |
| ARC | controller 正常；能建新的 runner scale set |
| 节点 | 至少两台「整机」可用的 HCU 节点，每台 8 卡；带统一标签（下文用 `ci.hygon.cn/hcu-model`、`ci.hygon.cn/hcu-health`） |
| 设备资源名 | 本文用 `hygon.com/hcu`、`rdma/hca_shared_devices_a`，按你们集群实际替换 |
| 共享存储 | 一个 RWX 卷（本文 `/ci_public`），用来放源码 tar、会合文件、日志 |
| 镜像 | 能构建 rocSHMEM 的基础镜像（含 DTK/ROCm、mpi、cmake） |

## 3. 集群侧配置（4 步）

### 3.1 dispatcher scale set

```yaml
# helm values: gha-runner-scale-set
githubConfigUrl: https://github.com/<org>
githubConfigSecret: <arc app secret>
runnerGroup: <runner group>
runnerScaleSetName: <pool>                    # 例如 hygon-bw1100-16card
minRunners: 0
maxRunners: 1                                 # 多机任务串行，避免排队互相占坑
containerMode:
  type: kubernetes-novolume                   # job 容器单独起 pod
template:
  metadata:
    annotations:
      scheduling.volcano.sh/queue-name: <cpu 队列>   # 入口 pod 不占卡，放 cpu 队列
  spec:
    nodeSelector:
      ci.hygon.cn/build-capable: "true"       # runner pod 落点，按需改
    serviceAccountName: <pool>-gha-rs-kube-mode
    containers:
    - name: runner
      image: ghcr.io/actions/actions-runner@sha256:...
      command: ["/home/runner/run.sh"]
      env:
      - name: ACTIONS_RUNNER_CONTAINER_HOOK_TEMPLATE
        value: /home/runner/job-template/content
      - name: ACTIONS_RUNNER_PREPARE_JOB_TIMEOUT_SECONDS
        value: "10800"                        # 双机构建+测试耗时长
      - name: ACTIONS_RUNNER_IMAGE
        value: ghcr.io/actions/actions-runner@sha256:...
      resources:
        requests: {cpu: 500m, memory: 1Gi}
        limits:   {cpu: "2",  memory: 4Gi}
      volumeMounts:
      - {name: job-template, mountPath: /home/runner/job-template, readOnly: true}
    volumes:
    - name: job-template
      configMap: {name: job-template-<pool>}
```

### 3.2 RBAC（两套，别混）

**a) runner 侧** —— ARC 的 container hook 需要建/删 job pod：

```yaml
apiVersion: v1
kind: ServiceAccount
metadata: {name: <pool>-gha-rs-kube-mode, namespace: arc-runners}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: <pool>-gha-rs-kube-mode, namespace: arc-runners}
rules:
- apiGroups: [""]
  resources: [pods]
  verbs: [get, list, create, delete]
- apiGroups: [""]
  resources: [pods/exec]
  verbs: [get, create]
- apiGroups: [""]
  resources: [pods/log]
  verbs: [get, list, watch]
- apiGroups: [""]
  resources: [secrets]
  verbs: [get, list, create, delete]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: <pool>-gha-rs-kube-mode, namespace: arc-runners}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: <pool>-gha-rs-kube-mode}
subjects:
- {kind: ServiceAccount, name: <pool>-gha-rs-kube-mode, namespace: arc-runners}
```

> 注意：chart 在 `kubernetes-novolume` 模式下**不会**自动创建这个 SA，需要手工建，否则 runner pod 起不来（报 `serviceaccount not found`）。

**b) dispatcher 侧** —— 入口 pod 要建 Volcano Job / Service 并读 worker 日志，权限落在 **worker 所在命名空间**：

```yaml
apiVersion: v1
kind: ServiceAccount
metadata: {name: multinode-dispatcher, namespace: arc-runners}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: multinode-dispatcher, namespace: <worker-ns>}   # 例如 ci-multinode
rules:
- apiGroups: [batch.volcano.sh]
  resources: [jobs]
  verbs: [create, get, list, watch, delete]
- apiGroups: [""]
  resources: [pods]
  verbs: [get, list, watch, delete]
- apiGroups: [""]
  resources: [pods/log]
  verbs: [get]
- apiGroups: [""]
  resources: [services, configmaps]
  verbs: [create, get, delete]
- apiGroups: [scheduling.volcano.sh]
  resources: [podgroups]
  verbs: [create, get, list, watch, delete]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: multinode-dispatcher, namespace: <worker-ns>}
roleRef: {apiGroup: rbac.authorization.k8s.io, kind: Role, name: multinode-dispatcher}
subjects:
- {kind: ServiceAccount, name: multinode-dispatcher, namespace: arc-runners}
```

### 3.3 入口 pod 的 job template

```json
{
  "spec": {
    "serviceAccountName": "multinode-dispatcher",
    "automountServiceAccountToken": true,
    "schedulerName": "volcano",
    "nodeSelector": {
      "ci.hygon.cn/hcu-model": "bw1100",
      "ci.hygon.cn/hcu-health": "ok"
    },
    "containers": [{
      "name": "$job",
      "resources": {"requests": {"cpu": "2", "memory": "4Gi", "ephemeral-storage": "10Gi"}},
      "volumeMounts": [{"name": "ci-public", "mountPath": "/ci_public"}]
    }],
    "volumes": [{"name": "ci-public", "persistentVolumeClaim": {"claimName": "ci-public"}}]
  },
  "metadata": {
    "annotations": {"scheduling.volcano.sh/queue-name": "ci-cpu"}
  }
}
```

以 ConfigMap `job-template-<pool>` 的 `content` 键保存，由 3.1 的 volume 挂给 runner。
`nodeSelector` 在这里的作用是**让平台能正确推导「可执行节点」**（入口 pod 本身不占卡，只占 2C/4Gi）。

### 3.4 共享存储

```yaml
apiVersion: v1
kind: PersistentVolume
metadata: {name: ci-public}
spec:
  accessModes: [ReadWriteMany]
  capacity: {storage: 3500Gi}
  nfs: {server: <nfs-ip>, path: /ci_public}
  mountOptions: [nfsvers=4.2, noatime, soft, timeo=600, retrans=2]
  persistentVolumeReclaimPolicy: Retain
---
# 每个会用到的命名空间各建一个 PVC，绑定到同一 PV（或用同一存储类动态供给）
```

## 4. 仓库侧改动（本 PR）

| 文件 | 作用 |
|---|---|
| `.github/workflows/rocshmem-multinode-k8s.yml` | 入口：`runs-on: <pool>`，staging 源码与脚本，调用调度器 |
| `scripts/ci/mn_dispatch.py` | 建 headless Service + Volcano Job，轮询、收日志、清理、回传退出码 |
| `scripts/ci/run_multi_node_ci_k8s.sh` | 每个 rank 在 pod 内执行：依赖 → topology → sshd → 构建 → 同步二进制 → 跨机 mpirun → run_ctest.sh |

关键环境变量（由 workflow 传给调度器，再注入 worker）：

| 变量 | 含义 |
|---|---|
| `MN_NODES` | 节点数，默认 2 |
| `MN_CARDS_PER_NODE` | 每节点卡数，**必须是 8（整机独占）** |
| `MN_QUEUE` | worker 用的 Volcano 队列（占卡的），例如 `ci-hcu` |
| `MN_IMAGE` / `MN_CMD` / `MN_SRC` / `MN_RUN_ID` / `MN_SUITE` | 镜像、worker 命令、源码 tar、运行号、套件名 |
| `MY_POD_IP` | 由 downward API 注入 `status.podIP`，用于会合 |

## 5. 验收

1. 触发一次：`workflow_dispatch`（或按需要加 label 触发）。
2. 期望现象：
   - 两个 worker pod 分别落在**不同节点**，各占 8 卡（`kubectl get pods -o wide`，`nodeSelector` 一致但 `podAntiAffinity` 不同机）；
   - `kubectl logs <job>-w0-0 -c c` 里依次出现：`ulimit: memlock=unlimited` → `addressing: w0=… w1=… self=…` → `NIC=mlx5_0` → `sshd 已在 … 启动` → `构建开始` → `构建完成` → `ssh <peer> 已确认落到对端 pod` → `运行 … 套件`。
   - 结束时 `logs-0/logs-1` 归档到共享目录。
3. 失败时先看这里的顺序：GitHub 是否接单 → 调度器日志里 Volcano 的 `phase` → worker pod 日志。

## 6. 踩过的坑（按出现频率）

| 现象 | 原因 | 处理 |
|---|---|---|
| worker 日志停在 `resolved …`，3 分钟后写 `fail` | 用 headless Service **短名**解析对端，`search` 域补不出 subdomain | 用 FQDN，或直接走本文的 podIP 交换（推荐） |
| `ssh 对端` 通但双机变单机、测试假通过 | 同一 job 名重试时 Endpoint 残留旧 pod 记录，解析到旧 IP，ssh 连回自己 | 各 rank 把真实 `status.podIP` 写到共享目录互读；断言两 IP 不同 + ssh 读回对端标记 |
| 脚本静默退出（无报错、无 fail 标记） | `set -Eeuo pipefail` 下 `NIC=$(… \| grep -q ACTIVE …)`，最后一个设备非 ACTIVE 时返回 1 | 管道末尾加 `\|\| true` |
| `bash: /script/worker.sh: Permission denied` | ConfigMap 挂载默认 0644 无执行位 | volume 加 `defaultMode: 0755`，或用 `bash script` |
| `Failed to lock memory pool … 0x1008` | `RLIMIT_MEMLOCK` 默认 64KB；且 **sshd 经 PAM(pam_limits) 会把 ssh 会话重置回 64KB** | 在启动 sshd **之前** `ulimit -l unlimited`，并注释掉 `/etc/pam.d/sshd` 里的 `pam_limits` |
| 申请 4 卡却能用到 8 卡 | 设备插件把整机 render 节点全暴露给 pod | 双机必须申请满 8 卡独占整机；worker 里有「可见卡数 == 申请卡数」断言 |
| 入口 pod 被杀后整机一直被占 | Volcano Job 不会随创建者消失 | 需要 ownerReference 或 TTL 兜底（本 PR 尚未实现，建议加） |
| 所有 CI 突然卡在挂卷 | 共享存储主机不可达 | 属于基础设施问题，需运维处理；可考虑会合改走 K8s API 降低依赖 |

## 7. 当前实测结果

- 2×8 卡、反亲和、gang、跨机 ssh、双端构建（约 15 分钟）、跨机 mpirun、`run_ctest.sh standard` 83 用例执行、日志归档：**全部跑通，且在不同存储上复现两次**。
- `ipc` 后端：83/83 通过。
- `gda` 后端：76/83 失败（`Failed to lock memory pool … 0x1008`）。该失败在裸机上用现有 CI 的 `docker run` 参数（`--privileged --ulimit memlock=-1:-1 --ipc=host --network=host`）+ 同一镜像 + 同一二进制**同样复现**，与本 PR 的 K8s 实现无关。

## 8. 触发控制与上线前验收条件

入口 pod 持有调度凭据（可建 Volcano Job、删 pod、读日志），worker 又是 privileged，
因此**不能让任意 PR 触发**。本 PR 的 workflow 有两道限制：

- 只保留 `workflow_dispatch`（手动）和 `pull_request: types: [labeled]`；
- job 级闸门要求：同仓库提交 + 标签为 `ci-k8s-multinode` + actor 在
  `vars.MULTINODE_TRIGGER_ACTORS` 白名单内（未配置时回退到单一账号）。

建议正式切换前还要补齐（这些是**验收条件**，不是可选优化）：

| 项 | 最低验收标准 |
|---|---|
| 调度权限隔离 | PR 可改测试代码，但不能指挥持凭据的进程；脚本应固定从默认分支的固定 SHA 取，不从 PR 树取 |
| worker 权限与存储 | worker 不挂 ServiceAccount token；SSH 私钥不落共享盘；每个 run 目录互相不可见 |
| 取消/重跑回收 | 运行中取消一次，确认 16 张卡全部释放；重跑不读到上一轮的残留文件 |
| 规格与超时 | 只开放 BW1100 双机 × 8 卡；资源不足时在约定时间内失败退出，不无限 Pending |
| 跨机正确性 | 至少一个用例证明两个**不同节点**的 HCU 真实交换数据且结果正确（`-noverif` 的用例不算） |

注意：`ipc` 套件是同机多 rank（日志里两个 rank 都在同一节点），不能作为跨机验收依据。

## 9. 哪些东西在集群侧、哪些在他们的仓库里

| 归属 | 内容 | 谁维护 |
|---|---|---|
| 集群侧（本集群已建好并实测） | dispatcher scale set、两套 RBAC、job-template ConfigMap、RWX 存储与 PVC、GPU 队列配额、节点标签 | 平台/我们 |
| 仓库侧（本 PR） | workflow 触发与 staging、`mn_dispatch.py`、`run_multi_node_ci_k8s.sh` | CI 同事 |

仓库代码里与集群绑定、但**已可用环境变量覆盖**的项：

| 变量 | 默认值（本集群） | 说明 |
|---|---|---|
| `MN_NAMESPACE` | `ci-multinode` | worker 所在命名空间 |
| `MN_QUEUE` | `ci-hcu` | worker 用的 Volcano 队列 |
| `MN_NODE_SELECTOR` | `{"ci.hygon.cn/hcu-model":"bw1100","ci.hygon.cn/hcu-health":"ok"}` | worker 落点（JSON） |
| `MN_HCU_RESOURCE` | `hygon.com/hcu` | HCU 设备资源名 |
| `MN_RDMA_RESOURCE` | `rdma/hca_shared_devices_a` | RDMA 资源名 |

也就是说：**在同一套集群里，他们的仓库只需要改 `runs-on` 和触发策略**；换集群才需要动上面这几个变量。
