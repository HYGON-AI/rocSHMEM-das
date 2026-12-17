# rocSHMEM 通用性能对比工具

`perf_compare_general.py` 对比已有测试日志，输出 BASE/NEW 并排的 Excel 带宽报告，不构建或执行测试。以下命令从仓库根目录执行，目录和名称按现场替换。

## 工具选择

| 工具 | 用途 | 输出 |
|---|---|---|
| `perf_compare_general.py` | 两组 rocSHMEM，或 rocSHMEM 与 RCCL；按 Volume、IPC/GDA 和 W/Z 展示 | Excel |
| `perf_compare.py` | 一个 rocSHMEM 基线与多个版本；支持多轮统计 | 延迟曲线、汇总热力图、CSV、TXT |

统计脚本的独立用法见 [README-perf_compare.md](README-perf_compare.md#generate-the-heatmap-from-existing-logs-no-rebuild-no-re-run)。

## 依赖

```bash
python3 -m pip install xlsxwriter
```

## 命令与参数

```text
python3 scripts/functional_tests/perf_compare_general.py --base INTRA INTER --new INTRA INTER [可选参数]
```

目录顺序始终为节点内、节点间。BASE 仅支持 rocSHMEM，NEW 默认也是 rocSHMEM；NEW 为 RCCL 时指定 `--vs rccl`。BASE 发现 RCCL 日志时直接报错，混合目录也不接受。

| 参数 | 必选 | 含义与默认值 |
|---|---|---|
| `--base INTRA INTER` | 是 | BASE 的 IPC、GDA 日志目录 |
| `--new INTRA INTER` | 是 | NEW 的节点内、节点间日志目录 |
| `--vs {rocshmem,rccl}` | 否 | NEW 类型，默认 rocshmem |
| `--ops {coll,rma,amo,all}` | 否 | 默认 coll；rma 为单边通信；amo 为原子操作；all 为三者。RCCL 仅允许 coll |
| `--labels BASE_NAME NEW_NAME` | 否 | 表格组名，默认 BASE/NEW；RCCL 模式为 BASE/RCCL |
| `--wgs N[,N...]` | 否 | 设备侧工作组数；不指定时不限制 |
| `--threads N[,N...]` | 否 | 设备侧每组线程数；不指定时不限制 |
| `--rccl-placement {out,in}` | 否 | RCCL 取 out-of-place 或 in-place，默认 out |
| `--min-volume BYTES` | 否 | 最小数据量，默认 256 字节 |
| `--max-volume BYTES` | 否 | 最大数据量，默认不限制 |
| `--device-type NAME` | 否 | 覆盖从日志识别的设备名称 |
| `-o OUTPUT` / `--output OUTPUT` | 否 | 输出文件；自动补 .xlsx；默认 rocshmem_vs_rocshmem.xlsx 或 rocshmem_vs_rccl.xlsx |
| `-h` / `--help` | 否 | 查看完整帮助 |

## 示例

### rocSHMEM 优化前后比较

```bash
python3 scripts/functional_tests/perf_compare_general.py \
  --base ./before/perf_ipc ./before/perf_gda \
  --new ./after/perf_ipc ./after/perf_gda \
  --labels 优化前 优化后 \
  --ops all --wgs 16,32 --threads 128,256 \
  -o comparison.xlsx
```

省略 `--ops` 时仅比较集合通信；单边通信使用 `--ops rma`。

### rocSHMEM 与 RCCL 比较

```bash
python3 scripts/functional_tests/perf_compare_general.py \
  --base ./rocshmem/perf_ipc ./rocshmem/perf_gda \
  --new ./rccl/intra ./rccl/inter --vs rccl \
  --labels rocSHMEM RCCL \
  --wgs 16,32 --threads 128,256 --rccl-placement out \
  -o rocshmem_vs_rccl.xlsx
```

## 输入日志

- 递归读取目录下的 `.log`。rocSHMEM 文件名采用 `<op>_n<PE>_w<W>_z<Z>_...log`，忽略 `_best.log` 和名称含 `.retry.` 的文件。
- rocSHMEM 使用八列：Volume、MsgSize、MsgCount、Latency、Bandwidth、AlgBwAlignRccl、BusBwAlignRccl、MsgRate。对齐带宽允许 `N/A`；本工具不读取旧六列日志。
- RCCL 按 `all_reduce_perf.log` 等用例文件名匹配；也兼容包含 `Test: ...` / `测试: ...` 的合并日志。
- rocSHMEM 按第一列 Volume 对齐；RCCL 按 size 列对齐。每个 W/Z 分组内，同一用例、节点范围和 Volume 有多条记录时，rocSHMEM 选择原始 Bandwidth 最大的整条记录，RCCL 选择 algbw 最大的整条记录；主机侧普通结果与 UseRccl 结果分别选择。
- 每个目录应只包含同一 PE 规模和待比较配置的数据。当前工具不按文件名中的 PE 数单独分组，混合多个规模会合并取最大值。

## 工作表与计算口径

- 主机侧 on-stream 数据与设备侧数据分开展示。集合通信区分“主机侧”和“主机侧_UseRccl”：以 `_userccl.log` 结尾的日志进入后者，与普通主机侧结果分别选取最大带宽；两类主机侧结果均忽略 W/Z 筛选。rma/amo 模式不创建 UseRccl 分组。
- 设备侧按 W/Z 笛卡尔积生成页签。例如 16,32 与 128,256 生成 w16z128、w16z256、w32z128、w32z256。
- W 或 Z 未指定时对应维度不限，合并选择最大带宽；两者都不指定时使用一个“设备侧”页签。
- 每页分别展示 IntraNode 和 InterNode。all 模式按集合通信、单边通信、原子操作的顺序展示；双方都没有数据的接口跳过。
- 只有 GDA 有数据也会展示，IPC 列留空。仅 BASE 或 NEW 有数据时保留单侧结果，变化率留空；双方指标有效但分母为零时显示 N/A，并以批注说明原因。
- rocSHMEM 变化率：`NEW.Bandwidth / BASE.Bandwidth - 1`。
- RCCL 变化率：`RCCL.algbw / BASE.AlgBwAlignRccl - 1`，使用对齐后的算法带宽，不能直接与原始 Bandwidth 相除。
- 正值表示 NEW 指标更高；自定义 labels 仅改变显示名称。使用相同数据比较，非零基线对应的变化率应为 0%。

## AMO 与时延

`--ops amo` 仅比较原子操作，`--ops all` 包含 COLL、RMA 和 AMO；RCCL 模式仍仅支持 coll。AMO 按相同 W/Z 和 Volume 对比，有单侧数据也保留。

每组数据以 `Latency (us)` 开头，随后展示各项带宽；BASE 时延紧跟 Volume。时延与带宽取自同一条选中的记录，不单独取最小时延。RCCL 同样按时延、algbw、busbw 排列，时延取对应 out/in-place 的 time（微秒）。Bandwidth change 的计算保持不变。

## 仅节点内或仅节点间

`--base`、`--new` 仍按 INTRA INTER 传入两个位置。每组至少提供一个目录；缺失侧可用 `-`（推荐）或 `""` 占位，不会扫描当前目录或复制另一侧数据。

```bash
# 仅节点内
python3 scripts/functional_tests/perf_compare_general.py \
  --base ./before/perf_ipc - --new ./after/perf_ipc - --ops all -o intra.xlsx

# 仅节点间
python3 scripts/functional_tests/perf_compare_general.py \
  --base - ./before/perf_gda --new - ./after/perf_gda --ops all -o inter.xlsx
```

也支持两组缺失不同侧，保留已存在一侧的结果，不复制或补齐缺失侧；对应变化率留空。该规则同样适用于 `--vs rccl`。

RCCL 比较仅为筛选后有 rocSHMEM 集合通信数据的组生成页签，无匹配数据的 W/Z 组合跳过。组内仅比较 rocSHMEM 已出现的接口，并保留双方 Volume 的并集；某个 Size 或节点侧缺少 rocSHMEM 数据时，仍展示已有 RCCL 参考值，rocSHMEM 和变化率留空。两侧都没有匹配的 rocSHMEM 数据时明确报错，不生成 RCCL 独有报告。rocSHMEM 间比较仍保留单侧数据。

变化率显示规则：数据缺失时留空；双方指标有效但基准带宽为零时显示 `N/A` 并附批注；可计算且相等时显示 `0.00%`。

## 环境信息页签（EnvInfo）

脚本自动递归收集 BASE/NEW 实际输入目录下的 `env_info.html` 和 `env_info_*.html`，无需额外参数。找到报告后，在所有性能比较页签之后创建 `EnvInfo`；没有报告时不创建该页签。

页签仅包含两列：

| 列 | 内容 |
|---|---|
| 节点 | 从 `env_info_<节点>.html` 提取节点名；`env_info.html` 使用所在目录名 |
| HTML 环境报告 | 嵌入的 HTML 附件，可在 Excel 中双击打开 |

同一物理路径只嵌入一次；不同目录中的同名报告分别保留。缺省为 `-` 或空字符串的输入侧不扫描。

HTML 附件嵌入需要 Windows 桌面版 Excel，支持 Windows 或 WSL。
