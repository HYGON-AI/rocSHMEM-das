# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

import base64
import json
import os
import shutil
import subprocess
import tempfile
import sys
import re
#from matplotlib import pyplot as plt
import xlsxwriter
from datetime import datetime
from dataclasses import dataclass
from typing import List

## EDIT THESE VALUES
bkc_version = "BKC 00.25.11.02 (38.4 GT/s XGMI)"
ifwi_version = "IFWI 00.940.956978"
amdgpu_version = "amdgpu 6.14.14-2193512"
os_kernel = "CentOS Kernel 6.9.0-0_fbk10_brcmrdma13_141_g9b20106afb70"
nic_driver = "Broadcom driver=6.9.0-0_fbk10_brcmrdma13_141_g9 firmware=232.0.213.0/pkg 232.1.190.0"
###

rocshmem_version = ""
rocm_version = ""
hip_version = ""
minmsgsize = 8

if len(sys.argv) <= 1:
    print("No input directory provided. Aborting")
    sys.exit()

files_in_dir = {}
files = 0
mode = "--both"  # 默认 both
out_file = "rocshmem_test" # 默认输出文件
show_mode = "--v" # 默认按volume显示, --s按msgsize显示

def get_innermost_dir_name(dir_path):
    path = dir_path.rstrip('/\\')
    return os.path.basename(path) or os.path.dirname(path)

for arg in sys.argv[1:]:
    if arg in ["--lat", "--bw", "--both"]:
        mode = arg
        continue
    elif arg in ["--s", "--v"]:
        show_mode = arg
        continue
    elif arg.startswith("-o="):
        out_file = arg.split("=")[1]
        continue
    
    dir_path = os.path.abspath(arg)

    if not os.path.isdir(dir_path):
        continue

    file_names = []
    for entry in os.listdir(dir_path):
        full_path = os.path.join(dir_path, entry)
        if os.path.isfile(full_path):
            file_names.append(entry)

    if file_names:
        files_in_dir[dir_path] = file_names
        files = files + len(file_names)

if not files_in_dir:
    print("用法: python heatmap-parse-rocshmem-general.py [--lat/--bw/--both] [--s/--v] [-o=out_file] 目录1 目录2...\n" \
         "目录支持绝对路径或相对路径，Sheet名称自动使用最内层目录名\n" \
         "示例:\n" \
         "  python heatmap-parse-rocshmem-general.py ./test_data\n" \
         "  python heatmap-parse-rocshmem-general.py /home/user/perf_data/result1 C:/data/result2\n" \
         "\n参数说明:\n" \
         "--lat: 只显示延迟,可选\n" \
         "--bw: 只显示带宽,可选\n" \
         "--both: 同时显示延迟和带宽(默认),可选\n" \
         "--s: 按消息大小显示(默认),可选\n" \
         "--v: 按Rank级消息总大小显示(volume=并发消息数*size),可选\n" \
         "-o=out_file: 指定输出Excel文件名(默认rocshmem_test),可选\n")
    sys.exit()

unique="rocSHMEM_MI300_Thor2_Heatmap"

## cols => no. of consecutive runs
## rows => no. of msg sizes in the sweep -- 29 = 8B-2GB
cols, rows = 1, 29
op_interval = 10

x = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432, 67108864, 134217728, 268435456, 536870912, 1073741824, 2147483648]
x_str = [8,16, 32, 64, 128, 256, 512, '1KB', '2KB', '4KB', '8KB', '16KB', '32KB', '64KB', '128KB', '256KB', '512KB', '1MB', '2MB', '4MB', '8MB', '16MB', '32MB', '64MB', '128MB', '256MB', '512MB', '1GB', '2GB']

max_failed_chars = 500  # 失败时总打印字符数

@dataclass
class Measurement:
    volume: int
    msgsize: int
    msgcount: int
    avg_time: float
    avg_bw: float
    align_rccl_algbw: object  # 支持float或str(NA)
    align_rccl_busbw: object  # 支持float或str(NA)
    msg_rate: float

@dataclass
class Series:
    op: str
    ngpus: int
    nwgs: int
    nthreads: int
    data: List[Measurement]
    has_error: bool = False  # 新增：标记是否出错
    error_messages: List[str] = None  # 新增：存储错误信息
    
    def __post_init__(self):
        if self.error_messages is None:
            self.error_messages = []

workbook = xlsxwriter.Workbook(f"{out_file}.xlsx")
workbook.set_properties({'company':  'AMD'})

# 基础格式
cell_format = workbook.add_format({
    'align': 'center',
    'valign': 'vcenter',
    'bold': True,
    'text_wrap': True  # 让表头也自动换行！
})
num_format = workbook.add_format({
    'align': 'center',
    'valign': 'vcenter',
    'num_format': '0.00'
})
wrap_format = workbook.add_format({
    'align': 'center',
    'valign': 'vcenter',
    'num_format': '0.00',
    'text_wrap': True
})
# 黄色背景格式
yellow_format = workbook.add_format({
    'align': 'left',
    'valign': 'vcenter',
    'bold': True,
    'bg_color': '#FFFF00',
    'text_wrap': True
})
# 红色失败格式（新增）
failed_format = workbook.add_format({
    'align': 'left',
    'valign': 'vcenter',
    'bold': True,
    'font_color': 'red',
    'text_wrap': True
})

# 收集所有环境信息，最后统一写入
env_reports = [
    (directory, name)
    for directory, names in files_in_dir.items()
    for name in sorted(names)
    if name == "env_info.html" or (name.startswith("env_info_") and name.endswith(".html"))
]
env_sheet_name = "EnvInfo"
used_sheet_names = set()

for dir, file_names in files_in_dir.items():
    # Excel sheet名限31字符；多目录最内层名相同时追加序号后缀去重
    base = get_innermost_dir_name(dir)
    sheet_name = base[:31]
    n = 1
    while sheet_name in used_sheet_names:
        suffix = f"_{n}"
        sheet_name = base[:31 - len(suffix)] + suffix
        n += 1
    used_sheet_names.add(sheet_name)
    worksheet = workbook.add_worksheet(sheet_name)
    worksheet.set_zoom(70)
    worksheet.set_column(0, 200, 14)  # 足够宽
    all_data = []
    
    for file in file_names:
        if file in ("env_info.log", "env_info.html") or (
            file.startswith("env_info_") and file.endswith((".log", ".html"))
        ):
            continue
        mpirun_cmd = ""
        filename=f"{dir}/{file}"

        match = re.search(r'^(.+?)_n(\d+)_w(\d+)_z(\d+)', file)
        if not match:
            print(f"⏭️ Skip: {file}")
            continue

        op      = match.group(1)
        # Preserve the RCCL-enabled run label in the exported operation group.
        if re.search(r'_userccl(?:\.retry)?\.log$', file):
            op += "_userccl"
        ngpu    = int(match.group(2))
        nwgs    = int(match.group(3))
        nthreads= int(match.group(4))

        this_series = Series(op, ngpu, nwgs, nthreads, [])

        # ===================== 先扫描是否有 error =====================
        has_error = False
        error_messages = []
        total_chars = 0  # 累计字符数
        
        try:
            with open(filename, 'r') as f_check:
                check_line = f_check.readline()
                while check_line:
                    lower_line = check_line.lower()
                    # 检测常见错误关键词
                    if 'error' in lower_line or 'failed' in lower_line or 'segfault' in lower_line:
                        has_error = True
                        # 将当前触发行与后续内容拼接，然后截取最多max_failed_chars个字符
                        remaining_content = check_line + f_check.read()
                        error_info = remaining_content[:max_failed_chars]
                        error_messages.append(error_info)
                        total_chars = len(error_info)
                        break
                    check_line = f_check.readline()
        except Exception as e:
            has_error = True
            error_messages.append(f"文件读取错误: {str(e)[:50]}")


        this_series.has_error = has_error
        this_series.error_messages = error_messages
        
        if has_error:
            print(f"❌ 文件包含错误，标记为 Failed: {filename}")
            all_data.append(this_series)
            continue
        # ====================================================================

        with open(f"{filename}", 'r') as file1:
            for line in file1:
                line = line.strip()
                if not line:
                    continue
                if '#' in line or '[' in line or 'mpirun' in line:
                    continue

                parts = line.split()
                if len(parts) < 5:
                    continue

                valid = True
                for idx, p in enumerate(parts):
                    if re.match(r'^n/?a$', p, re.IGNORECASE):
                        continue
                    if not re.match(r'^-?\d+(\.\d+)?$', p):
                        valid = False
                        break
                if not valid:
                    continue

                def parse_float_or_na(val):
                    if re.match(r'^n/?a$', val, re.IGNORECASE):
                        return "N/A"
                    return float(val)

                if len(parts) == 5:
                    volume1 = 0
                    size1 = int(parts[0])
                    msgcount1 = int(parts[1])
                    avg_time1 = float(parts[2])
                    avg_bw1 = float(parts[3])
                    msg_rate1 = float(parts[4])
                    align_rccl_algbw1 = 0
                    align_rccl_busbw1 = 0
                elif len(parts) == 6:
                    volume1 = int(parts[0])
                    size1 = int(parts[1])
                    msgcount1 = int(parts[2])
                    avg_time1 = float(parts[3])
                    avg_bw1 = float(parts[4])
                    msg_rate1 = float(parts[5])
                    align_rccl_algbw1 = 0
                    align_rccl_busbw1 = 0
                elif len(parts) == 8:
                    volume1 = int(parts[0])
                    size1 = int(parts[1])
                    msgcount1 = int(parts[2])
                    avg_time1 = float(parts[3])
                    avg_bw1 = float(parts[4])
                    align_rccl_algbw1 = parse_float_or_na(parts[5])
                    align_rccl_busbw1 = parse_float_or_na(parts[6])
                    msg_rate1 = float(parts[7])

                if volume1 < minmsgsize:
                    continue

                datapoint = Measurement(volume1, size1, msgcount1, avg_time1, avg_bw1, align_rccl_algbw1, align_rccl_busbw1, msg_rate1)
                this_series.data.append(datapoint)
        all_data.append(this_series)

    # sort all_data such that data of the same operation appear together
    # and num_gpus for the same operation are increasing
    all_data.sort(key = lambda item: (item.op, item.ngpus))

    prev_op = ""
    op_count = 1
    show_mode_info = f" Show Mode: {'Message Size' if show_mode=='--s' else 'Volume Size'}"
    worksheet.write(1, 2, f"Lat: us\nBw: GB/s", yellow_format)
    worksheet.merge_range(1, 4, 1, 15, f"{show_mode_info}", yellow_format)
    worksheet.merge_range(3, 2, 3, 15, f"Note: For OnStream operations, the actual values of w and z are automatically adjusted based on the message size.", yellow_format)
    # 在目录sheet第5行第3列添加跳转到对应环境信息工作表的链接
    if env_reports:
        worksheet.write_url(4, 2, f"internal:'{env_sheet_name}'!A1", string="📎 环境信息")

    dataset_count = 0
    pre_pad_top = 0
    dataset_count_one_op = 0
    pad_left = 2
    pad_top = 0
    for data_series in all_data:
        if prev_op != data_series.op:
            # ===================== 修改并扩大前一个op的行 =====================
            if dataset_count_one_op > op_interval:
                worksheet.merge_range(pre_pad_top, pad_left - 1, pre_pad_top + dataset_count_one_op, pad_left - 1, f"{prev_op}", cell_format)
                pad_top = 1 + pre_pad_top + dataset_count_one_op
            else:
                pad_top = 1 + pre_pad_top + op_interval

            prev_op = data_series.op
            pre_pad_top = pad_top
            pad_left = 2
            dataset_count = 0
            dataset_count_one_op = 0
            op_count = op_count + 1

            worksheet.merge_range(pad_top, pad_left - 1, pad_top + op_interval, pad_left - 1, f"{data_series.op}", cell_format)
            worksheet.write(pad_top, pad_left, f"num-gpus", cell_format)
            worksheet.write(pad_top, pad_left+1, f"num-wgs", cell_format)
            worksheet.write(pad_top, pad_left+2, f"num-threads", cell_format)

            for i in range(rows):
                if mode == "--lat":
                    header = f"{x_str[i]}\nLat"
                elif mode == "--bw":
                    header = f"{x_str[i]}\nBw/AlgBw/BusBw"
                else:
                    header = f"{x_str[i]}\nBw/AlgBw/BusBw/Lat"
                worksheet.write(pad_top, i+pad_left+3, header, cell_format)

        top_start = pad_top + 1 + dataset_count
        worksheet.write(top_start, pad_left, f"{data_series.ngpus}", cell_format)
        worksheet.write(top_start, pad_left+1, f"{data_series.nwgs}", cell_format)
        worksheet.write(top_start, pad_left+2, f"{data_series.nthreads}", cell_format)

        # ===================== 出错显示 Failed + 关键错误日志（合并单元格）=====================
        if data_series.has_error:
            # 获取第一条错误信息
            error_info = ""
            if data_series.error_messages:
                error_info = data_series.error_messages[0]
                # 限制长度在max_failed_chars字符以内
                if len(error_info) > max_failed_chars:
                    error_info_len = max_failed_chars-3
                    error_info = error_info[:error_info_len] + "..."
            
            # 合并从 pad_left+3 到 pad_left+3+rows-1 的所有列，写入错误信息
            error_text = f"Failed：{error_info}" if error_info else "Failed"
            worksheet.merge_range(top_start, pad_left+3, top_start, pad_left+3+rows-1, error_text, failed_format)
            dataset_count += 1
            dataset_count_one_op += 1
            continue
        # ======================================================================

        for i in range(rows):
            msg_size = x[i]
            lat = None
            bw = None
            align_rccl_algbw = None
            align_rccl_busbw = None
            for pt in data_series.data:
                if (show_mode == "--s" and pt.msgsize == msg_size) or (show_mode == "--v" and pt.volume == msg_size):
                    lat = pt.avg_time
                    bw = pt.avg_bw
                    align_rccl_algbw = pt.align_rccl_algbw
                    align_rccl_busbw = pt.align_rccl_busbw
                    break

            def fmt_val(v):
                if v is None:
                    return ""
                if isinstance(v, str):
                    return v
                return f"{v:.2f}"

            # ====================== 最终显示格式 ======================
            if mode == "--lat":
                val = f"{lat:.2f}" if lat is not None else ""
                worksheet.write(top_start, i+pad_left+3, val, wrap_format)
            elif mode == "--bw":
                if bw is not None:
                    val = f"{bw:.2f}\n{fmt_val(align_rccl_algbw)}\n{fmt_val(align_rccl_busbw)}"
                else:
                    val = ""
                worksheet.write(top_start, i+pad_left+3, val, wrap_format)
            else:
                if lat is not None and bw is not None:
                    val = f"{bw:.2f}\n{fmt_val(align_rccl_algbw)}\n{fmt_val(align_rccl_busbw)}\n{lat:.2f}"
                elif lat is not None:
                    val = f"Lat:{lat:.2f}"
                elif bw is not None:
                    val = f"Bw:{bw:.2f}"
                else:
                    val = ""
                worksheet.write(top_start, i+pad_left+3, val, wrap_format)
            # ============================================================

        dataset_count += 1
        dataset_count_one_op += 1

# 最后创建 EnvInfo 工作表（放在最后）
if env_reports:
    env_sheet = workbook.add_worksheet(env_sheet_name)
    env_sheet.write_row(0, 0, ["节点", "HTML 环境报告"], yellow_format)
    env_sheet.set_column(0, 0, 20)
    env_sheet.set_column(1, 1, 35)
    for row, (directory, name) in enumerate(env_reports, 1):
        node = name[len("env_info_"):-len(".html")] if name != "env_info.html" else get_innermost_dir_name(directory)
        env_sheet.write_string(row, 0, node)
        env_sheet.write_string(row, 1, name)

def embed_environment_reports(workbook_path, reports):
    """Embed files with Windows Excel, preserving the original workbook on failure."""
    if os.name == "nt":
        powershell = "powershell.exe"
        windows_path = os.path.abspath
    elif shutil.which("wslpath") and shutil.which("powershell.exe"):
        powershell = "powershell.exe"

        def windows_path(path):
            return subprocess.check_output(
                ["wslpath", "-w", os.path.abspath(path)], text=True
            ).strip()
    else:
        raise RuntimeError("HTML attachments require Windows desktop Excel (Windows or WSL)")

    script = r"""
$ErrorActionPreference = 'Stop'
$data = [Console]::In.ReadToEnd() | ConvertFrom-Json
$excel = $null
$book = $null
try {
    $excel = New-Object -ComObject Excel.Application
    $excel.DisplayAlerts = $false
    $excel.AutomationSecurity = 3
    $book = $excel.Workbooks.Open($data.workbook, 0, $false)
    $sheet = $book.Worksheets.Item('EnvInfo')
    $missing = [Type]::Missing
    foreach ($report in $data.reports) {
        $cell = $sheet.Cells.Item([int]$report.row, 2)
        $cell.EntireRow.RowHeight = 46
        $object = $sheet.OLEObjects().Add(
            $missing, $report.path, $false, $true, $missing, $missing,
            $report.name, ($cell.Left + 4), ($cell.Top + 2), ($cell.Width - 8), 42)
        if ($object.OLEType -ne 1) { throw "Report was not embedded: $($report.name)" }
        $cell.ClearContents()
    }
    $book.Save()
} finally {
    if ($null -ne $book) { $book.Close($false) }
    if ($null -ne $excel) { $excel.Quit() }
}
"""
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    workbook_dir = os.path.dirname(os.path.abspath(workbook_path))
    with tempfile.NamedTemporaryFile(suffix=".xlsx", dir=workbook_dir, delete=False) as temp:
        temp_path = temp.name
    try:
        shutil.copyfile(workbook_path, temp_path)
        payload = {
            "workbook": windows_path(temp_path),
            "reports": [
                {"row": row, "path": windows_path(os.path.join(directory, name)), "name": name}
                for row, (directory, name) in enumerate(reports, 2)
            ],
        }
        subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            input=json.dumps(payload), text=True, check=True,
        )
        os.replace(temp_path, workbook_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


workbook.close()
if env_reports:
    try:
        embed_environment_reports(f"{out_file}.xlsx", env_reports)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"HTML 附件嵌入失败，Excel 自动化退出码为 {exc.returncode}。")
    except (OSError, RuntimeError) as exc:
        sys.exit(f"HTML 附件嵌入失败：{exc}")
print(f"\n✅ 生成成功：{out_file}.xlsx")
print(f"✅ 输出模式：{'Message Size' if show_mode=='--s' else 'Volume Size'}, {'Latency' if mode=='--lat' else 'Bandwidth' if mode=='--bw' else 'Latency and Bandwidth'}")
