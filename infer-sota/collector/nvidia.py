# -*- coding: utf-8 -*-
"""nvidia-smi 输出的命令与解析（对照真实输出实现，容错 [N/A]/ANSI 等）。"""
import re

# 一、每卡查询字段（与需求文档 1~21 对应，顺序即 CSV 列顺序）
QUERY_FIELDS = [
    "index", "name", "uuid", "serial", "driver_version",
    "memory.total", "memory.used", "utilization.gpu", "temperature.gpu", "pstate",
    "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem",
    "power.limit", "power.max_limit",
    "pcie.link.gen.current", "pcie.link.gen.max",
    "pcie.link.width.current", "pcie.link.width.max",
    "compute_cap",
]

# csv 字段 -> (python 字段名, 类型)
FIELD_MAP = {
    "index":                   ("index", int),
    "name":                    ("name", str),
    "uuid":                    ("uuid", str),
    "serial":                  ("serial", str),
    "driver_version":          ("driver_version", str),
    "memory.total":            ("memory_total_mib", int),
    "memory.used":             ("memory_used_mib", int),
    "utilization.gpu":         ("utilization_gpu", float),
    "temperature.gpu":         ("temperature_gpu", float),
    "pstate":                  ("pstate", str),
    "clocks.sm":               ("clocks_sm", float),
    "clocks.mem":              ("clocks_mem", float),
    "clocks.max.sm":           ("clocks_max_sm", float),
    "clocks.max.mem":          ("clocks_max_mem", float),
    "power.limit":             ("power_limit", float),
    "power.max_limit":         ("power_max_limit", float),
    "pcie.link.gen.current":   ("pcie_gen_current", int),
    "pcie.link.gen.max":       ("pcie_gen_max", int),
    "pcie.link.width.current": ("pcie_width_current", int),
    "pcie.link.width.max":     ("pcie_width_max", int),
    "compute_cap":             ("compute_cap", str),
}

QUERY_CMD = ("nvidia-smi --query-gpu=" + ",".join(QUERY_FIELDS)
             + " --format=csv,noheader,nounits")
VERSION_CMD = "nvidia-smi --version"        # 二、驱动/CUDA 版本
TOPO_CMD = "nvidia-smi topo -m"             # 三、GPU 间拓扑
NVLINK_CMD = "nvidia-smi nvlink -s"         # 四、NVLink

_NA = {"", "n/a", "[n/a]", "[not supported]", "not supported", "none", "-"}


def _strip_ansi(s: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", s or "")


def _clean(v):
    if v is None:
        return None
    v = str(v).strip()
    if v.lower() in _NA:
        return None
    return v


def _to_int(v):
    v = _clean(v)
    if v is None:
        return None
    try:
        return int(v)
    except ValueError:
        try:
            return int(float(v))
        except ValueError:
            return None


def _to_float(v):
    v = _clean(v)
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def parse_query_gpus(text) -> list:
    """解析 --query-gpu CSV 输出 -> 每卡字典列表。"""
    gpus = []
    for line in _strip_ansi(text).splitlines():
        line = line.strip()
        if not line:
            continue
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(QUERY_FIELDS):
            # GPU 名内含逗号时把多出的列并回 name（第 2 列）
            extra = len(cells) - len(QUERY_FIELDS)
            if extra > 0:
                name = ",".join(cells[1:2 + extra]).strip()
                cells = cells[0:1] + [name] + cells[2 + extra:]
        if len(cells) != len(QUERY_FIELDS):
            continue
        row = {}
        for fname, cell in zip(QUERY_FIELDS, cells):
            key, typ = FIELD_MAP[fname]
            if typ is int:
                row[key] = _to_int(cell)
            elif typ is float:
                row[key] = _to_float(cell)
            else:
                row[key] = _clean(cell)
        if row.get("memory_total_mib") is not None:
            row["memory_total_gb"] = round(row["memory_total_mib"] / 1024.0, 2)
        else:
            row["memory_total_gb"] = None
        gpus.append(row)
    return gpus


def parse_nvidia_version(text) -> dict:
    """解析 nvidia-smi --version -> 驱动/CUDA 版本（需求 22/23）。"""
    res = {"nvidia_smi_version": None, "nvml_version": None,
           "driver_version": None, "cuda_version": None, "raw": text}
    for line in _strip_ansi(text).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().lower()
        v = v.strip()
        if k.startswith("nvidia-smi version"):
            res["nvidia_smi_version"] = v
        elif k.startswith("driver version"):
            res["driver_version"] = v
        elif k.startswith("cuda version"):
            res["cuda_version"] = v
        elif k.startswith("nvml version"):
            res["nvml_version"] = v
    return res


def parse_topo(text) -> dict:
    """解析 nvidia-smi topo -m -> GPU 两两互联（需求 24）。

    返回 {"available": bool, "gpu_count": n, "pair_links": {"0-1": {"type","raw"}}, "raw": str}
    type 归一化为 NVLink/PIX/PXB/PHB/NODE/SYS；raw 保留原始码（如 NV18）。
    """
    clean = _strip_ansi(text)
    res = {"available": False, "gpu_count": 0, "pair_links": {}, "raw": text}
    lines = clean.splitlines()

    header = None
    for ln in lines:
        t = ln.split()
        # 表头行: GPU0 GPU1 ... CPU Affinity NUMA Affinity [GPU NUMA ID]
        if len(t) >= 3 and t[0] == "GPU0" and any("Affinity" in x for x in t):
            header = t
            break
    if header is None:
        return res
    n = len([x for x in header if re.fullmatch(r"GPU\d+", x)])
    if n == 0:
        return res

    res["available"] = True
    res["gpu_count"] = n
    # 合法链路码（含 NV 带条数），防止把表头/其他列误认成链路
    link_re = re.compile(r"^(NV\d+|PIX|PXB|PHB|NODE|SYS)$", re.IGNORECASE)
    pair_links = {}
    for ln in lines:
        t = ln.split()
        if len(t) < n + 1:
            continue
        m = re.fullmatch(r"GPU(\d+)", t[0])
        if not m:
            continue
        if any("Affinity" in x for x in t):   # 跳过表头行
            continue
        i = int(m.group(1))
        for j, tok in enumerate(t[1:1 + n]):
            code = tok.strip().rstrip("#*").strip()
            if not code or code.upper() == "X" or not link_re.match(code):
                continue
            a, b = min(i, j), max(i, j)
            typ = "NVLink" if code.upper().startswith("NV") else code.upper()
            pair_links[f"{a}-{b}"] = {"type": typ, "raw": code}
    res["pair_links"] = pair_links
    return res


def parse_nvlink(text, rc=0, err="") -> dict:
    """解析 nvidia-smi nvlink -s -> 是否有 NVLink + 原始输出（需求 25）。"""
    res = {"present": False, "per_gpu": [], "raw": text}
    cur = None
    for ln in _strip_ansi(text).splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = re.match(r"GPU\s*(\d+):", ln)
        if m:
            cur = {"gpu": int(m.group(1)), "links": []}
            res["per_gpu"].append(cur)
            continue
        m = re.match(r"Link\s+(\d+):", ln)
        if m and cur is not None:
            cur["links"].append(ln)
    res["present"] = any(g["links"] for g in res["per_gpu"])
    if rc != 0 and not res["per_gpu"]:
        res["raw"] = (err or "").strip() or text.strip()
    return res
