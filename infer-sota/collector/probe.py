# -*- coding: utf-8 -*-
"""GPU 探针（需求 26~29 + 扩展）：带宽实测，采集默认包含。

两级探测策略:
  1) 首选 collector/gpu_probe_cuda.py —— 纯 ctypes + CUDA Driver API（libcuda 随驱动自带）
     单文件零安装：CE/SM 双路 D2D、H2D(pinned)、全部卡对 P2P，块尺寸 64KB~256MB 扫描
  2) 兜底 torch 探针 —— 目标机优先复用系统 torch，其次 /home/mini-work/infer-sota
     虚拟环境，都没有则测速选最快镜像安装（环境保留）
"""
import json
import os
import sys
import time
import uuid

from .runners import REMOTE_TMP_DIR

VENV_DIR = REMOTE_TMP_DIR + "/infer-sota"
VENV_PY = VENV_DIR + "/bin/python"

CUDA_PROBE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_probe_cuda.py")

# 候选 pip 镜像节点（仅 torch 兜底路径使用；先测速，选最快安装）
MIRROR_CANDIDATES = [
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple",
    "https://mirrors.cloud.tencent.com/pypi/simple",
    "https://mirrors.ustc.edu.cn/pypi/simple",
    "https://mirrors.huaweicloud.com/repository/pypi/simple",
]
SPEEDTEST_SPEC = "numpy==1.26.4"   # ~18MB 的真实 wheel，足够评估镜像吞吐
SPEEDTEST_MB = 18.3
TORCH_SPEC = "torch==2.4.1"        # 自动安装时的最小化 pin（约 2.3GB 含 CUDA 依赖）

# torch 兜底探针脚本（仅当 Driver API 探针不可用时使用）
PROBE_SCRIPT = r'''
# -*- coding: utf-8 -*-
import json, sys, traceback

RESULT = {"available": False, "error": None, "gpu_count": 0,
          "d2d": {}, "h2d": {}, "p2p": {}, "device_names": []}


def emit():
    sys.stdout.write("PROBE_JSON:" + json.dumps(RESULT) + "\n")
    sys.stdout.flush()


def bench(fn, iters=10, warmup=3):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters / 1000.0  # 秒


def alloc_cnt(i, candidates=(268435456, 67108864)):
    import torch
    for nb in candidates:
        cnt = nb // 4
        try:
            a = torch.empty(cnt, dtype=torch.float32, device="cuda:%d" % i)
            b = torch.empty_like(a)
            del a, b
            torch.cuda.empty_cache()
            return cnt, nb // 1048576
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return None, None


def gpu_bench(i):
    import torch
    with torch.cuda.device(i):
        cnt, mib = alloc_cnt(i)
        if cnt is None:
            RESULT["d2d"][str(i)] = None
            RESULT["h2d"][str(i)] = None
            RESULT.setdefault("errors", {})["gpu%d" % i] = "显存不足，无法分配测试缓冲"
            return
        nbytes = cnt * 4
        a = torch.empty(cnt, dtype=torch.float32, device="cuda:%d" % i)
        b = torch.empty_like(a)
        t = bench(lambda: b.copy_(a))
        RESULT["d2d"][str(i)] = round(2.0 * nbytes / t / 1e9, 2)
        del a, b
        torch.cuda.empty_cache()
        host = torch.empty(cnt, dtype=torch.float32, pin_memory=True)
        dev = torch.empty(cnt, dtype=torch.float32, device="cuda:%d" % i)
        t = bench(lambda: dev.copy_(host, non_blocking=True))
        RESULT["h2d"][str(i)] = round(nbytes / t / 1e9, 2)
        del host, dev
        torch.cuda.empty_cache()


def main():
    import torch
    if not torch.cuda.is_available():
        RESULT["error"] = "torch.cuda 不可用（无 CUDA 版 torch 或无 NVIDIA GPU）"
        return
    RESULT["available"] = True
    RESULT["torch"] = torch.__version__
    count = torch.cuda.device_count()
    RESULT["gpu_count"] = count
    for i in range(count):
        try:
            RESULT["device_names"].append(torch.cuda.get_device_name(i))
        except Exception:
            RESULT["device_names"].append("?")
        try:
            gpu_bench(i)
        except Exception as e:
            RESULT["d2d"].setdefault(str(i), None)
            RESULT["h2d"].setdefault(str(i), None)
            RESULT.setdefault("errors", {})["gpu%d" % i] = repr(e)
            torch.cuda.empty_cache()
    if count >= 2:
        try:
            with torch.cuda.device(0):
                cnt, mib = alloc_cnt(0)
                if cnt is None:
                    RESULT["p2p"]["0to1"] = None
                    RESULT.setdefault("errors", {})["p2p"] = "显存不足，无法分配测试缓冲"
                else:
                    nbytes = cnt * 4
                    src = torch.empty(cnt, dtype=torch.float32, device="cuda:0")
                    dst = torch.empty(cnt, dtype=torch.float32, device="cuda:1")
                    t = bench(lambda: dst.copy_(src, non_blocking=True))
                    RESULT["p2p"]["0to1"] = round(nbytes / t / 1e9, 2)
                    del src, dst
                    torch.cuda.empty_cache()
        except Exception as e:
            RESULT["p2p"]["0to1"] = None
            RESULT.setdefault("errors", {})["p2p"] = repr(e)


try:
    main()
except Exception:
    RESULT["error"] = traceback.format_exc(limit=3)
emit()
'''


def _peak(per_size: dict, sizes=None):
    """峰值口径：优先“最大可用块”——按 sizes 从大到小取第一个非 None 值。

    不直接取 max：中等块（如 16MB）可能整段落在 L2 cache 中，读出虚高带宽
    （如 4090 16MB d2d 可达 3000+ GB/s），不代表真实显存/互连稳态带宽；
    最大块才反映稳态水平。sizes 未知（旧数据）时退回最大值。
    """
    if not isinstance(per_size, dict):
        return None
    for s in reversed(sizes or []):
        if per_size.get(s) is not None:
            return per_size[s]
    vals = [v for k, v in per_size.items() if k != "peer_access" and v is not None]
    return max(vals) if vals else None


def probe_fields(result: dict) -> dict:
    """探针结果 -> 汇总参数字段（峰值口径：最大可用块的带宽）。

    兼容两种结构: CUDA Driver API 探针（分尺寸嵌套矩阵）与 torch 兜底探针（扁平）。
    """
    fields = {}
    if not result or not result.get("available"):
        return fields
    fields["gpu_count"] = result.get("gpu_count")
    d2d_ce = result.get("d2d_ce") or {}
    nested = bool(d2d_ce) and isinstance(next(iter(d2d_ce.values()), None), dict)
    if nested:
        sizes = result.get("sizes") or []
        d2d_sm = result.get("d2d_sm") or {}
        h2d = result.get("h2d") or {}
        for gpu, per_size in d2d_ce.items():
            peak_ce = _peak(per_size, sizes)
            fields["gpu%s_d2d_ce_gbps" % gpu] = peak_ce
            fields["gpu%s_d2d_sm_gbps" % gpu] = _peak(d2d_sm.get(gpu) or {}, sizes)
            fields["gpu%s_h2d_gbps" % gpu] = _peak(h2d.get(gpu) or {}, sizes)
            fields["gpu%s_d2d_gbps" % gpu] = peak_ce   # 兼容旧字段（CE 峰值口径）
        p2p = result.get("p2p") or {}
        p01 = p2p.get("0-1") or {}
        if isinstance(p01, dict):
            fields["p2p_0to1_gbps"] = _peak(p01, sizes)
        best_pair, best_v = None, None
        for key, per in p2p.items():
            if not isinstance(per, dict):
                continue
            v = _peak(per, sizes)
            if v is not None and (best_v is None or v > best_v):
                best_pair, best_v = key, v
        if best_v is not None:
            fields["p2p_peak_gbps"] = best_v
            fields["p2p_peak_pair"] = best_pair
    else:
        fields["gpu_count"] = result.get("gpu_count")
        try:
            d2d = sorted((result.get("d2d") or {}).items(), key=lambda kv: int(kv[0]))
            h2d = sorted((result.get("h2d") or {}).items(), key=lambda kv: int(kv[0]))
        except ValueError:
            d2d = sorted((result.get("d2d") or {}).items())
            h2d = sorted((result.get("h2d") or {}).items())
        for i, v in d2d:
            fields[f"gpu{i}_d2d_gbps"] = v
        for i, v in h2d:
            fields[f"gpu{i}_h2d_gbps"] = v
        p2p = result.get("p2p") or {}
        if "0to1" in p2p:
            fields["p2p_0to1_gbps"] = p2p["0to1"]
    return fields


def _parse_output(out):
    for line in reversed((out or "").splitlines()):
        if line.startswith("PROBE_JSON:"):
            try:
                data = json.loads(line[len("PROBE_JSON:"):].strip())
                data.setdefault("available", False)
                return data
            except (ValueError, TypeError):
                return None
    return None


def _upload_and_run(runner, tmp_dir, script_text, py_candidates, log, timeout):
    """上传脚本 -> 依次尝试候选解释器运行 -> 解析 PROBE_JSON（失败返回 None）。"""
    tag = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    base = "gpu_probe_%s.py" % tag
    local_path = os.path.join(tmp_dir, base)
    remote_path = f"{REMOTE_TMP_DIR}/{base}" if runner.mode == "ssh" else local_path
    uploaded = None
    try:
        uploaded = runner.upload_text(script_text, local_path, remote_path, timeout=60)
        for py in py_candidates:
            rc, out, err = runner.run("%s %s 2>&1" % (py, remote_path), timeout=timeout)
            data = _parse_output(out)
            if data is not None:
                data.setdefault("_py", py)
                return data
        log("探针脚本无有效输出: %s" % ((err or out or "").strip()[-300:] or "rc=%s" % rc))
        return None
    except Exception as e:
        log("探针运行异常: %r" % e)
        return None
    finally:
        if uploaded and runner.mode == "ssh":
            runner.cleanup(uploaded)
        try:
            if os.path.isfile(local_path):
                os.remove(local_path)
        except OSError:
            pass


def _run_cuda_probe(runner, tmp_dir, log, timeout) -> dict:
    """首选路径：CUDA Driver API 探针（零依赖）。"""
    try:
        with open(CUDA_PROBE_FILE, "r", encoding="utf-8") as f:
            script = f.read()
    except OSError as e:
        log("读取 CUDA 探针脚本失败: %r" % e)
        return None
    if runner.mode == "ssh":
        py_candidates = ["python3", "python"]
        log("使用 CUDA Driver API 探针（零依赖，无需 torch）...")
    else:
        py_candidates = ['"%s"' % sys.executable]
        log("本地 CUDA Driver API 探针（%s）..." % sys.executable)
    data = _upload_and_run(runner, tmp_dir, script, py_candidates, log, timeout)
    if data is not None:
        data["backend"] = "cuda-driver-api (%s)" % data.pop("_py", "?")
    return data


# ---------------- torch 兜底路径 ----------------
def resolve_torch(runner, log, bootstrap_timeout=3600):
    """返回 (python命令, 来源说明)；失败返回 (None, 错误说明)。"""
    for py in ("python3", "python"):
        try:
            rc, _, _ = runner.run('%s -c "import torch"' % py, timeout=120)
        except Exception:
            continue
        if rc == 0:
            log("目标机 %s 已装有 torch，直接复用" % py)
            return py, "system:%s" % py
    try:
        rc, _, _ = runner.run('%s -c "import torch"' % VENV_PY, timeout=120)
    except Exception:
        rc = 1
    if rc == 0:
        log("复用已保留的虚拟环境 %s" % VENV_DIR)
        return VENV_PY, "infer-sota venv"
    log("未发现可用 torch，开始引导安装到 %s ..." % VENV_DIR)
    try:
        rc, out, err = runner.run(_venv_ensure_cmd(), timeout=120)
    except Exception as e:
        return None, "创建虚拟环境异常: %r" % e
    if rc != 0:
        return None, "创建虚拟环境失败: %s" % (err or out).strip()[:200]
    mirror = _pick_mirror(runner, log)
    if mirror is None:
        mirror = MIRROR_CANDIDATES[0]
        log("测速全部失败，退回默认镜像: %s" % mirror)
    else:
        log("最快镜像: %s" % mirror)
    log("开始安装最小 torch（%s，视网速可能需要数分钟）..." % TORCH_SPEC)
    try:
        rc, out, err = runner.run(
            "%s -m pip install --no-input --progress-bar off %s -i %s"
            % (VENV_PY, TORCH_SPEC, mirror),
            timeout=bootstrap_timeout)
    except Exception as e:
        return None, "torch 安装异常: %r" % e
    if rc != 0:
        return None, "torch 安装失败: %s" % (err or out).strip()[:300]
    try:
        rc, _, _ = runner.run('%s -c "import torch"' % VENV_PY, timeout=120)
    except Exception as e:
        return None, "安装后校验异常: %r" % e
    if rc != 0:
        return None, "torch 安装后仍无法 import"
    log("torch 安装完成；虚拟环境保留在 %s 供后续采集复用" % VENV_DIR)
    return VENV_PY, "infer-sota venv（本次自动安装）"


def _venv_ensure_cmd() -> str:
    return ('if [ -x %s ]; then echo VENV_EXISTS; '
            'else python3 -m venv %s && echo VENV_CREATED; fi' % (VENV_PY, VENV_DIR))


def _pick_mirror(runner, log):
    """对各镜像节点下载同一真实 wheel 测速，返回最快者（全失败返回 None）。"""
    mirrors = " ".join(MIRROR_CANDIDATES)
    cmd = ('V=%s; D=$(mktemp -d /tmp/infer-sota-speed.XXXXXX); for M in %s; do '
           'T0=$(date +%%s%%N); '
           'if $V/bin/python -m pip download --no-deps -q --no-input --timeout 30 '
           '--retries 2 -d $D -i $M %s >/dev/null 2>&1; then '
           'T1=$(date +%%s%%N); echo "MIRROR_RESULT: $M $(( (T1-T0)/1000000 ))"; '
           'else echo "MIRROR_RESULT: $M FAIL"; fi; rm -f $D/*; done; rm -rf $D'
           % (VENV_DIR, mirrors, SPEEDTEST_SPEC))
    try:
        rc, out, err = runner.run(cmd, timeout=600)
    except Exception as e:
        log("镜像测速异常: %r" % e)
        return None
    best, best_ms = None, None
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[0] != "MIRROR_RESULT:":
            continue
        url, ms = parts[1], parts[2]
        if ms == "FAIL":
            log("镜像不可用: %s" % url)
            continue
        try:
            ms = int(ms)
        except ValueError:
            continue
        log("镜像测速: %s -> %d ms（约 %.1f MB/s）" % (url, ms, SPEEDTEST_MB / (ms / 1000.0)))
        if best_ms is None or ms < best_ms:
            best, best_ms = url, ms
    return best


def run_probe(runner, tmp_dir, log=None, probe_timeout=600, bootstrap_timeout=3600) -> dict:
    """两级探测：CUDA Driver API（首选，零依赖）-> torch（兜底）。"""
    log = log or (lambda msg: None)

    data = _run_cuda_probe(runner, tmp_dir, log, probe_timeout)
    if data is not None:
        return data

    log("回退 torch 探针...")
    if runner.mode == "ssh":
        py_cmd, source = resolve_torch(runner, log, bootstrap_timeout)
    else:
        py_cmd = '"%s"' % sys.executable
        source = "local-interpreter"
        log("本地 torch 探针使用当前解释器: %s" % sys.executable)
    result = {"available": False, "error": None, "gpu_count": 0, "d2d": {}, "h2d": {},
              "p2p": {}, "backend": "torch (%s)" % source}
    if py_cmd is None:
        result["error"] = source   # resolve 失败时 source 携带错误说明
        return result

    tag = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]
    base = f"gpu_probe_torch_{tag}.py"
    local_path = os.path.join(tmp_dir, base)
    remote_path = f"{REMOTE_TMP_DIR}/{base}" if runner.mode == "ssh" else local_path
    uploaded = None
    try:
        uploaded = runner.upload_text(PROBE_SCRIPT, local_path, remote_path, timeout=60)
        log("运行探针（%s）..." % source)
        rc, out, err = runner.run("%s %s 2>&1" % (py_cmd, remote_path), timeout=probe_timeout)
        data = _parse_output(out)
        if data is None:
            data = {"available": False, "gpu_count": 0, "d2d": {}, "h2d": {}, "p2p": {},
                    "error": ("探针无有效输出: " + ((err or out or "").strip()[-400:] or f"rc={rc}"))}
        data.setdefault("backend", "torch (%s)" % source)
        return data
    except Exception as e:  # 探针失败不影响其余采集
        result["error"] = repr(e)
        return result
    finally:
        if uploaded and runner.mode == "ssh":
            runner.cleanup(uploaded)
        try:
            if os.path.isfile(local_path):
                os.remove(local_path)
        except OSError:
            pass
