# -*- coding: utf-8 -*-
"""Benchmark 编排：发现 vLLM -> 记录引擎档案 -> 扫场景矩阵 -> 落库。

客户端脚本优先跑在 vllm 所在环境（docker 模式则 docker cp 进容器执行，
自带 aiohttp；native 模式用宿主机 python3），对 127.0.0.1:<port> 压测，
结果经 ssh 回收：BENCH_JSON 摘要 + 每请求 JSONL 轨迹（存 data/bench/）。

场景语义（128k 共享前缀 + 新增前缀 × 并发）与曲线口径见 matrix.py / charts.py / BENCHMARK.md。
"""
import json
import os
import time
import uuid

from . import discovery
from . import matrix as matrix_mod
from collector import probe as probe_mod
from collector.runners import REMOTE_TMP_DIR

CLIENT_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_client.py")


def gen_run_id(store) -> str:
    for _ in range(60):
        rid = "B" + time.strftime("%Y%m%d%H%M%S") + "%03d" % int(time.time() % 1 * 1000)
        if not store.has_bench_run(rid):
            return rid
        time.sleep(0.003)
    return "B" + time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]


def resolve_client_env(engine, runner, client_src, tmp_dir, log):
    """确定 bench_client 的执行环境。

    返回 dict: {py_exec, client_path, host_upload, container} 或 None。
    优先级:
      1. docker 模式且容器内有 aiohttp -> docker cp 进容器用容器 python 跑
         （vllm 官方镜像依赖 aiohttp，必然可用，无需目标机联网装包）
      2. 宿主机任一 python 已带 aiohttp（含 infer-sota venv）
      3. 宿主机 python3 + pip 装 aiohttp（镜像测速，需要外网）
    """
    hexid = uuid.uuid4().hex[:6]
    clocal = os.path.join(tmp_dir, "bench_client_up_%s.py" % hexid)

    def _upload(remote_path):
        runner.upload_text(client_src, clocal, remote_path, timeout=60)
        try:
            os.remove(clocal)
        except OSError:
            pass

    # 1) 容器内执行
    cid = (engine or {}).get("container")
    if (engine or {}).get("mode") == "docker" and cid:
        rc, _, _ = runner.run(
            "docker exec %s python3 -c 'import aiohttp'" % cid, timeout=120)
        if rc == 0:
            host_up = "%s/bench_client_%s.py" % (REMOTE_TMP_DIR, hexid)
            ctr_path = "/tmp/bench_client_%s.py" % hexid
            _upload(host_up)
            rc, out, err = runner.run("docker cp %s %s:%s" % (host_up, cid, ctr_path),
                                      timeout=60)
            runner.cleanup(host_up)
            if rc == 0:
                log("客户端环境: vLLM 容器 %s 内（aiohttp 随镜像，免安装）" % cid[:12])
                return {"py_exec": "docker exec %s python3" % cid,
                        "client_path": ctr_path, "host_upload": host_up,
                        "container": cid}
            log("docker cp 失败，回退宿主机: %s" % (err or out).strip()[:150])
        else:
            log("容器内无 aiohttp，回退宿主机 python")

    # 2) 宿主机现成 python（infer-sota venv / python3 / /usr/bin/python3）
    host_up = "%s/bench_client_%s.py" % (REMOTE_TMP_DIR, hexid)
    cand = [probe_mod.VENV_PY, "python3", "/usr/bin/python3"]
    for py in cand:
        rc, _, _ = runner.run("%s -c 'import aiohttp'" % py, timeout=60)
        if rc == 0:
            _upload(host_up)
            log("客户端环境: 宿主机 %s（自带 aiohttp）" % py)
            return {"py_exec": py, "client_path": host_up, "host_upload": host_up,
                    "container": None}

    # 3) pip 安装（需外网/镜像可达）
    py = "python3"
    log("宿主机缺 aiohttp，测速镜像并安装...")
    mirror = probe_mod._pick_mirror(runner, log)
    if mirror:
        rc, out, err = runner.run(
            "%s -m pip install --no-input --progress-bar off aiohttp -i %s"
            % (py, mirror), timeout=900)
        if rc == 0:
            _upload(host_up)
            log("客户端环境: 宿主机 %s（pip 安装 aiohttp）" % py)
            return {"py_exec": py, "client_path": host_up, "host_upload": host_up,
                    "container": None}
        log("aiohttp 安装失败: %s" % (err or out).strip()[:200])
    else:
        log("所有 pip 镜像不可达（目标机可能无外网）")
    return None


def _parse_client_output(out):
    for line in reversed((out or "").splitlines()):
        if line.startswith("BENCH_JSON:"):
            try:
                return json.loads(line[len("BENCH_JSON:"):])
            except ValueError:
                return None
    return None


def _max_num_seqs(engine):
    """引擎档案中的 max-num-seqs（白名单视图数值优先，其次全量 argv 参数解析）。

    未显式设置（引擎用默认值，argv 中无从得知）时返回 None。
    """
    for src in ((engine or {}).get("args_key") or {},
                (engine or {}).get("args_all") or {}):
        v = src.get("max-num-seqs")
        if v is True or v is None:
            continue
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return None


def apply_conc_boundary(conc, engine, log=print):
    """并发边界：只保留 N < 引擎参数 max-num-seqs 的并发档（严格小于）。

    达到/超过该值时请求只会在引擎内部排队或顶满批量上限，TTFT/prefill
    口径失真；未显式设置时跳过检查（记警告），全部被过滤时报错。
    """
    conc = list(conc)
    max_seqs = _max_num_seqs(engine)
    if not max_seqs:
        log("max-num-seqs 未显式设置（引擎默认值），跳过并发边界检查")
        return conc
    kept = [c for c in conc if c < max_seqs]
    dropped = sorted(c for c in conc if c >= max_seqs)
    if dropped:
        log("并发边界: max-num-seqs=%d，过滤不小于它的 %s" % (max_seqs, dropped))
    if not kept:
        raise RuntimeError("并发 %s 全部不小于 max-num-seqs=%d，请调低 --conc"
                           % (conc, max_seqs))
    return sorted(set(kept))


def run_benchmark(service, alias, conc=None, prefix_tokens=None, unique_tokens=None,
                  out_div=None, num_override=None, case_timeout_cap=None,
                  dry=False, log=print, rid=None):
    """一次完整 benchmark。返回 bench_runs 行 dict（含 summary）。

    场景矩阵：conc 并发 × 新增前缀列表（unique_tokens），共享前缀固定
    （默认 128k），输出 = 新增输入 ÷ out_div（默认 4，即新增输入的 1/4）。见 matrix.py。
    """
    store = service.store
    server = store.get_server(alias)
    if server is None:
        raise KeyError("[%s] 未注册，请先注册或确认 config/ssh_config" % alias)
    runner = service._make_runner(server)
    rid = rid or gen_run_id(store)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    log("发现 vLLM 实例...")
    rc, out, err = runner.run("echo __DISCOVER_PING__", timeout=15)
    if rc != 0:
        raise ConnectionError("连接 [%s] 失败: %s" % (alias, (err or out).strip()[:200]))

    # 1) 远端事实采集
    tmp_dir = service._tmp_dir()
    local = os.path.join(tmp_dir, "vllm_discover_%d.py" % int(time.time()))
    remote = "%s/vllm_discover_%s.py" % (REMOTE_TMP_DIR, uuid.uuid4().hex[:6])
    up = runner.upload_text(discovery.DISCOVER_SCRIPT, local, remote, timeout=60)
    try:
        rc, out, err = runner.run("python3 %s 2>&1" % remote, timeout=600)
    finally:
        runner.cleanup(up)
        try:
            os.remove(local)
        except OSError:
            pass
    raw = None
    for line in reversed((out or "").splitlines()):
        if line.startswith("DISCOVER_JSON:"):
            try:
                raw = json.loads(line[len("DISCOVER_JSON:"):])
            except ValueError:
                raw = None
            break
    if raw is None:
        raise RuntimeError("vLLM 发现失败（无有效输出）: %s" % (err or out or "").strip()[-300:])
    engine = discovery.structure_discovery(raw)
    if not engine["found"]:
        engine["candidates"] = engine.get("candidates") or []
        raise RuntimeError("未发现运行中的 vLLM（单机约定只跑一个实例；"
                           "请先启动 vllm serve 或 docker 容器）")
    if not engine["health_ok"]:
        log("警告: /health 未通过，仍按发现结果继续")
    log("vLLM: %s 模式 | 模型 %s | 端口 %s | vllm %s | 补丁: %s" % (
        engine["mode"], engine.get("model_served"), engine["port"],
        (engine.get("version") or {}).get("vllm"),
        _patch_summary(engine.get("patches"))))

    # 2) 并发边界 + 场景矩阵（共享前缀 + 新增前缀 × 并发）
    conc = apply_conc_boundary(conc or matrix_mod.DEFAULT_CONC, engine, log)
    prefix = int(prefix_tokens if prefix_tokens is not None
                 else matrix_mod.SHARED_PREFIX_TOKENS)
    uniques = sorted(int(u) for u in
                     (unique_tokens if unique_tokens else matrix_mod.UNIQUE_SUFFIXES))
    out_div = int(out_div or matrix_mod.OUT_DIV)
    cases = matrix_mod.build_cases(conc=conc, prefix_tokens=prefix,
                                   unique_tokens=uniques, out_div=out_div,
                                   num_override=num_override)
    run_row = {"id": rid, "alias": alias, "collected_at": started, "status": "running",
               "engine": engine,
               "server_info": {"machine_info": server.get("machine_info") or {},
                               "host": server.get("host"), "mode": server.get("mode")},
               "matrix": {"cases": cases,
                          "shared_prefix_tokens": prefix,
                          "unique_tokens": uniques,
                          "out_div": out_div,
                          "out_tokens": {str(u): u // out_div for u in uniques},
                          "default_conc": matrix_mod.DEFAULT_CONC},
               "summary": [], "error": None}
    store.save_bench_run(run_row)
    log("矩阵: %d 个场景（并发 %s × 新增前缀 %s，共享 %d，输出=新增÷%s，dry=%s）"
        % (len(cases), conc, uniques, prefix, out_div, dry))

    if dry:
        run_row["status"] = "dry"
        store.save_bench_run(run_row)
        runner.close()
        return run_row

    # 3) 客户端环境与上传
    with open(CLIENT_SRC, "r", encoding="utf-8") as f:
        client_src = f.read()
    cenv = resolve_client_env(engine, runner, client_src, tmp_dir, log)
    if cenv is None:
        run_row["status"] = "error"
        run_row["error"] = "目标机无可用 python+aiohttp（容器/宿主机均失败）"
        store.save_bench_run(run_row)
        runner.close()
        raise RuntimeError(run_row["error"])
    py_exec = cenv["py_exec"]
    cremote = cenv["client_path"]
    # 容器内执行 -> 用容器侧端口；宿主机执行 -> 用宿主机侧端口
    client_port = cenv["container"] and (engine.get("container_port") or engine["port"]) \
        or engine["port"]

    # 4) 扫矩阵
    raw_dir = os.path.join(os.path.dirname(service.db_path), "bench", rid)
    os.makedirs(raw_dir, exist_ok=True)
    ok_cnt = 0
    try:
        for i, case in enumerate(cases, 1):
            key = case["case_key"]
            timeout = case_timeout_cap or matrix_mod.estimate_timeout(case)
            if cenv.get("container"):
                jsonl_remote = "/tmp/bench_trace_%s.jsonl" % uuid.uuid4().hex[:6]
                jsonl_recover = ("docker exec %s cat %s 2>/dev/null; "
                                 "docker exec %s rm -f %s"
                                 % (cenv["container"], jsonl_remote,
                                    cenv["container"], jsonl_remote))
            else:
                jsonl_remote = "%s/bench_trace_%s.jsonl" % (REMOTE_TMP_DIR, uuid.uuid4().hex[:6])
                jsonl_recover = "cat %s 2>/dev/null; rm -f %s" % (jsonl_remote, jsonl_remote)
            cmd = ("%s %s --port %d --conc %d --num %d --in-tokens %d --out-tokens %d "
                   "--prefix-tokens %d --warmup %d --timeout %d --label '%s' "
                   "--jsonl %s 2>&1"
                   % (py_exec, cremote, client_port, case["conc"], case["num"],
                      case["in_tokens"], case["out_tokens"], case["prefix_tokens"],
                      case["warmup"], timeout, key, jsonl_remote))
            log("[%d/%d] %s（conc=%d num=%d 共享=%d 新增=%d 输出=%d，超时 %ds）..."
                % (i, len(cases), key, case["conc"], case["num"],
                   case["prefix_tokens"], case["unique_tokens"], case["out_tokens"],
                   timeout))
            t0 = time.time()
            rc, out, err = runner.run(cmd, timeout=timeout + 120)
            metrics = _parse_client_output(out)
            status = "ok" if metrics and metrics.get("completed") else "error"
            if metrics is None:
                metrics = {"error": (out or err or "").strip()[-400:] or "rc=%s" % rc,
                           "case": key}
            elif not metrics.get("completed"):
                # 请求级失败原因（客户端 errors 数组 / 尾部输出）
                errs = metrics.get("errors") or []
                if not errs:
                    errs = ["无成功请求且无错误详情（rc=%s）" % rc]
                metrics["error"] = "; ".join(str(e) for e in errs[:3])[:300]
            # 回收轨迹
            raw_file = None
            if metrics.get("completed"):
                rc2, trace, _ = runner.run(jsonl_recover, timeout=60)
                if trace and trace.strip():
                    raw_file = os.path.join(raw_dir, "%s.jsonl" % key)
                    with open(raw_file, "w", encoding="utf-8", newline="\n") as f:
                        f.write(trace)
            case_row = {"run_id": rid, "case_key": key, "scenario": case,
                        "metrics": metrics,
                        "gpu_samples": _downsample(metrics.get("gpu_samples") or []),
                        "metrics_snap": {"prefix_cache_counters":
                                         metrics.get("prefix_cache_counters") or {}},
                        "status": status,
                        "duration_s": metrics.get("duration_s"),
                        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "raw_file": raw_file}
            store.save_bench_case(case_row)
            run_row["summary"].append(_case_summary(key, case, metrics, status))
            if status == "ok":
                ok_cnt += 1
                log("    完成: %.1fs | out %.0f tok/s | TTFT avg/p95 %s/%s s | "
                    "prefill 新增 %s tok/s | decode 平均 %s / p95 %s tok/s%s"
                    % (metrics.get("duration_s") or 0,
                       metrics.get("output_tok_per_s") or 0,
                       _s((metrics.get("ttft_ms") or {}).get("avg")),
                       _s((metrics.get("ttft_ms") or {}).get("p95")),
                       _f((metrics.get("prefill_tps") or {}).get("avg")),
                       _f((metrics.get("decode_tps") or {}).get("avg")),
                       _f((metrics.get("decode_tps") or {}).get("p95")),
                       (" | 缓存命中 %.1f%%" % (metrics["cache_hit_rate"] * 100))
                       if metrics.get("cache_hit_rate") is not None else ""))
            else:
                log("    失败: %s" % str(metrics.get("error"))[:160])
            store.save_bench_run(run_row)   # 进度持久化
    finally:
        # 清理：宿主机上传文件 + 容器内客户端副本
        runner.cleanup(cremote)
        runner.cleanup(cenv["host_upload"])
        if cenv.get("container"):
            runner.run("docker exec %s rm -f %s" % (cenv["container"], cremote),
                       timeout=30)
        run_row["status"] = "ok" if ok_cnt == len(cases) else (
            "partial" if ok_cnt else "error")
        run_row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        store.save_bench_run(run_row)
        runner.close()
    return run_row


def _downsample(samples, cap=600):
    """GPU 采样按时间均匀降采样入库（完整轨迹看原始 JSONL/客户端输出）。"""
    if len(samples) <= cap:
        return samples
    step = (len(samples) + cap - 1) // cap
    return samples[::step]


def _case_summary(key, case, metrics, status):
    """单场景扁平摘要（bench_runs.summary 元素；曲线图/表格直接取用）。"""
    def st(name, field):
        return (metrics.get(name) or {}).get(field)
    return {"case_key": key, "type": case["type"],
            "conc": case["conc"], "in_tokens": case["in_tokens"],
            "out_tokens": case["out_tokens"], "prefix_tokens": case["prefix_tokens"],
            "unique_tokens": case.get("unique_tokens"), "num": case["num"],
            "status": status,
            "duration_s": metrics.get("duration_s"),
            "req_throughput": metrics.get("req_throughput"),
            "output_tok_per_s": metrics.get("output_tok_per_s"),
            "ttft_avg": st("ttft_ms", "avg"), "ttft_p50": st("ttft_ms", "p50"),
            "ttft_p95": st("ttft_ms", "p95"), "ttft_p99": st("ttft_ms", "p99"),
            "prefill_tps_avg": st("prefill_tps", "avg"),
            "prefill_tps_p95": st("prefill_tps", "p95"),   # 项目口径：95% 请求 ≥ 该速度
            "decode_tps_avg": st("decode_tps", "avg"),
            "decode_tps_p95": st("decode_tps", "p95"),     # 项目口径：95% 请求 ≥ 该速度
            "itl_p50": st("itl_ms", "p50"),
            "cache_hit_rate": metrics.get("cache_hit_rate"),
            "completed": metrics.get("completed"),
            "failed": metrics.get("failed")}


def _patch_summary(patches):
    if not patches:
        return "无记录"
    mode = patches.get("mode") or "?"
    if mode == "git":
        return "git %s%s" % ((patches.get("describe") or "")[:24],
                             "（有未提交修改 %s 处）" % patches["n_changes"]
                             if patches.get("dirty") else "（干净）")
    if mode == "wheel-record":
        n = len(patches.get("modified_files") or [])
        return "wheel%s" % ("，%d 个文件被改动" % n if n else "（与 RECORD 一致）")
    return mode


def _f(v):
    if v is None:
        return "-"
    return ("%.0f" % v) if abs(float(v)) >= 100 else ("%.1f" % v)


def _s(v):
    """ms -> 秒（TTFT 展示口径：库内/JSON 仍为 ms，仅人读输出转 s）。"""
    if v is None:
        return "-"
    v = float(v) / 1000.0
    return ("%.1f" % v) if v >= 10 else ("%.2f" % v)