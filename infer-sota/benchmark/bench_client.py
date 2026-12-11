# -*- coding: utf-8 -*-
"""vLLM 在线压测客户端（单文件，跑在目标服务器本机，需 aiohttp）。

对 http://127.0.0.1:<port> 的 OpenAI 兼容 /v1/completions 发起闭式并发
（semaphore 控制同时在途数）流式请求，逐请求记录 TTFT/ITL/E2E/token 数，
同时采样 nvidia-smi，并抓取 /metrics 前后快照差分计算前缀缓存命中率。

场景语义（长上下文 + 前缀缓存，共享前缀 = 真实 agent 长上下文语料）：
  - 共享前缀：随机挑一个脚本同目录的真实语料 txt（bench_corpus_*.txt，
    runner 上传），先按服务端实测 token 数校准、超出目标则削掉多的
    （tokenize+detokenize 精确裁剪；端点缺失时字符比例估算 + 探针复核），
    预热 1 发建立前缀缓存（不计入统计）；
  - 唯一后缀：同一语料文档的字符窗口（窗口长度一次性校准；窗口起点
    偏移 = seq × 7919 取模 -> 逐请求唯一，块级缓存不互撞，全部真实 token）；
  - 逐请求记录：
    - TTFT / ITL / E2E / usage token 数
    - prefill 速度 = (prompt_tokens − 前缀缓存命中 token) / ttft
      （只算新增部分，含排队；命中量优先取 /metrics 差分 hits 均摊到每请求，
        计数器缺失时按配置 prefix_tokens 退化，见 main_async）
    - decode 速度  = completion_tokens / (e2e - ttft)（单流解码速度）
  - 汇总输出 avg/p50/p90/p95/p99 与吞吐；速度类的 p95 按本项目统一口径 = 95% 请求 ≥ 该速度
    （取值即标准升序 p5，慢而不极端；延迟类 p95 维持行业口径：95% 请求 ≤ 该值）。

输出:
  --jsonl PATH   每请求一行 JSON（轨迹）
  stdout 最后一行: BENCH_JSON:<summary json>
"""
import argparse
import asyncio
import glob
import json
import os
import random
import re
import subprocess
import sys
import time

METRIC_LINE_RE = re.compile(r"^(vllm:[^\s{}]+)(\{[^}]*\})?\s+([0-9.eE+NaNn-]+)\s*$")


def pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(q / 100.0 * (len(s) - 1))))
    return round(s[idx], 3)


def stats(vals):
    if not vals:
        return {"avg": None, "p5": None, "p50": None, "p90": None, "p95": None, "p99": None}
    return {"avg": round(sum(vals) / len(vals), 3), "p5": pct(vals, 5),
            "p50": pct(vals, 50), "p90": pct(vals, 90), "p95": pct(vals, 95),
            "p99": pct(vals, 99)}


def find_corpus_docs():
    """真实语料：脚本同目录的 bench_corpus_*.txt（runner 上传）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    return sorted(glob.glob(os.path.join(here, "bench_corpus_*.txt")))


def parse_metrics(text):
    """Prometheus 文本 -> {metric_name: value}（取无 label 的原始行，label 行求和）。"""
    out = {}
    for line in (text or "").splitlines():
        m = METRIC_LINE_RE.match(line.strip())
        if not m:
            continue
        name, _, val = m.group(1), m.group(2) or "", m.group(3)
        try:
            v = float(val)
        except ValueError:
            continue
        out[name] = out.get(name, 0.0) + v
    return out


def cache_hit_from_snapshots(before, after):
    """/metrics 差分 -> 前缀缓存命中率（自适应版本命名：抓所有 prefix_cache 计数器）。

    排除 *_created（时间戳 gauge），保留 0 增量以便区分"无缓存命中"与"计数器缺失"。
    """
    deltas = {}
    for name, after_v in after.items():
        if "prefix_cache" not in name or name.endswith("_created"):
            continue
        b = before.get(name, 0.0)
        d = after_v - b
        if d >= 0:
            deltas[name] = d
    hits = next((v for k, v in deltas.items() if "hit" in k), None)
    queries = next((v for k, v in deltas.items() if "quer" in k), None)
    rate = round(hits / queries, 4) if (hits is not None and queries) else None
    return rate, deltas


class Sampler(object):
    """nvidia-smi 1Hz 采样（线程池里跑子进程，不阻塞事件循环）。"""

    def __init__(self, interval=2.0):
        self.interval = interval
        self.samples = []
        self._stop = False
        self._task = None

    async def _loop(self):
        while not self._stop:
            t0 = time.perf_counter()
            try:
                loop = asyncio.get_running_loop()
                out = await loop.run_in_executor(
                    None, lambda: subprocess.run(
                        # BENCH_NVIDIA_SMI：docker 内 nvidia-smi 不在 PATH 时可覆盖
                        [os.environ.get("BENCH_NVIDIA_SMI", "nvidia-smi"),
                         "--query-gpu=index,utilization.gpu,memory.used,"
                         "power.draw,temperature.gpu,clocks.sm",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=10).stdout)
                for line in (out or "").splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) == 6:
                        try:
                            self.samples.append({
                                "t": round(time.perf_counter() - T0, 3),
                                "gpu": int(parts[0]), "util": float(parts[1]),
                                "mem_mib": float(parts[2]), "power_w": float(parts[3]),
                                "temp_c": float(parts[4]), "sm_clk": float(parts[5])})
                        except ValueError:
                            continue
            except Exception:
                pass
            wait = self.interval - (time.perf_counter() - t0)
            if wait > 0:
                await asyncio.sleep(wait)

    def start(self):
        self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self):
        self._stop = True
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass


T0 = time.perf_counter()


async def fetch_text(session, url, timeout):
    try:
        async with session.get(url, timeout=timeout) as r:
            return await r.text()
    except Exception:
        return ""


async def one_request(session, sem, url, model, body, timeout, use_stream_options,
                      out, seq, prompt_builder):
    """单个流式请求：记录 TTFT/ITL/E2E 与 usage；异常记为失败请求。

    prompt_builder(seq) 由调用方在压测前预生成全部后缀（此处只剩字符串拼接），
    payload 在并发名额之外构造，临界区内不做 CPU 密集工作；
    计时从实际发出（sem 排队后）起算。
    """
    rec = {"seq": seq, "offset_ms": None, "ttft_ms": None, "itls_ms": [],
           "e2e_ms": None, "prompt_tokens": None, "completion_tokens": None,
           "prefill_tps": None, "decode_tps": None, "ok": False, "error": None}
    t0 = None
    try:
        payload = dict(body, prompt=prompt_builder(seq))
        if use_stream_options:
            payload["stream_options"] = {"include_usage": True}
        async with sem:
            t0 = time.perf_counter()
            rec["offset_ms"] = round((t0 - T0) * 1000, 1)
            async with session.post(url, json=payload, timeout=timeout) as resp:
                if resp.status != 200:
                    txt = (await resp.text())[:300]
                    raise RuntimeError("HTTP %d: %s" % (resp.status, txt))
                last = t0
                usage = None
                async for line in resp.content:
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    now = time.perf_counter()
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices and rec["ttft_ms"] is None:
                        rec["ttft_ms"] = round((now - t0) * 1000, 2)
                    elif rec["ttft_ms"] is not None:
                        rec["itls_ms"].append(round((now - last) * 1000, 2))
                    last = now
                rec["e2e_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if usage:
            rec["prompt_tokens"] = usage.get("prompt_tokens")
            rec["completion_tokens"] = usage.get("completion_tokens")
        # 单请求速度口径：decode = 输出 / decode 时长。
        # prefill 速度在汇总阶段统一计算——要剔除前缀缓存命中 token（共享前缀
        # 命中部分不算 prefill 工作量），依赖 /metrics 差分，见 main_async。
        if rec["ttft_ms"] is not None:
            n_out = rec["completion_tokens"] or (len(rec["itls_ms"]) + 1)
            if n_out and rec["e2e_ms"] and rec["e2e_ms"] > rec["ttft_ms"]:
                rec["decode_tps"] = round(
                    n_out / ((rec["e2e_ms"] - rec["ttft_ms"]) / 1000.0), 1)
        if rec["ttft_ms"] is not None:
            rec["ok"] = True
    except Exception as e:
        rec["error"] = repr(e)[:200]
        if t0 is not None:
            rec["e2e_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    out.append(rec)


async def warmup_request(session, url, model, prompt, timeout):
    """预热请求（共享前缀场景先建立前缀缓存，不计入统计）。"""
    body = {"model": model, "prompt": prompt, "max_tokens": 1,
            "temperature": 0.0, "stream": False}
    try:
        async with session.post(url, json=body, timeout=timeout) as r:
            await r.read()
            return r.status == 200
    except Exception:
        return False


async def main_async(opt):
    import aiohttp
    base = "http://%s:%d" % (opt.host, opt.port)
    url = base + "/v1/completions"
    timeout = aiohttp.ClientTimeout(total=opt.timeout)
    conn = aiohttp.TCPConnector(limit=max(opt.conc * 2, 32))
    summary = {"label": opt.label, "host": opt.host, "port": opt.port,
               "conc": opt.conc, "num": opt.num, "in_tokens": opt.in_tokens,
               "out_tokens": opt.out_tokens, "prefix_tokens": opt.prefix_tokens,
               "unique_tokens": max(0, opt.in_tokens - opt.prefix_tokens),
               "timeout_s": opt.timeout, "completed": 0, "failed": 0,
               "errors": [], "cache_hit_rate": None, "gpu_samples": []}

    async with aiohttp.ClientSession(connector=conn) as session:
        # 模型名
        model = opt.model
        if not model:
            txt = await fetch_text(session, base + "/v1/models", timeout)
            try:
                model = (json.loads(txt).get("data") or [{}])[0].get("id")
            except Exception:
                model = None
        summary["model"] = model
        if not model:
            summary["errors"].append("无法获取模型名（/v1/models 失败），用 --model 指定")
            print("BENCH_JSON:" + json.dumps(summary), flush=True)
            return

        # —— 真实语料：随机挑一个脚本同目录的 agent 长上下文 txt ——
        docs = find_corpus_docs()
        if not docs:
            summary["errors"].append(
                "语料缺失：脚本目录 %s 无 bench_corpus_*.txt（应由 runner 上传）"
                % os.path.dirname(os.path.abspath(__file__)))
            print("BENCH_JSON:" + json.dumps(summary), flush=True)
            return
        doc_path = random.choice(docs)          # 随机挑一个 txt
        try:
            with open(doc_path, encoding="utf-8", errors="replace") as f:
                doc_text = f.read()
        except OSError as e:
            summary["errors"].append("语料文档读取失败: %r" % e)
            print("BENCH_JSON:" + json.dumps(summary), flush=True)
            return

        # token 校准工具（/v1/tokenize 优先，completions max_tokens=1 探针兜底）
        cal = {"method": "uncalibrated", "iterations": 0}
        uniq_target = max(1, opt.in_tokens - opt.prefix_tokens)
        prefix_target = max(0, opt.prefix_tokens)

        async def count_tokens(text):
            try:
                async with session.post(base + "/v1/tokenize",
                                        json={"model": model, "prompt": text},
                                        timeout=aiohttp.ClientTimeout(total=60)) as r:
                    if r.status == 200:
                        ids = json.loads(await r.text()).get("tokens") or []
                        if ids:
                            cal["method"] = "tokenize"
                            return len(ids)
            except Exception:
                pass
            try:
                async with session.post(url, json={"model": model, "prompt": text,
                                                   "max_tokens": 1, "temperature": 0},
                                        timeout=aiohttp.ClientTimeout(total=180)) as r:
                    if r.status == 200:
                        pt = ((json.loads(await r.text()).get("usage")
                               or {}).get("prompt_tokens") or 0)
                        if pt > 0:
                            cal["method"] = "completions-probe"
                            return pt
            except Exception:
                pass
            return None

        async def tokenize_ids(text):
            try:
                async with session.post(base + "/v1/tokenize",
                                        json={"model": model, "prompt": text},
                                        timeout=aiohttp.ClientTimeout(total=120)) as r:
                    if r.status == 200:
                        ids = json.loads(await r.text()).get("tokens") or []
                        if ids:
                            return ids
            except Exception:
                pass
            return None

        async def detokenize(ids):
            try:
                async with session.post(base + "/detokenize",
                                        json={"model": model, "tokens": ids},
                                        timeout=aiohttp.ClientTimeout(total=60)) as r:
                    if r.status == 200:
                        d = json.loads(await r.text())
                        return d.get("prompt") if d.get("prompt") is not None else d.get("text")
            except Exception:
                pass
            return None

        async def fit_corpus_prefix(text, target):
            """真实语料共享前缀：先校准（服务端实测 token 数），超过目标则削掉多的。

            优先 /v1/tokenize 切前 target 个 token + /detokenize 还原（精确裁剪）；
            端点不可用时按字符比例估算裁剪点 + completions 探针复核（最多 2 次）。
            返回 (prefix_text, measured_tokens 或 None, info 统计)。
            """
            info = {"chars": len(text)}
            n_full = await count_tokens(text)
            info["tokens_full"] = n_full
            if n_full is None:
                info.update(method="uncalibrated", tokens_used=None, trimmed=False)
                return text, None, info
            if n_full <= target:
                info.update(method="as-is", tokens_used=n_full, trimmed=False)
                return text, n_full, info
            ids = await tokenize_ids(text)
            if ids and len(ids) >= target:
                trimmed = await detokenize(ids[:target])
                if trimmed:
                    n2 = await count_tokens(trimmed)   # 复核 tokenize 往返抖动
                    info.update(method="tokenize+detokenize", trimmed=True,
                                tokens_used=n2 if n2 is not None else target)
                    return trimmed, (n2 if n2 is not None else target), info
            cut = max(1, int(len(text) * target / float(n_full)))
            trimmed = text[:cut]
            n_cut = await count_tokens(trimmed)
            if n_cut and abs(n_cut - target) > max(16, int(target * 0.02)):
                cut = max(1, int(cut * target / float(n_cut)))
                trimmed2 = text[:cut]
                n2 = await count_tokens(trimmed2)
                if n2 is not None:
                    trimmed, n_cut = trimmed2, n2
            info.update(method="char-ratio+probe", trimmed=True, tokens_used=n_cut)
            return trimmed, n_cut, info

        # —— 一次性校准模式（runner 在矩阵前调用）：逐文档实测 + 就地裁剪 + 写
        #    sidecar（<stem>.calib.json），场景压测直接读结果，不再重复校准 ——
        if opt.calibrate:
            calib_out = {}
            for dp in docs:
                bname = os.path.basename(dp)
                try:
                    with open(dp, encoding="utf-8", errors="replace") as f:
                        text = f.read()
                except OSError as e:
                    calib_out[bname] = {"error": repr(e)}
                    print("%s: 读取失败 %r" % (bname, e), flush=True)
                    continue
                print("%s: 实测中（%d chars）..." % (bname, len(text)),
                      flush=True)
                try:
                    trimmed, used, finfo = await fit_corpus_prefix(text, prefix_target)
                except Exception as e:
                    # 单文档异常只记失败，不炸整个校准（剩余文档继续）
                    calib_out[bname] = {"error": repr(e)}
                    print("%s: 校准异常 %r" % (bname, e), flush=True)
                    continue
                if used is None:
                    calib_out[bname] = {"error": "无法实测 token（tokenize/探针均不可用）"}
                    print("%s: 无法实测 token" % bname, flush=True)
                    continue
                if trimmed is not text:
                    with open(dp, "w", encoding="utf-8", newline="\n") as f:
                        f.write(trimmed)          # 就地裁剪，后续场景直接用
                side = {"doc": bname, "chars": len(trimmed),
                        "tokens_full": finfo.get("tokens_full"),
                        "tokens_used": used, "trimmed": finfo.get("trimmed"),
                        "method": finfo.get("method")}
                with open(os.path.splitext(dp)[0] + ".calib.json",
                          "w", encoding="utf-8") as f:
                    json.dump(side, f, ensure_ascii=False)
                calib_out[bname] = side
                print("%s: 全文 %s tok -> 用 %s tok%s"
                      % (bname, side["tokens_full"], used,
                         "（已裁剪）" if side["trimmed"] else ""), flush=True)
            print("CALIB_JSON:" + json.dumps(calib_out, ensure_ascii=False),
                  flush=True)
            return

        # —— 共享前缀：语料全文。一次性校准已裁剪过则直接用（sidecar），
        #    否则现场实测裁剪（兜底路径）——
        side = None
        side_path = os.path.splitext(doc_path)[0] + ".calib.json"
        if os.path.isfile(side_path):
            try:
                with open(side_path, encoding="utf-8") as f:
                    side = json.load(f)
            except Exception:
                side = None
        if side and side.get("tokens_used"):
            prefix_text, p_act = doc_text, side["tokens_used"]
            corpus_info = dict(side)
        elif prefix_target > 0:
            prefix_text, p_act, corpus_info = await fit_corpus_prefix(
                doc_text, prefix_target)
        else:
            prefix_text, p_act = "", None
            corpus_info = {"chars": len(doc_text), "tokens_full": None,
                           "method": "disabled", "tokens_used": 0, "trimmed": False}
        summary["corpus"] = dict(corpus_info, doc=os.path.basename(doc_path),
                                 calib="one-shot" if (side and side.get("tokens_used"))
                                 else "client-fit")

        # —— 唯一后缀：语料文档的字符窗口 ——
        # 窗口长度按语料实测字符/token 比例换算（不逐场景再测）；
        # 窗口起点偏移 = seq × 7919 取模 -> 逐请求唯一（块级缓存不互撞）。
        if side and side.get("tokens_used"):
            avg_chars_per_tok = ((side.get("chars") or len(doc_text))
                                 / float(side["tokens_used"]))
        else:
            _full_tok = corpus_info.get("tokens_full")
            avg_chars_per_tok = (len(doc_text) / float(_full_tok)) if _full_tok else 4.0
        wc = max(64, int(uniq_target * avg_chars_per_tok))
        span = max(1, len(doc_text) - wc)
        summary["token_calibration"] = {
            "prefix_target_tokens": prefix_target, "prefix_actual_tokens": p_act,
            "prefix_chars": len(prefix_text),
            "suffix_target_tokens": uniq_target,
            "suffix_window_chars": wc,
            "chars_per_tok": round(avg_chars_per_tok, 4)}
        body = {"model": model, "max_tokens": opt.out_tokens, "temperature": 0.7,
                "ignore_eos": True, "stream": True}

        # 预热（共享前缀场景建立前缀缓存；后缀窗口偏移避开请求偏移集合，
        # 防止首个请求整段命中缓存）
        if opt.warmup > 0:
            req_offsets = {(i * 7919) % span for i in range(opt.num)}
            wu = random.randrange(span)
            for _ in range(64):
                if wu not in req_offsets:
                    break
                wu = random.randrange(span)
            ok = await warmup_request(session, url, model,
                                      prefix_text + " " + doc_text[wu:wu + wc],
                                      aiohttp.ClientTimeout(total=opt.timeout))
            summary["warmup_ok"] = ok

        # /metrics 前快照
        snap_before = parse_metrics(await fetch_text(session, base + "/metrics", timeout))

        # 压测开始前预生成全部后缀窗口（纯切片，内存开销可接受）
        suffixes = [doc_text[(i * 7919) % span:(i * 7919) % span + wc]
                    for i in range(opt.num)]

        def prompt_builder(seq):
            return (prefix_text + " " + suffixes[seq]).strip()

        # 压测
        sampler = Sampler(opt.sampler_interval)
        sampler.start()
        sem = asyncio.Semaphore(opt.conc)
        results = []
        t_start = time.perf_counter()

        tasks = []
        for i in range(opt.num):
            tasks.append(asyncio.get_running_loop().create_task(
                one_request(session, sem, url, model, body, timeout,
                            opt.stream_options, results, i, prompt_builder)))
        await asyncio.gather(*tasks, return_exceptions=True)
        duration = time.perf_counter() - t_start
        await sampler.stop()
        summary["gpu_samples"] = sampler.samples

        # /metrics 后快照 -> 命中率
        snap_after = parse_metrics(await fetch_text(session, base + "/metrics", timeout))
        rate, deltas = cache_hit_from_snapshots(snap_before, snap_after)
        summary["cache_hit_rate"] = rate
        summary["prefix_cache_counters"] = deltas

        # 汇总
        for i, rec in enumerate(results):
            rec["seq"] = i
        ok = [r for r in results if r["ok"]]
        summary["completed"] = len(ok)
        summary["failed"] = len(results) - len(ok)
        summary["errors"] = [r["error"] for r in results if r["error"]][:5]
        ttfts = [r["ttft_ms"] for r in ok]
        itls = [x for r in ok for x in r["itls_ms"]]
        tpots = [round((r["e2e_ms"] - r["ttft_ms"]) / max(1, (r["completion_tokens"] or 1) - 1), 3)
                 for r in ok if r["completion_tokens"]]
        e2es = [r["e2e_ms"] for r in ok]
        out_toks = [r["completion_tokens"] or opt.out_tokens for r in ok]
        in_toks = [r["prompt_tokens"] for r in ok if r["prompt_tokens"]]
        # 校准自检：服务端实测 prompt_tokens 均值应 ≈ 校准前缀 tok + 后缀目标 tok
        #（校准与后缀窗口各 ±2% 内 -> 总容差 5%；超出说明校准值/缓存可疑）
        if p_act and in_toks:
            exp_in = p_act + uniq_target
            mean_in = sum(in_toks) / float(len(in_toks))
            summary["corpus"]["used_server_mean"] = int(round(mean_in))
            summary["corpus"]["used_check"] = bool(
                abs(mean_in - exp_in) <= max(256.0, exp_in * 0.05))
        # prefill 速度口径：剔除前缀缓存命中 token（共享前缀命中部分不计入
        # prefill 工作量）。优先用 /metrics 差分的 prefix_cache hits（token 计数）
        # 均摊到每请求；计数器缺失时退化为配置 prefix_tokens（假设前缀全命中）。
        hits_tok = next((v for k, v in deltas.items() if "hit" in k), None)
        cached_per_req = (hits_tok / len(ok)) if (hits_tok is not None and ok) else None
        for r in ok:
            cached = cached_per_req if cached_per_req is not None else opt.prefix_tokens
            base = r["prompt_tokens"] or opt.in_tokens
            if r["ttft_ms"] is not None and base:
                r["prefill_tps"] = round(
                    max(1, base - cached) / (r["ttft_ms"] / 1000.0), 1)
        summary["prefill_basis"] = ("metrics-hits-per-req"
                                    if cached_per_req is not None else "prefix_tokens")
        prefill_tps = [r["prefill_tps"] for r in ok if r.get("prefill_tps")]
        decode_tps = [r["decode_tps"] for r in ok if r.get("decode_tps")]
        summary["duration_s"] = round(duration, 3)
        summary["req_throughput"] = round(len(ok) / duration, 3) if duration else None
        summary["output_tok_per_s"] = round(sum(out_toks) / duration, 1) if duration else None
        summary["total_tokens"] = {"input_avg": round(sum(in_toks) / len(in_toks), 1) if in_toks else None,
                                   "output_avg": round(sum(out_toks) / len(out_toks), 1) if out_toks else None}
        summary["ttft_ms"] = stats(ttfts)
        summary["itl_ms"] = stats(itls)
        summary["tpot_ms"] = stats(tpots)
        summary["e2e_ms"] = stats(e2es)
        summary["prefill_tps"] = stats(prefill_tps)
        summary["decode_tps"] = stats(decode_tps)
        # 口径统一（项目约定）：速度类 "p95" = 95% 请求 ≥ 该速度（慢而不极端），
        # 取值即标准升序 p5；延迟类（TTFT/ITL/TPOT/E2E）的 p95 维持行业升序口径
        # （95% 请求 ≤ 该值）。标准升序 p95（最快 5% 门槛）如需复查，用 JSONL 重算。
        for _name in ("prefill_tps", "decode_tps"):
            _st = summary[_name]
            _st["p95"] = _st.get("p5")
            _st.pop("p5", None)

    # 轨迹落盘
    if opt.jsonl:
        with open(opt.jsonl, "w", encoding="utf-8") as f:
            for rec in sorted(results, key=lambda r: r["seq"] or 0):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("BENCH_JSON:" + json.dumps(summary), flush=True)


def main():
    global T0
    T0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="infer-sota vLLM bench client")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--num", type=int, default=32)
    ap.add_argument("--in-tokens", type=int, default=1024, dest="in_tokens")
    ap.add_argument("--out-tokens", type=int, default=128, dest="out_tokens")
    ap.add_argument("--prefix-tokens", type=int, default=0, dest="prefix_tokens")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--sampler-interval", type=float, default=2.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--no-stream-options", dest="stream_options",
                    action="store_false", help="不使用 stream_options.include_usage")
    ap.add_argument("--calibrate", action="store_true",
                    help="一次性校准模式：逐语料文档实测 token 并就地裁剪 + 写 sidecar，"
                         "不发压测请求（runner 在矩阵前调用一次）")
    opt = ap.parse_args()
    try:
        asyncio.run(main_async(opt))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
