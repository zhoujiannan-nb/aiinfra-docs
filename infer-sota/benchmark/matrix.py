# -*- coding: utf-8 -*-
"""Benchmark 场景矩阵：128k 共享前缀 + 新增前缀（2k / 4.5k）× 并发（8~128）。

场景语义（长上下文 + 前缀缓存）：
  - 全部请求共享同一 128k 前缀；预热 1 发建立前缀缓存（不计入统计），
    之后仅新增部分真正走 prefill，命中率约 96%~98%；
    前缀文本用真实 agent 长上下文语料（benchmark/corpus/）：runner 每次 run
    从语料池随机选 1 条上传（其余不上传），服务端实测 token 并裁掉超出部分；
    唯一后缀为同一文档的字符窗口（见 bench_client.py / runner.py）；
  - 新增前缀（唯一后缀）两档：2048（2k）/ 4608（4.5k = 4.5×1024）token，
    取自同一语料文档的字符窗口（窗口起点偏移含请求序号 -> 逐请求唯一）；
  - 输出长度 = 新增输入 × 1/4（OUT_DIV）：2k → 512；4.5k → 1152 token；
  - 并发 N = 8 / 16 / 32 / 64 / 96 / 128（闭式并发，semaphore 压满在途数）；
  - 共 6 × 2 = 12 个场景；每场景请求数 num = 并发（一波压满，最快口径；
    需要更多分位数样本用 --num 覆盖）；
  - 矩阵之前对选中语料做一次远端校准（客户端 --calibrate 模式）：目标服务端
    实测 token 数、超出目标的就地裁剪并写 sidecar，场景直接读结果；
    校准结果按（语料内容 sha + 目标 tok + 模型名）落本地缓存，同语料+同模型
    的后续 run 直接复用，不再实测。

每个场景采集三类曲线（横轴=并发，按新增前缀分组成对曲线）：
  - TTFT        单请求口径 avg / p95（95% 请求不高于该延迟）
  - prefill 速度  (prompt_tokens − 前缀缓存命中) / ttft（只算新增部分，含排队）
                avg / p95（项目口径：95% 请求 ≥ 该速度，取值=标准升序 p5）
  - decode 速度   completion_tokens / (e2e - ttft)（单流解码速度）
                avg / p95（项目口径：95% 请求 ≥ 该速度，取值=标准升序 p5）
曲线渲染见 charts.py。
"""

DEFAULT_CONC = [8, 16, 32, 64, 96, 128]
SHARED_PREFIX_TOKENS = 131072      # 128k 共享前缀
UNIQUE_SUFFIXES = [2048, 4608]     # 新增前缀 2k / 4.5k
OUT_DIV = 4                        # 输出 = 新增输入 ÷ 4（输出为新增输入的 1/4）
WARMUP = 1                         # 预热 1 发建立共享前缀缓存，不计入统计
CASE_TYPE = "shared_prefix"
CALIB_TYPE = "prefill_calib"       # 旧版校准场景类型（仅用于曲线图排除，不再产生）


def default_num(conc):
    """每场景请求数 = 并发（一波压满，最快口径）；分位数样本不足用 --num 覆盖。"""
    return int(conc)


def build_cases(conc=None, prefix_tokens=None, unique_tokens=None,
                out_div=None, num_override=None):
    """生成场景列表：新增前缀升序 × 并发升序。

    返回 case dict 列表：case_key / type / conc / in_tokens(总输入) /
    out_tokens / prefix_tokens(共享) / unique_tokens(新增) / num / warmup。
    """
    conc = list(conc or DEFAULT_CONC)
    prefix = int(prefix_tokens if prefix_tokens is not None else SHARED_PREFIX_TOKENS)
    uniques = sorted(int(u) for u in
                     (unique_tokens if unique_tokens else UNIQUE_SUFFIXES))
    out_div = int(out_div or OUT_DIV)
    cases = []
    for u in uniques:
        out = int(u // out_div)
        for c in conc:
            cases.append({
                "case_key": "p%d_u%d_c%d" % (prefix, u, c),
                "type": CASE_TYPE,
                "conc": int(c),
                "in_tokens": prefix + u,     # 总输入 = 共享前缀 + 新增前缀
                "out_tokens": out,
                "prefix_tokens": prefix,
                "unique_tokens": u,
                "num": int(num_override or default_num(c)),
                "warmup": WARMUP,
            })
    return cases


def estimate_timeout(case, default_cap=5400):
    """场景超时启发式（秒）。

    预热后共享前缀命中缓存，实际 prefill 只算新增部分；单请求耗时约
    = 新增输入 prefill + 输出 decode（按高并发下单流 20 tok/s 估算），
    再按波次（num/conc）与 3 倍裕量放大，上限 default_cap。
    """
    per_req = case["unique_tokens"] / 1000.0 * 0.5 + case["out_tokens"] / 20.0
    waves = case["num"] / float(case["conc"])
    return int(min(default_cap, max(900, waves * per_req * 3)))