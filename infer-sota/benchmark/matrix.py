# -*- coding: utf-8 -*-
"""Benchmark 场景矩阵：128k 共享前缀 + 新增前缀（2k / 4.5k）× 并发（8~128）。

场景语义（长上下文 + 前缀缓存）：
  - 全部请求共享同一 128k 前缀；预热 1 发建立前缀缓存（不计入统计），
    之后仅新增部分真正走 prefill，命中率约 96%~98%；
  - 新增前缀（唯一后缀）两档：2048（2k）/ 4608（4.5k = 4.5×1024）token；
  - 文本：句式模板组成的有意义文档（客户端内生成，不再随机词表拼接）；
    token 数经 tokenize/探针双路探测迭代矫正（summary.token_calibration），
    后缀开头嵌入请求序号保证逐请求唯一；
  - 输出长度 = 新增输入 × 1/4（OUT_DIV）：2k → 512；4.5k → 1152 token；
  - 并发 N = 8 / 16 / 32 / 64 / 96 / 128（闭式并发，semaphore 压满在途数）；
  - 共 6 × 2 = 12 个场景；每场景请求数 num = clamp(2×conc, 32, 128)。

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
NUM_MIN, NUM_MAX = 32, 128         # 每场景请求数夹取范围
WARMUP = 1                         # 预热 1 发建立共享前缀缓存，不计入统计
CASE_TYPE = "shared_prefix"
CALIB_CONC = 1                     # 单并发 prefill 校准（无排队 -> 纯 prefill）
CALIB_NUM = 8                      # 每档校准请求数（够 avg + 慢尾样本）
CALIB_TYPE = "prefill_calib"


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def default_num(conc):
    """每场景请求数：至少 2× 并发（保证 p95 样本量且并发压满），封顶控时长。"""
    return int(_clamp(2 * conc, NUM_MIN, NUM_MAX))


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


def calib_cases(prefix_tokens, unique_tokens_list, out_div):
    """单并发（conc=1）prefill 校准场景：每个新增前缀档一个，矩阵前先跑。

    无排队，预热后 TTFT ≈ 新增部分纯 prefill 耗时，即"单并发 prefill 速度"
    （(prompt_tokens − 缓存命中) / ttft）的干净口径；prefill 图（柱状图）
    用这组场景的值，不受并发扫描的排队效应影响。
    """
    prefix = int(prefix_tokens)
    out_div = int(out_div)
    cases = []
    for u in sorted(int(x) for x in unique_tokens_list):
        cases.append({
            "case_key": "calib_u%d_c%d" % (u, CALIB_CONC),
            "type": CALIB_TYPE,
            "conc": CALIB_CONC,
            "in_tokens": prefix + u,
            "out_tokens": int(u // out_div),
            "prefix_tokens": prefix,
            "unique_tokens": u,
            "num": CALIB_NUM,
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