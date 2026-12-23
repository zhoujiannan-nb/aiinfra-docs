# -*- coding: utf-8 -*-
"""公开基准数据缓存（开源源：HuggingFace / GitHub raw）。

统一缓存到 <项目>/data/bench_cache/（data/ 已 gitignore，不入版本库）。
- 运行前可用 `python -m evals.bench_data prefetch` 一次性预下载；
- 也可以由首次 build_cases 按需自动下载（缺失时）。
- 离线/单测：设置环境变量 INFER_SOTA_BENCH_CACHE 指向临时目录即可。
"""
import os
import sys
import time
import urllib.request
from pathlib import Path

_HF = "https://huggingface.co/datasets/"
_GH_BFCL = "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/"

# rel_path -> (url, license, note)
SOURCES = {
    # Meta Multi-IF（3 轮 × 8 语言；数据 cc-by-nc-2.0，仅内部评测使用，不随仓库分发）
    "multi_if/multiIF_20241018.csv": (
        _HF + "facebook/Multi-IF/resolve/main/multiIF_20241018.csv",
        "cc-by-nc-2.0", "facebook/Multi-IF 4501 段 3 轮多语言对话"),
    # THUDM LongBench v2（503 题四选一；Apache-2.0）
    "longbench_v2/data.json": (
        _HF + "THUDM/LongBench-v2/resolve/main/data.json",
        "apache-2.0", "LongBench v2 全量 503 题（约 465MB）"),
    # Berkeley BFCL v4（AST 单轮子集；Apache-2.0）
    "bfcl/BFCL_v4_multiple.json": (
        _GH_BFCL + "BFCL_v4_multiple.json", "apache-2.0", "BFCL v4 multiple"),
    "bfcl/BFCL_v4_parallel.json": (
        _GH_BFCL + "BFCL_v4_parallel.json", "apache-2.0", "BFCL v4 parallel"),
    "bfcl/BFCL_v4_parallel_multiple.json": (
        _GH_BFCL + "BFCL_v4_parallel_multiple.json", "apache-2.0", "BFCL v4 parallel_multiple"),
    "bfcl/BFCL_v4_live_multiple.json": (
        _GH_BFCL + "BFCL_v4_live_multiple.json", "apache-2.0", "BFCL v4 live_multiple"),
    "bfcl/BFCL_v4_irrelevance.json": (
        _GH_BFCL + "BFCL_v4_irrelevance.json", "apache-2.0", "BFCL v4 irrelevance"),
    "bfcl/possible_answer/BFCL_v4_multiple.json": (
        _GH_BFCL + "possible_answer/BFCL_v4_multiple.json", "apache-2.0", "BFCL v4 答案"),
    "bfcl/possible_answer/BFCL_v4_parallel.json": (
        _GH_BFCL + "possible_answer/BFCL_v4_parallel.json", "apache-2.0", "BFCL v4 答案"),
    "bfcl/possible_answer/BFCL_v4_parallel_multiple.json": (
        _GH_BFCL + "possible_answer/BFCL_v4_parallel_multiple.json", "apache-2.0", "BFCL v4 答案"),
    "bfcl/possible_answer/BFCL_v4_live_multiple.json": (
        _GH_BFCL + "possible_answer/BFCL_v4_live_multiple.json", "apache-2.0", "BFCL v4 答案"),
    # EPFL JSONSchemaBench（test 切分；MIT）
    "jsonschema_bench/Github_hard/test-00000-of-00001.parquet": (
        _HF + "epfl-dlab/JSONSchemaBench/resolve/main/Github_hard/test-00000-of-00001.parquet",
        "mit", "JSONSchemaBench Github_hard test"),
    "jsonschema_bench/Github_ultra/test-00000-of-00001.parquet": (
        _HF + "epfl-dlab/JSONSchemaBench/resolve/main/Github_ultra/test-00000-of-00001.parquet",
        "mit", "JSONSchemaBench Github_ultra test"),
    "jsonschema_bench/Snowplow/test-00000-of-00001.parquet": (
        _HF + "epfl-dlab/JSONSchemaBench/resolve/main/Snowplow/test-00000-of-00001.parquet",
        "mit", "JSONSchemaBench Snowplow test"),
    "jsonschema_bench/Kubernetes/test-00000-of-00001.parquet": (
        _HF + "epfl-dlab/JSONSchemaBench/resolve/main/Kubernetes/test-00000-of-00001.parquet",
        "mit", "JSONSchemaBench Kubernetes test"),
    # 第二层：AI-MO AIME 验证集（2022–2024 六套卷 × 15 题 = 90 题；Apache-2.0）
    "aime/aimo-validation-aime.parquet": (
        _HF + "AI-MO/aimo-validation-aime/resolve/main/data/train-00000-of-00001.parquet",
        "apache-2.0", "AIME 2022–2024 共 90 题（含答案/解析/AoPS 链接）"),
    # 第二层：M-A-P SuperGPQA（26,529 题 10 选 1 学科知识题；ODC-By 1.0）
    "supergpqa/SuperGPQA-all.jsonl": (
        _HF + "m-a-p/SuperGPQA/resolve/main/SuperGPQA-all.jsonl",
        "odc-by", "SuperGPQA 全量 26,529 题（约 24MB）"),
}

NLTK_DATA_FILES = ("tokenizers/punkt", "tokenizers/punkt_tab")


def cache_root() -> Path:
    """基准数据缓存根目录（可用环境变量 INFER_SOTA_BENCH_CACHE 覆盖）。"""
    env = os.environ.get("INFER_SOTA_BENCH_CACHE")
    if env:
        return Path(env)
    root = Path(__file__).resolve().parent.parent
    return root / "data" / "bench_cache"


def ensure(rel: str, log=print) -> Path:
    """返回缓存文件路径；不存在则按 SOURCES 下载（原子替换）。"""
    p = cache_root() / rel
    if p.exists() and p.stat().st_size > 0:
        return p
    if rel not in SOURCES:
        raise FileNotFoundError("基准数据未登记来源: %s" % rel)
    if os.environ.get("INFER_SOTA_OFFLINE"):
        raise RuntimeError("缺少基准数据 %s（INFER_SOTA_OFFLINE 已设置，不联网下载；"
                           "请联网后先运行 python -m evals.bench_data prefetch）" % rel)
    url = SOURCES[rel][0]
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    log("  下载基准数据 %s ← %s" % (rel, url))
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        last = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total and got - last >= 20 * (1 << 20):
                    last = got
                    log("    … %.1f / %.1f MB（%.1f%%）" % (got / 1e6, total / 1e6, 100.0 * got / total))
    os.replace(tmp, p)
    log("  已缓存 %s（%.1f MB，%.1fs）" % (rel, p.stat().st_size / 1e6, time.time() - t0))
    return p


def nltk_data_dir() -> Path:
    d = cache_root() / "nltk_data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_nltk(log=print):
    """确保 nltk 的 punkt / punkt_tab 分词数据在缓存目录里。

    直接从 nltk_data 仓库（raw.githubusercontent）下载 zip 解压到 <cache>/nltk_data/tokenizers/；
    不走 nltk.download（部分环境会拦截它的 URL 检查）。
    """
    import io
    import zipfile
    import nltk
    d = nltk_data_dir()
    ds = str(d)
    if ds not in nltk.data.path:
        nltk.data.path.insert(0, ds)
    missing = []
    for rel in NLTK_DATA_FILES:
        try:
            nltk.data.find(rel)
        except LookupError:
            missing.append(rel)
    if not missing:
        return
    if os.environ.get("INFER_SOTA_OFFLINE"):
        raise RuntimeError("缺少 nltk 分词数据（punkt / punkt_tab）；请先联网运行 python -m evals.bench_data prefetch")
    log("  下载 nltk 分词数据 → %s" % ds)
    for pkg in ("punkt", "punkt_tab"):
        url = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/%s.zip" % pkg
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=120) as r:
            blob = r.read()
        zipfile.ZipFile(io.BytesIO(blob)).extractall(d / "tokenizers")
        log("    ✓ %s（%.1f MB）" % (pkg, len(blob) / 1e6))
    still = []
    for rel in NLTK_DATA_FILES:
        try:
            nltk.data.find(rel)
        except LookupError:
            still.append(rel)
    if still:
        raise RuntimeError("nltk 分词数据不可用: %s（请检查网络后重跑 python -m evals.bench_data prefetch）" % ", ".join(still))


def prefetch(only=None, log=print):
    """预下载全部（或指定前缀的）基准数据 + nltk 分词数据。"""
    ok, fail = 0, []
    for rel in SOURCES:
        if only and not any(rel.startswith(x) for x in only):
            continue
        try:
            ensure(rel, log=log)
            ok += 1
        except Exception as e:  # pragma: no cover - 依赖网络
            fail.append("%s: %r" % (rel, e))
            log("  [x] %s 下载失败: %r" % (rel, e))
    if any(rel.startswith("multi_if/") for rel in SOURCES if not only or "multi_if" in only):
        try:
            ensure_nltk(log=log)
        except Exception as e:
            fail.append("nltk: %r" % (e,))
            log("  [x] nltk 数据: %r" % (e,))
    log("基准数据预下载完成：成功 %d 个文件%s" % (ok, ("，失败 %d 项" % len(fail)) if fail else ""))
    return {"ok": ok, "failed": fail}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = sys.argv[1:]
    if args and args[0] == "prefetch":
        only = args[1:] or None
        res = prefetch(only=only)
        raise SystemExit(0 if not res["failed"] else 1)
    if args and args[0] == "status":
        for rel, (url, lic, note) in SOURCES.items():
            p = cache_root() / rel
            print("%-8s %9s  %s  [%s] %s" % ("✓" if p.exists() else "缺失", (p.stat().st_size if p.exists() else "-"), rel, lic, note))
    else:
        print("用法: python -m evals.bench_data {prefetch [前缀...] | status}")
