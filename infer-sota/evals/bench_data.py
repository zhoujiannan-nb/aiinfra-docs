# -*- coding: utf-8 -*-
"""公开基准数据缓存（开源源：HuggingFace）。

统一缓存到 <项目>/data/bench_cache/（data/ 已 gitignore，不入版本库）。
- 运行前可用 `python -m evals.bench_data prefetch` 一次性预下载；
- 也可以由首次 build_cases 按需自动下载（缺失时）；
- 离线/单测：设置环境变量 INFER_SOTA_BENCH_CACHE 指向临时目录即可。

精简后只保留 4 个套件用到的 4 个文件（Multi-IF / LongBench v2 / BFCL 已砍，不再下载）。
"""
import os
import sys
import time
import urllib.request
from pathlib import Path

_HF = "https://huggingface.co/datasets/"

# rel_path -> (url, license, note)
SOURCES = {
    # EPFL JSONSchemaBench（test 切分；MIT）—— 只下默认用到的 2 个难子集
    "jsonschema_bench/Github_hard/test-00000-of-00001.parquet": (
        _HF + "epfl-dlab/JSONSchemaBench/resolve/main/Github_hard/test-00000-of-00001.parquet",
        "mit", "JSONSchemaBench Github_hard test"),
    "jsonschema_bench/Github_ultra/test-00000-of-00001.parquet": (
        _HF + "epfl-dlab/JSONSchemaBench/resolve/main/Github_ultra/test-00000-of-00001.parquet",
        "mit", "JSONSchemaBench Github_ultra test"),
    # AI-MO AIME 验证集（2022–2024 六套卷 × 15 题 = 90 题；Apache-2.0）
    "aime/aimo-validation-aime.parquet": (
        _HF + "AI-MO/aimo-validation-aime/resolve/main/data/train-00000-of-00001.parquet",
        "apache-2.0", "AIME 2022–2024 共 90 题（含答案/解析/AoPS 链接）"),
    # M-A-P SuperGPQA（26,529 题 10 选 1 学科知识题；ODC-By 1.0）
    "supergpqa/SuperGPQA-all.jsonl": (
        _HF + "m-a-p/SuperGPQA/resolve/main/SuperGPQA-all.jsonl",
        "odc-by", "SuperGPQA 全量 26,529 题（约 24MB）"),
}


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


def prefetch(only=None, log=print):
    """预下载全部（或指定前缀的）基准数据。"""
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
