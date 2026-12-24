# -*- coding: utf-8 -*-
"""精简评测 · SuperGPQA 学科知识十选一（M-A-P/SuperGPQA，按 seed 分层抽 100 题）。

角色：主测 —— 知识推理 + 通过率 / CoT token / 思考截断三项一起看（实测量化三档在此最易出现
16k 截断与 token 膨胀）。
- 数据：m-a-p/SuperGPQA（ODC-By 1.0）`SuperGPQA-all.jsonl`（26,529 题，约 24MB；首次使用自动缓存到
  data/bench_cache/）。字段：uuid/question/options/answer/answer_letter/discipline/field/subfield/
  difficulty/is_calculation；13 个学科（Science/Engineering/Medicine/…），选项 4–10 个不等。
- 候选池：只保留「恰好 10 个选项、选项文本互不相同且非空、answer_letter ∈ A–J 且与 answer 文本一致、
  题干非空」的题（选项重复会让题意有歧义，直接不入池）。
- 抽样：按 seed 在学科内分层抽样——按各学科题量比例用最大余数法分配 100 个名额，每学科内 `rng.sample`；
  第一轮 40 题沿用旧版抽样序列（同 seed 下旧 40 题原样保留为子集，历史 run 可按 case_key 继续配对），
  第二轮 60 题用独立 rng 从剩余池按学科比例补足，合并后按 (学科, uuid) 排序；
  同一 seed 完全可复现，不同 seed 换一批题。
- 题面：英文四段式（题干 + A–J 选项 + 末行 "Answer: X" 格式要求）；**每题选项顺序按 (seed, uuid)
  确定性重排**（答案字母随选项一起重映射），消除原始数据集的选项位置偏差。
- 打分：从回复抽选项字母（Answer: X / \boxed{X} / 末行独立字母 / 末行 "X. …" / 唯一 (X)），与
  check.answer 精确匹配；pass = 字母一致且未被截断；二值计分（1.0 / 0.0）。10 选 1 随机猜中率 10%。
- kind = 学科（discipline）。
"""
import json
import random
import re

from .. import bench_data

SEED_MULT = 0x53475051  # "SGPQ"
REL = "supergpqa/SuperGPQA-all.jsonl"
DEFAULT_CASES = 100  # 扩到 100 题以增加区分度（旧版 40 题原样保留为子集，历史 run 可按 case_key 继续配对）
BASE_CASES = 40      # 旧版 40 题的抽样序列（原样保留：同 seed 下旧 40 题与历史完全一致）
MAX_TOKENS = 16384  # 学科题要推理 + 读 10 个选项（8192 实测 40 题中 5 题 reasoning 截断）
LETTERS = "ABCDEFGHIJ"

PROMPT_TPL = (
    "Answer the following multiple-choice question. Think step by step, then give your final answer "
    "as a single capital letter (one of A, B, C, D, E, F, G, H, I, J) on the last line in the form: "
    "Answer: X\n\n"
    "Question:\n{question}\n\n"
    "Options:\n{options}"
)


def default_cases(seed=0):
    return DEFAULT_CASES


def load_pool(log=None):
    """读取 jsonl 并过滤成干净候选池（按 uuid 排序），返回 dict 列表。"""
    path = bench_data.ensure(REL, log=log or (lambda *_a: None))
    pool = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            opts = r.get("options") or []
            if not isinstance(opts, list) or len(opts) != 10:
                continue
            texts = [str(o).strip() for o in opts]
            if any(not t for t in texts) or len(set(texts)) != 10:
                continue   # 空选项 / 重复选项 → 题意有歧义，不入池
            letter = str(r.get("answer_letter") or "").strip().upper()
            if letter not in LETTERS:
                continue
            idx = LETTERS.index(letter)
            ans_text = str(r.get("answer") if r.get("answer") is not None else "").strip()
            if not ans_text or texts[idx] != ans_text:
                continue   # 答案字母与选项文本对不上 → 不入池
            question = str(r.get("question") or "").strip()
            if not question:
                continue
            pool.append({
                "uuid": str(r.get("uuid") or "").strip(),
                "question": question,
                "options": texts,
                "answer": ans_text,
                "answer_letter": letter,
                "discipline": str(r.get("discipline") or "Other").strip() or "Other",
                "field": str(r.get("field") or "").strip(),
                "subfield": str(r.get("subfield") or "").strip(),
                "difficulty": str(r.get("difficulty") or "").strip(),
                "is_calculation": bool(r.get("is_calculation")),
            })
    pool = [r for r in pool if r["uuid"]]
    pool.sort(key=lambda r: r["uuid"])
    return pool


def allocate_by_group(counts: dict, k: int) -> dict:
    """按最大余数法把 k 个名额按各学科池大小比例分配（确定性；余数相同按学科名排序）。"""
    total = sum(int(v) for v in counts.values())
    alloc = {d: 0 for d in counts}
    if total <= 0 or k <= 0:
        return alloc
    exact = {d: k * int(n) / float(total) for d, n in counts.items()}
    for d in counts:
        alloc[d] = min(int(counts[d]), int(exact[d]))
    rem = k - sum(alloc.values())
    order = sorted(counts, key=lambda d: (-(exact[d] - int(exact[d])), d))
    i = 0
    while rem > 0:
        d = order[i % len(order)]
        if alloc[d] < int(counts[d]):
            alloc[d] += 1
            rem -= 1
        i += 1
        if i > 10000 * max(1, len(order)):
            break
    return alloc


def _shuffled_options(r, seed):
    """按 (seed, uuid) 确定性重排选项；返回 (新选项列表, 新答案字母, 新答案下标)。"""
    opts = list(r["options"])
    ans_idx = LETTERS.index(r["answer_letter"])
    order = list(range(len(opts)))
    random.Random("supergpqa:%s:%s" % (int(seed), r["uuid"])).shuffle(order)
    new_opts = [opts[i] for i in order]
    new_idx = order.index(ans_idx)
    return new_opts, LETTERS[new_idx], new_idx


def _make_case(r, seed):
    opts, letter, ans_idx = _shuffled_options(r, seed)
    options_block = "\n".join("%s. %s" % (LETTERS[i], o) for i, o in enumerate(opts))
    prompt = PROMPT_TPL.format(question=r["question"], options=options_block)
    return {
        "case_key": "sgpqa:" + r["uuid"],
        "suite": "supergpqa",
        "kind": r["discipline"],
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"answer": letter, "answer_text": r["answer"], "uuid": r["uuid"],
                  "discipline": r["discipline"], "field": r["field"],
                  "subfield": r["subfield"], "difficulty": r["difficulty"],
                  "is_calculation": r["is_calculation"],
                  "original_letter": r["answer_letter"]},
        "meta": {"uuid": r["uuid"], "discipline": r["discipline"], "field": r["field"],
                 "subfield": r["subfield"], "difficulty": r["difficulty"],
                 "is_calculation": r["is_calculation"], "answer_index": ans_idx,
                 "question_chars": len(r["question"]),
                 "options_chars": sum(len(o) for o in opts)},
    }


def _sample_round(groups, seed, k, tag=0):
    """一轮按学科分层的抽样（最大余数法分配名额，每学科 rng.sample）。

    tag=0 的 rng 种子与旧版一致（seed * SEED_MULT + 131），在 k=40 时抽出的 40 题与旧版完全相同；
    第二轮（tag=1）用独立 rng 从剩余池补足，避免改变第一轮旧题的抽样序列。
    """
    rng = random.Random(seed * SEED_MULT + 131 + tag)
    alloc = allocate_by_group({d: len(v) for d, v in groups.items()}, k)
    picked = []
    for disc in sorted(groups):
        n = min(int(alloc.get(disc, 0)), len(groups[disc]))
        if n > 0:
            picked.extend(rng.sample(groups[disc], n))
    if len(picked) < k:   # 理论上不会发生（名额分配不超池大小）；兜底从池内补足
        have = set(r["uuid"] for r in picked)
        rest = [r for g in groups.values() for r in g if r["uuid"] not in have]
        picked.extend(rng.sample(rest, min(k - len(picked), len(rest))))
    return picked


def build_cases(seed=0, limit=None, **opts):
    seed = int(seed)
    pool = load_pool()
    if not pool:
        raise RuntimeError("SuperGPQA 候选池为空（%s 无有效记录）" % REL)
    groups = {}
    for r in pool:
        groups.setdefault(r["discipline"], []).append(r)
    total = sum(len(v) for v in groups.values())
    k = min(DEFAULT_CASES, total)
    if k <= BASE_CASES:
        picked = _sample_round(groups, seed, k)
    else:
        picked = _sample_round(groups, seed, BASE_CASES)      # 历史 40 题：抽样序列与旧版完全一致
        have = set(r["uuid"] for r in picked)
        rest_groups = {}
        for d, v in groups.items():
            rest = [r for r in v if r["uuid"] not in have]
            if rest:
                rest_groups[d] = rest
        picked = picked + _sample_round(rest_groups, seed, k - len(picked), tag=1)
    picked.sort(key=lambda r: (r["discipline"], r["uuid"]))
    cases = [_make_case(r, seed) for r in picked[:k]]
    if limit:
        cases = cases[:int(limit)]
    return cases


# ---------------------------------------------------------------- 打分
# 关键词用 (?i:...) 局部忽略大小写；选项字母必须大写（除非是 "Answer: d" 这种带冒号/等号的写法），
# 避免 "the answer is a fraction" 这类句子被误抽成字母 A。
_RE_BOXED = re.compile(r"\\boxed\s*\{\s*[\(\[]?([A-Ja-j])[\)\]]?\s*(?:\.[\w ]*)?\}")
_RE_ANS_IS = re.compile(
    r"(?i:final\s+answer|correct\s+answer|correct\s+option|correct\s+choice|answer|option|choice)"
    r"\s+(?i:is)\s*[:：]?\s*[\(\[]?\s*([A-J])\s*[\)\]]?(?![A-Za-z])")
_RE_ANS_COLON = re.compile(
    r"(?i:final\s+answer|correct\s+answer|correct\s+option|answer|option|choice)"
    r"\s*[:=：]\s*[\(\[]?\s*([A-Ja-j])\s*[\)\]]?(?![A-Za-z])")
_RE_ANS_LOOSE = re.compile(
    r"(?i:final\s+answer|correct\s+answer|answer)\s+[\(\[]?\s*([A-J])\s*[\)\]]?(?![A-Za-z])")
_RE_LINE = re.compile(r"^\s*[\(\[]?([A-Ja-j])[\)\]]?\s*[\.\)\:]?\s*$")
# 只认 "A. 文本" / "A: 文本"（不认 "(A) 文本"，括号选项统一交给 paren_unique 判唯一，避免列出多个选项时误抽）
_RE_OPT_LINE = re.compile(r"^\s*[\(\[]?([A-Ja-j])[\)\]]?\s*[\.\:]\s+\S")
_RE_OPT_PAREN = re.compile(r"(?:^|\n)\s*[\(\[]([A-Ja-j])[\)\]]")


def extract_choice(text):
    """从回复里抽选项字母（A–J）；抽不到返回 (None, '')。返回 (letter, how)。"""
    if not text:
        return None, ""
    cleaned = str(text).replace("*", "").replace("`", "")
    for rx, how in ((_RE_ANS_IS, "answer_is"), (_RE_ANS_COLON, "answer_kw"),
                    (_RE_BOXED, "boxed")):
        hits = rx.findall(cleaned)
        if hits:
            return hits[-1].upper(), how
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        mm = _RE_LINE.match(ln)
        if mm:
            return mm.group(1).upper(), "line"
    hits = _RE_ANS_LOOSE.findall(cleaned)
    if hits:
        return hits[-1].upper(), "answer_loose"
    for ln in reversed(lines[-2:]):
        mm = _RE_OPT_LINE.match(ln)
        if mm:
            return mm.group(1).upper(), "opt_line"
    cands = set(x.upper() for x in _RE_OPT_PAREN.findall("\n" + cleaned))
    if len(cands) == 1:
        return cands.pop(), "paren_unique"
    return None, ""


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        err = output.get("error") or "request failed"
        return {
            "pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err,
        }
    text = output.get("content") or ""
    want = chk.get("answer") or ""
    got, how = extract_choice(text)
    checks = [{"name": "answer_extract", "pass": got is not None,
               "detail": ("抽到 %s（%s）" % (got, how)) if got else "回复里未找到选项字母"}]
    ok = bool(got) and got == want
    checks.append({"name": "answer_match", "pass": ok,
                   "detail": "got %s want %s" % (got, want)})
    truncated = output.get("finish_reason") == "length"
    if truncated:
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "finish_reason=length（输出被 max_tokens 截断）"})
        ok = False
    detail = "ok" if ok else ("抽到 %s，正确答案 %s" % (got, want) if got else "未抽到答案（want %s）" % want)
    if truncated:
        detail += "；finish_reason=length 截断"
    return {"pass": ok, "score": 1.0 if ok else 0.0, "checks": checks,
            "detail": detail, "status": "ok"}
