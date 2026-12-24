# -*- coding: utf-8 -*-
"""精简评测 · AIME 数学精确答案（AI-MO/aimo-validation-aime，2022–2024 固定 40 题）。

角色：数学能力 + CoT token 传感器（题目确定、答案精确；满血 API 全量 40 题 40/40 饱和，区分度主要在
CoT token 比与偶发尾部失败/截断；实测 IQ1_M/API 逐题 token 几何均值 +27%）。
- 数据：AI-MO/aimo-validation-aime（Apache-2.0）`data/train-00000-of-00001.parquet`，共 90 题 =
  AIME 2022 I/II、2023 I/II、2024 I/II 六套卷 × 15 题；字段 id/problem/solution/answer/url，
  answer 为 0–999 的整数字符串（可能带前导零如 "004"），url 指向 AoPS wiki（据此解析年份/卷别/题号）。
  首次使用自动缓存到 data/bench_cache/（约 0.26MB）。
- **固定 40 题（不随评测 seed 变化）**：按卷分层、固定种子抽样——六套卷分别固定抽
  7 / 7 / 7 / 7 / 6 / 6 题（2022-I、2022-II、2023-I、2023-II、2024-I、2024-II），
  覆盖全部六套卷与各难度段；同一份数据 → 每次构建的 case_key / 题面 / check 完全一致。
- 题面：英文，要求给出推理并把最终整数放进 \\boxed{}；答案 0–999。
- 打分：从回复里抽最终整数（\\boxed{} → "final answer is N / Answer: N" → 末行 **N** →
  末行整数 → 全文最后一个独立整数兜底），按整数比较（容忍前导零，如 \\boxed{004} == 4）；
  pass = 抽到且相等且未被 max_tokens 截断；二值计分（1.0 / 0.0）。
- kind = 卷别（如 "2024-I"）；check 含 answer（int）/ answer_raw / id / year / paper / num / url。
"""
import random
import re

from .. import bench_data

REL = "aime/aimo-validation-aime.parquet"
DEFAULT_CASES = 40
MAX_TOKENS = 24576  # AIME 要逐步演算，给推理模型留足 reasoning 预算（16384 实测 40 题仍有 1 题截断）

FIXED_SEED = 0xA1E24   # 固定 40 题的抽样种子（与评测 seed 无关）
# 每套卷固定抽几题（合计 40）：覆盖 2022–2024 六套 AIME 卷
PICK_PER_CONTEST = [
    (2022, "I", 7), (2022, "II", 7),
    (2023, "I", 7), (2023, "II", 7),
    (2024, "I", 6), (2024, "II", 6),
]

PROMPT_TPL = (
    "Solve the following AIME problem. The answer is an integer from 0 to 999.\n"
    "Show your reasoning, then put the final answer in \\boxed{{}}.\n\n"
    "Problem:\n{problem}"
)

_RE_URL = re.compile(r"(\d{4})_AIME_(I|II)_Problems/Problem_(\d+)")
_RE_URL_FALLBACK = re.compile(r"(\d{4})[_\-]AIME[_\-]?(I|II)?[_\-]?(\d+)", re.I)


def default_cases(seed=0):
    return DEFAULT_CASES


def _parse_url(url):
    """从 AoPS wiki url 解析 (year, paper, num)；解析不了返回 None。"""
    s = str(url or "")
    m = _RE_URL.search(s)
    if not m:
        m = _RE_URL_FALLBACK.search(s)
    if not m:
        return None
    paper = (m.group(2) or "I").upper()
    return int(m.group(1)), paper, int(m.group(3))


def load_pool(log=None):
    """读取并校验 90 题池（按 year/paper/num 排序），字段不合法/答案非 0–999 整数的行不入池。"""
    import pyarrow.parquet as pq
    path = bench_data.ensure(REL, log=log or (lambda *_a: None))
    rows = pq.read_table(path).to_pylist()
    pool = []
    for r in rows:
        parsed = _parse_url(r.get("url"))
        if not parsed:
            continue
        year, paper, num = parsed
        prob = str(r.get("problem") or "").strip()
        ans_raw = str(r.get("answer") if r.get("answer") is not None else "").strip()
        if not prob or not re.fullmatch(r"\d{1,3}", ans_raw):
            continue
        ans = int(ans_raw)
        if not (0 <= ans <= 999):
            continue
        pool.append({"id": str(r.get("id")), "problem": prob, "answer": ans,
                     "answer_raw": ans_raw, "year": year, "paper": paper, "num": num,
                     "url": str(r.get("url") or "")})
    pool.sort(key=lambda x: (x["year"], x["paper"], x["num"]))
    return pool


def _fixed_pick(pool):
    """固定 40 题：按 PICK_PER_CONTEST 分层、固定种子抽样（与评测 seed 无关）。"""
    rng = random.Random(FIXED_SEED)
    picked = []
    for year, paper, k in PICK_PER_CONTEST:
        sub = [r for r in pool if r["year"] == year and r["paper"] == paper]
        if len(sub) < k:
            raise RuntimeError(
                "AIME 数据不足：%d-%s 只有 %d 题（需要 %d 题；检查 %s 是否完整）" % (
                    year, paper, len(sub), k, REL))
        picked.extend(rng.sample(sub, k))
    picked.sort(key=lambda r: (r["year"], r["paper"], r["num"]))
    return picked


def _make_case(r):
    prompt = PROMPT_TPL.format(problem=r["problem"])
    return {
        "case_key": "aime:%d-%s-%02d" % (r["year"], r["paper"], r["num"]),
        "suite": "aime",
        "kind": "%d-%s" % (r["year"], r["paper"]),
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"answer": r["answer"], "answer_raw": r["answer_raw"], "id": r["id"],
                  "year": r["year"], "paper": r["paper"], "num": r["num"], "url": r["url"]},
        "meta": {"id": r["id"], "year": r["year"], "paper": r["paper"], "num": r["num"],
                 "answer_raw": r["answer_raw"], "problem_chars": len(r["problem"])},
    }


def build_cases(seed=0, limit=None, **opts):
    """构建固定 40 题（seed 不影响选题：AIME 题量有限，固定同一批 40 题便于逐题对比）。"""
    pool = load_pool()
    picked = _fixed_pick(pool)
    if len(picked) < DEFAULT_CASES:
        raise RuntimeError("AIME 候选不足：仅 %d 题（需要 %d）" % (len(picked), DEFAULT_CASES))
    cases = [_make_case(r) for r in picked[:DEFAULT_CASES]]
    if limit:
        cases = cases[:int(limit)]
    return cases


# ---------------------------------------------------------------- 打分
_BOX_OPEN = re.compile(r"\\boxed\s*\{")
_RE_FINAL = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:|=)?\s*[:：]?\s*[\\$]*\s*[\(\[]?\s*(-?\d{1,4})\b",
    re.I)
_RE_BOLD = re.compile(r"(?:\*\*|__)\s*(-?\d{1,4})\s*(?:\*\*|__)")
_RE_INT = re.compile(r"(?<![\d.])(-?\d{1,4})(?![\d.])")
_RE_PURE_INT = re.compile(r"^\s*[\\$]*\s*[\(\[]?\s*(-?\d{1,4})\s*[\)\]]?\s*[\\$]*\s*[.,;]?\s*$")


def _balanced_inner(text, open_idx):
    """text[open_idx] 是 '{'，返回配平花括号内部文本（找不到闭合返回 None）。"""
    depth = 0
    for i in range(open_idx, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1:i]
    return None


def _boxed_values(text):
    """按出现顺序返回所有 \\boxed{...} 内能解析出的整数。"""
    out = []
    for m in _BOX_OPEN.finditer(text):
        inner = _balanced_inner(text, m.end() - 1)
        if inner is None:
            continue
        inner = inner.strip()
        val = None
        m_pure = _RE_PURE_INT.match(inner)
        if m_pure:
            val = int(m_pure.group(1))
        else:
            # 容错 \text{116} / \mathrm{116} / \mathbf{116} 之类包裹
            m_wrap = re.search(r"\\(?:text|mathrm|mathbf|textbf|operatorname)\s*\{\s*(-?\d{1,4})\s*\}", inner)
            if m_wrap:
                val = int(m_wrap.group(1))
            else:
                m_any = _RE_INT.search(inner)
                if m_any:
                    val = int(m_any.group(1))
        if val is not None:
            out.append(val)
    return out


def extract_answer(text):
    """从回复里抽最终整数答案；返回 (int|None, how)。"""
    if not text:
        return None, ""
    cleaned = str(text).replace("*", "").replace("`", "")
    boxes = _boxed_values(cleaned)
    if boxes:
        return boxes[-1], "boxed"
    finals = list(_RE_FINAL.finditer(cleaned))
    if finals:
        return int(finals[-1].group(1)), "answer_kw"
    bolds = list(_RE_BOLD.finditer(text))
    if bolds:
        return int(bolds[-1].group(1)), "bold"
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        m = _RE_INT.search(lines[-1])
        if m:
            return int(m.group(1)), "last_line"
    ints = list(_RE_INT.finditer(cleaned))
    if ints:
        return int(ints[-1].group(1)), "last_int"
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
    want = int(chk["answer"])
    got, how = extract_answer(text)
    checks = [{"name": "answer_extract", "pass": got is not None,
               "detail": ("抽到 %s（%s）" % (got, how)) if got is not None else "回复里未找到整数答案"}]
    ok = (got is not None and got == want)
    checks.append({"name": "answer_match", "pass": ok,
                   "detail": "got %s want %s" % (got, want)})
    truncated = output.get("finish_reason") == "length"
    if truncated:
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "finish_reason=length（输出被 max_tokens 截断）"})
        ok = False
    detail = "ok" if ok else ("抽到 %s，正确答案 %s" % (got, want) if got is not None
                              else "未抽到整数答案（want %s）" % want)
    if truncated:
        detail += "；finish_reason=length 截断"
    return {"pass": ok, "score": 1.0 if ok else 0.0, "checks": checks,
            "detail": detail, "status": "ok"}
