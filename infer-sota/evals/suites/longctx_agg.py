# -*- coding: utf-8 -*-
"""长上下文 · 账本精确聚合（longctx_agg，程序化合成固定 12 题；无外部数据）。

只保留「长上下文里精确聚合」这一种最吃上下文与 CoT 的任务，沿长度与同长度序号拉 12 条：
  agg ×12（8k / 16k / 24k / 32k / 48k 标称 token，同长度 2–3 个不同 seed 序号）
  账本导出（约 4 字符 ≈ 1 token 的 TX 行；实测 prompt token 约标称的 1.8 倍：16k→29k、32k→58k、64k→115k），
  求 12 个账号中指定 1 个账号的全部交易金额（USD）精确合计到分。
  pass = 精确到分相等（1.0 / 0.0）。

为什么只留 agg（2026-12-24 实测定档）：
  niah 多针召回 8k–88k 五端全过（饱和，无区分度）；fwe 高频词五端几乎全截断（也被预算卡死）。
- 固定 12 条：case_key 形如 lca:agg:32k#2（不随 seed 变化）；内容由 seed 确定性生成
  （与同 (seed, tokens, idx) 的旧 longctx_synth/longctx_curve agg 题一致，历史数据可按内容对照）。
- 预算 MAX_TOKENS = 24576：最长 48k 档 prompt ≈ 86k token + 24576 ≈ 111k < 本地 131072 上下文；
  再高的 64k 档 prompt 已 115k，预算最多约 15k，装不下 24576，故本套件最高取 48k。
- 截断（finish_reason=length）一律判失败。
"""
import random
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

MAX_TOKENS = 24576
SEED_MULT = 0x4C435458
CHARS_PER_TOKEN = 4   # 约 4 字符 ≈ 1 token

# (目标 token 数, 同题序号)；固定 12 条，长度升序
PLAN = [
    (8000, 1), (8000, 2),
    (16000, 1), (16000, 2),
    (24000, 1), (24000, 2),
    (32000, 1), (32000, 2), (32000, 3),
    (48000, 1), (48000, 2), (48000, 3),
]

_AGG_MERCHANTS = [
    "Northwind Supply", "Bluepeak Logistics", "Cedar Market", "Ironwood Tools",
    "Lantern Books", "Harbor Freight Co", "Summit Coffee", "Quartz Electronics",
    "Juniper Pharmacy", "Silverline Transit", "Meadow Farms", "Beacon Insurance",
    "Cobalt Energy", "Oasis Water", "Vertex Cloud", "Pinecrest Hotel",
]
_AGG_ACCOUNT_COUNT = 12
_AGG_TARGET_TX = (9, 14)
_AVG_LINE_CHARS = 62

_AGG_PROMPT_TPL = (
    "Below is a ledger export inside <ledger> tags. Each line is one transaction: "
    "transaction ID | date | account | merchant | amount in USD.\n\n"
    "<ledger>\n{doc}\n</ledger>\n\n"
    "Question: What is the total amount, in USD, of all transactions whose account is {acct}? "
    "Include every transaction for that exact account (and no other account) exactly once. "
    "Give the exact total to two decimal places. On the last line, reply in exactly this format:\n"
    "Total: <amount>\n"
)
_RE_TOTAL_KW = re.compile(r"(?i)\btotal\b[^\d\n\-]{0,24}(-?[\d,]+(?:\.\d{1,4})?)")
_RE_MONEY = re.compile(r"(?<![A-Za-z0-9.,])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,4})?)(?![A-Za-z0-9])")


def default_cases(seed=0):
    return len(PLAN)


def _size_label(tokens):
    return ("%dk" % (tokens // 1000)) if tokens % 1000 == 0 else str(tokens)


def _rng(seed, tag):
    # 字符串种子走 sha512，跨进程/平台稳定
    return random.Random("%d:%s:%d" % (SEED_MULT, tag, int(seed)))


def _fmt_money(cents):
    return "%s.%02d" % ("{:,}".format(cents // 100), cents % 100)


def _build_agg(seed, tokens, idx):
    target_chars = tokens * CHARS_PER_TOKEN
    rng = _rng(seed, "agg:%d:%d" % (tokens, idx))
    base_acct = rng.randint(1000, 8000)
    accounts = ["AC-%d" % (base_acct + i) for i in range(_AGG_ACCOUNT_COUNT)]
    target = accounts[rng.randrange(len(accounts))]
    others = [a for a in accounts if a != target]
    k = rng.randint(*_AGG_TARGET_TX)

    def rec(acct):
        return {"date": "2024-%02d-%02d" % (rng.randint(1, 12), rng.randint(1, 28)),
                "acct": acct,
                "merchant": _AGG_MERCHANTS[rng.randrange(len(_AGG_MERCHANTS))],
                "cents": rng.randint(100, 99999)}

    recs = [rec(target) for _ in range(k)]
    target_total = sum(r["cents"] for r in recs)
    n_other = max(40, target_chars // _AVG_LINE_CHARS)
    recs.extend(rec(others[rng.randrange(len(others))]) for _ in range(n_other))
    rng.shuffle(recs)

    def render(rows):
        lines = ["Transaction ID | Date | Account | Merchant | Amount (USD)"]
        for i, r in enumerate(rows):
            lines.append("TX%05d | %s | %s | %s | %s" % (
                i + 1, r["date"], r["acct"], r["merchant"], _fmt_money(r["cents"])))
        return "\n".join(lines)

    doc = render(recs)
    while len(doc) < target_chars:
        add = max(4, (target_chars - len(doc)) // _AVG_LINE_CHARS + 1)
        recs.extend(rec(others[rng.randrange(len(others))]) for _ in range(add))
        rng.shuffle(recs)
        doc = render(recs)
    total_str = _fmt_money(target_total)
    prompt = _AGG_PROMPT_TPL.format(doc=doc, acct=target)
    return {
        "case_key": "lca:agg:%s#%d" % (_size_label(tokens), idx),
        "suite": "longctx_agg",
        "kind": "agg",
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"task": "agg", "target_tokens": tokens, "account": target,
                  "total_cents": int(target_total), "total": total_str, "tx_count": k},
        "meta": {"task": "agg", "target_tokens": tokens, "chars": len(prompt),
                 "approx_tokens": len(prompt) // CHARS_PER_TOKEN, "doc_chars": len(doc),
                 "n_records": len(recs), "target_tx": k},
    }


def build_cases(seed=0, limit=None, **opts):
    """构建固定 12 条长上下文聚合题（case_key 与 seed 无关；内容随 seed 变）。"""
    cases = [_build_agg(int(seed or 0), tokens, idx) for tokens, idx in PLAN]
    if limit:
        cases = cases[:int(limit)]
    return cases


# ---------------------------------------------------------------- 打分
def _to_cents(raw):
    s = str(raw).strip().replace(",", "").replace("$", "").replace("USD", "").replace("usd", "").strip()
    if not s:
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    return int((d * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def extract_total_cents(text):
    """从回复里抽最终金额：返回 (cents|None, raw|None, how)。"""
    if not text:
        return None, None, ""
    t = str(text).replace("*", "").replace("`", "").replace("__", "")
    totals = list(_RE_TOTAL_KW.finditer(t))
    if totals:
        raw = totals[-1].group(1)
        c = _to_cents(raw)
        if c is not None:
            return c, raw, "total_kw"
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        nums = list(_RE_MONEY.finditer(ln))
        if nums:
            raw = nums[-1].group(1)
            c = _to_cents(raw)
            if c is not None:
                return c, raw, "last_lines"
    nums = list(_RE_MONEY.finditer(t))
    if nums:
        raw = nums[-1].group(1)
        c = _to_cents(raw)
        if c is not None:
            return c, raw, "last_number"
    return None, None, ""


def _err_output(err):
    return {"pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err}


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        return _err_output(output.get("error") or "request failed")
    text = output.get("content") or ""
    truncated = output.get("finish_reason") == "length"
    want = int(chk["total_cents"])
    cents, raw, how = extract_total_cents(text)
    checks = [{"name": "answer_extract", "pass": cents is not None,
               "detail": ("抽到 %s（%s）" % (raw, how)) if cents is not None else "回复里未找到金额"}]
    ok = cents is not None and cents == want
    checks.append({"name": "answer_match", "pass": ok,
                   "detail": "got %s want %s" % (raw, chk["total"])})
    detail = ("ok" if ok else ("抽到 %s，正确答案 %s" % (raw, chk["total"]) if cents is not None
                               else "未抽到金额（want %s）" % chk["total"]))
    if truncated:
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "finish_reason=length（输出被 max_tokens 截断）"})
        ok = False
        detail += "；finish_reason=length 截断"
    return {"pass": ok, "score": 1.0 if ok else 0.0, "checks": checks,
            "detail": detail, "status": "ok"}
