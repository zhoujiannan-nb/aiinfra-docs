# -*- coding: utf-8 -*-
"""第二层 · 合成长上下文（longctx_synth，程序化生成，固定 10 条；无外部数据）。

3 类任务 × 长度档（约 4 字符 ≈ 1 token：16k / 32k / 64k tokens）：
  niah_multi ×4（16k, 32k×2, 64k）  多针召回：4 个项目的 6 位验证码散落在数百条格式相同的
                                     「Archive note」记录中；要求按给定顺序给出 4 个 token。
                                     pass = 4 个全对，score = 命中数 / 4。
  fwe        ×3（16k, 32k×2）       高频词 top3：按固定词频生成文档（3 个目标词 ~3.5/3.0/2.5%，
                                     其余 47 个词各 ~1.9%，间隔明显），要求按词频降序给出 3 个词。
                                     pass = 顺序全对，score = 按位命中数 / 3。
  agg        ×3（16k, 32k×2）       多记录汇总：账本导出（约 16k 字符 ≈ 250 行、32k ≈ 500+ 行），
                                     求 12 个账号中指定 1 个账号的全部交易金额（USD）精确合计。
                                     pass = 精确到分相等（1.0 / 0.0）。

- 固定 10 条：case_key 如 lcs:niah_multi:32k#1（不随 seed 变化）；题目内容由 seed 确定性生成
  （同 seed 同内容/同指纹；换 seed 换内容——检查模型是否「背答案」）。
- 纯程序化、零下载、零第三方依赖。
- 截断（finish_reason=length）一律判失败。
"""
import random
import re
from collections import Counter
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

MAX_TOKENS = 4096
DEFAULT_CASES = 10
SEED_MULT = 0x4C435458
CHARS_PER_TOKEN = 4   # 约 4 字符 ≈ 1 token

# (task, 目标 token 数, 同题序号)；固定 10 条，按任务分组、长度升序
PLAN = [
    ("niah_multi", 16000, 1),
    ("niah_multi", 32000, 1),
    ("niah_multi", 32000, 2),
    ("niah_multi", 64000, 1),
    ("fwe", 16000, 1),
    ("fwe", 32000, 1),
    ("fwe", 32000, 2),
    ("agg", 16000, 1),
    ("agg", 32000, 1),
    ("agg", 32000, 2),
]


def default_cases(seed=0):
    return DEFAULT_CASES


def _size_label(tokens):
    return ("%dk" % (tokens // 1000)) if tokens % 1000 == 0 else str(tokens)


def _rng(seed, tag):
    # 字符串种子走 sha512，跨进程/平台稳定
    return random.Random("%d:%s:%d" % (SEED_MULT, tag, int(seed)))


def _case_key(task, tokens, idx):
    return "lcs:%s:%s#%d" % (task, _size_label(tokens), idx)


# ============================================================ niah_multi
_NIAH_BASES = [
    "Alder", "Amber", "Basalt", "Beacon", "Birch", "Bramble", "Canyon", "Cedar",
    "Cinder", "Cobalt", "Compass", "Coral", "Cypress", "Dahlia", "Dolphin", "Dune",
    "Eclipse", "Ember", "Estuary", "Falcon", "Fathom", "Fjord", "Flint", "Garnet",
    "Glacier", "Granite", "Harbor", "Harrow", "Hazel", "Hearth", "Hollow", "Indigo",
    "Ivory", "Jasper", "Jetty", "Juniper", "Kestrel", "Knoll", "Lagoon", "Lantern",
    "Linden", "Lotus", "Marble", "Marrow", "Meadow", "Nettle", "Nimbus", "Oasis",
    "Opal", "Osprey", "Pebble", "Pelican", "Quarry", "Quartz", "Quiver", "Ripple",
    "Rowan", "Sable", "Saffron", "Sequoia", "Silver", "Summit", "Thicket", "Thistle",
    "Timber", "Tundra", "Umber", "Upland", "Velvet", "Vesper", "Vortex", "Whisper",
    "Willow", "Wren", "Yarrow", "Zephyr", "Acorn", "Aurora", "Drifter", "Elmwood",
    "Galaxy", "Horizon",
]
# 所有项目名统一为「Base-编号」（1..40），避免一个名字是另一个的前缀
_NIAH_SUFFIX_MAX = 40
_MONTHS = ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"]

_NIAH_FACT_TPL = [
    "Archive note {seq}: the verification token for Project {name} is {code}. "
    "Filed by the records office on {date}.",
    "Records office memo {seq}: Project {name} was assigned verification token {code} "
    "as of {date}.",
    "On {date}, the archive office recorded verification token {code} for Project {name} "
    "(entry {seq}).",
    "Ledger of tokens, entry {seq}: Project {name} — verification token {code} — recorded {date}.",
]

_NIAH_PROMPT_TPL = (
    "You are given a long archive document inside <document> tags. "
    "It contains many archive notes, each mentioning a project and a verification token.\n\n"
    "<document>\n{doc}\n</document>\n\n"
    "Question: Find the verification token recorded for each of these four projects: {names}. "
    "Each token is a 6-digit number. Report the tokens exactly as they appear in the document.\n"
    "Reply with exactly four lines in the order listed, using this format:\n"
    "{order}\n"
)


def _build_niah(seed, tokens, idx):
    target_chars = tokens * CHARS_PER_TOKEN
    rng = _rng(seed, "niah_multi:%d:%d" % (tokens, idx))
    names = ["%s-%d" % (b, k) for b in _NIAH_BASES for k in range(1, _NIAH_SUFFIX_MAX + 1)]
    rng.shuffle(names)
    target_names = names[:4]
    distractor_names = names[4:]
    used_codes = set()

    def new_code():
        while True:
            c = "%06d" % rng.randint(100000, 999999)
            if c not in used_codes:
                used_codes.add(c)
                return c

    targets = [{"name": n, "code": new_code()} for n in target_names]

    def fact(seq, name, code):
        tpl = _NIAH_FACT_TPL[rng.randrange(len(_NIAH_FACT_TPL))]
        date = "%s %d, %d" % (_MONTHS[rng.randrange(12)], rng.randint(1, 28),
                              rng.randint(2019, 2025))
        return tpl.format(seq="%05d" % seq, name=name, code=code, date=date)

    paras = []
    total = 0
    seq = 1
    di = 0
    need = len(names) - 4
    while total < target_chars:
        if di >= need:
            raise RuntimeError("niah 干扰名不足: 需要超过 %d 个" % need)
        p = fact(seq, distractor_names[di], new_code())
        di += 1
        seq += 1
        paras.append(p)
        total += len(p) + 2
    # 4 条目标事实插入到互不相邻、不在首尾 3 段内的位置（每 6 段为一个候选块）
    n = len(paras)
    blocks = list(range(1, max(2, n // 6)))
    pick = sorted(rng.sample(blocks, 4))
    for k, b in enumerate(pick):
        pos = b * 6 + rng.randint(0, 3)
        t = targets[k]
        paras.insert(pos + k, fact(seq, t["name"], t["code"]))
        seq += 1
    doc = "\n\n".join(paras)
    order = "\n".join("%s: <token>" % t["name"] for t in targets)
    names_txt = ", ".join("Project %s" % t["name"] for t in targets)
    prompt = _NIAH_PROMPT_TPL.format(doc=doc, names=names_txt, order=order)
    return {
        "case_key": _case_key("niah_multi", tokens, idx),
        "suite": "longctx_synth",
        "kind": "niah_multi",
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"task": "niah_multi", "target_tokens": tokens,
                  "items": [{"name": t["name"], "code": t["code"]} for t in targets]},
        "meta": {"task": "niah_multi", "target_tokens": tokens, "chars": len(prompt),
                 "approx_tokens": len(prompt) // CHARS_PER_TOKEN, "doc_chars": len(doc),
                 "n_facts": len(paras)},
    }


_RE_CODE6 = re.compile(r"(?<!\d)(\d{6})(?!\d)")
_RE_SOLO_LINE_CODE = re.compile(r"^\s*[\-*•\d.)\s]*(\d{6})\s*$")


def _name_re(name):
    return re.compile(r"(?i)(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])")


def extract_niah_codes(text, names):
    """从回复里抽每个项目对应的 6 位 token；返回 {name: code_str}（抽不到的项不出现）。"""
    if not text:
        return {}
    t = str(text).replace("**", "").replace("`", "").replace("__", "")
    pos = []
    for n in names:
        for m in _name_re(n).finditer(t):
            pos.append((m.start(), m.end(), n))
    pos.sort(key=lambda x: (x[0], x[1]))
    got = {}
    for i, (s, e, n) in enumerate(pos):
        if n in got:
            continue
        nxt = pos[i + 1][0] if i + 1 < len(pos) else len(t)
        window = t[e:min(nxt, e + 40)]
        m6 = _RE_CODE6.search(window)
        if m6:
            got[n] = m6.group(1)
    if not got:
        # 兜底：只回了 4 行纯 token（没写名字）时按题目顺序对齐
        solo = []
        for ln in t.splitlines():
            m = _RE_SOLO_LINE_CODE.match(ln)
            if m:
                solo.append(m.group(1))
        if len(solo) == len(names):
            got = dict(zip(names, solo))
    return got


# ============================================================ fwe（高频词 top3）
_FWE_WORDS = [
    "harbor", "lantern", "meadow", "quartz", "cobalt", "willow", "granite", "saffron",
    "compass", "ripple", "thicket", "velvet", "amber", "cinder", "drifter", "ember",
    "fathom", "glimmer", "hearth", "ivory", "juniper", "lichen", "marble", "nectar",
    "opal", "prairie", "quill", "reverie", "silver", "timber", "umbra", "vertex",
    "whisper", "zephyr", "anchor", "beacon", "canyon", "dune", "fjord", "grove",
    "hollow", "islet", "jetty", "knoll", "lagoon", "marsh", "notch", "oasis",
    "pebble", "summit",
]
_FWE_SET = set(_FWE_WORDS)
_FWE_PROMPT_TPL = (
    "Below is a long document inside <document> tags.\n\n"
    "<document>\n{doc}\n</document>\n\n"
    "Question: Which three words occur most frequently in the document? "
    "Only words from the document count, regardless of capitalization. "
    "On the last line, reply in exactly this format with the three words in descending "
    "order of frequency:\n"
    "TOP3: word1, word2, word3\n"
)
_RE_TOP3 = re.compile(r"(?i)top[\s_\-]?3\s*(?:words?)?\s*[:：=\-—]?\s*([^\n]{0,160})")
_RE_ALPHA = re.compile(r"[A-Za-z]+")


def _build_fwe(seed, tokens, idx):
    target_chars = tokens * CHARS_PER_TOKEN
    rng = _rng(seed, "fwe:%d:%d" % (tokens, idx))
    words = list(_FWE_WORDS)
    targets = rng.sample(words, 3)
    fillers = [w for w in words if w not in targets]
    avg = sum(len(w) for w in words) / float(len(words))
    # 每个词平均占 (词长 + 空格 + 句号/段落开销) ≈ avg + 1.10 字符
    n_words = max(600, int(round(target_chars / (avg + 1.10))))
    c1 = max(24, int(round(n_words * 0.035)))
    c2 = max(20, int(round(n_words * 0.030)))
    c3 = max(16, int(round(n_words * 0.025)))
    rest = n_words - c1 - c2 - c3
    nf = len(fillers)
    base, extra = divmod(rest, nf)
    if base + (1 if extra else 0) > c3 - 5:
        raise RuntimeError("fwe 词频构造失败（文档过小）: n_words=%d c3=%d base=%d" % (
            n_words, c3, base))
    counts = {targets[0]: c1, targets[1]: c2, targets[2]: c3}
    all_words = list(targets[0:1]) * c1 + list(targets[1:2]) * c2 + list(targets[2:3]) * c3
    for i, w in enumerate(fillers):
        k = base + (1 if i < extra else 0)
        counts[w] = k
        all_words.extend([w] * k)
    rng.shuffle(all_words)
    sentences = []
    i = 0
    n = len(all_words)
    while i < n:
        ln = rng.randint(8, 18)
        chunk = all_words[i:i + ln]
        i += ln
        s = " ".join(chunk)
        sentences.append(s[0].upper() + s[1:] + ".")
    paras = []
    j = 0
    while j < len(sentences):
        m = rng.randint(5, 9)
        paras.append(" ".join(sentences[j:j + m]))
        j += m
    doc = "\n\n".join(paras)
    # 生成后自校验：实际词频 top3 必须严格等于目标词（顺序 c1 > c2 > c3）
    cnt = Counter(w.lower() for w in _RE_ALPHA.findall(doc))
    top = [w for w, _ in cnt.most_common(3)]
    if top != targets or sum(cnt.values()) != n_words:
        raise RuntimeError("fwe 生成校验失败: top=%r targets=%r" % (top, targets))
    prompt = _FWE_PROMPT_TPL.format(doc=doc)
    return {
        "case_key": _case_key("fwe", tokens, idx),
        "suite": "longctx_synth",
        "kind": "fwe",
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"task": "fwe", "target_tokens": tokens, "top3": list(targets),
                  "counts": {targets[0]: c1, targets[1]: c2, targets[2]: c3, "_n_words": n_words}},
        "meta": {"task": "fwe", "target_tokens": tokens, "chars": len(prompt),
                 "approx_tokens": len(prompt) // CHARS_PER_TOKEN, "doc_chars": len(doc),
                 "n_words": n_words},
    }


def extract_top3(text):
    """抽出模型给出的 top3 词（小写、按出现顺序、去重、只认词表内的词、最多 3 个）；抽不到返回 []。"""
    if not text:
        return []
    t = str(text).replace("**", "").replace("`", "").replace("__", "").replace("_", " ")
    ms = list(_RE_TOP3.finditer(t))
    if ms:
        out = []
        for w in _RE_ALPHA.findall(ms[-1].group(1)):
            w = w.lower()
            if w in _FWE_SET and w not in out:
                out.append(w)
        if out:
            return out[:3]
    # 兜底：从最后几行里按出现顺序收集词表单词
    lines = [ln for ln in t.splitlines() if ln.strip()]
    out = []
    for ln in reversed(lines[-8:]):
        for w in _RE_ALPHA.findall(ln):
            w = w.lower()
            if w in _FWE_SET and w not in out:
                out.append(w)
    return out[:3]


# ============================================================ agg（账本精确求和）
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
        "case_key": _case_key("agg", tokens, idx),
        "suite": "longctx_synth",
        "kind": "agg",
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"task": "agg", "target_tokens": tokens, "account": target,
                  "total_cents": int(target_total), "total": total_str, "tx_count": k},
        "meta": {"task": "agg", "target_tokens": tokens, "chars": len(prompt),
                 "approx_tokens": len(prompt) // CHARS_PER_TOKEN, "doc_chars": len(doc),
                 "n_records": len(recs), "target_tx": k},
    }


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


# ============================================================ 构建
_BUILDERS = {"niah_multi": _build_niah, "fwe": _build_fwe, "agg": _build_agg}


def build_cases(seed=0, limit=None, **opts):
    """构建固定 10 条合成长上下文题（case_key 与 seed 无关；内容随 seed 变）。"""
    cases = [_BUILDERS[task](seed, tokens, idx) for task, tokens, idx in PLAN]
    if limit:
        cases = cases[:int(limit)]
    return cases


# ============================================================ 打分
def _err_output(err):
    return {"pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err}


def _score_niah(chk, text, truncated):
    items = chk["items"]
    got = extract_niah_codes(text, [it["name"] for it in items])
    checks = []
    hits = 0
    for it in items:
        g = got.get(it["name"])
        ok = g == it["code"]
        if ok:
            hits += 1
        checks.append({"name": "code:%s" % it["name"], "pass": ok,
                       "detail": "got %s want %s" % (g, it["code"])})
    ok = hits == len(items)
    sc = hits / float(len(items))
    detail = "命中 %d/%d 个 token" % (hits, len(items))
    if not ok and not any(c["pass"] for c in checks):
        detail += "（一个也没抽到）"
    if truncated:
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "finish_reason=length（输出被 max_tokens 截断）"})
        ok = False
        sc = 0.0
        detail += "；finish_reason=length 截断"
    return {"pass": ok, "score": sc, "checks": checks, "detail": detail, "status": "ok"}


def _score_fwe(chk, text, truncated):
    want = [w.lower() for w in chk["top3"]]
    got = extract_top3(text)
    checks = []
    hits = 0
    for i, w in enumerate(want):
        g = got[i] if i < len(got) else None
        ok = g == w
        if ok:
            hits += 1
        checks.append({"name": "top%d" % (i + 1), "pass": ok,
                       "detail": "got %s want %s" % (g, w)})
    ok = hits == len(want)
    sc = hits / float(len(want))
    detail = "命中 %d/%d 位（got %s want %s）" % (hits, len(want), got or "-", ", ".join(want))
    if truncated:
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "finish_reason=length（输出被 max_tokens 截断）"})
        ok = False
        sc = 0.0
        detail += "；finish_reason=length 截断"
    return {"pass": ok, "score": sc, "checks": checks, "detail": detail, "status": "ok"}


def _score_agg(chk, text, truncated):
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


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        return _err_output(output.get("error") or "request failed")
    text = output.get("content") or ""
    truncated = output.get("finish_reason") == "length"
    task = chk.get("task")
    if task == "niah_multi":
        return _score_niah(chk, text, truncated)
    if task == "fwe":
        return _score_fwe(chk, text, truncated)
    if task == "agg":
        return _score_agg(chk, text, truncated)
    return _err_output("未知任务类型: %r" % (task,))
