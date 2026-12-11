# -*- coding: utf-8 -*-
"""Benchmark 曲线图：纯 Python 渲染 SVG（零依赖；可 <img> 内嵌，也可内联进页面——
内联时每个数据点带 data-* 属性 + 扩大热区，供前端悬停显示场景详情）。

三类图（横轴=并发 N；每个新增前缀档一对曲线：实线=平均，虚线=p95 慢尾）：
  ttft     TTFT (s)              请求发出 -> 首个流式 chunk（含排队；库内 ms，图上 s）；
                                 p95 = 95% 请求不高于该延迟
  prefill  prefill 速度 (tok/s)  单请求 (prompt_tokens − 前缀缓存命中) / ttft（只算新增部分）；
                                 p95 = 95% 请求不低于该速度（项目口径，取值=标准升序 p5）
  decode   decode 速度 (tok/s)   单请求 completion_tokens / (e2e - ttft)；
                                 p95 = 95% 请求不低于该速度（项目口径，取值=标准升序 p5）
"""

METRICS = {
    "ttft": {"field_avg": "ttft_avg", "field_tail": "ttft_p95",
             "tail_stat": "p95", "tail_label": "p95",
             "label": "TTFT", "unit": "s", "scale": 0.001,
             "note": "TTFT = 请求发出 → 首个流式 chunk（含排队等待；存储 ms，展示 s）；"
                     "虚线 p95 = 95% 请求不高于该延迟（慢尾）"},
    "prefill": {"field_avg": "prefill_tps_avg", "field_tail": "prefill_tps_p95",
                "tail_stat": "p95", "tail_label": "p95",
                "label": "prefill 速度", "unit": "tok/s",
                "note": "prefill 速度 = (prompt_tokens − 前缀缓存命中) / ttft（只算新增部分，含排队）；"
                        "虚线 p95 = 95% 请求不低于该速度（项目口径，取值=标准升序 p5）"},
    "decode": {"field_avg": "decode_tps_avg", "field_tail": "decode_tps_p95",
               "tail_stat": "p95", "tail_label": "p95",
               "label": "decode 速度", "unit": "tok/s",
               "note": "decode 速度 = completion_tokens / (e2e - ttft)（单流解码速度）；"
                       "虚线 p95 = 95% 请求不低于该速度（项目口径，取值=标准升序 p5）"},
}

from . import matrix as matrix_mod

GROUP_COLORS = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#e11d48", "#0e7490"]

W, H = 780, 400
ML, MR, MT, MB = 80, 26, 64, 58


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _fmt(v):
    if v is None:
        return "-"
    v = float(v)
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return "%.2f" % v


def chart_records(cases):
    """bench_cases 行（含 scenario/metrics）-> 扁平记录（每场景一条）。

    仅收录含 conc/新增前缀且有任一目标指标的场景；旧格式记录自动缺省不入图。
    校准场景（prefill_calib，conc=1）不入图——曲线为客户口径 = 并发扫描场景。
    """
    recs = []
    for c in cases or []:
        sc = c.get("scenario") or {}
        if (sc.get("type") or "") == matrix_mod.CALIB_TYPE:
            continue
        m = c.get("metrics") or {}
        conc = sc.get("conc")
        uniq = sc.get("unique_tokens")
        if uniq is None and sc.get("in_tokens"):
            uniq = sc["in_tokens"] - (sc.get("prefix_tokens") or 0)
        if not conc or not uniq:
            continue

        def pair(name, tail_stat):
            s = m.get(name) or {}
            return s.get("avg"), s.get(tail_stat)

        rec = {"conc": int(conc), "unique": int(uniq)}
        for mkey, metric_key in (("ttft", "ttft_ms"),
                                 ("prefill", "prefill_tps"),
                                 ("decode", "decode_tps")):
            meta = METRICS[mkey]
            a, t = pair(metric_key, meta["tail_stat"])
            scale = meta.get("scale", 1.0)   # ttft: ms -> s（库内仍 ms）
            rec[meta["field_avg"]] = None if a is None else a * scale
            rec[meta["field_tail"]] = None if t is None else t * scale
        recs.append(rec)
    return recs


def render_svg(records, metric, title=""):
    """渲染单张曲线图，返回 SVG 字符串（metric 见 METRICS）。"""
    if metric not in METRICS:
        raise KeyError("unknown metric: %s" % metric)
    meta = METRICS[metric]
    f_avg, f_tail = meta["field_avg"], meta["field_tail"]
    tail_label = meta["tail_label"]
    unit, label = meta["unit"], meta["label"]
    records = [r for r in (records or [])
               if r.get(f_avg) is not None or r.get(f_tail) is not None]
    concs = sorted({r["conc"] for r in records})
    groups = sorted({r["unique"] for r in records})

    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
             'viewBox="0 0 %d %d" font-family="Segoe UI,Microsoft YaHei,sans-serif">'
             % (W, H, W, H),
             '<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]
    if not concs or not groups:
        parts.append('<text x="%d" y="%d" text-anchor="middle" fill="#8b98b4" '
                     'font-size="14">无有效场景数据</text>' % (W // 2, H // 2))
        parts.append('</svg>')
        return "".join(parts)

    # 标题 + 图例
    parts.append('<text x="%d" y="26" fill="#1a2438" font-size="15" '
                 'font-weight="600">%s</text>'
                 % (ML - 44, _esc(title or ("%s — 横轴：并发 N" % label))))
    lx, ly = ML - 44, MT - 26
    for gi, g in enumerate(groups):
        color = GROUP_COLORS[gi % len(GROUP_COLORS)]
        parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" '
                     'stroke-width="2.4"/>' % (lx, ly, lx + 22, ly, color))
        parts.append('<text x="%d" y="%d" fill="#3b4a66" font-size="11.5">'
                     '新增 %s · 平均</text>' % (lx + 27, ly + 4, g))
        lx += 150
        parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" '
                     'stroke-width="2" stroke-dasharray="7 4"/>'
                     % (lx, ly, lx + 22, ly, color))
        parts.append('<text x="%d" y="%d" fill="#3b4a66" font-size="11.5">%s</text>'
                     % (lx + 27, ly + 4, _esc(tail_label)))
        lx += 86

    plot_w, plot_h = W - ML - MR, H - MT - MB
    vals = [r[f] for r in records for f in (f_avg, f_tail)
            if r.get(f) is not None]
    ymax = max(vals) * 1.08 if vals else 1.0
    if ymax <= 0:
        ymax = 1.0
    n = len(concs)

    def x_of(c):
        i = concs.index(c)
        return ML + (plot_w * i / (n - 1)) if n > 1 else ML + plot_w / 2.0

    def y_of(v):
        return MT + plot_h * (1.0 - float(v) / ymax)

    # 横向网格 + y 刻度
    grid_n = 4
    for i in range(grid_n + 1):
        gy = MT + plot_h * i / grid_n
        parts.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" '
                     'stroke="#eef2f8" stroke-width="1"/>' % (ML, gy, W - MR, gy))
        parts.append('<text x="%d" y="%.1f" text-anchor="end" fill="#8b98b4" '
                     'font-size="11" dominant-baseline="middle">%s</text>'
                     % (ML - 8, gy, _fmt(ymax * (1 - i / grid_n))))
    # x 刻度（并发）
    for c in concs:
        parts.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#5c6b8a" '
                     'font-size="11">%s</text>' % (x_of(c), H - MB + 20, c))
    parts.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#c8d3e4" '
                 'stroke-width="1"/>' % (ML, H - MB, W - MR, H - MB))

    # 曲线：每新增前缀档 × {平均实线, p95 虚线}
    for gi, g in enumerate(groups):
        color = GROUP_COLORS[gi % len(GROUP_COLORS)]
        by_conc = {r["conc"]: r for r in records if r["unique"] == g}
        for field, dash, stat in ((f_avg, "", "平均"),
                                  (f_tail, ' stroke-dasharray="7 4"', tail_label)):
            pts, cs = [], []
            for c in concs:
                r = by_conc.get(c)
                if r and r.get(field) is not None:
                    pts.append((x_of(c), y_of(r[field])))
                    cs.append(c)
            if not pts:
                continue
            if len(pts) > 1:
                parts.append('<polyline points="%s" fill="none" stroke="%s" '
                             'stroke-width="2.2"%s opacity="0.9"/>'
                             % (" ".join("%.1f,%.1f" % p for p in pts), color, dash))
            for (px, py), c in zip(pts, cs):
                val = by_conc[c][field]
                # g.pt：透明大热区 + 可见圆点；data-* 供前端悬停详情定位场景
                parts.append(
                    '<g class="pt" data-conc="%s" data-unique="%s" data-stat="%s" '
                    'data-value="%.4g" data-unit="%s">'
                    '<circle class="pt-hit" cx="%.1f" cy="%.1f" r="11" fill="rgba(0,0,0,0)"/>'
                    '<circle class="pt-dot" cx="%.1f" cy="%.1f" r="3.4" fill="%s">'
                    '<title>并发=%s 新增=%s %s=%s %s</title></circle></g>'
                    % (c, g, stat, val, unit, px, py, px, py, color,
                       c, g, _fmt(val), stat, unit))

    # 轴标题 + 注释
    parts.append('<text x="%d" y="%d" text-anchor="middle" fill="#5c6b8a" '
                 'font-size="12">并发 N</text>' % (ML + plot_w // 2, H - 10))
    parts.append('<text transform="translate(20 %d) rotate(-90)" text-anchor="middle" '
                 'fill="#5c6b8a" font-size="12">%s (%s)</text>'
                 % (MT + plot_h // 2, _esc(label), unit))
    parts.append('<text x="%d" y="%d" fill="#8b98b4" font-size="10.5">%s；'
                 '实线=平均，虚线=%s</text>'
                 % (ML, H - MB + 42, _esc(meta["note"]), _esc(tail_label)))
    parts.append('</svg>')
    return "".join(parts)