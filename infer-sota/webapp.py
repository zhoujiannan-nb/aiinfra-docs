# -*- coding: utf-8 -*-
"""infer-sota GPU 采集器 —— 本地 Web 控制台

启动: python webapp.py [--port 5000]  或在 cli 交互里输入 web
访问: http://127.0.0.1:5000 （仅监听本机回环地址）
"""
import argparse
import os
import re
import shutil
import sys
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not sys.stderr.isatty():
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from flask import Flask, jsonify, render_template, request, Response  # noqa: E402

from collector.service import CollectorService  # noqa: E402

app = Flask("infer_sota_web",
            template_folder=os.path.join(BASE_DIR, "templates"),
            static_folder=None)
svc = CollectorService()
svc.sync_from_config()   # 启动即从 config/ssh_config 自动补齐注册


@app.context_processor
def inject_meta():
    return {"db_path": svc.db_path}


@app.route("/")
def index():
    return render_template("index.html")


# ---------------- servers ----------------
@app.get("/api/config/aliases")
def api_aliases():
    return jsonify({"ok": True, "aliases": svc.config_aliases()})


@app.get("/api/servers")
def api_servers():
    return jsonify({"ok": True, "servers": svc.store.list_servers()})


@app.post("/api/register")
def api_register():
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    password = data.get("password") or None
    if not alias:
        return jsonify({"ok": False, "error": "缺少 alias"})
    try:
        server = svc.register(alias, password=password)
        return jsonify({"ok": True, "server": server})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.post("/api/register-local")
def api_register_local():
    try:
        server = svc.register_local()
        return jsonify({"ok": True, "server": server})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.post("/api/servers/delete")
def api_server_delete():
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    ok = svc.delete_server(alias)
    return jsonify({"ok": ok, "error": None if ok else "未注册: %s" % alias})


# ---------------- collect ----------------
@app.post("/api/collect")
def api_collect():
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    with_probe = bool(data.get("probe", True))   # 探针默认开启
    password = data.get("password") or None
    if not alias:
        return jsonify({"ok": False, "error": "缺少 alias"})
    try:
        coll = svc.collect(alias, with_probe=with_probe, password=password)
        return jsonify({"ok": True, "collection_id": coll["id"], "status": coll["status"],
                        "summary": coll["summary"], "text": svc.render_text(coll)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


# ---------------- stats ----------------
@app.get("/api/stats")
def api_stats():
    return jsonify({"ok": True, **svc.store.stats()})


# ---------------- collections ----------------
@app.get("/api/collections")
def api_collections():
    alias = request.args.get("alias") or None
    limit = request.args.get("limit", default=50, type=int)
    return jsonify({"ok": True, "collections": svc.store.list_collections(alias=alias, limit=limit)})


@app.get("/api/collections/<cid>")
def api_collection(cid):
    coll = svc.store.get_collection(cid)
    if coll is None:
        return jsonify({"ok": False, "error": "采集记录不存在: %s" % cid}), 404
    return jsonify({"ok": True, "collection": coll, "text": svc.render_text(coll)})


@app.post("/api/collections/<cid>/delete")
def api_collection_delete(cid):
    ok = svc.store.delete_collection(cid)
    return jsonify({"ok": ok, "error": None if ok else "记录不存在: %s" % cid})


# ---------------- bench ----------------
BENCH_JOBS = {}          # rid -> {"alias","status","log":[],"error","started_at"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def _job_view(j):
    return {"rid": None, "alias": j["alias"], "status": j["status"],
            "error": j.get("error"), "started_at": j.get("started_at"),
            "log_tail": j["log"][-14:], "n_lines": len(j["log"])}


def _int_list(s):
    return [int(x) for x in str(s or "").split(",") if x.strip()]


@app.get("/api/bench")
def api_bench_list():
    alias = request.args.get("alias") or None
    limit = request.args.get("limit", default=30, type=int)
    runs = svc.store.list_bench_runs(alias=alias, limit=limit)
    return jsonify({"ok": True, "runs": runs,
                    "jobs": {rid: _job_view(j) for rid, j in BENCH_JOBS.items()}})


@app.get("/api/bench/<rid>")
def api_bench_detail(rid):
    run = svc.store.get_bench_run(rid, with_cases=True)
    if run is None:
        return jsonify({"ok": False, "error": "压测记录不存在: %s" % rid}), 404
    return jsonify({"ok": True, "run": run})


@app.get("/api/bench/<rid>/chart/<metric>")
def api_bench_chart(rid, metric):
    """曲线图 SVG：metric ∈ ttft / prefill / decode（横轴=并发，平均+p95）。"""
    from benchmark import charts
    if metric not in charts.METRICS:
        return jsonify({"ok": False, "error": "未知指标（ttft/prefill/decode）"}), 400
    run = svc.store.get_bench_run(rid, with_cases=True)
    if run is None:
        return jsonify({"ok": False, "error": "压测记录不存在: %s" % rid}), 404
    meta = charts.METRICS[metric]
    title = "%s · %s（%s）— 横轴：并发 N" % (run.get("alias"), meta["label"], meta["unit"])
    svg = charts.render_svg(charts.chart_records(run.get("cases") or []),
                            metric, title=title)
    return Response(svg, mimetype="image/svg+xml")


@app.get("/api/bench/<rid>/trace/<case_key>")
def api_bench_trace(rid, case_key):
    if not (_SAFE_ID.match(rid or "") and _SAFE_ID.match(case_key or "")):
        return jsonify({"ok": False, "error": "非法 ID"}), 400
    path = os.path.join(os.path.dirname(svc.db_path), "bench", rid,
                        case_key + ".jsonl")
    if not os.path.isfile(path):
        return jsonify({"ok": False, "error": "轨迹文件不存在（该场景未留轨迹）"}), 404
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    head = [l.rstrip("\n") for l in lines[:300]]
    return jsonify({"ok": True, "case_key": case_key, "total": len(lines),
                    "truncated": len(lines) > len(head), "lines": head})


@app.post("/api/bench/<rid>/delete")
def api_bench_delete(rid):
    ok = svc.store.delete_bench_run(rid)
    shutil.rmtree(os.path.join(os.path.dirname(svc.db_path), "bench", rid),
                  ignore_errors=True)
    BENCH_JOBS.pop(rid, None)
    return jsonify({"ok": ok, "error": None if ok else "记录不存在: %s" % rid})


@app.post("/api/bench/run")
def api_bench_run():
    from benchmark import runner as bench_runner

    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    if not alias:
        return jsonify({"ok": False, "error": "缺少 alias"})
    for rid, j in BENCH_JOBS.items():
        if j["status"] == "running":
            return jsonify({"ok": False,
                            "error": "已有压测在运行（%s @ %s），等它结束或删除后再启动" % (rid, j["alias"])})
    rid = bench_runner.gen_run_id(svc.store)
    opts = {"conc": _int_list(data.get("conc")) or None,
            "prefix_tokens": int(data["prefix"]) if data.get("prefix") else None,
            "unique_tokens": _int_list(data.get("unique")) or None,
            "out_div": int(data["out_div"]) if data.get("out_div") else None,
            "num_override": int(data["num"]) if data.get("num") else None,
            "case_timeout_cap": int(data["case_timeout"]) if data.get("case_timeout") else None,
            "dry": bool(data.get("dry"))}

    job = {"alias": alias, "status": "running", "log": [], "error": None,
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    BENCH_JOBS[rid] = job

    def log(msg):
        job["log"].append(time.strftime("[%H:%M:%S] ") + str(msg))
        if len(job["log"]) > 500:
            del job["log"][:250]

    def worker():
        try:
            bench_runner.run_benchmark(svc, alias, rid=rid, log=log, **opts)
            job["status"] = "ok"
            log("✓ 压测结束，记录 %s" % rid)
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)
            log("✗ 失败: %s" % e)

    threading.Thread(target=worker, name="bench-%s" % rid, daemon=True).start()
    return jsonify({"ok": True, "rid": rid})


def run_web(port=5000):
    print("Web 控制台地址: http://127.0.0.1:%d （Ctrl+C 退出）" % port)
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="infer-sota Web 控制台")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    run_web(args.port)
