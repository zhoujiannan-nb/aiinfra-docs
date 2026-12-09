# -*- coding: utf-8 -*-
"""infer-sota GPU 采集器 —— 本地 Web 控制台

启动: python webapp.py [--port 5000]  或在 cli 交互里输入 web
访问: http://127.0.0.1:5000 （仅监听本机回环地址）
"""
import argparse
import os
import sys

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

from flask import Flask, jsonify, render_template, request  # noqa: E402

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


def run_web(port=5000):
    print("Web 控制台地址: http://127.0.0.1:%d （Ctrl+C 退出）" % port)
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="infer-sota Web 控制台")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    run_web(args.port)
