# -*- coding: utf-8 -*-
"""infer-sota GPU 采集器 —— 命令行入口

交互模式（python 命令行交互）:
    python cli.py

单次命令:
    python cli.py list
    python cli.py config
    python cli.py register gpu8
    python cli.py register-local
    python cli.py collect gpu8 [--probe] [--password [密码]]
    python cli.py show gpu8 | show C20250611153045123
    python cli.py history [别名] [--limit 20]
    python cli.py serve --port 5000
"""
import argparse
import getpass
import os
import shlex
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


def _setup_stdio():
    """真控制台走 WriteConsoleW 无需干预；重定向/管道统一 UTF-8（中文安全）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is None or stream.isatty():
                continue
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_setup_stdio()

from collector.service import CollectorService  # noqa: E402

BANNER = r"""
=============================================================
  infer-sota GPU 采集器  v1.0
  注册远程/本机 -> 采集 GPU 数据 -> SQLite 存档 (为 vLLM 模拟计算做准备)
=============================================================
"""

HELP = """命令:
  help                        显示本帮助
  list                        列出已注册服务器
  config                      列出 config/ssh_config 中可注册的主机别名
  register <别名>             手动注册（连通测试 + 记录机器信息）
  register-local              注册本机（local 模式）
  collect [别名] [--no-probe] 采集已注册服务器；默认附带带宽探针
                              （CUDA Driver API 零依赖：d2d CE/SM 双路、H2D、
                               全卡对 P2P、64KB~256MB 分尺寸；失败才走 torch 兜底，
                               --no-probe 跳过探针）
  show <采集ID|别名>          展示某次/该机最近一次采集详情（缺省=最近一次）
  history [别名] [条数]       采集历史列表
  delete <采集ID>             删除某次采集数据
  delete-server <别名>        注销服务器（连同其采集数据）
  web [端口]                  启动本地 Web 控制台（默认 5000，Ctrl+C 退出）
  quit / exit                 退出

说明: 启动时自动把 config/ssh_config 里的主机补注册到本地库（无需每次手动
      register）；只有 config 文件被删除时才需要手动注册。
提示: 密码认证的服务器可用 register <别名> --password / collect <别名> --password
     （密码只在使用时输入，不落盘）"""


class Cli:
    def __init__(self):
        self.svc = CollectorService()
        # 启动即从 config/ssh_config 自动补齐注册（config 被删时才需要手动 register）
        self.synced = self.svc.sync_from_config()

    # ---------- 各命令 ----------
    def cmd_list(self, _args):
        servers = self.svc.store.list_servers()
        if not servers:
            print("（尚未注册任何服务器，试试: config / register <别名> / register-local）")
            return
        rows = [[s["alias"], s["mode"], "%s:%s" % (s["host"] or "-", s["port"] or "-"),
                 s["username"] or "-", s["status"],
                 (s["machine_info"] or {}).get("os", "-"),
                 s["registered_at"] or "-", s["last_collect_at"] or "-"] for s in servers]
        print(_table(["别名", "模式", "地址", "用户", "状态", "系统", "注册时间", "最近采集"], rows))

    def cmd_config(self, _args):
        aliases = self.svc.config_aliases()
        if aliases:
            print("config/ssh_config 可注册主机: %s" % ", ".join(aliases))
        else:
            print("config/ssh_config 中没有可注册主机，请编辑该文件后重试（可用 reload 重载）")

    def cmd_register(self, args, password=None):
        if not args:
            print("用法: register <别名>   （config 可查看可用别名）")
            return
        alias = args[0]
        try:
            server = self.svc.register(alias, password=password)
        except KeyError as e:
            print("[x] %s" % e.args[0])
            return
        except ConnectionError as e:
            print("[x] %s" % e)
            if "Permission denied" in str(e):
                self._offer_password(lambda pw: self.cmd_register(args, password=pw))
            return
        mi = server.get("machine_info") or {}
        print("[ok] 已注册 %s -> %s:%s (%s, %s)" % (
            server["alias"], server["host"], server["port"], server["mode"], server["status"]))
        if mi:
            print("     %s | %s x%s核 | 内存 %sGB" % (
                mi.get("os", "-"), mi.get("cpu_model", "-"),
                mi.get("cpu_cores", "?"), mi.get("mem_total_gb", "-")))

    def cmd_register_local(self, _args):
        server = self.svc.register_local()
        mi = server.get("machine_info") or {}
        print("[ok] 已注册本机 localhost（local 模式）")
        print("     %s | %s x%s核" % (mi.get("os", "-"), mi.get("cpu_model", "-"),
                                     mi.get("cpu_cores", "?")))

    def cmd_collect(self, args, password=None):
        alias, probe = None, True          # 探针默认开启
        rest = list(args)
        while rest:
            tok = rest.pop(0)
            if tok in ("--no-probe", "--without-probe"):
                probe = False
            elif tok in ("--probe", "-p"):
                probe = True
            else:
                alias = tok
        if not alias:
            alias = self._pick_server()
            if not alias:
                return
        try:
            coll = self.svc.collect(alias, with_probe=probe, password=password)
        except KeyError as e:
            print("[x] %s" % e.args[0])
            return
        except ConnectionError as e:
            print("[x] %s" % e)
            if "Authentication failed" in str(e) or "Permission denied" in str(e):
                self._offer_password(lambda pw: self.cmd_collect(args, password=pw))
            return
        print("[ok] 采集完成（状态 %s）" % coll["status"])
        print("-" * 70)
        print(self.svc.render_text(coll))

    def cmd_show(self, args):
        target = args[0] if args else None
        cid = self._resolve_target(target)
        if not cid:
            print("[x] 未找到对应采集记录（history 可查看）")
            return
        coll = self.svc.store.get_collection(cid)
        print(self.svc.render_text(coll))

    def cmd_history(self, args):
        alias = None
        limit = 20
        for tok in args:
            if tok.isdigit():
                limit = int(tok)
            else:
                alias = tok
        rows = self.svc.store.list_collections(alias=alias, limit=limit)
        if not rows:
            print("（暂无采集记录）")
            return
        table = [[r["id"], r["alias"], r["collected_at"], r["status"], r["gpu_count"],
                  r.get("driver_version") or "-", r.get("cuda_version") or "-",
                  "是" if r.get("probe_included") else "-"] for r in rows]
        print(_table(["采集ID", "主机", "时间", "状态", "GPU数", "驱动", "CUDA", "探针"], table))

    def cmd_delete(self, args):
        if not args:
            print("用法: delete <采集ID>")
            return
        ok = self.svc.store.delete_collection(args[0])
        print("[ok] 已删除 %s" % args[0] if ok else "[x] 记录不存在: %s" % args[0])

    def cmd_delete_server(self, args):
        if not args:
            print("用法: delete-server <别名>")
            return
        ok = self.svc.delete_server(args[0])
        print("[ok] 已注销 %s（含其采集数据）" % args[0] if ok else "[x] 未注册: %s" % args[0])

    def cmd_web(self, args):
        port = 5000
        for tok in args:
            if tok.isdigit():
                port = int(tok)
        print("启动 Web 控制台: http://127.0.0.1:%d  （Ctrl+C 退出）" % port)
        try:
            from webapp import run_web
            run_web(port)
        except KeyboardInterrupt:
            print("\nWeb 控制台已退出")

    # ---------- 辅助 ----------
    def _offer_password(self, retry):
        try:
            ans = input("尝试密码登录? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return
        if ans == "y":
            pw = getpass.getpass("ssh 密码: ")
            retry(pw)

    def _pick_server(self):
        servers = self.svc.store.list_servers()
        if not servers:
            print("尚无已注册服务器，先执行: register <别名> 或 register-local")
            return None
        if len(servers) == 1:
            return servers[0]["alias"]
        for i, s in enumerate(servers, 1):
            print("  %d. %s (%s, %s:%s, %s)" % (i, s["alias"], s["mode"], s["host"],
                                                s["port"], s["status"]))
        try:
            pick = input("选择服务器（序号或别名）: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if pick.isdigit() and 1 <= int(pick) <= len(servers):
            return servers[int(pick) - 1]["alias"]
        return pick or None

    def _resolve_target(self, target):
        store = self.svc.store
        if target is None:
            rows = store.list_collections(limit=1)
            return rows[0]["id"] if rows else None
        if store.get_collection(target):
            return target
        rows = store.list_collections(alias=target, limit=1)
        return rows[0]["id"] if rows else None

    # ---------- 交互循环 ----------
    def loop(self):
        print(BANNER)
        if self.synced:
            print("[i] 已从 config/ssh_config 自动注册: %s" % ", ".join(self.synced))
        print("输入 help 查看命令。")
        while True:
            try:
                line = input("gpu-collect> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见。")
                return 0
            if not line:
                continue
            try:
                toks = shlex.split(line)
            except ValueError:
                toks = line.split()
            cmd, args = toks[0].lower(), toks[1:]
            if cmd in ("quit", "exit", "q"):
                return 0
            elif cmd in ("help", "h", "?"):
                print(HELP)
            elif cmd in ("list", "ls"):
                self.cmd_list(args)
            elif cmd == "config":
                self.cmd_config(args)
            elif cmd == "reload":
                self.svc.reload_config()
                self.cmd_config(args)
            elif cmd == "register":
                self.cmd_register(args)
            elif cmd in ("register-local", "registerlocal"):
                self.cmd_register_local(args)
            elif cmd in ("collect", "c"):
                self.cmd_collect(args)
            elif cmd == "show":
                self.cmd_show(args)
            elif cmd in ("history", "his"):
                self.cmd_history(args)
            elif cmd == "delete":
                self.cmd_delete(args)
            elif cmd == "delete-server":
                self.cmd_delete_server(args)
            elif cmd == "web":
                self.cmd_web(args)
            else:
                print("未知命令: %s（help 查看命令）" % cmd)


def _table(headers, rows) -> str:
    def s(v):
        return "-" if v is None else str(v)
    cells = [[s(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in cells:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def fmt(vals):
        return "  ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    out = [fmt(headers), fmt(["-" * w for w in widths])]
    out.extend(fmt(r) for r in cells)
    return "\n".join(out)


def _resolve_password_flag(value, label):
    if value == "__PROMPT__":
        return getpass.getpass("%s ssh 密码: " % label)
    return value


def build_parser():
    ap = argparse.ArgumentParser(prog="cli.py", description="infer-sota GPU 采集器")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list", help="列出已注册服务器")
    sub.add_parser("config", help="列出 ssh 配置中可注册主机")
    p = sub.add_parser("register", help="注册服务器")
    p.add_argument("alias")
    p.add_argument("--password", nargs="?", const="__PROMPT__", default=None,
                   help="ssh 密码（缺省交互输入，不落盘）")
    p = sub.add_parser("register-local", help="注册本机")
    p = sub.add_parser("collect", help="采集已注册服务器（默认含 torch 带宽探针）")
    p.add_argument("alias")
    p.add_argument("--no-probe", action="store_true",
                   help="跳过 torch 带宽探针（默认开启）")
    p.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--password", nargs="?", const="__PROMPT__", default=None,
                   help="ssh 密码（缺省交互输入，不落盘）")
    p = sub.add_parser("show", help="展示采集详情")
    p.add_argument("target", nargs="?", help="采集ID或主机别名（缺省=最近一次）")
    p = sub.add_parser("history", help="采集历史")
    p.add_argument("alias", nargs="?")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("delete", help="删除采集记录")
    p.add_argument("collection_id")
    p = sub.add_parser("delete-server", help="注销服务器")
    p.add_argument("alias")
    p = sub.add_parser("serve", help="启动 Web 控制台")
    p.add_argument("--port", type=int, default=5000)
    return ap


def main(argv=None):
    ap = build_parser()
    ns = ap.parse_args(argv)
    cli = Cli()
    if ns.cmd is None:
        return cli.loop()
    if ns.cmd == "list":
        cli.cmd_list([])
    elif ns.cmd == "config":
        cli.cmd_config([])
    elif ns.cmd == "register":
        cli.cmd_register([ns.alias], password=_resolve_password_flag(ns.password, ns.alias))
    elif ns.cmd == "register-local":
        cli.cmd_register_local([])
    elif ns.cmd == "collect":
        probe = False if ns.no_probe else True
        cli.cmd_collect([ns.alias] + (["--probe"] if probe else ["--no-probe"]),
                        password=_resolve_password_flag(ns.password, ns.alias))
    elif ns.cmd == "show":
        cli.cmd_show([ns.target] if ns.target else [])
    elif ns.cmd == "history":
        cli.cmd_history(([ns.alias] if ns.alias else []) + [str(ns.limit)])
    elif ns.cmd == "delete":
        cli.cmd_delete([ns.collection_id])
    elif ns.cmd == "delete-server":
        cli.cmd_delete_server([ns.alias])
    elif ns.cmd == "serve":
        cli.cmd_web([str(ns.port)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
