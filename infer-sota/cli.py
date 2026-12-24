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
  bench <别名> [选项]         对该机运行中的 vLLM 做基准测试（见下）
  bench-list [别名]           benchmark 历史列表
  bench-show <runID>          展示某次 benchmark（引擎档案 + 场景指标 + 曲线图）
  bench-del <runID>           删除某次 benchmark（含轨迹文件）
  sim <别名> [选项]           一键 vLLM 模拟测试（不发请求，纯解析推演，见下）
  sim-list [别名]             模拟测试历史列表
  sim-show <simID>            展示某次模拟（模型/硬件/版本档案 + 场景 + 误差）
  sim-del <simID>             删除某次模拟记录
  sim-calibrate <别名>        用该机实测 bench 场景校准模拟因子（落库）
  eval <端点> [选项]          对 OpenAI 兼容端点做模型能力评测（见下）
  eval-list [端点]            评测运行历史列表
  eval-show <runID> [--failures]  展示某次评测（--failures 列出未通过用例）
  eval-del <runID>            删除某次评测（含轨迹文件 data/evals/<runID>/）
  eval-repair [runID]         按原始轨迹 data/evals/<runID>/*.jsonl 补建缺失的逐用例记录
                              （runID 省略 = 检查全部 run；用于摘要有用量但详情无用例的记录）
  eval-compare <A> <B>        两次评测按用例配对对比（A=基线, B=对照）
  eval-board [选项]           横向对比看板：多端点 × 多套件（通过率/效率/成本/稳定性）
                              --endpoint <名,名> --suite <套件,套件> --json
  eval-endpoints              列出已配置的评测端点（api_key 脱敏）
  eval-endpoint-add <名称> ... 新增/更新评测端点（见下）
  eval-endpoint-del <名称>    删除评测端点
  eval-endpoint-test <名称>   连通性测试（先 GET /v1/models；网关不支持时发一次极短 chat 探测）
  web [端口]                  启动本地 Web 控制台（默认 5000，Ctrl+C 退出）
  quit / exit                 退出

bench 选项:
  --conc 8,16,32,64,96,128   并发列表（默认全部六档）
  --prefix 131072            共享前缀 token 数（默认 131072 = 128k，预热建立缓存）
  --unique 2048,4608         新增前缀列表（默认 2048 与 4608 = 2k 与 4.5k）
  --out-div 4                输出 = 新增输入 ÷ 该值（默认 4，即输出为新增输入的 1/4）
  --num N                    每场景请求数（默认 clamp(2×并发, 32, 128)）
  --case-timeout N           单场景超时上限秒（默认启发式 ≤5400）
  --dry                      只发现 vLLM 并打印引擎档案与场景矩阵，不压测
  --fresh                    忽略探测/校准缓存，全部重新实测（缓存可疑时用）
说明: 场景 = 128k 共享前缀（预热后缓存命中）+ 新增前缀 2k/4.5k，输出=新增输入×1/4，
      并发 8~128（自动 ≤ 引擎 max-num-seqs）；采集 TTFT / prefill 速度 / decode 速度三类曲线（平均+p95），
      Web 控制台「压测详情 → 曲线图」查看。自动发现 native/docker 运行中的
      vLLM（单机单实例约定），记录启动参数、版本与补丁；客户端在目标机本机
      回环压测，逐请求轨迹存 data/bench/。

说明: 启动时自动把 config/ssh_config 里的主机补注册到本地库（无需每次手动
      register）；只有 config 文件被删除时才需要手动注册。
提示: 密码认证的服务器可用 register <别名> --password / collect <别名> --password
     （密码只在使用时输入，不落盘）"""

EVAL_HELP = """
eval 选项（端点来自 config/endpoints.json 或 eval-endpoint-add；见 eval-endpoints）:
  --suite <层|套件|列表>      套件（默认 open = 精简评测 4 个套件 172 题）:
                                   supergpqa(100, SuperGPQA 学科知识 10 选 1；按 seed 分层抽 100 题),
                                   aime(40, 2022–2024 六套卷 7/7/7/7/6/6 固定题，整数答案精确匹配),
                                   longctx_agg(12, 8k–48k token 账本求指定账号交易总额到分),
                                   jsonschema_bench(20, 真实 JSON Schema 原生合规；CoT token 传感器)
                                   all（别名 open/tier1/layer1）= 上述 4 套 172 题；
                                   也可写逗号列表（按出现顺序去重）
                                   首次使用会自动下载基准数据到 data/bench_cache/
                                   （SuperGPQA 约 24MB、AIME 约 0.3MB、JSONSchemaBench 约 2MB），
                                   也可先跑 python -m evals.bench_data prefetch 预取；longctx_agg 无需数据
  --limit N                   每个套件只取前 N 题（小规模冒烟/控预算）
  --repeat N                  每个用例重复采样 N 次（测方差/稳定性，默认 1）
  --seed N                    抽样种子（默认 0；同种子同指纹可逐题配对对比；
                                  aime 固定 40 题不随 seed 变，supergpqa/longctx_agg 内容随 seed 变）
  --conc N                    并发请求数（默认 4）
  --timeout N                 单请求超时秒（默认 600）
  --dry                       只构建用例并打印计划与数据集指纹，不请求端点、不落库
  --resume <runID>            续跑已有运行：沿用该 run 的套件/seed/limit/温度，跳过已落库用例，
                              只补跑缺失的，最后合并重算 summary 并收尾（适用于运行被中断/被杀后继续）
  --temperature 1.0           覆盖端点温度（默认取端点配置；标准口径 t=1.0；--resume 时忽略）
  --endpoint-name <名称>      也可用 eval --endpoint-name <名称>
说明: 打分全部程序化（不依赖 LLM judge，不看 reasoning，只看 content）；
      SuperGPQA = 抽最终选项字母（A–J）精确相等；AIME = 抽最终整数（\\boxed{} 等）精确相等；
      longctx_agg = 金额精确到分相等；JSONSchemaBench = 按 schema $schema 选 draft 的 jsonschema
      严格校验（0.2 可解析 + 0.8 合规；通过 = 二者皆满足且未截断）；
      四个套件截断（finish_reason=length）均判失败。不启用约束解码/response_format。
      看差距用 eval-compare <基线> <对照>：按 case_key 配对，给出通过率差 / McNemar p /
      token比 / CoT比（同题 reasoning_tokens 中位比 A/B）/ 推理%A/B / 截断A/B（finish_reason=length 题数），
      以及逐套件「思考长度」行（CoT 中位/均值 reasoning_tokens、总CoT比、推理占 completion 比例）。
      eval-show / summary 也带思考长度指标：reasoning_median / reasoning_mean / completion_median /
      completion_mean / reasoning_share / truncated_rate（逐题 reasoning_tokens 口径）。
      结果落库 eval_runs/eval_cases，逐用例轨迹（含原始回复）写 data/evals/<runID>/<套件>.jsonl
      （长 prompt >12000 字符只存 sha256/长度，不存原文）；
      估算成本仅在端点配置了 price_in/price_out 时给出。
      数据缓存目录默认 data/bench_cache/（gitignored，可用 INFER_SOTA_BENCH_CACHE 覆盖）；
      INFER_SOTA_OFFLINE=1 时缺数据直接报错而不联网下载。

eval-endpoint-add 选项:
  --display <显示名> --provider <供应商> --base-url <URL> --model <模型名>
  --api-key <key>（或 --api-key-env <环境变量名>，不把 key 写进命令历史）
  --context <上下文窗口> --max-tokens <最大输出> --temperature <温度>
  --price-in <元/百万输入token> --price-out <元/百万输出token>
说明: 端点保存在 SQLite（eval_endpoints）；config/endpoints.json（已 gitignore）
      里的端点会在启动时自动同步（按 name upsert）；示例见 config/endpoints.example.json。
"""

SIM_HELP = """
sim 选项（全部输入可选，模拟 = 用采集数据推演该模型该机器的 benchmark 成绩）:
  --model <来源>              模型来源（必需）:
                                HF/魔搭 repo id（如 Qwen/Qwen3-32B）
                                本地 config.json 路径
                                deployed:<别名>（该机已部署模型，经 ssh 只读取 config）
                                远端模型目录（如 /models/Qwen4-35B-A3B-FP8，需先选目标机）
  --version <版本串>          vLLM 版本（任意串：已知档映射 + dev/fork 标注；
                                缺省 generic）
  --conc 8,16,32              并发列表（默认 8,16,32,64,96,128）
  --prefix 131072             共享前缀 token 数（默认 131072 = 128k）
  --unique 2048,4608          新增前缀列表（默认 2048 与 4608）
  --out-div 4                 输出 = 新增输入 ÷ 该值（默认 4）
  --num N                     每场景请求数
  --no-calib                  不使用校准因子（纯物理推演，误差可能放大）
  --hw <JSON>                 自定义硬件 JSON（无采集数据时；如 '{"gpu_count":8,
                                "gpu_name":"RTX 4090","gpu_mem_gb":48}'）
说明: 模拟输出 TTFT / prefill 速度 / decode 速度 / out 速度 + 模拟 vs 实测误差
      （该机有实测同场景时）；校准因子按目标（硬件|模型|版本簇）拟合/迁移。
"""


class Cli:
    def __init__(self):
        self.svc = CollectorService()
        from simulator.service import SimulatorService
        # 启动即从 config/ssh_config 自动补齐注册（config 被删时才需要手动 register）
        self.synced = self.svc.sync_from_config()
        self.sim_svc = SimulatorService(collector_service=self.svc)
        from evals.service import EvalService
        self.eval_svc = EvalService(self.svc.store)
        self.eval_synced = self.eval_svc.sync_from_config(log=lambda m: print("[!] " + m))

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

    # ---------- benchmark ----------
    def _bench_opts(self, args):
        o = {"conc": None, "prefix": None, "unique": None, "out_div": None,
             "num": None, "case_timeout": None, "dry": False, "fresh": False}
        rest = list(args)
        while rest:
            tok = rest.pop(0)
            if tok == "--dry":
                o["dry"] = True
            elif tok == "--fresh":
                o["fresh"] = True
            elif tok == "--conc" and rest:
                o["conc"] = [int(x) for x in rest.pop(0).split(",") if x.strip()]
            elif tok == "--prefix" and rest:
                o["prefix"] = int(rest.pop(0))
            elif tok == "--unique" and rest:
                o["unique"] = [int(x) for x in rest.pop(0).split(",") if x.strip()]
            elif tok == "--out-div" and rest:
                o["out_div"] = int(rest.pop(0))
            elif tok == "--num" and rest:
                o["num"] = int(rest.pop(0))
            elif tok in ("--case-timeout", "--timeout") and rest:
                o["case_timeout"] = int(rest.pop(0))
            else:
                o.setdefault("alias", tok)
        return o

    def cmd_bench(self, args):
        o = self._bench_opts(args)
        alias = o.get("alias")
        if not alias:
            alias = self._pick_server()
            if not alias:
                return
        from benchmark import runner as bench_runner
        try:
            run = bench_runner.run_benchmark(
                self.svc, alias, conc=o["conc"], prefix_tokens=o["prefix"],
                unique_tokens=o["unique"], out_div=o["out_div"],
                num_override=o["num"], case_timeout_cap=o["case_timeout"],
                dry=o["dry"], fresh=o["fresh"])
        except KeyError as e:
            print("[x] %s" % e.args[0])
            return
        except KeyboardInterrupt:
            print("[!] 已中断（远端压测进程已尽力清理，timeout 兜底仍生效）")
            return
        except (ConnectionError, RuntimeError) as e:
            print("[x] %s" % e)
            return
        self._print_bench_run(run)

    def cmd_bench_list(self, args):
        alias = args[0] if args and not args[0].isdigit() else None
        limit = 10
        for tok in args:
            if tok.isdigit():
                limit = int(tok)
        rows = self.svc.store.list_bench_runs(alias=alias, limit=limit)
        if not rows:
            print("（暂无 benchmark 记录）")
            return
        eng0 = (rows[0].get("engine") or {})
        table = [[r["id"], r["alias"], r["collected_at"], r["status"],
                  (eng0.get("mode") or "-"),
                  (eng0.get("version") or {}).get("vllm") or "-",
                  len(r.get("summary") or []),
                  _bench_score(r)] for r in rows]
        print(_table(["runID", "主机", "时间", "状态", "模式", "vllm", "场景数", "out tok/s(最大)"], table))

    def cmd_bench_show(self, args):
        rid = args[0] if args else None
        if not rid:
            rows = self.svc.store.list_bench_runs(limit=1)
            if not rows:
                print("（暂无 benchmark 记录）")
                return
            rid = rows[0]["id"]
        run = self.svc.store.get_bench_run(rid, with_cases=True)
        if not run:
            print("[x] 记录不存在: %s" % rid)
            return
        self._print_bench_run(run, with_cases=True)

    def cmd_bench_del(self, args):
        if not args:
            print("用法: bench-del <runID>（bench-list 可查）")
            return
        rid = args[0]
        if not self.svc.store.delete_bench_run(rid):
            print("[x] 记录不存在: %s" % rid)
            return
        import shutil
        raw_dir = os.path.join(os.path.dirname(os.path.abspath(self.svc.db_path)),
                               "bench", rid)
        shutil.rmtree(raw_dir, ignore_errors=True)
        print("[ok] 已删除 %s（含场景数据与轨迹目录）" % rid)

    def _print_bench_run(self, run, with_cases=False):
        eng = run.get("engine") or {}
        print("benchmark run : %s（%s，状态 %s）" % (run["id"], run.get("collected_at"), run.get("status")))
        print("主机          : %s [%s]" % (run.get("alias"), (run.get("server_info") or {}).get("mode")))
        print("引擎          : %s 模式 | 端口 %s | /health %s" % (
            eng.get("mode"), eng.get("port"), "通过" if eng.get("health_ok") else "未验证"))
        print("模型          : %s" % (eng.get("model_served") or "-"))
        ver = eng.get("version") or {}
        print("版本          : vllm %s | torch %s | cuda %s" % (
            ver.get("vllm") or "-", ver.get("torch") or "-", ver.get("cuda") or "-"))
        pat = eng.get("patches") or {}
        if pat.get("mode") == "git":
            print("补丁          : git %s %s" % (pat.get("describe") or "-",
                                                "（dirty，%s 处修改，diff 已存档）" % pat.get("n_changes")
                                                if pat.get("dirty") else "（干净）"))
        elif pat.get("mode") == "wheel-record":
            mod = pat.get("modified_files") or []
            print("补丁          : wheel RECORD 校验 %d 文件，%s" % (
                pat.get("checked_files") or 0,
                "被改动: %s" % ", ".join(mod[:5]) + ("..." if len(mod) > 5 else "") if mod else "全部一致"))
        ak = eng.get("args_key") or {}
        if ak:
            items = ["%s=%s" % (k, v) for k, v in sorted(ak.items()) if v is not True]
            items += [k for k, v in sorted(ak.items()) if v is True]
            print("关键参数      : %s" % (" ".join(items) if items else "-"))
        if eng.get("cmdline_full"):
            print("启动命令      : %s" % eng["cmdline_full"][:300])
        summary = run.get("summary") or []
        if summary:
            print("-" * 100)
            print(_table(
                ["场景", "并发", "共享", "新增", "out", "num", "时长s", "req/s", "out tok/s",
                 "TTFT avg s", "TTFT p95 s", "prefill新增 tok/s", "decode avg", "decode p95", "命中率"],
                [[s["case_key"], s["conc"], s.get("prefix_tokens"), s.get("unique_tokens"),
                  s["out_tokens"], s["num"], _f(s.get("duration_s")), _f(s.get("req_throughput")),
                  _f(s.get("output_tok_per_s")),
                  _f(s["ttft_avg"] / 1000.0 if s.get("ttft_avg") is not None else None),
                  _f(s["ttft_p95"] / 1000.0 if s.get("ttft_p95") is not None else None),
                  _f(s.get("prefill_tps_avg")), _f(s.get("decode_tps_avg")),
                  _f(s.get("decode_tps_p95")),
                  ("%s%%" % round(s["cache_hit_rate"] * 100, 1))
                  if s.get("cache_hit_rate") is not None else "-"] for s in summary]))
        if with_cases:
            cases = run.get("cases") or []
            traces = [c for c in cases if c.get("raw_file")]
            if traces:
                print("轨迹文件      : %d 个（%s ...）" % (len(traces), traces[0]["raw_file"]))
        if run.get("error"):
            print("错误          : %s" % run["error"])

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

    # ---------- 模拟测试命令 ----------
    def _sim_opts(self, args):
        """sim 选项解析：--model/--version/--conc/--prefix/--unique/--out-div/
        --num/--no-calib/--hw。"""
        opts = {"model": None, "version": None, "conc": None, "prefix": None,
                "unique": None, "out_div": None, "num": None,
                "no_calib": False, "hw": None}
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "--model" and i + 1 < len(args):
                opts["model"] = args[i + 1]
                i += 2
            elif tok == "--version" and i + 1 < len(args):
                opts["version"] = args[i + 1]
                i += 2
            elif tok == "--conc" and i + 1 < len(args):
                opts["conc"] = [int(x) for x in args[i + 1].split(",") if x.strip()]
                i += 2
            elif tok == "--prefix" and i + 1 < len(args):
                opts["prefix"] = int(args[i + 1])
                i += 2
            elif tok == "--unique" and i + 1 < len(args):
                opts["unique"] = [int(x) for x in args[i + 1].split(",") if x.strip()]
                i += 2
            elif tok == "--out-div" and i + 1 < len(args):
                opts["out_div"] = int(args[i + 1])
                i += 2
            elif tok == "--num" and i + 1 < len(args):
                opts["num"] = int(args[i + 1])
                i += 2
            elif tok == "--no-calib":
                opts["no_calib"] = True
                i += 1
            elif tok == "--hw" and i + 1 < len(args):
                opts["hw"] = args[i + 1]
                i += 2
            else:
                i += 1
        return opts

    def cmd_sim(self, args):
        opts = self._sim_opts(args)
        alias = args[0] if args and not args[0].startswith("--") else None
        if not opts["model"]:
            print(SIM_HELP)
            print("用法: sim <别名> --model <HF/魔搭 repo | config路径 | deployed:别名>")
            return
        if not alias and not opts["hw"]:
            alias = self._pick_server()
            if not alias:
                return
        workload = {}
        if opts["conc"]:
            workload["conc"] = opts["conc"]
        if opts["prefix"]:
            workload["prefix_tokens"] = opts["prefix"]
        if opts["unique"]:
            workload["unique_tokens"] = opts["unique"]
        if opts["out_div"]:
            workload["out_div"] = opts["out_div"]
        if opts["num"]:
            workload["num"] = opts["num"]
        custom_hw = None
        if opts["hw"]:
            import json as _json
            try:
                custom_hw = _json.loads(opts["hw"])
            except Exception as e:
                print("[x] 自定义硬件 JSON 解析失败: %r" % e)
                return
        try:
            row = self.sim_svc.run_simulation(
                alias=alias, custom_hw=custom_hw, model_source=opts["model"],
                vllm_version=opts["version"], workload=workload,
                use_calibration=not opts["no_calib"], store=self.svc.store)
        except Exception as e:
            print("[x] 模拟失败: %s" % e)
            return
        from simulator import report as sim_report
        print(sim_report.render_text(row))

    def cmd_sim_list(self, args):
        alias = args[0] if args and not args[0].startswith("-") else None
        runs = self.svc.store.list_sim_runs(alias=alias, limit=20)
        if not runs:
            print("（尚无模拟记录，试试: sim <别名> --model <来源>）")
            return
        rows = []
        for r in runs:
            mp = r.get("model") or {}
            hw = r.get("hardware") or {}
            sc = r.get("summary") or []
            best = max([s.get("out_tok_per_s") or 0 for s in sc] or [0])
            rows.append([r["id"], r.get("alias"), r.get("status"),
                         mp.get("name") or "-", hw.get("alias") or "-",
                         len(sc), _f(best), r.get("collected_at") or "-"])
        print(_table(["模拟ID", "主机", "状态", "模型", "硬件", "场景数", "峰值out", "时间"], rows))
        cals = self.svc.store.list_sim_calibrations()
        if cals:
            print("-" * 100)
            print(_table(["校准目标", "主机", "模型", "拟合误差%", "场景数", "时间"],
                         [[c.get("target_key"), c.get("alias"), c.get("model_name"),
                           _f(c.get("fit_error")), c.get("n_scenes"),
                           c.get("calibrated_at")] for c in cals[:10]]))

    def cmd_sim_show(self, args):
        if not args:
            runs = self.svc.store.list_sim_runs(limit=1)
            if not runs:
                print("用法: sim-show <simID>（sim-list 可查）")
                return
            sid = runs[0]["id"]
        else:
            sid = args[0]
        run = self.svc.store.get_sim_run(sid)
        if run is None:
            print("[x] 记录不存在: %s" % sid)
            return
        from simulator import report as sim_report
        print(sim_report.render_text(run))

    def cmd_sim_del(self, args):
        if not args:
            print("用法: sim-del <simID>（sim-list 可查）")
            return
        sid = args[0]
        if not self.svc.store.delete_sim_run(sid):
            print("[x] 记录不存在: %s" % sid)
            return
        print("[ok] 已删除 %s" % sid)

    def cmd_sim_calibrate(self, args):
        if not args:
            print("用法: sim-calibrate <别名> [--model-name qwen4] [--version 0.5.4]")
            return
        alias = args[0]
        model_name = None
        version = None
        i = 1
        while i < len(args):
            if args[i] == "--model-name" and i + 1 < len(args):
                model_name = args[i + 1]
                i += 2
            elif args[i] == "--version" and i + 1 < len(args):
                version = args[i + 1]
                i += 2
            else:
                i += 1
        try:
            r = self.sim_svc.calibrate_target(alias, model_name=model_name,
                                              vllm_version=version, store=self.svc.store)
        except Exception as e:
            print("[x] 校准失败: %s" % e)
            return
        print("[ok] 校准完成 %s（拟合误差 %s%%，%s 个场景）" % (
            r["key"], r["fit_error"], r["n_scenes"]))
        print("  因子: %s" % {k: round(v, 4) for k, v in (r["factors"] or {}).items()})

    # ---------- 模型评测（evals） ----------
    def _eval_opts(self, args):
        o = {"endpoint": None, "suites": None, "limit": None, "repeat": 1, "seed": 0,
             "conc": 4, "timeout": 600, "dry": False, "temperature": None,
             "failures": False, "max_failures": 30, "resume": None}
        rest = list(args)
        ints = {"--limit": "limit", "--repeat": "repeat", "--seed": "seed",
                "--conc": "conc", "--timeout": "timeout", "--max-failures": "max_failures"}
        while rest:
            tok = rest.pop(0)
            if tok == "--dry":
                o["dry"] = True
            elif tok in ("--resume", "--resume-run") and rest:
                o["resume"] = rest.pop(0)
            elif tok in ("--failures", "-f"):
                o["failures"] = True
            elif tok in ("--suite", "--suites", "-s") and rest:
                o["suites"] = rest.pop(0)
            elif tok in ints and rest:
                try:
                    o[ints[tok]] = int(rest.pop(0))
                except ValueError:
                    print("[!] %s 需要整数" % tok)
            elif tok == "--temperature" and rest:
                try:
                    o["temperature"] = float(rest.pop(0))
                except ValueError:
                    print("[!] --temperature 需要数字")
            elif tok in ("--endpoint", "--endpoint-name") and rest:
                o["endpoint"] = rest.pop(0)
            elif not tok.startswith("-") and o["endpoint"] is None:
                o["endpoint"] = tok
            elif tok.startswith("-"):
                print("[!] 未识别的选项: %s（help 查看 eval 选项）" % tok)
        return o

    def _resolve_eval_endpoint(self, name):
        eps = self.eval_svc.list_endpoints()
        if not name:
            if len(eps) == 1:
                return eps[0]
            if not eps:
                print("（尚未配置评测端点：编辑 config/endpoints.json 或 eval-endpoint-add <名称> ...）")
                return None
            print("可用评测端点（eval <端点> 或 eval --endpoint-name <端点>）:")
            print(_table(["端点", "显示名", "供应商", "模型", "上下文", "max_tokens"],
                         [[e["name"], e.get("display_name") or "-", e.get("provider") or "-",
                           e.get("model"), e.get("context_window"), e.get("max_tokens")]
                          for e in eps]))
            return None
        ep = self.eval_svc.get_endpoint(name)
        if ep is None and name.isdigit() and 1 <= int(name) <= len(eps):
            ep = eps[int(name) - 1]
        if ep is None:
            print("[x] 端点不存在: %s（eval-endpoints 可查）" % name)
        return ep

    def cmd_eval(self, args):
        o = self._eval_opts(args)
        if o["resume"]:
            # 续跑：端点/套件/seed/limit/温度沿用原 run 落库的 config（此时不解析 endpoints.json）
            try:
                run = self.eval_svc.run(None, conc=o["conc"], log=print,
                                        timeout=o["timeout"], resume_id=o["resume"])
            except ValueError as e:
                print("[x] %s" % e)
                return
            except KeyboardInterrupt:
                print("\n[!] 已中断（已完成的用例已落库，可再次 --resume 续跑或 eval-show 查看）")
                return
            print(self.eval_svc.render_run(run["id"]))
            return
        ep = self._resolve_eval_endpoint(o["endpoint"])
        if ep is None:
            return
        if o["temperature"] is not None:
            ep = dict(ep, temperature=o["temperature"])
        try:
            run = self.eval_svc.run(ep, suites=o["suites"], limit=o["limit"],
                                    repeat=o["repeat"], seed=o["seed"], conc=o["conc"],
                                    log=print, timeout=o["timeout"], dry=o["dry"])
        except ValueError as e:
            print("[x] %s" % e)
            return
        except KeyboardInterrupt:
            print("\n[!] 已中断（已完成的用例已落库，可用 eval-show 查看）")
            return
        except Exception as e:
            print("[x] 评测失败: %r" % (e,))
            return
        if run.get("dry"):
            return
        print("")
        print(self.eval_svc.render_run(run["id"]))

    def cmd_eval_list(self, args):
        endpoint = args[0] if args and not args[0].startswith("-") and not args[0].isdigit() else None
        limit = 20
        for tok in args:
            if tok.isdigit():
                limit = int(tok)
        rows = self.eval_svc.list_runs(endpoint=endpoint, limit=limit)
        if not rows:
            print("（暂无评测记录，试试: eval <端点> --limit 10）")
            return
        table = []
        for r in rows:
            s = r.get("summary") or {}
            t = s.get("totals") or {}
            cfg = r.get("config") or {}
            table.append([
                r["id"], r.get("endpoint") or "-", r.get("model") or "-", r.get("status"),
                ",".join(r.get("suites") or []) or "-",
                "%s/%s" % (t.get("passed", 0), t.get("cases", 0)) if t else "-",
                ("%.1f%%" % (100.0 * t["pass_rate"])) if t else "-",
                _f(t.get("total_tokens")) if t else "-",
                "s%s l%s r%s" % (cfg.get("seed", "-"), cfg.get("limit") or "all",
                                 cfg.get("repeat", 1)),
                r.get("finished_at") or r.get("started_at") or "-",
            ])
        print(_table(["runID", "端点", "模型", "状态", "套件", "通过", "通过率", "tokens",
                      "配置", "完成时间"], table))

    def cmd_eval_show(self, args):
        o = self._eval_opts(args)
        rid = o["endpoint"]
        if not rid:
            rows = self.eval_svc.list_runs(limit=1)
            if not rows:
                print("（暂无评测记录）")
                return
            rid = rows[0]["id"]
        try:
            print(self.eval_svc.render_run(rid, failures_only=o["failures"],
                                           max_failures=o["max_failures"]))
        except ValueError as e:
            print("[x] %s" % e)

    def cmd_eval_del(self, args):
        if not args or args[0].startswith("-"):
            print("用法: eval-del <runID>（eval-list 可查）")
            return
        rid = args[0]
        if not self.eval_svc.delete_run(rid):
            print("[x] 记录不存在: %s" % rid)
            return
        print("[ok] 已删除 %s（含轨迹文件）" % rid)

    def cmd_eval_repair(self, args):
        pos = [a for a in args if not a.startswith("-")]
        rid = pos[0] if pos else None
        try:
            r = self.eval_svc.repair_cases(rid, log=lambda m: None)
        except Exception as e:
            print("[x] 补建失败: %r" % (e,))
            return
        if not r["inserted"]:
            print("（无需补建：没有缺失的逐用例记录）")
            return
        print("[ok] 已按原始轨迹补建 %d 条逐用例记录（%d 个 run）" % (r["inserted"], r["runs"]))

    def cmd_eval_compare(self, args):
        pos = [a for a in args if not a.startswith("-")]
        if len(pos) < 2:
            print("用法: eval-compare <A runID> <B runID>   （A=基线, B=对照；同一 seed 的数据集才能逐题配对）")
            return
        try:
            print(self.eval_svc.render_compare(pos[0], pos[1]))
        except ValueError as e:
            print("[x] %s" % e)

    def cmd_eval_board(self, args):
        o = {"endpoints": None, "suites": None, "json": False}
        rest = list(args)
        while rest:
            tok = rest.pop(0)
            if tok in ("--endpoint", "--endpoints", "-e") and rest:
                o["endpoints"] = rest.pop(0)
            elif tok in ("--suite", "--suites", "-s") and rest:
                o["suites"] = rest.pop(0)
            elif tok == "--json":
                o["json"] = True
            elif not tok.startswith("-") and o["endpoints"] is None:
                o["endpoints"] = tok
            elif tok.startswith("-"):
                print("[!] 未识别的选项: %s" % tok)
        try:
            board = self.eval_svc.board(o["endpoints"], o["suites"])
        except Exception as e:
            print("[x] 看板失败: %r" % (e,))
            return
        if o["json"]:
            import json as _json
            print(_json.dumps(board, ensure_ascii=False, indent=2, default=str))
        else:
            from evals.leaderboard import render_board
            print(render_board(board))

    def cmd_eval_endpoints(self, _args):
        eps = self.eval_svc.list_endpoints()
        if not eps:
            print("（尚未配置评测端点：编辑 config/endpoints.json 或 eval-endpoint-add <名称> ...）")
            print("  示例: config/endpoints.example.json")
            return
        rows = []
        for e in eps:
            rows.append([e["name"], e.get("display_name") or "-", e.get("provider") or "-",
                         e.get("model"), e.get("context_window") or "-",
                         e.get("max_tokens") or "-", e.get("temperature"),
                         _mask_key(e.get("api_key")), e.get("base_url"),
                         "%.3g/%.3g" % (e["price_in"] or 0, e["price_out"] or 0)
                         if (e.get("price_in") is not None or e.get("price_out") is not None) else "-"])
        print(_table(["端点", "显示名", "供应商", "模型", "上下文", "max_tokens", "温度",
                      "api_key", "Base URL", "元/Mtok(入/出)"], rows))
        if self.eval_synced:
            print("i 本次启动已从 config/endpoints.json 同步: %s" % ", ".join(self.eval_synced))

    def cmd_eval_endpoint_add(self, args):
        o = {}
        rest = list(args)
        flags = {"--display": "display_name", "--provider": "provider",
                 "--base-url": "base_url", "--url": "base_url", "--api-key": "api_key",
                 "--api-key-env": "api_key_env", "--model": "model",
                 "--context": "context_window", "--context-window": "context_window",
                 "--max-tokens": "max_tokens", "--temperature": "temperature",
                 "--price-in": "price_in", "--price-out": "price_out"}
        name = None
        while rest:
            tok = rest.pop(0)
            if tok in flags and rest:
                o[flags[tok]] = rest.pop(0)
            elif not tok.startswith("-") and name is None:
                name = tok
            elif tok.startswith("-"):
                print("[!] 未识别的选项: %s" % tok)
        if not name:
            print("用法: eval-endpoint-add <名称> --base-url <URL> --model <模型> --api-key-env <ENV> "
                  "[--display 显示名] [--provider 供应商] [--context 262144] [--max-tokens 32764] "
                  "[--temperature 0.0] [--price-in 元/百万入] [--price-out 元/百万出]")
            return
        o["name"] = name
        try:
            ep = self.eval_svc.save_endpoint(o)
        except ValueError as e:
            print("[x] %s" % e)
            return
        print("[ok] 已保存端点 %s（%s / %s，key %s）" % (
            ep["name"], ep["model"], ep["base_url"],
            "已配置 " + _mask_key(ep["api_key"]) if ep.get("api_key") else "未配置"))
        print("i 提示: 运行时会按环境变量读取 api_key_env；需要持久化 key 时用 --api-key 或写入 config/endpoints.json")

    def cmd_eval_endpoint_del(self, args):
        if not args or args[0].startswith("-"):
            print("用法: eval-endpoint-del <名称>")
            return
        ok = self.eval_svc.delete_endpoint(args[0])
        print("[ok] 已删除端点 %s" % args[0] if ok else "[x] 端点不存在: %s" % args[0])

    def cmd_eval_endpoint_test(self, args):
        if not args or args[0].startswith("-"):
            print("用法: eval-endpoint-test <名称>")
            return
        try:
            r = self.eval_svc.test_endpoint(args[0])
        except ValueError as e:
            print("[x] %s" % e)
            return
        if r["ok"]:
            if r.get("method") == "chat":
                print("[ok] %s 连通（HTTP %s，%.2fs；chat 探测；/v1/models 不可用）回复: %s" % (
                    args[0], r["status_code"], r["latency_s"] or 0.0, r.get("reply") or "-"))
            else:
                print("[ok] %s 连通（HTTP %s，%.2fs；GET /v1/models），模型列表: %s" % (
                    args[0], r["status_code"], r["latency_s"] or 0.0,
                    ", ".join(r["models"][:12]) or "-"))
        else:
            print("[x] %s 不可用: %s" % (args[0], r.get("error") or ("HTTP %s" % r.get("status_code"))))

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
                print(HELP + EVAL_HELP)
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
            elif cmd == "bench":
                self.cmd_bench(args)
            elif cmd in ("bench-list", "benchlist"):
                self.cmd_bench_list(args)
            elif cmd in ("bench-show", "benchshow"):
                self.cmd_bench_show(args)
            elif cmd in ("bench-del", "benchdelete"):
                self.cmd_bench_del(args)
            elif cmd == "sim":
                self.cmd_sim(args)
            elif cmd in ("sim-list", "simlist"):
                self.cmd_sim_list(args)
            elif cmd in ("sim-show", "simshow"):
                self.cmd_sim_show(args)
            elif cmd in ("sim-del", "simdelete"):
                self.cmd_sim_del(args)
            elif cmd in ("sim-calibrate", "simcalibrate"):
                self.cmd_sim_calibrate(args)
            elif cmd == "eval":
                self.cmd_eval(args)
            elif cmd in ("eval-list", "evallist"):
                self.cmd_eval_list(args)
            elif cmd in ("eval-show", "evalshow"):
                self.cmd_eval_show(args)
            elif cmd in ("eval-del", "evaldelete"):
                self.cmd_eval_del(args)
            elif cmd in ("eval-repair", "evalrepair"):
                self.cmd_eval_repair(args)
            elif cmd in ("eval-compare", "evalcompare"):
                self.cmd_eval_compare(args)
            elif cmd in ("eval-board", "evalboard"):
                self.cmd_eval_board(args)
            elif cmd in ("eval-endpoints", "evalendpoints"):
                self.cmd_eval_endpoints(args)
            elif cmd in ("eval-endpoint-add", "evalendpointadd"):
                self.cmd_eval_endpoint_add(args)
            elif cmd in ("eval-endpoint-del", "evalendpointdel"):
                self.cmd_eval_endpoint_del(args)
            elif cmd in ("eval-endpoint-test", "evalendpointtest"):
                self.cmd_eval_endpoint_test(args)
            elif cmd == "web":
                self.cmd_web(args)
            else:
                print("未知命令: %s（help 查看命令）" % cmd)


def _f(v):
    if v is None:
        return "-"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _bench_score(run) -> str:
    vals = [s.get("output_tok_per_s") for s in (run.get("summary") or [])
            if s.get("output_tok_per_s")]
    return _f(max(vals)) if vals else "-"


def _mask_key(s) -> str:
    s = str(s or "")
    if not s:
        return "-"
    if len(s) <= 8:
        return s[:2] + "***"
    return s[:6] + "…" + s[-4:]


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
    p = sub.add_parser("bench", help="对运行中的 vLLM 做基准测试（--dry 只看发现结果）")
    p.add_argument("opts", nargs=argparse.REMAINDER, help="别名与 bench 选项")
    p = sub.add_parser("bench-list", help="benchmark 历史列表")
    p.add_argument("args", nargs="*")
    p = sub.add_parser("bench-show", help="展示某次 benchmark 详情")
    p.add_argument("run_id", nargs="?")
    p = sub.add_parser("bench-del", help="删除某次 benchmark（含轨迹文件）")
    p.add_argument("run_id")
    p = sub.add_parser("sim", help="一键 vLLM 模拟测试（纯解析推演，不发请求）")
    p.add_argument("opts", nargs=argparse.REMAINDER, help="别名与 sim 选项")
    p = sub.add_parser("sim-list", help="模拟测试历史列表")
    p.add_argument("args", nargs="*")
    p = sub.add_parser("sim-show", help="展示某次模拟详情")
    p.add_argument("sim_id", nargs="?")
    p = sub.add_parser("sim-del", help="删除某次模拟记录")
    p.add_argument("sim_id")
    p = sub.add_parser("sim-calibrate", help="用实测 bench 场景校准模拟因子")
    p.add_argument("opts", nargs=argparse.REMAINDER, help="别名与校准选项")
    p = sub.add_parser("eval", help="对 OpenAI 兼容端点做模型能力评测")
    p.add_argument("opts", nargs=argparse.REMAINDER, help="端点名与 eval 选项")
    p = sub.add_parser("eval-list", help="评测运行历史列表")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-show", help="展示某次评测（--failures 列出失败用例）")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-del", help="删除某次评测（含轨迹文件）")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-repair", help="按原始轨迹补建缺失的逐用例记录")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-compare", help="两次评测按用例配对对比")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-board", help="横向对比看板（多端点 × 多套件）")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-endpoints", help="列出评测端点")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-endpoint-add", help="新增/更新评测端点")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-endpoint-del", help="删除评测端点")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("eval-endpoint-test", help="评测端点连通性测试")
    p.add_argument("opts", nargs=argparse.REMAINDER)
    p = sub.add_parser("serve", help="启动 Web 控制台")
    p.add_argument("--port", type=int, default=5000)
    return ap


_EVAL_CMDS = ("eval", "eval-list", "eval-show", "eval-del", "eval-repair", "eval-compare",
              "eval-board", "eval-endpoints", "eval-endpoint-add", "eval-endpoint-del",
              "eval-endpoint-test")


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in _EVAL_CMDS:
        # eval 系命令的选项全部自己解析（支持任意顺序与以 -- 开头），不交给 argparse 的 REMAINDER
        ns = argparse.Namespace(cmd=raw[0], opts=raw[1:])
        if any(t in ("-h", "--help") for t in raw[1:]):
            print(EVAL_HELP)
            return 0
    else:
        ap = build_parser()
        ns, unknown = ap.parse_known_args(raw)
        if unknown:
            ap.error("unrecognized arguments: %s" % " ".join(unknown))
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
    elif ns.cmd == "bench":
        cli.cmd_bench(ns.opts)
    elif ns.cmd == "bench-list":
        cli.cmd_bench_list(ns.args)
    elif ns.cmd == "bench-show":
        cli.cmd_bench_show([ns.run_id] if ns.run_id else [])
    elif ns.cmd == "bench-del":
        cli.cmd_bench_del([ns.run_id])
    elif ns.cmd == "sim":
        cli.cmd_sim(ns.opts)
    elif ns.cmd == "sim-list":
        cli.cmd_sim_list(ns.args)
    elif ns.cmd == "sim-show":
        cli.cmd_sim_show([ns.sim_id] if ns.sim_id else [])
    elif ns.cmd == "sim-del":
        cli.cmd_sim_del([ns.sim_id])
    elif ns.cmd == "sim-calibrate":
        cli.cmd_sim_calibrate(ns.opts)
    elif ns.cmd == "eval":
        cli.cmd_eval(ns.opts)
    elif ns.cmd == "eval-list":
        cli.cmd_eval_list(ns.opts)
    elif ns.cmd == "eval-show":
        cli.cmd_eval_show(ns.opts)
    elif ns.cmd == "eval-del":
        cli.cmd_eval_del(ns.opts)
    elif ns.cmd == "eval-repair":
        cli.cmd_eval_repair(ns.opts)
    elif ns.cmd == "eval-compare":
        cli.cmd_eval_compare(ns.opts)
    elif ns.cmd == "eval-board":
        cli.cmd_eval_board(ns.opts)
    elif ns.cmd == "eval-endpoints":
        cli.cmd_eval_endpoints(ns.opts)
    elif ns.cmd == "eval-endpoint-add":
        cli.cmd_eval_endpoint_add(ns.opts)
    elif ns.cmd == "eval-endpoint-del":
        cli.cmd_eval_endpoint_del(ns.opts)
    elif ns.cmd == "eval-endpoint-test":
        cli.cmd_eval_endpoint_test(ns.opts)
    elif ns.cmd == "serve":
        cli.cmd_web([str(ns.port)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
