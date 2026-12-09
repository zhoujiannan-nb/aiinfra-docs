# -*- coding: utf-8 -*-
"""采集编排：注册服务器 → 采集（更新机器信息 + GPU 数据）→ 展示。"""
import os
import time
import platform
import uuid

from . import nvidia
from . import probe as probe_mod
from .runners import LocalRunner, ParamikoRunner, SshRunner
from .sshcfg import parse_ssh_config
from .storage import Store

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(BASE_DIR, "data", "gpu_collect.db")
DEFAULT_SSH_CONFIG = os.path.join(BASE_DIR, "config", "ssh_config")


def gen_collection_id(store) -> str:
    """以采集时间生成唯一 ID：C + yyyymmddHHMMSSmmm（本地时间+毫秒，撞车自动顺延）。"""
    for _ in range(60):
        t = time.time()
        cid = "C" + time.strftime("%Y%m%d%H%M%S") + "%03d" % int(t % 1 * 1000)
        if not store.has_collection(cid):
            return cid
        time.sleep(0.003)
    return "C" + time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]


class CollectorService:
    def __init__(self, db_path=None, ssh_config=None):
        self.db_path = db_path or DEFAULT_DB
        self.ssh_config = ssh_config or DEFAULT_SSH_CONFIG
        self.store = Store(self.db_path)
        self.reload_config()

    def reload_config(self):
        self.ssh_entries = parse_ssh_config(self.ssh_config)

    def sync_from_config(self) -> list:
        """启动时自动从 ssh 配置补齐注册：新增缺失主机，无需手动 register。

        - config/ssh_config 不存在或为空时不做任何事（此时才需要手动注册）；
        - 不做连通测试（保持启动快），先以 offline 占位，采集/注册时刷新状态与机器信息；
        - 已注册主机的连接参数若在配置里改过，这里同步刷新（保留状态与机器信息）；
        - 手动注册的主机（含密码方式）不受影响，也不会被删除。
        返回本次新补注册的别名列表。
        """
        added = []
        if not self.ssh_entries:
            return added
        known = {s["alias"]: s for s in self.store.list_servers()}
        for alias, entry in self.ssh_entries.items():
            cur = known.get(alias)
            if cur is None:
                self.store.upsert_server(alias, "ssh", entry.hostname, entry.real_port,
                                         entry.user, entry.identity_file, "offline", {})
                added.append(alias)
            elif cur.get("mode") == "ssh" and (
                    (cur.get("host") or "") != (entry.hostname or "")
                    or int(cur.get("port") or 22) != int(entry.real_port or 22)
                    or (cur.get("username") or "") != (entry.user or "")
                    or (cur.get("identity_file") or "") != (entry.identity_file or "")):
                self.store.upsert_server(alias, "ssh", entry.hostname, entry.real_port,
                                         entry.user, entry.identity_file,
                                         cur.get("status") or "offline",
                                         cur.get("machine_info") or {})
        return added

    def config_aliases(self):
        return list(self.ssh_entries.keys())

    def _tmp_dir(self) -> str:
        d = os.path.join(BASE_DIR, "data", "tmp")
        os.makedirs(d, exist_ok=True)
        return d

    # ================= 注册 =================
    def register(self, alias: str, password=None) -> dict:
        """注册 ssh 配置中的服务器：解析条目 -> 连通性测试 -> 记录机器信息。"""
        entry = self.ssh_entries.get(alias)
        if entry is None:
            raise KeyError("ssh 配置(config/ssh_config)中未找到主机 [%s]，可用: %s"
                           % (alias, ", ".join(self.config_aliases()) or "（无）"))
        if password:
            runner = ParamikoRunner(entry.hostname or alias, entry.real_port,
                                    entry.user or "root", password=password,
                                    identity_file=entry.identity_file or None)
        else:
            runner = SshRunner(alias, self.ssh_config)
        try:
            rc, out, err = runner.run("echo __ALIVE__; uname -s", timeout=30)
        except Exception as e:
            self.store.upsert_server(alias, "ssh", entry.hostname, entry.real_port,
                                     entry.user, entry.identity_file, "offline", {})
            raise ConnectionError("连接 [%s] 失败: %s" % (alias, e))
        alive = rc == 0 and "__ALIVE__" in out
        machine = self._collect_machine_info(runner) if alive else {}
        self.store.upsert_server(alias, "ssh", entry.hostname, entry.real_port,
                                 entry.user, entry.identity_file,
                                 "online" if alive else "offline", machine)
        runner.close()
        if not alive:
            raise ConnectionError("连接 [%s] 失败: %s" % (alias, (err or out).strip()[:300]))
        return self.store.get_server(alias)

    def register_local(self) -> dict:
        """注册本机（local 模式，不经 ssh 直接本地执行采集命令）。"""
        runner = LocalRunner()
        machine = self._collect_machine_info(runner)
        self.store.upsert_server("localhost", "local", "127.0.0.1", 0, "", "", "online", machine)
        return self.store.get_server("localhost")

    def delete_server(self, alias) -> bool:
        return self.store.delete_server(alias)

    def _make_runner(self, server: dict, password=None):
        if server.get("mode") == "local":
            return LocalRunner()
        if password:
            return ParamikoRunner(server.get("host"), server.get("port") or 22,
                                  server.get("username") or "root", password=password,
                                  identity_file=server.get("identity_file") or None)
        return SshRunner(server["alias"], self.ssh_config)

    # ================= 采集 =================
    def collect(self, alias: str, with_probe=True, password=None) -> dict:
        """采集/更新已注册机器的信息，整次数据以时间唯一 ID 存入 SQLite。

        with_probe 默认 True：附带 torch 带宽探针（d2d/H2D/P2P），
        torch 环境按 系统 -> infer-sota 虚拟环境 -> 自动安装 的顺序解析。
        """
        server = self.store.get_server(alias)
        if server is None:
            raise KeyError("[%s] 未注册，请先执行: register %s（或 register-local）" % (alias, alias))
        runner = self._make_runner(server, password=password)
        cid = gen_collection_id(self.store)
        collected_at = time.strftime("%Y-%m-%d %H:%M:%S")
        payload = {"collection_id": cid, "alias": alias, "mode": server.get("mode"),
                   "collected_at": collected_at, "machine_info": {},
                   "gpus": [], "driver": {}, "topo": {}, "nvlink": {},
                   "probe": {}, "probe_fields": {}, "errors": []}
        errors = payload["errors"]

        # 0) 机器信息（刷新 servers 表，best effort）
        try:
            payload["machine_info"] = self._collect_machine_info(runner)
            self.store.touch_server_collect(alias, payload["machine_info"])
        except Exception as e:
            errors.append("machine_info: %r" % e)

        # 1) nvidia-smi 每卡参数（必需；失败则整次记为 error）
        query_ok = False
        try:
            rc, out, err = runner.run(nvidia.QUERY_CMD, timeout=60)
            gpus = nvidia.parse_query_gpus(out)
            if rc != 0 or not gpus:
                raise RuntimeError((err or out).strip()[:300] or "rc=%s" % rc)
            payload["gpus"] = gpus
            query_ok = True
        except Exception as e:
            errors.append("nvidia-smi query: %s" % e)

        # 2) 驱动/CUDA 版本
        try:
            rc, out, err = runner.run(nvidia.VERSION_CMD, timeout=30)
            if rc == 0 and out.strip():
                payload["driver"] = nvidia.parse_nvidia_version(out)
            else:
                errors.append("nvidia-smi --version: rc=%s %s" % (rc, (err or "").strip()[:200]))
        except Exception as e:
            errors.append("nvidia-smi --version: %r" % e)

        # 3) GPU 间拓扑
        try:
            rc, out, err = runner.run(nvidia.TOPO_CMD, timeout=60)
            payload["topo"] = nvidia.parse_topo(out)
        except Exception as e:
            errors.append("topo: %r" % e)

        # 4) NVLink
        try:
            rc, out, err = runner.run(nvidia.NVLINK_CMD, timeout=60)
            payload["nvlink"] = nvidia.parse_nvlink(out, rc=rc, err=err)
        except Exception as e:
            errors.append("nvlink: %r" % e)

        # 5) GPU 探针（默认开启；torch 环境：系统 -> infer-sota venv -> 自动安装）
        if with_probe:
            probe_log = []

            def _plog(msg):
                probe_log.append("%s %s" % (time.strftime("%H:%M:%S"), msg))

            try:
                payload["probe"] = probe_mod.run_probe(runner, self._tmp_dir(), log=_plog)
                payload["probe_fields"] = probe_mod.probe_fields(payload["probe"])
            except Exception as e:
                payload["probe"] = {"available": False, "error": repr(e),
                                    "gpu_count": 0, "d2d": {}, "h2d": {}, "p2p": {}}
                errors.append("probe: %r" % e)
            payload["probe_log"] = probe_log

        status = "ok" if (query_ok and not errors) else ("error" if not query_ok else "partial")
        drv = payload.get("driver") or {}
        summary = {
            "gpu_count": len(payload["gpus"]),
            "gpu_names": sorted({g.get("name") or "?" for g in payload["gpus"]}),
            "driver_version": drv.get("driver_version"),
            "cuda_version": drv.get("cuda_version"),
            "nvlink": bool((payload.get("nvlink") or {}).get("present")),
            "topo_pairs": len((payload.get("topo") or {}).get("pair_links") or {}),
            "probe": bool((payload.get("probe") or {}).get("available")),
            "errors": errors,
        }
        coll = {"id": cid, "alias": alias, "collected_at": collected_at, "status": status,
                "probe_included": bool(with_probe), "gpu_count": len(payload["gpus"]),
                "driver_version": summary["driver_version"], "cuda_version": summary["cuda_version"],
                "summary": summary, "payload": payload}
        self.store.save_collection(coll)
        self.store.touch_server_collect(alias)
        self.store.set_server_status(alias, "online" if query_ok else "offline")
        runner.close()
        return coll

    # ================= 机器信息 =================
    def _collect_machine_info(self, runner) -> dict:
        if runner.mode == "local":
            return {
                "hostname": platform.node(),
                "os": "%s %s" % (platform.system(), platform.release()),
                "kernel": platform.version(),
                "arch": platform.machine(),
                "cpu_model": platform.processor() or platform.machine(),
                "cpu_cores": os.cpu_count(),
            }
        cmd = ("echo hostname=$(hostname); echo kernel=$(uname -r); echo arch=$(uname -m); "
               "echo cpu_cores=$(nproc); "
               "echo mem_total_kb=$(free | awk '/Mem:/{print $2}'); "
               "echo os=$(. /etc/os-release 2>/dev/null; echo $PRETTY_NAME); "
               "echo cpu_model=$(lscpu 2>/dev/null | grep -m1 'Model name' | cut -d: -f2-)")
        rc, out, err = runner.run(cmd, timeout=30)
        mi = {}
        for line in (out or "").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                mi[k.strip()] = v.strip()
        try:
            if mi.get("cpu_cores"):
                mi["cpu_cores"] = int(mi["cpu_cores"])
        except ValueError:
            pass
        try:
            if mi.get("mem_total_kb"):
                mi["mem_total_gb"] = round(int(mi["mem_total_kb"]) / 1048576.0, 1)
        except ValueError:
            pass
        return mi

    # ================= 展示 =================
    def render_text(self, coll: dict) -> str:
        """把一次采集渲染成可读文本（CLI show 与 Web 详情共用）。"""
        p = coll.get("payload") or coll
        mi = p.get("machine_info") or {}
        drv = p.get("driver") or {}
        lines = []
        lines.append("采集ID   : %s" % p.get("collection_id"))
        lines.append("主机     : %s [%s]  %s" % (p.get("alias"), p.get("mode"),
                                                 mi.get("os", "")))
        if mi:
            lines.append("机器信息 : %s x%s核  内存%sGB  %s" % (
                mi.get("cpu_model") or "?", mi.get("cpu_cores") or "?",
                mi.get("mem_total_gb", "-"), mi.get("kernel", "")))
        lines.append("采集时间 : %s    状态: %s" % (p.get("collected_at"), coll.get("status")))
        lines.append("驱动     : %s    CUDA: %s    NVML: %s" % (
            drv.get("driver_version") or "-", drv.get("cuda_version") or "-",
            drv.get("nvml_version") or "-"))
        gpus = p.get("gpus") or []
        lines.append("GPU 数量 : %d" % len(gpus))
        if gpus:
            headers = ["idx", "name", "mem_GB", "used_MiB", "util_%", "temp_C",
                       "pstate", "SM(max)MHz", "memclk(max)", "power_lim/max",
                       "PCIe gen x width", "cc"]
            rows = []
            for g in gpus:
                rows.append([
                    g.get("index"), g.get("name"), g.get("memory_total_gb"),
                    g.get("memory_used_mib"), g.get("utilization_gpu"),
                    g.get("temperature_gpu"), g.get("pstate"),
                    "%s(%s)" % (_f(g.get("clocks_sm")), _f(g.get("clocks_max_sm"))),
                    "%s(%s)" % (_f(g.get("clocks_mem")), _f(g.get("clocks_max_mem"))),
                    "%s/%s" % (_f(g.get("power_limit")), _f(g.get("power_max_limit"))),
                    "%s x %s (max %s x %s)" % (
                        g.get("pcie_gen_current"), g.get("pcie_width_current"),
                        g.get("pcie_gen_max"), g.get("pcie_width_max")),
                    g.get("compute_cap"),
                ])
            lines.append(_table(headers, rows))

        topo = p.get("topo") or {}
        if topo.get("available"):
            lines.append("GPU 拓扑 (%d 卡):" % topo.get("gpu_count", 0))
            items = []
            for k, v in sorted((topo.get("pair_links") or {}).items(),
                               key=lambda kv: tuple(int(x) for x in kv[0].split("-"))):
                raw = v.get("raw") or ""
                items.append("%s: %s(%s)" % (k, v.get("type"), raw)
                             if raw.upper() != (v.get("type") or "").upper()
                             else "%s: %s" % (k, v.get("type")))
            for i in range(0, len(items), 5):
                lines.append("  " + "  ".join(items[i:i + 5]))
        else:
            lines.append("GPU 拓扑: 不可用")

        nv = p.get("nvlink") or {}
        lines.append("NVLink   : %s" % ("有（检测到链路）" if nv.get("present")
                                        else "无 / 不支持"))

        pr = p.get("probe") or {}
        if pr:
            if pr.get("available"):
                backend = pr.get("backend") or pr.get("torch_source") or "?"
                extra = ("，torch %s" % pr.get("torch")) if pr.get("torch") else ""
                lines.append("GPU 探针 : 可用（%s%s）" % (backend, extra))
                pf = p.get("probe_fields") or probe_mod.probe_fields(pr)
                n = pf.get("gpu_count") or 0
                rows = []
                for i in range(n):
                    rows.append([i, pf.get("gpu%d_d2d_ce_gbps" % i),
                                 pf.get("gpu%d_d2d_sm_gbps" % i),
                                 pf.get("gpu%d_h2d_gbps" % i)])
                lines.append("  峰值带宽（GB/s，最大块口径）:")
                lines.append(_indent(_table(["gpu", "d2d_ce", "d2d_sm", "h2d"], rows), 4))
                for k in ("p2p_0to1_gbps", "p2p_peak_gbps", "p2p_peak_pair"):
                    if k in pf:
                        lines.append("  %s = %s" % (k, pf[k]))
                # 分尺寸矩阵（GPU0 示例；全量矩阵在详情 JSON / Web 每卡参数页）
                sizes = pr.get("sizes") or []
                if sizes and isinstance((pr.get("d2d_ce") or {}).get("0"), dict):
                    d2 = pr["d2d_ce"].get("0") or {}
                    dsm = (pr.get("d2d_sm") or {}).get("0") or {}
                    h2 = (pr.get("h2d") or {}).get("0") or {}
                    p01 = (pr.get("p2p") or {}).get("0-1") or {}
                    mrows = []
                    for s in sizes:
                        mrows.append([s, d2.get(s), dsm.get(s), h2.get(s),
                                      p01.get(s) if isinstance(p01, dict) else None])
                    lines.append("  分尺寸矩阵（GPU0，GB/s；全部卡对矩阵见详情）:")
                    lines.append(_indent(_table(["尺寸", "d2d_ce", "d2d_sm", "h2d", "p2p 0-1"],
                                                mrows), 4))
            else:
                lines.append("GPU 探针 : 不可用（%s）" % (pr.get("error") or "未启用"))
        plog = p.get("probe_log") or []
        if plog:
            lines.append("探针过程:")
            for ln in plog:
                lines.append("  " + ln)

        if p.get("errors"):
            lines.append("警告/错误:")
            for e in p["errors"]:
                lines.append("  - %s" % e)
        return "\n".join(lines)


def _f(v):
    if v is None:
        return "-"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _indent(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + ln for ln in text.splitlines())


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
