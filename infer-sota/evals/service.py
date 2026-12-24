# -*- coding: utf-8 -*-
"""评测服务层：端点配置（config/endpoints.json ↔ SQLite）+ 运行编排 + 报告/对比。

CLI 与 Web 共用；不直接发 HTTP，实际请求由 evals.runner / evals.client 完成。
"""
import json
import os
import re
import shutil
import time

from . import SUITE_LABELS, SUITE_NAMES, suites as suites_mod
from . import report as eval_report
from . import runner as eval_runner

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config", "endpoints.json")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-\.]{1,47}$")
_ENDPOINT_FIELDS = ("name", "display_name", "provider", "base_url", "api_key", "model",
                    "context_window", "max_tokens", "temperature", "price_in",
                    "price_out", "extra")


def mask_secret(s):
    s = str(s or "")
    if not s:
        return ""
    if len(s) <= 8:
        return s[:2] + "***"
    return s[:6] + "…" + s[-4:]


def _as_int(v, default=None):
    if v is None or v == "":
        return default
    try:
        return int(v)
    except Exception:
        return default


def _as_float(v, default=None):
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def normalize_endpoint(data: dict) -> dict:
    """校验并规整单个端点配置；非法时抛 ValueError。"""
    d = dict(data or {})
    name = str(d.get("name") or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError("端点名不合法（2~48 位字母/数字/_-./，字母数字开头）: %r" % name)
    base_url = str(d.get("base_url") or "").strip().rstrip("/")
    if not re.match(r"^https?://", base_url):
        raise ValueError("base_url 必须以 http:// 或 https:// 开头: %r" % base_url)
    model = str(d.get("model") or "").strip()
    if not model:
        raise ValueError("缺少 model（请求体里的 model 字段）")
    api_key = d.get("api_key")
    if not api_key and d.get("api_key_env"):
        api_key = os.environ.get(str(d["api_key_env"]).strip(), "")
    ep = {
        "name": name,
        "display_name": str(d.get("display_name") or name).strip(),
        "provider": str(d.get("provider") or "").strip(),
        "base_url": base_url,
        "api_key": str(api_key or "").strip(),
        "model": model,
        "context_window": _as_int(d.get("context_window")),
        "max_tokens": _as_int(d.get("max_tokens")),
        "temperature": _as_float(d.get("temperature"), 0.0),
        "price_in": _as_float(d.get("price_in")),
        "price_out": _as_float(d.get("price_out")),
        "extra": d.get("extra") if isinstance(d.get("extra"), dict) else {},
    }
    if ep["temperature"] is None:
        ep["temperature"] = 0.0
    return ep


def public_endpoint(ep: dict) -> dict:
    """给前端/CLI 列表展示用：脱敏 api_key。"""
    if ep is None:
        return None
    out = dict(ep)
    out["has_key"] = bool(ep.get("api_key"))
    out["api_key_masked"] = mask_secret(ep.get("api_key"))
    out.pop("api_key", None)
    return out


class EvalService:
    def __init__(self, store, config_path=None):
        self.store = store
        self.config_path = config_path or DEFAULT_CONFIG_PATH

    # ---------------- 端点配置 ----------------
    def sync_from_config(self, log=None) -> list:
        """从 config/endpoints.json 同步端点（按 name upsert；文件不存在则跳过）。"""
        path = self.config_path
        if not path or not os.path.isfile(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            if log:
                log("读取 %s 失败: %r" % (path, e))
            return []
        items = raw.get("endpoints") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        synced = []
        for it in items:
            try:
                ep = normalize_endpoint(it)
            except Exception as e:
                if log:
                    log("跳过非法端点 %r: %s" % ((it or {}).get("name"), e))
                continue
            self.store.upsert_eval_endpoint(ep)
            synced.append(ep["name"])
        return synced

    def list_endpoints(self) -> list:
        return self.store.list_eval_endpoints()

    def get_endpoint(self, name):
        return self.store.get_eval_endpoint(name)

    def save_endpoint(self, data: dict) -> dict:
        ep = normalize_endpoint(data)
        old = self.store.get_eval_endpoint(ep["name"])
        if ep["api_key"] == "" and old and old.get("api_key"):
            ep["api_key"] = old["api_key"]   # 更新时不回传 key 则保留原值
        self.store.upsert_eval_endpoint(ep)
        return ep

    def delete_endpoint(self, name) -> bool:
        return self.store.delete_eval_endpoint(name)

    def test_endpoint(self, name, timeout=30) -> dict:
        """连通性测试。

        先 GET /v1/models（不消耗 token）；有的网关不开放 /models（返回 404/500/非 JSON），
        这时退回一次极短的 chat 探测（与评测实际走的 /v1/chat/completions 一致），
        所以“能评测但 /models 不通”的端点不会被误判为不可用。
        """
        ep = self.store.get_eval_endpoint(name)
        if ep is None:
            raise ValueError("端点不存在: %s" % name)
        c = eval_runner.client_from_endpoint(ep, timeout=timeout)
        t0 = time.perf_counter()
        models_err = None
        try:
            models = c.list_models()
            return {"ok": True, "method": "models", "status_code": 200,
                    "models": list(models or []), "reply": "", "error": None,
                    "latency_s": round(time.perf_counter() - t0, 3)}
        except Exception as e:
            models_err = str(e)
        try:
            r = c.ping()
        except Exception as e:
            return {"ok": False, "method": "chat", "status_code": None, "models": [],
                    "reply": "", "models_error": models_err,
                    "error": "/v1/models 失败（%s）；chat 探测异常: %r" % (models_err, e),
                    "latency_s": round(time.perf_counter() - t0, 3)}
        latency_s = round(time.perf_counter() - t0, 3)
        if r.ok:
            reply = " ".join((r.content or "").split())[:40]
            return {"ok": True, "method": "chat", "status_code": r.status_code,
                    "models": [], "reply": reply, "models_error": models_err,
                    "error": None, "latency_s": latency_s}
        return {"ok": False, "method": "chat", "status_code": r.status_code, "models": [],
                "reply": "", "models_error": models_err,
                "error": "%s（/v1/models 失败: %s）" % (r.error or "chat 探测失败", models_err),
                "latency_s": latency_s}

    # ---------------- 运行 ----------------
    def dry_run(self, endpoint, suites=None, limit=None, repeat=1, seed=0, options=None) -> dict:
        return eval_runner.run_eval(self.store, endpoint, suites=suites, limit=limit,
                                    repeat=repeat, seed=seed, options=options,
                                    log=lambda *a: None, dry=True)

    def run(self, endpoint, suites=None, limit=None, repeat=1, seed=0, conc=4,
            log=print, options=None, client=None, timeout=600, dry=False,
            cancel=None, on_start=None, resume_id=None) -> dict:
        return eval_runner.run_eval(self.store, endpoint, suites=suites, limit=limit,
                                    repeat=repeat, seed=seed, conc=conc, log=log,
                                    options=options, client=client, timeout=timeout,
                                    dry=dry, cancel=cancel, on_start=on_start,
                                    resume_id=resume_id)

    def repair_cases(self, run_id=None, log=None) -> dict:
        """按原始轨迹 data/evals/<run>/<suite>.jsonl 补建缺失的逐用例落库记录。

        典型场景：运行记录在评测进行中被删除 / 数据库被重置，导致摘要里有通过率与 tokens
        但 eval_cases 为空（详情里看不到用例）。只补缺失的 (run_id, case_key)，已有用例不覆盖。
        run_id 为空时扫描全部 run。
        """
        out = {"runs": 0, "inserted": 0, "skipped": 0}
        if run_id:
            runs = [self.store.get_eval_run(run_id)]
        else:
            runs = self.store.list_eval_runs(limit=100000)
        base = os.path.join(os.path.dirname(os.path.abspath(self.store.db_path)), "evals")
        for run in runs:
            if not run:
                continue
            rid = run["id"]
            raw_dir = os.path.join(base, rid)
            if not os.path.isdir(raw_dir):
                continue
            existing = {c["case_key"] for c in self.store.get_eval_cases(rid)}
            rows = []
            for fn in sorted(os.listdir(raw_dir)):
                if not fn.endswith(".jsonl"):
                    continue
                path = os.path.join(raw_dir, fn)
                try:
                    f = open(path, "r", encoding="utf-8")
                except OSError:
                    continue
                with f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            out["skipped"] += 1
                            continue
                        key = rec.get("case_key")
                        if not key or key in existing or rec.get("run_id") not in (None, rid):
                            out["skipped"] += 1
                            continue
                        row = eval_runner.case_row_from_raw(rec, path)
                        row["run_id"] = rid
                        rows.append(row)
                        existing.add(key)
            if not rows:
                continue
            self.store.save_eval_cases(rows)
            out["runs"] += 1
            out["inserted"] += len(rows)
            if log:
                log("补齐 %s 逐用例记录 %d 条（来源 data/evals/%s/*.jsonl）" % (rid, len(rows), rid))
        return out

    def list_runs(self, endpoint=None, limit=30) -> list:
        return self.store.list_eval_runs(endpoint=endpoint, limit=limit)

    def get_run(self, run_id, with_cases=False):
        return self.store.get_eval_run(run_id, with_cases=with_cases)

    def render_run(self, run_id, failures_only=False, max_failures=30) -> str:
        run = self.store.get_eval_run(run_id, with_cases=bool(failures_only))
        if run is None:
            raise ValueError("评测运行不存在: %s" % run_id)
        return eval_report.render_run(run, failures_only=failures_only,
                                      max_failures=max_failures)

    def delete_run(self, run_id) -> bool:
        ok = self.store.delete_eval_run(run_id)
        raw_dir = os.path.join(os.path.dirname(os.path.abspath(self.store.db_path)),
                               "evals", run_id)
        if ok:
            shutil.rmtree(raw_dir, ignore_errors=True)
        return ok

    def compare(self, run_a, run_b) -> dict:
        return eval_report.compare_runs(self.store, run_a, run_b)

    def render_compare(self, run_a, run_b) -> str:
        return eval_report.render_compare(self.compare(run_a, run_b))

    def raw_path(self, run_id, suite):
        return os.path.join(os.path.dirname(os.path.abspath(self.store.db_path)),
                            "evals", run_id, suite + ".jsonl")

    # ---------------- 横向对比看板 ----------------
    def board(self, endpoints=None, suites=None) -> dict:
        """汇总各端点 × 各套件的最新完整结果（满血 vs 量化 vs 第三方 API 横向看板）。"""
        from . import leaderboard
        return leaderboard.build_board(self.store, endpoints=endpoints, suites=suites)

    def render_board(self, endpoints=None, suites=None) -> str:
        from . import leaderboard
        return leaderboard.render_board(self.board(endpoints=endpoints, suites=suites))


def suite_catalog() -> list:
    """套件元信息（供 CLI/Web 展示）：短名、说明、所属层、默认全量题量。"""
    from . import SUITE_DESCS, SUITE_SHORT, SUITE_TAGS, SUITE_TIER
    out = []
    for name in SUITE_NAMES:
        d = {"name": name, "label": SUITE_LABELS.get(name, name),
             "short": SUITE_SHORT.get(name, SUITE_LABELS.get(name, name)),
             "desc": SUITE_DESCS.get(name, ""),
             "tier": SUITE_TIER.get(name, ""),
             "tag": SUITE_TAGS.get(name, "")}
        try:
            mod = suites_mod.MODULES[name]
            dc = getattr(mod, "default_cases", None)
            if callable(dc):
                # 固定题量套件：直接问模块要默认题量，不触发数据加载
                d["default_cases"] = int(dc(seed=0))
            else:
                d["default_cases"] = len(suites_mod.build_cases(name, seed=0))
        except Exception:
            d["default_cases"] = None
        out.append(d)
    return out


def tier_catalog() -> list:
    """评测分层（供 Web 层选择器 / CLI 帮助展示）：tier / spec / label / desc / suites。"""
    from . import TIER_META
    out = []
    for t in TIER_META:
        out.append({"tier": t["tier"], "spec": t["spec"], "label": t["label"],
                    "desc": t["desc"], "suites": list(t.get("suites") or [])})
    return out


__all__ = ["EvalService", "normalize_endpoint", "public_endpoint", "mask_secret",
           "suite_catalog", "tier_catalog", "suites_mod", "DEFAULT_CONFIG_PATH"]
