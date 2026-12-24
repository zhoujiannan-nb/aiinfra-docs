# -*- coding: utf-8 -*-
"""SQLite 存储：servers / collections / gpu_records / bench_runs / bench_cases。"""
import json
import os
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS servers (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    alias         TEXT UNIQUE NOT NULL,
    mode          TEXT NOT NULL DEFAULT 'ssh',   -- ssh | local
    host          TEXT DEFAULT '',
    port          INTEGER DEFAULT 22,
    username      TEXT DEFAULT '',
    identity_file TEXT DEFAULT '',
    status        TEXT DEFAULT 'unknown',        -- online | offline | unknown
    machine_info  TEXT DEFAULT '{}',
    registered_at TEXT DEFAULT '',
    last_collect_at TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS collections (
    id             TEXT PRIMARY KEY,             -- 以采集时间生成的唯一ID C+yyyymmddHHMMSSmmm
    alias          TEXT NOT NULL,
    collected_at   TEXT NOT NULL,
    status         TEXT DEFAULT 'ok',            -- ok | partial | error
    probe_included INTEGER DEFAULT 0,
    gpu_count      INTEGER,
    driver_version TEXT,
    cuda_version   TEXT,
    summary        TEXT DEFAULT '{}',
    payload        TEXT NOT NULL,                -- 本次采集完整 JSON
    FOREIGN KEY (alias) REFERENCES servers(alias) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_collections_alias
    ON collections(alias, collected_at DESC);

CREATE TABLE IF NOT EXISTS gpu_records (
    collection_id     TEXT NOT NULL,
    gpu_index         INTEGER,
    name              TEXT, uuid TEXT, serial TEXT, driver_version TEXT,
    memory_total_mib  INTEGER, memory_total_gb REAL, memory_used_mib INTEGER,
    utilization_gpu   REAL, temperature_gpu REAL, pstate TEXT,
    clocks_sm REAL, clocks_mem REAL, clocks_max_sm REAL, clocks_max_mem REAL,
    power_limit REAL, power_max_limit REAL,
    pcie_gen_current INTEGER, pcie_gen_max INTEGER,
    pcie_width_current INTEGER, pcie_width_max INTEGER,
    compute_cap TEXT,
    PRIMARY KEY (collection_id, gpu_index),
    FOREIGN KEY (collection_id) REFERENCES collections(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS bench_runs (
    id           TEXT PRIMARY KEY,             -- B+yyyymmddHHMMSSmmm
    alias        TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    status       TEXT DEFAULT 'running',       -- running | ok | partial | error | dry
    engine       TEXT DEFAULT '{}',            -- vLLM 引擎档案（argv/白名单参数/版本/补丁/端口）
    server_info  TEXT DEFAULT '{}',
    matrix       TEXT DEFAULT '{}',
    summary      TEXT DEFAULT '[]',            -- 各场景关键指标列表
    error        TEXT,
    started_at   TEXT DEFAULT '',
    finished_at  TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_bench_runs_alias ON bench_runs(alias, collected_at DESC);

CREATE TABLE IF NOT EXISTS bench_cases (
    run_id       TEXT NOT NULL,
    case_key     TEXT NOT NULL,                -- 如 p131072_u2048_c32（共享前缀_新增前缀_并发）
    scenario     TEXT NOT NULL,                -- 场景定义 JSON
    metrics      TEXT DEFAULT '{}',            -- 客户端汇总指标 JSON
    gpu_samples  TEXT DEFAULT '[]',            -- GPU 采样（默认 2s 间隔，降采样后）
    metrics_snap TEXT DEFAULT '{}',            -- /metrics 差分等
    status       TEXT DEFAULT 'ok',
    duration_s   REAL,
    started_at   TEXT DEFAULT '',
    raw_file     TEXT DEFAULT '',              -- 每请求轨迹 JSONL 路径
    PRIMARY KEY (run_id, case_key),
    FOREIGN KEY (run_id) REFERENCES bench_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sim_runs (
    id           TEXT PRIMARY KEY,             -- S+yyyymmddHHMMSSmmm
    alias        TEXT NOT NULL,                -- 目标机别名（或 hw:custom）
    collected_at TEXT NOT NULL,
    status       TEXT DEFAULT 'ok',            -- ok | error
    model        TEXT DEFAULT '{}',            -- 模型档案（config 解析 + 来源）
    hardware     TEXT DEFAULT '{}',            -- 硬件档案（采集器数据 + 来源）
    engine       TEXT DEFAULT '{}',            -- vLLM 版本档案（matched/默认值/覆盖）
    workload     TEXT DEFAULT '{}',            -- 场景矩阵（prefix/unique/out/并发）
    factors      TEXT DEFAULT '{}',            -- 校准因子（含来源与迁移说明）
    summary      TEXT DEFAULT '[]',            -- 各场景模拟指标列表
    error        TEXT,
    started_at   TEXT DEFAULT '',
    finished_at  TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_sim_runs_alias ON sim_runs(alias, collected_at DESC);

CREATE TABLE IF NOT EXISTS sim_calibrations (
    id            TEXT PRIMARY KEY,            -- SC+yyyymmddHHMMSSmmm
    target_key    TEXT UNIQUE NOT NULL,        -- hw签名|模型签名|版本簇
    alias         TEXT DEFAULT '',
    model_name    TEXT DEFAULT '',
    factors       TEXT DEFAULT '{}',           -- 拟合因子 JSON
    fit_error     REAL,                        -- 拟合平均相对误差 %
    n_scenes      INTEGER DEFAULT 0,
    source_runs   TEXT DEFAULT '[]',           -- 校准来源 run 列表
    calibrated_at TEXT DEFAULT ''
);

-- ---------------- 模型 API 评测（evals） ----------------
CREATE TABLE IF NOT EXISTS eval_endpoints (
    name           TEXT PRIMARY KEY,           -- 端点名（如 uaibasic-dsv41-262k）
    display_name   TEXT DEFAULT '',
    provider       TEXT DEFAULT 'vllm',        -- vllm | openai-compatible | ...
    base_url       TEXT NOT NULL,              -- OpenAI 兼容根地址（可带 /v1）
    api_key        TEXT DEFAULT '',
    model          TEXT NOT NULL,
    context_window INTEGER DEFAULT 0,
    max_tokens     INTEGER DEFAULT 0,          -- 模型输出上限（仅记录；单请求上限由套件决定）
    temperature    REAL DEFAULT 0.0,
    price_in       REAL,                       -- 元 / 百万输入 token（可选，用于估算成本）
    price_out      REAL,                       -- 元 / 百万输出 token（可选）
    extra          TEXT DEFAULT '{}',
    created_at     TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id           TEXT PRIMARY KEY,             -- E+yyyymmddHHMMSSmmm
    endpoint     TEXT NOT NULL,                -- 端点名
    model        TEXT DEFAULT '',
    collected_at TEXT NOT NULL,
    status       TEXT DEFAULT 'running',       -- running | ok | error | dry
    suites       TEXT DEFAULT '[]',            -- 本次评测套件列表
    config       TEXT DEFAULT '{}',            -- seed/limit/repeat/options/校准等
    summary      TEXT DEFAULT '{}',            -- 各套件通过率/用量/成本汇总
    error        TEXT,
    started_at   TEXT DEFAULT '',
    finished_at  TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_endpoint ON eval_runs(endpoint, collected_at DESC);

CREATE TABLE IF NOT EXISTS eval_cases (
    run_id       TEXT NOT NULL,
    case_key     TEXT NOT NULL,                -- 套件:用例[#rN]（重复采样带 #rN）
    suite        TEXT NOT NULL,
    kind         TEXT DEFAULT '',
    status       TEXT DEFAULT 'ok',            -- ok | error | unsupported
    payload      TEXT DEFAULT '{}',            -- 用例元信息（check/约束/needle 等，不含大 prompt）
    response     TEXT DEFAULT '{}',            -- content/reasoning/tool_calls/usage/latency/finish_reason
    score        TEXT DEFAULT '{}',            -- pass/score/checks/detail
    raw_file     TEXT DEFAULT '',
    duration_s   REAL,
    PRIMARY KEY (run_id, case_key),
    FOREIGN KEY (run_id) REFERENCES eval_runs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_eval_cases_suite ON eval_cases(run_id, suite);
"""

GPU_COLUMNS = ["collection_id", "gpu_index", "name", "uuid", "serial", "driver_version",
               "memory_total_mib", "memory_total_gb", "memory_used_mib",
               "utilization_gpu", "temperature_gpu", "pstate",
               "clocks_sm", "clocks_mem", "clocks_max_sm", "clocks_max_mem",
               "power_limit", "power_max_limit",
               "pcie_gen_current", "pcie_gen_max",
               "pcie_width_current", "pcie_width_max", "compute_cap"]


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Store:
    """线程安全的 SQLite 封装（Flask 多线程下用锁保护写操作）。"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        d = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(d, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=30000")   # 多个评测进程并行写库时等待锁而不是直接报错
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self):
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ---------------- servers ----------------
    def upsert_server(self, alias, mode="ssh", host="", port=22, username="",
                      identity_file="", status="unknown", machine_info=None):
        with self._lock:
            self._conn.execute(
                """INSERT INTO servers(alias, mode, host, port, username, identity_file,
                                       status, machine_info, registered_at)
                   VALUES(?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(alias) DO UPDATE SET
                       mode=excluded.mode, host=excluded.host, port=excluded.port,
                       username=excluded.username, identity_file=excluded.identity_file,
                       status=excluded.status, machine_info=excluded.machine_info""",
                (alias, mode, host or "", int(port or 22), username or "",
                 identity_file or "", status or "unknown",
                 json.dumps(machine_info or {}, ensure_ascii=False), now_str()))
            self._conn.commit()

    def get_server(self, alias):
        with self._lock:
            row = self._conn.execute("SELECT * FROM servers WHERE alias=?", (alias,)).fetchone()
        return self._server_row(row) if row else None

    def list_servers(self):
        with self._lock:
            rows = self._conn.execute("SELECT * FROM servers ORDER BY id").fetchall()
        return [self._server_row(r) for r in rows]

    @staticmethod
    def _server_row(row) -> dict:
        d = dict(row)
        try:
            d["machine_info"] = json.loads(d.get("machine_info") or "{}")
        except ValueError:
            d["machine_info"] = {}
        return d

    def set_server_status(self, alias, status):
        with self._lock:
            self._conn.execute("UPDATE servers SET status=? WHERE alias=?", (status, alias))
            self._conn.commit()

    def touch_server_collect(self, alias, machine_info=None):
        with self._lock:
            if machine_info is not None:
                self._conn.execute(
                    "UPDATE servers SET last_collect_at=?, machine_info=? WHERE alias=?",
                    (now_str(), json.dumps(machine_info, ensure_ascii=False), alias))
            else:
                self._conn.execute("UPDATE servers SET last_collect_at=? WHERE alias=?",
                                   (now_str(), alias))
            self._conn.commit()

    def delete_server(self, alias) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM servers WHERE alias=?", (alias,))
            self._conn.commit()
        return cur.rowcount > 0

    # ---------------- collections ----------------
    def has_collection(self, cid) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM collections WHERE id=?", (cid,)).fetchone()
        return row is not None

    def save_collection(self, coll: dict):
        payload = coll["payload"]
        with self._lock:
            for attempt in range(8):
                try:
                    self._conn.execute(
                        """INSERT INTO collections(id, alias, collected_at, status, probe_included,
                                                   gpu_count, driver_version, cuda_version, summary, payload)
                           VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (coll["id"], coll["alias"], coll["collected_at"], coll.get("status") or "ok",
                         int(bool(coll.get("probe_included"))), coll.get("gpu_count"),
                         coll.get("driver_version"), coll.get("cuda_version"),
                         json.dumps(coll.get("summary") or {}, ensure_ascii=False),
                         json.dumps(payload, ensure_ascii=False)))
                    break
                except sqlite3.IntegrityError:
                    # 跨进程并发采集时 ID 撞车（两个进程同一毫秒生成同 ID）：
                    # 换新 ID 重试（撞车自动顺延，保留全部数据不丢失）
                    import uuid as _uuid
                    coll["id"] = "%s-%s" % (coll["id"], _uuid.uuid4().hex[:4])
                    payload["collection_id"] = coll["id"]
                    if attempt == 7:
                        raise
            recs = []
            for g in payload.get("gpus") or []:
                recs.append(tuple([coll["id"]] + [g.get(c) for c in GPU_COLUMNS[1:]]))
            if recs:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO gpu_records({}) VALUES({})".format(
                        ",".join(GPU_COLUMNS), ",".join("?" * len(GPU_COLUMNS))), recs)
            self._conn.commit()

    def list_collections(self, alias=None, limit=50) -> list:
        q = ("SELECT id, alias, collected_at, status, probe_included, gpu_count,"
             " driver_version, cuda_version, summary FROM collections")
        args = []
        if alias:
            q += " WHERE alias=?"
            args.append(alias)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["summary"] = json.loads(d.get("summary") or "{}")
            except ValueError:
                d["summary"] = {}
            d["probe_included"] = bool(d.get("probe_included"))
            out.append(d)
        return out

    def latest_collection_payload(self, alias):
        """某主机最近一次采集的完整 payload JSON（模拟硬件输入用）。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM collections WHERE alias=? ORDER BY id DESC LIMIT 1",
                (alias,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["payload"] or "{}")
        except ValueError:
            return None

    def get_collection(self, cid):
        with self._lock:
            row = self._conn.execute("SELECT * FROM collections WHERE id=?", (cid,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        try:
            d["payload"] = json.loads(d.get("payload") or "{}")
        except ValueError:
            d["payload"] = {}
        try:
            d["summary"] = json.loads(d.get("summary") or "{}")
        except ValueError:
            d["summary"] = {}
        d["probe_included"] = bool(d.get("probe_included"))
        return d

    def delete_collection(self, cid) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM collections WHERE id=?", (cid,))
            self._conn.commit()
        return cur.rowcount > 0

    # ---------------- bench ----------------
    @staticmethod
    def _bench_run_row(row) -> dict:
        d = dict(row)
        for col, default in (("engine", "{}"), ("server_info", "{}"),
                             ("matrix", "{}"), ("summary", "[]")):
            try:
                d[col] = json.loads(d.get(col) or default)
            except ValueError:
                d[col] = json.loads(default)
        return d

    def has_bench_run(self, rid) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM bench_runs WHERE id=?", (rid,)).fetchone()
        return row is not None

    def save_bench_run(self, run_row: dict):
        with self._lock:
            self._conn.execute(
                """INSERT INTO bench_runs(id, alias, collected_at, status, engine,
                                          server_info, matrix, summary, error,
                                          started_at, finished_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                       status=excluded.status, engine=excluded.engine,
                       matrix=excluded.matrix, summary=excluded.summary,
                       error=excluded.error, started_at=excluded.started_at,
                       finished_at=excluded.finished_at""",
                (run_row["id"], run_row["alias"], run_row["collected_at"],
                 run_row.get("status") or "running",
                 json.dumps(run_row.get("engine") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("server_info") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("matrix") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("summary") or [], ensure_ascii=False),
                 run_row.get("error"),
                 run_row.get("started_at") or "", run_row.get("finished_at") or ""))
            self._conn.commit()

    def list_bench_runs(self, alias=None, limit=20) -> list:
        q = ("SELECT b.id, b.alias, b.collected_at, b.status, b.engine, b.summary, b.error,"
              " b.started_at, b.finished_at,"
              " (SELECT c.gpu_count FROM collections c WHERE c.alias = b.alias"
              "  AND c.gpu_count IS NOT NULL ORDER BY c.collected_at DESC LIMIT 1) AS gpu_count"
              " FROM bench_runs b")
        args = []
        if alias:
            q += " WHERE b.alias=?"
            args.append(alias)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._bench_run_row(r) for r in rows]

    def get_bench_run(self, rid, with_cases=False):
        with self._lock:
            row = self._conn.execute("SELECT * FROM bench_runs WHERE id=?", (rid,)).fetchone()
            if row is None:
                return None
            d = self._bench_run_row(row)
            if with_cases:
                crows = self._conn.execute(
                    "SELECT * FROM bench_cases WHERE run_id=? ORDER BY case_key",
                    (rid,)).fetchall()
                cases = []
                for cr in crows:
                    c = dict(cr)
                    for col, default in (("scenario", "{}"), ("metrics", "{}"),
                                         ("gpu_samples", "[]"), ("metrics_snap", "{}")):
                        try:
                            c[col] = json.loads(c.get(col) or default)
                        except ValueError:
                            c[col] = json.loads(default)
                    cases.append(c)
                d["cases"] = cases
        return d

    def delete_bench_run(self, rid) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM bench_runs WHERE id=?", (rid,))
            self._conn.commit()
        return cur.rowcount > 0

    def save_bench_case(self, case_row: dict):
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO bench_cases(run_id, case_key, scenario,
                       metrics, gpu_samples, metrics_snap, status, duration_s,
                       started_at, raw_file)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (case_row["run_id"], case_row["case_key"],
                 json.dumps(case_row.get("scenario") or {}, ensure_ascii=False),
                 json.dumps(case_row.get("metrics") or {}, ensure_ascii=False),
                 json.dumps(case_row.get("gpu_samples") or [], ensure_ascii=False),
                 json.dumps(case_row.get("metrics_snap") or {}, ensure_ascii=False),
                 case_row.get("status") or "ok", case_row.get("duration_s"),
                 case_row.get("started_at") or "", case_row.get("raw_file") or ""))
            self._conn.commit()

    # ---------------- 模拟测试（simulator）----------------
    def save_sim_run(self, run_row: dict):
        with self._lock:
            self._conn.execute(
                """INSERT INTO sim_runs(id, alias, collected_at, status, model,
                                        hardware, engine, workload, factors, summary,
                                        error, started_at, finished_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                       status=excluded.status, model=excluded.model,
                       hardware=excluded.hardware, engine=excluded.engine,
                       workload=excluded.workload, factors=excluded.factors,
                       summary=excluded.summary, error=excluded.error,
                       started_at=excluded.started_at, finished_at=excluded.finished_at""",
                (run_row["id"], run_row["alias"], run_row["collected_at"],
                 run_row.get("status") or "ok",
                 json.dumps(run_row.get("model") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("hardware") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("engine") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("workload") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("factors") or {}, ensure_ascii=False),
                 json.dumps(run_row.get("summary") or [], ensure_ascii=False),
                 run_row.get("error"),
                 run_row.get("started_at") or "", run_row.get("finished_at") or ""))
            self._conn.commit()

    def list_sim_runs(self, alias=None, limit=20) -> list:
        q = ("SELECT id, alias, collected_at, status, model, hardware, engine,"
             " workload, factors, summary, error, started_at, finished_at FROM sim_runs")
        args = []
        if alias:
            q += " WHERE alias=?"
            args.append(alias)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._sim_run_row(r) for r in rows]

    def get_sim_run(self, rid):
        with self._lock:
            row = self._conn.execute("SELECT * FROM sim_runs WHERE id=?", (rid,)).fetchone()
        return self._sim_run_row(row) if row is not None else None

    def delete_sim_run(self, rid) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sim_runs WHERE id=?", (rid,))
            self._conn.commit()
        return cur.rowcount > 0

    def _sim_run_row(self, r) -> dict:
        d = dict(r)
        for col in ("model", "hardware", "engine", "workload", "factors", "summary"):
            default = "[]" if col == "summary" else "{}"
            try:
                d[col] = json.loads(d.get(col) or default)
            except ValueError:
                d[col] = json.loads(default)
        return d

    def save_sim_calibration(self, row: dict):
        with self._lock:
            self._conn.execute(
                """INSERT INTO sim_calibrations(id, target_key, alias, model_name,
                                                factors, fit_error, n_scenes,
                                                source_runs, calibrated_at)
                   VALUES(?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(target_key) DO UPDATE SET
                       alias=excluded.alias, model_name=excluded.model_name,
                       factors=excluded.factors, fit_error=excluded.fit_error,
                       n_scenes=excluded.n_scenes, source_runs=excluded.source_runs,
                       calibrated_at=excluded.calibrated_at""",
                (row["id"], row["target_key"], row.get("alias") or "",
                 row.get("model_name") or "",
                 json.dumps(row.get("factors") or {}, ensure_ascii=False),
                 row.get("fit_error"), int(row.get("n_scenes") or 0),
                 json.dumps(row.get("source_runs") or [], ensure_ascii=False),
                 row.get("calibrated_at") or ""))
            self._conn.commit()

    def get_sim_calibration(self, key):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sim_calibrations WHERE target_key=?", (key,)).fetchone()
        return dict(row) if row is not None else None

    def list_sim_calibrations(self, limit=50) -> list:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sim_calibrations ORDER BY calibrated_at DESC LIMIT ?",
                (int(limit),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["factors"] = json.loads(d.get("factors") or "{}")
                d["source_runs"] = json.loads(d.get("source_runs") or "[]")
            except ValueError:
                pass
            out.append(d)
        return out

    # ---------------- 模型 API 评测（evals） ----------------
    def upsert_eval_endpoint(self, ep: dict):
        with self._lock:
            row = self._conn.execute(
                "SELECT created_at FROM eval_endpoints WHERE name=?", (ep["name"],)).fetchone()
            created = row["created_at"] if row is not None and row["created_at"] else now_str()
            self._conn.execute(
                """INSERT INTO eval_endpoints(name, display_name, provider, base_url, api_key,
                       model, context_window, max_tokens, temperature, price_in, price_out,
                       extra, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(name) DO UPDATE SET
                       display_name=excluded.display_name, provider=excluded.provider,
                       base_url=excluded.base_url, api_key=excluded.api_key,
                       model=excluded.model, context_window=excluded.context_window,
                       max_tokens=excluded.max_tokens, temperature=excluded.temperature,
                       price_in=excluded.price_in, price_out=excluded.price_out,
                       extra=excluded.extra""",
                (ep["name"], ep.get("display_name") or "", ep.get("provider") or "vllm",
                 str(ep["base_url"]).strip().rstrip("/"), ep.get("api_key") or "",
                 ep["model"], int(ep.get("context_window") or 0),
                 int(ep.get("max_tokens") or 0),
                 float(ep.get("temperature") if ep.get("temperature") is not None else 0.0),
                 ep.get("price_in"), ep.get("price_out"),
                 json.dumps(ep.get("extra") or {}, ensure_ascii=False), created))
            self._conn.commit()

    def get_eval_endpoint(self, name):
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM eval_endpoints WHERE name=?", (name,)).fetchone()
        return self._eval_endpoint_row(row) if row is not None else None

    def list_eval_endpoints(self):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_endpoints ORDER BY name").fetchall()
        return [self._eval_endpoint_row(r) for r in rows]

    def delete_eval_endpoint(self, name) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM eval_endpoints WHERE name=?", (name,))
            self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _eval_endpoint_row(r) -> dict:
        d = dict(r)
        try:
            d["extra"] = json.loads(d.get("extra") or "{}")
        except ValueError:
            d["extra"] = {}
        return d

    def has_eval_run(self, rid) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM eval_runs WHERE id=?", (rid,)).fetchone()
        return row is not None

    def save_eval_run(self, run_row: dict):
        with self._lock:
            try:
                self._conn.execute(
                    """INSERT INTO eval_runs(id, endpoint, model, collected_at, status, suites,
                           config, summary, error, started_at, finished_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET
                           endpoint=excluded.endpoint, model=excluded.model,
                           status=excluded.status, suites=excluded.suites,
                           config=excluded.config, summary=excluded.summary,
                           error=excluded.error, started_at=excluded.started_at,
                           finished_at=excluded.finished_at""",
                    (run_row["id"], run_row.get("endpoint") or "", run_row.get("model") or "",
                     run_row.get("collected_at") or now_str(),
                     run_row.get("status") or "running",
                     json.dumps(run_row.get("suites") or [], ensure_ascii=False),
                     json.dumps(run_row.get("config") or {}, ensure_ascii=False),
                     json.dumps(run_row.get("summary") or {}, ensure_ascii=False),
                     run_row.get("error"),
                     run_row.get("started_at") or "", run_row.get("finished_at") or ""))
                self._conn.commit()
            except Exception:
                # 写失败（如外键/约束冲突）必须回滚，否则脏事务会挂在共享连接上，挡住后续所有写入
                self._conn.rollback()
                raise

    @staticmethod
    def _eval_run_row(r) -> dict:
        d = dict(r)
        for col, default in (("suites", "[]"), ("config", "{}"), ("summary", "{}")):
            try:
                d[col] = json.loads(d.get(col) or default)
            except ValueError:
                d[col] = json.loads(default)
        return d

    def list_eval_runs(self, endpoint=None, limit=20) -> list:
        q = "SELECT * FROM eval_runs"
        args = []
        if endpoint:
            q += " WHERE endpoint=?"
            args.append(endpoint)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._eval_run_row(r) for r in rows]

    def get_eval_run(self, rid, with_cases=False):
        with self._lock:
            row = self._conn.execute("SELECT * FROM eval_runs WHERE id=?", (rid,)).fetchone()
            if row is None:
                return None
            d = self._eval_run_row(row)
            if with_cases:
                crows = self._conn.execute(
                    "SELECT * FROM eval_cases WHERE run_id=? ORDER BY suite, case_key",
                    (rid,)).fetchall()
                d["cases"] = [self._eval_case_row(cr) for cr in crows]
        return d

    def delete_eval_run(self, rid) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM eval_runs WHERE id=?", (rid,))
            self._conn.commit()
        return cur.rowcount > 0

    @staticmethod
    def _eval_case_row(r) -> dict:
        d = dict(r)
        for col in ("payload", "response", "score"):
            try:
                d[col] = json.loads(d.get(col) or "{}")
            except ValueError:
                d[col] = {}
        return d

    def save_eval_case(self, case_row: dict):
        self.save_eval_cases([case_row])

    def save_eval_cases(self, case_rows):
        """批量写入逐用例记录（单事务、失败回滚），供运行落库与按轨迹补建共用。"""
        rows = list(case_rows or [])
        if not rows:
            return
        with self._lock:
            try:
                self._conn.executemany(
                    """INSERT OR REPLACE INTO eval_cases(run_id, case_key, suite, kind, status,
                           payload, response, score, raw_file, duration_s)
                       VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    [(r["run_id"], r["case_key"], r.get("suite") or "",
                      r.get("kind") or "", r.get("status") or "ok",
                      json.dumps(r.get("payload") or {}, ensure_ascii=False),
                      json.dumps(r.get("response") or {}, ensure_ascii=False),
                      json.dumps(r.get("score") or {}, ensure_ascii=False),
                      r.get("raw_file") or "", r.get("duration_s")) for r in rows])
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def get_eval_cases(self, rid, suite=None) -> list:
        q = "SELECT * FROM eval_cases WHERE run_id=?"
        args = [rid]
        if suite:
            q += " AND suite=?"
            args.append(suite)
        q += " ORDER BY suite, case_key"
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._eval_case_row(r) for r in rows]

    # ---------------- stats ----------------
    def stats(self) -> dict:
        with self._lock:
            n_servers = self._conn.execute("SELECT COUNT(*) FROM servers").fetchone()[0]
            n_coll = self._conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0]
            n_bench = self._conn.execute("SELECT COUNT(*) FROM bench_runs").fetchone()[0]
            n_eval = self._conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0]
            last = self._conn.execute(
                "SELECT alias, collected_at, gpu_count FROM collections ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if last:
            return {"servers": n_servers, "collections": n_coll, "bench_runs": n_bench,
                    "eval_runs": n_eval,
                    "gpus_last": last["gpu_count"] or 0,
                    "last_alias": last["alias"], "last_time": last["collected_at"]}
        return {"servers": n_servers, "collections": n_coll, "bench_runs": n_bench,
                "eval_runs": n_eval,
                "gpus_last": 0, "last_alias": "-", "last_time": "-"}
