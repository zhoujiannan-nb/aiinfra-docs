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
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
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
            self._conn.execute(
                """INSERT INTO collections(id, alias, collected_at, status, probe_included,
                                           gpu_count, driver_version, cuda_version, summary, payload)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (coll["id"], coll["alias"], coll["collected_at"], coll.get("status") or "ok",
                 int(bool(coll.get("probe_included"))), coll.get("gpu_count"),
                 coll.get("driver_version"), coll.get("cuda_version"),
                 json.dumps(coll.get("summary") or {}, ensure_ascii=False),
                 json.dumps(payload, ensure_ascii=False)))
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
        q = ("SELECT id, alias, collected_at, status, engine, summary, error,"
             " started_at, finished_at FROM bench_runs")
        args = []
        if alias:
            q += " WHERE alias=?"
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

    # ---------------- stats ----------------
    def stats(self) -> dict:
        with self._lock:
            n_servers = self._conn.execute("SELECT COUNT(*) FROM servers").fetchone()[0]
            n_coll = self._conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0]
            n_bench = self._conn.execute("SELECT COUNT(*) FROM bench_runs").fetchone()[0]
            last = self._conn.execute(
                "SELECT alias, collected_at, gpu_count FROM collections ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if last:
            return {"servers": n_servers, "collections": n_coll, "bench_runs": n_bench,
                    "gpus_last": last["gpu_count"] or 0,
                    "last_alias": last["alias"], "last_time": last["collected_at"]}
        return {"servers": n_servers, "collections": n_coll, "bench_runs": n_bench,
                "gpus_last": 0, "last_alias": "-", "last_time": "-"}
