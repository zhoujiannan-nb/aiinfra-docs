# -*- coding: utf-8 -*-
"""Benchmark 编排：发现 vLLM -> 记录引擎档案 -> 扫场景矩阵 -> 落库。

客户端脚本优先跑在 vllm 所在环境（docker 模式则 docker cp 进容器执行，
自带 aiohttp；native 模式用宿主机 python3），对 127.0.0.1:<port> 压测，
结果经 ssh 回收：BENCH_JSON 摘要 + 每请求 JSONL 轨迹（存 data/bench/）。

场景语义（128k 共享前缀 + 新增前缀 × 并发 + 前置校准）与曲线口径见 matrix.py / charts.py。
"""
import base64
import hashlib
import json
import os
import random
import time
import uuid

from . import discovery
from . import matrix as matrix_mod
from collector import probe as probe_mod
from collector.runners import REMOTE_TMP_DIR

CLIENT_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_client.py")
CORPUS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus")


def load_corpus(log=print):
    """读 benchmark/corpus/manifest.json 的真实语料清单。

    返回 (docs, err)：docs 为文档元信息列表（file/type/db_prompt_tokens...），
    语料不可用时 (None, 原因)——bench 回退模板前缀。
    """
    mf = os.path.join(CORPUS_DIR, "manifest.json")
    if not os.path.isfile(mf):
        return None, "无 benchmark/corpus/manifest.json"
    try:
        with open(mf, encoding="utf-8") as f:
            man = json.load(f)
        docs = [d for d in (man.get("docs") or [])
                if d.get("file")
                and os.path.isfile(os.path.join(CORPUS_DIR, d["file"]))]
        if not docs:
            return None, "manifest 中无有效文档"
        return docs, None
    except Exception as e:
        return None, "manifest 解析失败: %r" % e


# —— 语料校准缓存：key = 语料内容 sha + 目标 tok + 模型名。命中 = 同一语料在
#    同一模型/目标下校准过 -> 直接复用裁剪后文本与 token 统计，跳过远端实测
#    （语料内容、模型（tokenizer）、目标任一变化自动 miss，重新实测）——
CALIB_CACHE_KEEP = 12


def _calib_cache_dir(service):
    return os.path.join(os.path.dirname(service.db_path), "bench_calib_cache")


def _calib_cache_key(text, target, model):
    sha = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]
    return "%s-%d-%s" % (sha, target, model)


def _calib_cache_get(service, key, log=print):
    """命中且指纹自洽返回 (side, trimmed_text)；否则 (None, None)（当 miss 重校）。"""
    cdir = _calib_cache_dir(service)
    try:
        with open(os.path.join(cdir, "index.json"), encoding="utf-8") as f:
            ent = json.load(f)[key]
        side = dict(ent.get("side") or {})
        with open(os.path.join(cdir, ent["file"]), encoding="utf-8") as f:
            text = f.read()
        want = side.get("sha_trimmed")
        if not want:
            log("校准缓存为旧格式（无指纹），丢弃重校")
            return None, None
        if want != hashlib.sha256(
                text.encode("utf-8", "replace")).hexdigest()[:16]:
            log("校准缓存指纹不符（side 与裁剪文本错配），丢弃重校")
            return None, None
        if side.get("chars") and abs(int(side["chars"]) - len(text)) > 2:
            log("校准缓存 chars 与文本长度不符，丢弃重校")
            return None, None
        return side, text
    except Exception:
        return None, None


def _calib_cache_put(service, key, side, trimmed_text, log=print):
    """写入缓存（LRU 保留最近 CALIB_CACHE_KEEP 条）。写失败不影响压测。"""
    cdir = _calib_cache_dir(service)
    try:
        os.makedirs(cdir, exist_ok=True)
        try:
            with open(os.path.join(cdir, "index.json"), encoding="utf-8") as f:
                index = json.load(f)
            if not isinstance(index, dict):
                index = {}
        except Exception:
            index = {}
        fname = "%s.txt" % "".join(
            c if (c.isalnum() or c in "._-") else "_" for c in key)
        with open(os.path.join(cdir, fname), "w", encoding="utf-8",
                  newline="\n") as f:
            f.write(trimmed_text)
        side = dict(side)
        side["sha_trimmed"] = hashlib.sha256(
            trimmed_text.encode("utf-8", "replace")).hexdigest()[:16]
        index[key] = {"file": fname, "side": side,
                      "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "seq": max([e.get("seq") or 0 for e in index.values()] or [0]) + 1}
        keep = sorted(index.items(),
                      key=lambda kv: ((kv[1].get("calibrated_at") or ""),
                                      kv[1].get("seq") or 0),
                      reverse=True)[:CALIB_CACHE_KEEP]
        kept = dict(keep)
        for k, ent in index.items():
            if k not in kept:
                try:
                    os.remove(os.path.join(cdir, ent["file"]))
                except OSError:
                    pass
        with open(os.path.join(cdir, "index.json"), "w", encoding="utf-8") as f:
            json.dump(kept, f, ensure_ascii=False, indent=1)
    except Exception as e:
        log("校准缓存写入失败（不影响本次压测）: %r" % e)


def _calib_cache_drop(service, key, log=print):
    """删除可疑的校准缓存条目（下次 run 自动重新校准自愈）。"""
    cdir = _calib_cache_dir(service)
    try:
        with open(os.path.join(cdir, "index.json"), encoding="utf-8") as f:
            index = json.load(f)
        ent = index.pop(key, None)
        if ent:
            try:
                os.remove(os.path.join(cdir, ent["file"]))
            except OSError:
                pass
            with open(os.path.join(cdir, "index.json"), "w",
                      encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


# —— vLLM 探测缓存：同机器的 vLLM 服务一般不变（host/端口/模型/容器），把上次
#    完整探测结果存本地；下次 bench 先快验（/v1/models 模型名比对，~1s）——
#    通过则跳过整轮扫描，失败（服务没起/换端口/换模型）自动重新完整探测——
def _discover_cache_path(service):
    return os.path.join(os.path.dirname(service.db_path), "discover_cache.json")


def _load_discover_cache(service, alias):
    try:
        with open(_discover_cache_path(service), encoding="utf-8") as f:
            return json.load(f).get(alias)
    except Exception:
        return None


def _save_discover_cache(service, alias, engine, host, log=print):
    try:
        p = _discover_cache_path(service)
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        data[alias] = {"host": host, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "engine": engine}
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    except Exception as e:
        log("探测缓存写入失败（不影响本次压测）: %r" % e)


def _verify_discover_cache(runner, engine, log=print):
    """快验缓存的 vLLM：/v1/models 能通且含缓存模型名 -> 返回 engine，否则 None。

    容器模式在容器内打 127.0.0.1:<容器端口>；宿主模式打宿主端口。
    """
    try:
        cport = engine.get("port")
        if engine.get("mode") == "docker" and engine.get("container"):
            cport = engine.get("container_port") or cport
        model = engine.get("model_served")
        code = ("import json,urllib.request as u;"
                "print('MODELS_JSON:'+json.dumps([m.get('id') for m in "
                "json.load(u.urlopen('http://127.0.0.1:%d/v1/models',timeout=6))"
                ".get('data',[])]))" % cport)
        if engine.get("container"):
            cmd = "docker exec %s python3 -c \"%s\"" % (engine["container"], code)
        else:
            cmd = "python3 -c \"%s\"" % code
        rc, out, _e = runner.run(cmd, timeout=25)
        for line in reversed((out or "").splitlines()):
            if line.startswith("MODELS_JSON:"):
                ids = json.loads(line[len("MODELS_JSON:"):])
                if isinstance(ids, list) and model in ids:
                    return engine
                log("探测缓存验证: /v1/models 无模型 %s（ids=%s）" % (model, ids))
                return None
        return None
    except Exception as e:
        log("探测缓存验证异常: %r" % e)
        return None


def gen_run_id(store) -> str:
    for _ in range(60):
        rid = "B" + time.strftime("%Y%m%d%H%M%S") + "%03d" % int(time.time() % 1 * 1000)
        if not store.has_bench_run(rid):
            return rid
        time.sleep(0.003)
    return "B" + time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]


def resolve_client_env(engine, runner, client_src, tmp_dir, log, run_dir=None):
    """确定 bench_client 的执行环境。

    返回 dict: {py_exec, client_path, host_upload, container} 或 None。
    优先级:
      1. docker 模式且容器内有 aiohttp -> docker cp 进容器用容器 python 跑
         （vllm 官方镜像依赖 aiohttp，必然可用，无需目标机联网装包）
      2. 宿主机任一 python 已带 aiohttp（含 infer-sota venv）
      3. 宿主机 python3 + pip 装 aiohttp（镜像测速，需要外网）
    """
    hexid = uuid.uuid4().hex[:6]
    clocal = os.path.join(tmp_dir, "bench_client_up_%s.py" % hexid)
    if run_dir:
        # 每 run 独立目录：客户端脚本、语料、sidecar、trace 全在里面，
        # 客户端"脚本同目录找语料"只看得见本次的 1 条（/tmp 根的残留不再污染）
        runner.run("mkdir -p %s" % run_dir, timeout=15)
        if (engine or {}).get("mode") == "docker" and (engine or {}).get("container"):
            runner.run("docker exec %s mkdir -p %s"
                       % (engine["container"], run_dir), timeout=15)

    def _upload(remote_path):
        runner.upload_text(client_src, clocal, remote_path, timeout=60)
        try:
            os.remove(clocal)
        except OSError:
            pass

    # 1) 容器内执行
    cid = (engine or {}).get("container")
    if (engine or {}).get("mode") == "docker" and cid:
        rc, _, _ = runner.run(
            "docker exec %s python3 -c 'import aiohttp'" % cid, timeout=120)
        if rc == 0:
            host_up = "%s/host_client.py" % run_dir
            ctr_path = "%s/bench_client.py" % run_dir
            _upload(host_up)
            rc, out, err = runner.run("docker cp %s %s:%s" % (host_up, cid, ctr_path),
                                      timeout=60)
            runner.cleanup(host_up)
            if rc == 0:
                log("客户端环境: vLLM 容器 %s 内（aiohttp 随镜像，免安装）" % cid[:12])
                return {"py_exec": "docker exec %s python3" % cid,
                        "client_path": ctr_path, "host_upload": host_up,
                        "container": cid}
            log("docker cp 失败，回退宿主机: %s" % (err or out).strip()[:150])
        else:
            log("容器内无 aiohttp，回退宿主机 python")

    # 2) 宿主机现成 python（infer-sota venv / python3 / /usr/bin/python3）
    host_up = "%s/bench_client.py" % (run_dir or REMOTE_TMP_DIR)
    cand = [probe_mod.VENV_PY, "python3", "/usr/bin/python3"]
    for py in cand:
        rc, _, _ = runner.run("%s -c 'import aiohttp'" % py, timeout=60)
        if rc == 0:
            _upload(host_up)
            log("客户端环境: 宿主机 %s（自带 aiohttp）" % py)
            return {"py_exec": py, "client_path": host_up, "host_upload": host_up,
                    "container": None}

    # 3) pip 安装（需外网/镜像可达）
    py = "python3"
    log("宿主机缺 aiohttp，测速镜像并安装...")
    mirror = probe_mod._pick_mirror(runner, log)
    if mirror:
        rc, out, err = runner.run(
            "%s -m pip install --no-input --progress-bar off aiohttp -i %s"
            % (py, mirror), timeout=900)
        if rc == 0:
            _upload(host_up)
            log("客户端环境: 宿主机 %s（pip 安装 aiohttp）" % py)
            return {"py_exec": py, "client_path": host_up, "host_upload": host_up,
                    "container": None}
        log("aiohttp 安装失败: %s" % (err or out).strip()[:200])
    else:
        log("所有 pip 镜像不可达（目标机可能无外网）")
    return None


def _parse_client_output(out):
    for line in reversed((out or "").splitlines()):
        if line.startswith("BENCH_JSON:"):
            try:
                return json.loads(line[len("BENCH_JSON:"):])
            except ValueError:
                return None
    return None


def _max_num_seqs(engine):
    """引擎档案中的 max-num-seqs（白名单视图数值优先，其次全量 argv 参数解析）。

    未显式设置（引擎用默认值，argv 中无从得知）时返回 None。
    """
    for src in ((engine or {}).get("args_key") or {},
                (engine or {}).get("args_all") or {}):
        v = src.get("max-num-seqs")
        if v is True or v is None:
            continue
        try:
            v = int(float(v))
        except (TypeError, ValueError):
            continue
        if v > 0:
            return v
    return None


def apply_conc_boundary(conc, engine, log=print):
    """并发边界：只保留 N < 引擎参数 max-num-seqs 的并发档（严格小于）。

    达到/超过该值时请求只会在引擎内部排队或顶满批量上限，TTFT/prefill
    口径失真；未显式设置时跳过检查（记警告），全部被过滤时报错。
    """
    conc = list(conc)
    max_seqs = _max_num_seqs(engine)
    if not max_seqs:
        log("max-num-seqs 未显式设置（引擎默认值），跳过并发边界检查")
        return conc
    kept = [c for c in conc if c < max_seqs]
    dropped = sorted(c for c in conc if c >= max_seqs)
    if dropped:
        log("并发边界: max-num-seqs=%d，过滤不小于它的 %s" % (max_seqs, dropped))
    if not kept:
        raise RuntimeError("并发 %s 全部不小于 max-num-seqs=%d，请调低 --conc"
                           % (conc, max_seqs))
    return sorted(set(kept))


def run_benchmark(service, alias, conc=None, prefix_tokens=None, unique_tokens=None,
                  out_div=None, num_override=None, case_timeout_cap=None,
                  dry=False, log=print, rid=None, fresh=False):
    """一次完整 benchmark。返回 bench_runs 行 dict（含 summary）。

    场景矩阵：conc 并发 × 新增前缀列表（unique_tokens），共享前缀固定
    （默认 128k），输出 = 新增输入 ÷ out_div（默认 4，即新增输入的 1/4）。见 matrix.py。
    主矩阵之前先做一次**一次性语料校准**：在目标服务端实测每条语料的 token 数、
    超出目标的就地裁剪并写 sidecar，场景压测直接读结果，不再逐场景重复校准。
    共享前缀 = benchmark/corpus/ 的真实 agent 长上下文语料：整批上传到客户端
    同目录，客户端每场景随机挑一个 txt；语料不可用直接报错（无模板回退）。
    远端进程一律带 timeout 硬兜底，本地 Ctrl+C 时尽力 pkill 清理远端残留。
    """
    store = service.store
    server = store.get_server(alias)
    if server is None:
        raise KeyError("[%s] 未注册，请先注册或确认 config/ssh_config" % alias)
    runner = service._make_runner(server)
    rid = rid or gen_run_id(store)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    log("发现 vLLM 实例...")
    rc, out, err = runner.run("echo __DISCOVER_PING__", timeout=15)
    if rc != 0:
        raise ConnectionError("连接 [%s] 失败: %s" % (alias, (err or out).strip()[:200]))

    # 1) 远端事实采集：优先探测缓存（同机 vLLM 一般不动）——命中且快验通过
    #    （/v1/models 模型名比对）直接用，跳过整轮扫描；失败自动重探
    tmp_dir = service._tmp_dir()
    engine = None
    if fresh:
        log("--fresh: 忽略探测/校准缓存，全部重新实测")
    cached = None if fresh else _load_discover_cache(service, alias)
    if cached and cached.get("host") == server.get("host"):
        engine = _verify_discover_cache(runner, cached.get("engine") or {}, log)
        if engine is not None:
            log("探测缓存命中（快验通过）—— 跳过完整扫描")
        else:
            log("探测缓存未通过验证，重新完整探测...")
    if engine is None:
        local = os.path.join(tmp_dir, "vllm_discover_%d.py" % int(time.time()))
        remote = "%s/vllm_discover_%s.py" % (REMOTE_TMP_DIR, uuid.uuid4().hex[:6])
        up = runner.upload_text(discovery.DISCOVER_SCRIPT, local, remote, timeout=60)
        try:
            rc, out, err = runner.run("python3 %s 2>&1" % remote, timeout=600)
        finally:
            runner.cleanup(up)
            try:
                os.remove(local)
            except OSError:
                pass
        raw = None
        for line in reversed((out or "").splitlines()):
            if line.startswith("DISCOVER_JSON:"):
                try:
                    raw = json.loads(line[len("DISCOVER_JSON:"):])
                except ValueError:
                    raw = None
                break
        if raw is None:
            raise RuntimeError("vLLM 发现失败（无有效输出）: %s"
                               % (err or out or "").strip()[-300:])
        engine = discovery.structure_discovery(raw)
        if not engine["found"]:
            engine["candidates"] = engine.get("candidates") or []
            raise RuntimeError("未发现运行中的 vLLM（单机约定只跑一个实例；"
                               "请先启动 vllm serve 或 docker 容器）")
        _save_discover_cache(service, alias, engine, server.get("host"), log)
    if not engine.get("health_ok"):
        log("警告: /health 未通过，仍按发现结果继续")
    log("vLLM: %s 模式 | 模型 %s | 端口 %s | vllm %s | 补丁: %s" % (
        engine["mode"], engine.get("model_served"), engine["port"],
        (engine.get("version") or {}).get("vllm"),
        _patch_summary(engine.get("patches"))))

    # 2) 并发边界 + 场景矩阵（共享前缀 + 新增前缀 × 并发）
    conc = apply_conc_boundary(conc or matrix_mod.DEFAULT_CONC, engine, log)
    prefix = int(prefix_tokens if prefix_tokens is not None
                 else matrix_mod.SHARED_PREFIX_TOKENS)
    uniques = sorted(int(u) for u in
                     (unique_tokens if unique_tokens else matrix_mod.UNIQUE_SUFFIXES))
    out_div = int(out_div or matrix_mod.OUT_DIV)
    cases = matrix_mod.build_cases(conc=conc, prefix_tokens=prefix,
                                   unique_tokens=uniques, out_div=out_div,
                                   num_override=num_override)
    docs, corpus_err = load_corpus(log)
    if not docs:
        raise RuntimeError("语料不可用（%s）：压测必须使用真实语料——"
                           "请把 agent 长上下文 txt 与 manifest.json 放在 "
                           "benchmark/corpus/ 下" % corpus_err)
    picked_doc = random.choice(docs)            # 本次 run 只用随机 1 条语料
    log("真实语料池: %d 条 agent 长上下文 -> 本次随机选中 %s（其余不上传不校准）"
        % (len(docs), picked_doc.get("file")))
    run_row = {"id": rid, "alias": alias, "collected_at": started, "status": "running",
               "engine": engine,
               "server_info": {"machine_info": server.get("machine_info") or {},
                               "host": server.get("host"), "mode": server.get("mode")},
               "matrix": {"cases": cases,
                          "corpus": [{"file": picked_doc.get("file"),
                                      "type": picked_doc.get("type"),
                                      "db_prompt_tokens": picked_doc.get("db_prompt_tokens")}],
                           "corpus_pool": len(docs),
                           "shared_prefix_tokens": prefix,
                          "unique_tokens": uniques,
                          "out_div": out_div,
                          "out_tokens": {str(u): u // out_div for u in uniques},
                          "default_conc": matrix_mod.DEFAULT_CONC},
               "summary": [], "error": None}
    store.save_bench_run(run_row)
    log("矩阵: %d 个场景（并发 %s × 新增前缀 %s，共享 %d，输出=新增÷%s，num=并发，dry=%s）"
        % (len(cases), conc, uniques, prefix, out_div, dry))
    log("校准: 矩阵前一次（选中语料远端实测 token，超出就地裁剪；同语料+同模型"
        "走本地缓存，秒过）")

    if dry:
        run_row["status"] = "dry"
        store.save_bench_run(run_row)
        runner.close()
        return run_row

    # 3) 客户端环境与上传
    with open(CLIENT_SRC, "r", encoding="utf-8") as f:
        client_src = f.read()
    hexid = uuid.uuid4().hex[:6]
    run_dir = "%s/bench_run_%s" % (REMOTE_TMP_DIR, hexid)
    cenv = resolve_client_env(engine, runner, client_src, tmp_dir, log, run_dir)
    if cenv is None:
        run_row["status"] = "error"
        run_row["error"] = "目标机无可用 python+aiohttp（容器/宿主机均失败）"
        store.save_bench_run(run_row)
        runner.close()
        raise RuntimeError(run_row["error"])
    py_exec = cenv["py_exec"]
    cremote = cenv["client_path"]
    # 容器内执行 -> 用容器侧端口；宿主机执行 -> 用宿主机侧端口
    client_port = cenv["container"] and (engine.get("container_port") or engine["port"]) \
        or engine["port"]

    # 语料整批上传 + 一次性校准：整段受 KeyboardInterrupt 保护（上传窗口 1-2 分钟
    # 同样会被 Ctrl+C 打断——不保护则 DB 永挂 running + 远端语料残留）。
    corpus_uploads = []
    trace_paths = []                            # 本 run 的远端轨迹文件（清理兜底用）
    try:
        # 语料上传：本次只传随机选中的 1 条（客户端启动时随机挑同目录 txt，
        # 目录里只有它 -> 必然命中）。容器模式 docker cp 进容器。
        d = picked_doc
        stem = os.path.splitext(os.path.basename(d.get("file") or "doc"))[0]
        local_tmp = os.path.join(tmp_dir, "corpus_up_%s.txt" % hexid)
        up_name = "bench_corpus_%s_%s.txt" % (hexid, stem)
        try:
            with open(os.path.join(CORPUS_DIR, d["file"]), "r",
                      encoding="utf-8") as f:
                corpus_text = f.read()
            rp = runner.upload_text(corpus_text, local_tmp,
                                    "%s/%s" % (run_dir, up_name),
                                    timeout=180)
            if cenv.get("container"):
                ctr = "%s/%s" % (run_dir, up_name)
                rc2, _, cerr2 = runner.run(
                    "docker cp %s %s:%s" % (rp, cenv["container"], ctr), timeout=60)
                if rc2 == 0:
                    runner.cleanup(rp)          # 宿主机副本不再需要
                    rp = ctr
                else:
                    raise RuntimeError("docker cp 失败: %s"
                                       % (cerr2 or "").strip()[:120])
            corpus_uploads.append(rp)
        except Exception as e:
            run_row["status"] = "error"
            run_row["error"] = "语料上传失败（%s）: %r" % (d.get("file"), e)
            run_row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            store.save_bench_run(run_row)
            runner.close()
            raise RuntimeError(run_row["error"])
        finally:
            try:
                os.remove(local_tmp)
            except OSError:
                pass
        log("语料已上传: %s -> %s" % (up_name, os.path.dirname(rp)))

        # 校准：优先本地缓存（key = 语料内容 sha + 目标 tok + 模型名；命中 =
        # 上次同一语料在同模型/目标下校准过 -> 直接上传裁剪文本 + sidecar，
        # 跳过远端实测）。未命中才远端实测；实测失败场景回退客户端现场校准。
        run_row["matrix"]["corpus_calib"] = []
        bname = up_name
        ckey = _calib_cache_key(corpus_text, prefix,
                                engine.get("model_served") or "?")
        calib = None
        out = ""
        err = ""
        cached_side, cached_text = ((None, None) if fresh
                                    else _calib_cache_get(service, ckey, log))
        if cached_side and cached_text and cached_side.get("tokens_used"):
            cached_side = dict(cached_side)
            cached_side["doc"] = bname
            cached_side["cached"] = True
            sp = os.path.splitext(rp)[0] + ".calib.json"
            try:
                local_side = os.path.join(tmp_dir, "side_%s.json" % hexid)
                corpus_uploads.append(runner.upload_text(
                    json.dumps(cached_side, ensure_ascii=False), local_side,
                    sp, timeout=60))
            except Exception as e:
                log("校准 sidecar 上传失败（场景将现场实测兜底）: %r" % e)
            calib = {bname: cached_side}
            run_row["matrix"]["corpus_calib"] = [cached_side]
            log("校准缓存命中: 用 %s tok | %s（%s 校准）—— 跳过远端实测"
                % (cached_side.get("tokens_used"), cached_side.get("method"),
                   cached_side.get("calibrated_at") or "早前"))
        if calib is None:
            # 远端实测（1 条）：流式执行，逐行进度实时上屏
            cal_cmd = ("%s %s --port %d --prefix-tokens %d --calibrate 2>&1"
                       % (_remote_cmd(cenv, py_exec, 1950), cremote,
                          client_port, prefix))
            log("语料校准: 1 条实测（目标前缀 %d tok，超出就地裁剪）..." % prefix)

            def _calib_line(ln):
                if ln and not ln.startswith("CALIB_JSON:"):
                    log("  [校准] %s" % ln)

            try:
                rc, out, err = runner.run_stream(cal_cmd, timeout=1800,
                                                 on_line=_calib_line)
            except Exception as e:
                # ssh 超时/连接异常：校准失败不致命，场景回退客户端现场实测
                log("语料校准调用异常（%r），场景回退现场实测" % e)
            for line in reversed((out or "").splitlines()):
                if line.startswith("CALIB_JSON:"):
                    try:
                        calib = json.loads(line[len("CALIB_JSON:"):])
                    except ValueError:
                        calib = None
                    break
        if calib:
            run_row["matrix"]["corpus_calib"] = list(calib.values())
            info = calib.get(bname) or {}
            if info.get("error"):
                log("语料校准: %s 失败（%s），场景回退现场实测"
                    % (bname, info["error"]))
            elif not info.get("tokens_used"):
                log("语料校准: %s 无有效结果，场景回退现场实测" % bname)
            else:
                used = info.get("tokens_used") or 0
                log("语料校准: %s | 全文 %s tok | 用 %s tok | 裁剪=%s | %s%s"
                    % (bname, info.get("tokens_full"), used,
                       "是" if info.get("trimmed") else "否", info.get("method"),
                       "" if used >= prefix else "（低于目标 %d）" % prefix))
                if not info.get("cached"):
                    # 拉回裁剪后文本写缓存：下次同语料+同模型直接复用（秒过）
                    if cenv.get("container"):
                        cat_cmd = ("docker exec %s base64 -w0 %s 2>/dev/null"
                                   % (cenv["container"], rp))
                    else:
                        cat_cmd = "base64 -w0 %s 2>/dev/null" % rp
                    try:
                        rc3, out3, _e3 = runner.run(cat_cmd, timeout=120)
                        trimmed_text = base64.b64decode(
                            "".join((out3 or "").split())).decode("utf-8")
                        if rc3 == 0 and trimmed_text:
                            _calib_cache_put(service, ckey,
                                             {k: v for k, v in info.items()
                                              if k != "doc"},
                                             trimmed_text, log)
                            log("校准结果已写本地缓存（下次同语料同模型秒过）")
                    except Exception as e:
                        log("校准缓存写入失败（不影响本次压测）: %r" % e)
        else:
            log("语料校准失败（%s），场景回退现场实测"
                % ((err or out or "").strip()[-150:]))
    except KeyboardInterrupt:
        # 本地中断（上传或校准阶段）：存状态 + 清远端残留（语料/客户端/压测进程）
        run_row["status"] = "error"
        run_row["error"] = "本地中断（Ctrl+C，语料准备/校准阶段）"
        run_row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        store.save_bench_run(run_row)
        _cleanup_run_files(runner, cenv, corpus_uploads, cremote, trace_paths,
                           run_dir=run_dir)
        _kill_remote(runner, cenv, [os.path.basename(cremote)], log)
        runner.close()
        raise

    # 4) 扫矩阵
    raw_dir = os.path.join(os.path.dirname(service.db_path), "bench", rid)
    os.makedirs(raw_dir, exist_ok=True)
    ok_cnt = 0
    total = len(cases)
    used_check_bad = False
    try:
        idx = 0
        for case in cases:
            idx += 1
            st, mtr = _exec_case(store, runner, run_row, cenv, py_exec,
                                 client_port, raw_dir, case, idx, total,
                                 log, case_timeout_cap, trace_paths)
            if st == "ok":
                ok_cnt += 1
            if (mtr or {}).get("corpus", {}).get("used_check") is False:
                used_check_bad = True
        if used_check_bad:
            # 校准值与服务端实测偏差超容差：校准/缓存可疑 -> 丢弃，下次重校自愈
            _calib_cache_drop(service, ckey, log)
            log("校准自检未通过（服务端实测 prompt_tokens 偏差 >5%），"
                "已丢弃校准缓存，下次 run 自动重新校准")
    except KeyboardInterrupt:
        # 本地中断：主动清理远端残留压测进程（timeout 硬兜底之外的双保险）
        run_row["status"] = "error"
        run_row["error"] = "本地中断（Ctrl+C）"
        run_row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        store.save_bench_run(run_row)
        _kill_remote(runner, cenv, [os.path.basename(cremote)], log)
        raise
    finally:
        # 清理：客户端脚本 + 语料 + 校准 sidecar + 轨迹（容器内路径必须进容器删）
        _cleanup_run_files(runner, cenv, corpus_uploads, cremote, trace_paths,
                           run_dir=run_dir)
        run_row["status"] = "ok" if ok_cnt == total else (
            "partial" if ok_cnt else "error")
        run_row["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        store.save_bench_run(run_row)
        runner.close()
    return run_row


def _cleanup_run_files(runner, cenv, corpus_uploads, cremote, trace_paths=(),
                       run_dir=None):
    """清理本次 run 的远端痕迹：客户端脚本（宿主机/容器两份）+ 语料 + sidecar + 轨迹。

    容器模式下语料路径是容器内 /tmp 路径，宿主机 rm -f 够不着，必须 docker exec。
    trace 单独记录路径：中断可能落在 recover 的 cat 与 rm 之间，靠这里兜底删除。
    """
    runner.cleanup(cremote)                     # 宿主机侧客户端副本
    hu = cenv.get("host_upload")
    if hu:
        runner.cleanup(hu)
    if cenv.get("container"):
        runner.run("docker exec %s rm -f %s" % (cenv["container"], cremote),
                   timeout=30)
    for up in corpus_uploads:
        # sidecar 与客户端一致：splitext(doc)[0] + ".calib.json"（.txt 被去掉）
        side = os.path.splitext(up)[0] + ".calib.json"
        if cenv.get("container"):
            runner.run("docker exec %s rm -f %s %s"
                       % (cenv["container"], up, side), timeout=30)
        else:
            runner.cleanup(up)
            runner.cleanup(side)
    for tp in trace_paths:
        if cenv.get("container"):
            runner.run("docker exec %s rm -f %s" % (cenv["container"], tp),
                       timeout=30)
        else:
            runner.cleanup(tp)
    if run_dir:
        # 整目录兜底删除：宿主侧（scp 落地副本/中转文件）+ 容器内（语料/sidecar/
        # 客户端脚本/trace）。find -delete 深度优先删整树，等价 rm -rf。
        runner.run("find %s -delete 2>/dev/null; true" % run_dir, timeout=30)
        if cenv.get("container"):
            runner.run("docker exec %s find %s -delete 2>/dev/null; true"
                       % (cenv["container"], run_dir), timeout=30)


def _remote_cmd(cenv, py_exec, cap_secs):
    """远端 python 执行前缀：包 timeout 硬兜底，防止本地中断/断网后孤儿进程。

    容器模式把 timeout 放进容器内（docker exec 宿主机侧被杀不会带走容器内进程）。
    -u 关闭 stdout 缓冲：ssh 非交互下 Python 全缓冲会让进度行攒到进程退出才可见。
    """
    to = "timeout -k 15 %d" % cap_secs
    if cenv.get("container") and py_exec.endswith("python3"):
        return "%s %s python3 -u" % (py_exec[:-len("python3")].rstrip(), to)
    return "%s %s -u" % (to, py_exec)


def _kill_remote(runner, cenv, markers, log):
    """本地中断后尽力清理远端残留压测进程（timeout 硬兜底之外的主动清理）。

    模式加 [b] 前缀防止 pkill 命令行自身被匹配（避免误杀自己的 shell）。
    容器内必须 docker exec 直接跑 pkill——包一层 sh -c 会在容器 shell 里发生
    二次解析，实测 [b] 模式参数会丢失（pkill 报 no matching criteria，杀不掉）。
    """
    for m in markers:
        pat = "[b]" + m
        runner.run("pkill -f '%s' 2>/dev/null; true" % pat, timeout=30)
        if cenv.get("container"):
            # 诊断三连：杀前 pgrep（确认可见性）→ pkill → 杀后 pgrep（确认死亡）
            rc0, out0, _ = runner.run(
                "docker exec %s pgrep -af '%s'" % (cenv["container"], pat), timeout=30)
            log("  [pgrep 前] rc=%s out=%s" % (rc0, (out0 or "").strip()[:150]))
            rc, out, err = runner.run(
                "docker exec %s pkill -f '%s'" % (cenv["container"], pat), timeout=30)
            log("  [pkill 容器内] rc=%s %s" % (rc, (err or out or "").strip()[:120]))
            rc2, out2, _ = runner.run(
                "docker exec %s pgrep -af '%s'" % (cenv["container"], pat), timeout=30)
            log("  [pgrep 后] rc=%s out=%s" % (rc2, (out2 or "").strip()[:150]))
    log("已发送中断清理: pkill %s（timeout 兜底仍会生效）" % markers)


def _exec_case(store, runner, run_row, cenv, py_exec, client_port, raw_dir,
               case, idx, total, log, timeout_cap=None, trace_paths=None):
    """执行单个场景：目标机跑 bench_client + 回收轨迹 + 落库。

    返回 (status, metrics)。共享前缀由客户端随机挑同目录语料
    （bench_corpus_*.txt，一次性校准已就地裁剪）。
    """
    key = case["case_key"]
    cremote = cenv["client_path"]
    timeout = timeout_cap or matrix_mod.estimate_timeout(case)
    jdir = cenv.get("run_dir") or REMOTE_TMP_DIR
    if cenv.get("container"):
        jsonl_remote = "%s/bench_trace_%s.jsonl" % (jdir, uuid.uuid4().hex[:6])
        jsonl_recover = ("docker exec %s cat %s 2>/dev/null; "
                         "docker exec %s rm -f %s"
                         % (cenv["container"], jsonl_remote,
                            cenv["container"], jsonl_remote))
    else:
        jsonl_remote = "%s/bench_trace_%s.jsonl" % (jdir, uuid.uuid4().hex[:6])
        jsonl_recover = "cat %s 2>/dev/null; rm -f %s" % (jsonl_remote, jsonl_remote)
    if trace_paths is not None:
        trace_paths.append(jsonl_remote)
    cmd = ("%s %s --port %d --conc %d --num %d --in-tokens %d --out-tokens %d "
           "--prefix-tokens %d --warmup %d --timeout %d --label '%s' "
           "--jsonl %s 2>&1"
           % (_remote_cmd(cenv, py_exec, timeout + 150), cremote, client_port,
              case["conc"], case["num"],
              case["in_tokens"], case["out_tokens"], case["prefix_tokens"],
              case["warmup"], timeout, key, jsonl_remote))
    log("[%d/%d] %s（conc=%d num=%d 共享=%d 新增=%d 输出=%d，超时 %ds）..."
        % (idx, total, key, case["conc"], case["num"],
           case["prefix_tokens"], case["unique_tokens"], case["out_tokens"],
           timeout))
    rc, out, err = runner.run(cmd, timeout=timeout + 120)
    metrics = _parse_client_output(out)
    status = "ok" if metrics and metrics.get("completed") else "error"
    if metrics is None:
        metrics = {"error": (out or err or "").strip()[-400:] or "rc=%s" % rc,
                   "case": key}
    elif not metrics.get("completed"):
        # 请求级失败原因（客户端 errors 数组 / 尾部输出）
        errs = metrics.get("errors") or []
        if not errs:
            errs = ["无成功请求且无错误详情（rc=%s）" % rc]
        metrics["error"] = "; ".join(str(e) for e in errs[:3])[:300]
    # 回收轨迹（失败也回收：残留 trace 可诊断；recover 命令含 rm -f，防容器内泄漏）
    raw_file = None
    rc2, trace, _ = runner.run(jsonl_recover, timeout=60)
    if trace and trace.strip():
        raw_file = os.path.join(raw_dir, "%s.jsonl" % key)
        with open(raw_file, "w", encoding="utf-8", newline="\n") as f:
            f.write(trace)
    case_row = {"run_id": run_row["id"], "case_key": key, "scenario": case,
                "metrics": metrics,
                "gpu_samples": _downsample(metrics.get("gpu_samples") or []),
                "metrics_snap": {"prefix_cache_counters":
                                 metrics.get("prefix_cache_counters") or {}},
                "status": status,
                "duration_s": metrics.get("duration_s"),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "raw_file": raw_file}
    store.save_bench_case(case_row)
    run_row["summary"].append(_case_summary(key, case, metrics, status))
    ci = metrics.get("corpus")
    if ci:
        # 挂在 matrix（持久化 JSON）下，随每次 save_bench_run 落库
        run_row.setdefault("matrix", {}).setdefault("corpus_stats", []).append(
            {"case_key": key, "doc": ci.get("doc"),
             "tokens_full": ci.get("tokens_full"),
             "tokens_used": ci.get("tokens_used"),
             "trimmed": ci.get("trimmed"), "method": ci.get("method"),
             "used_server_mean": ci.get("used_server_mean"),
             "used_check": ci.get("used_check")})
    if status == "ok":
        log("    完成: %.1fs | out %.0f tok/s | TTFT avg/p95 %s/%s s | "
            "prefill 新增 %s tok/s | decode 平均 %s / p95 %s tok/s%s"
            % (metrics.get("duration_s") or 0,
               metrics.get("output_tok_per_s") or 0,
               _s((metrics.get("ttft_ms") or {}).get("avg")),
               _s((metrics.get("ttft_ms") or {}).get("p95")),
               _f((metrics.get("prefill_tps") or {}).get("avg")),
               _f((metrics.get("decode_tps") or {}).get("avg")),
               _f((metrics.get("decode_tps") or {}).get("p95")),
               (" | 缓存命中 %.1f%%" % (metrics["cache_hit_rate"] * 100))
               if metrics.get("cache_hit_rate") is not None else ""))
        if ci:
            log("    语料: %s | 全文 %s tok | 用 %s tok | 裁剪=%s | %s"
                % (ci.get("doc"), ci.get("tokens_full"), ci.get("tokens_used"),
                   "是" if ci.get("trimmed") else "否", ci.get("method")))
    else:
        log("    失败: %s" % str(metrics.get("error"))[:160])
    store.save_bench_run(run_row)   # 进度持久化
    return status, metrics


def _downsample(samples, cap=600):
    """GPU 采样按时间均匀降采样入库（完整轨迹看原始 JSONL/客户端输出）。"""
    if len(samples) <= cap:
        return samples
    step = (len(samples) + cap - 1) // cap
    return samples[::step]


def _case_summary(key, case, metrics, status):
    """单场景扁平摘要（bench_runs.summary 元素；曲线图/表格直接取用）。"""
    def st(name, field):
        return (metrics.get(name) or {}).get(field)
    return {"case_key": key, "type": case["type"],
            "conc": case["conc"], "in_tokens": case["in_tokens"],
            "out_tokens": case["out_tokens"], "prefix_tokens": case["prefix_tokens"],
            "unique_tokens": case.get("unique_tokens"), "num": case["num"],
            "status": status,
            "duration_s": metrics.get("duration_s"),
            "req_throughput": metrics.get("req_throughput"),
            "output_tok_per_s": metrics.get("output_tok_per_s"),
            "ttft_avg": st("ttft_ms", "avg"), "ttft_p50": st("ttft_ms", "p50"),
            "ttft_p95": st("ttft_ms", "p95"), "ttft_p99": st("ttft_ms", "p99"),
            "prefill_tps_avg": st("prefill_tps", "avg"),
            "prefill_tps_p95": st("prefill_tps", "p95"),   # 项目口径：95% 请求 ≥ 该速度
            "decode_tps_avg": st("decode_tps", "avg"),
            "decode_tps_p95": st("decode_tps", "p95"),     # 项目口径：95% 请求 ≥ 该速度
            "itl_p50": st("itl_ms", "p50"),
            "cache_hit_rate": metrics.get("cache_hit_rate"),
            "completed": metrics.get("completed"),
            "failed": metrics.get("failed")}


def _patch_summary(patches):
    if not patches:
        return "无记录"
    mode = patches.get("mode") or "?"
    if mode == "git":
        return "git %s%s" % ((patches.get("describe") or "")[:24],
                             "（有未提交修改 %s 处）" % patches["n_changes"]
                             if patches.get("dirty") else "（干净）")
    if mode == "wheel-record":
        n = len(patches.get("modified_files") or [])
        return "wheel%s" % ("，%d 个文件被改动" % n if n else "（与 RECORD 一致）")
    return mode


def _f(v):
    if v is None:
        return "-"
    return ("%.0f" % v) if abs(float(v)) >= 100 else ("%.1f" % v)


def _s(v):
    """ms -> 秒（TTFT 展示口径：库内/JSON 仍为 ms，仅人读输出转 s）。"""
    if v is None:
        return "-"
    v = float(v) / 1000.0
    return ("%.1f" % v) if v >= 10 else ("%.2f" % v)