# -*- coding: utf-8 -*-
"""vLLM 运行实例发现与参数/补丁记录（native / docker 两种形态）。

远端事实采集（argv/cwd/environ/版本/RECORD 校验/git 状态/docker inspect）由
内嵌脚本一次完成并输出 DISCOVER_JSON；本模块负责本地解析与结构化
（白名单参数、端口、补丁归类），全部纯函数、可单测。
"""
import json
import re
import shlex

# 关注的环境变量（前缀匹配）
ENV_KEY_RE = re.compile(r"^(VLLM_|CUDA_VISIBLE|NCCL_|HF_|HUGGING|TRANSFORMERS_|TORCH_|PYTORCH_)")

# 结构化白名单：vllm serve 中对 pareto 分析有意义的参数；其余参数原样保留在 argv
ARG_WHITELIST = [
    "model", "served-model-name", "task", "tokenizer", "tokenizer-mode",
    "tensor-parallel-size", "pipeline-parallel-size", "data-parallel-size",
    "enable-expert-parallel", "dtype", "quantization", "kv-cache-dtype",
    "load-format", "max-model-len", "max-num-seqs", "max-num-batched-tokens",
    "max-num-prefill-tokens", "block-size", "gpu-memory-utilization",
    "swap-space", "cpu-offload-gb", "enable-prefix-caching",
    "no-enable-prefix-caching", "enable-chunked-prefill",
    "no-enable-chunked-prefill", "enforce-eager", "disable-custom-all-reduce",
    "scheduler-delay-factor", "num-scheduler-steps", "speculative-config",
    "seed", "trust-remote-code", "host", "port", "api-key",
    "disable-log-stats", "reasoning-parser", "tool-call-parser",
    "enable-auto-tool-choice", "rope-scaling",
]

DEFAULT_PORT = 8000

# 远端事实采集脚本：native /proc 扫描 + docker inspect + 版本/补丁检测
DISCOVER_SCRIPT = r'''
import base64
import hashlib
import json
import os
import re
import subprocess
import sys

OUT = {"found": False, "mode": None, "candidates": [], "selected": None,
       "errors": []}


def run(cmd, cwd=None, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return p.returncode, (p.stdout or ""), (p.stderr or "")
    except Exception as e:
        return -1, "", repr(e)


def scan_native():
    """扫描 /proc 找 vLLM 进程（argv 含 vllm 且含 serve/entrypoints，或 api_server）。"""
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                raw = f.read()
            argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
            joined = " ".join(argv)
        except Exception:
            continue
        low = joined.lower()
        if "vllm" not in low:
            continue
        if not ("serve" in low or "api_server" in low or "entrypoints.cli" in low):
            continue
        try:
            cwd = os.readlink("/proc/%s/cwd" % pid)
            exe = os.readlink("/proc/%s/exe" % pid)
        except Exception:
            cwd, exe = None, None
        env = {}
        try:
            with open("/proc/%s/environ" % pid, "rb") as f:
                for kv in f.read().split(b"\0"):
                    if b"=" in kv:
                        k, v = kv.split(b"=", 1)
                        env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
        except Exception:
            pass
        hits.append({"kind": "native", "pid": int(pid), "argv": argv,
                     "cwd": cwd, "exe": exe, "environ": env})
    return hits


def scan_docker():
    rc, out, err = run("docker ps --format '{{.ID}}\t{{.Image}}\t{{.Names}}\t{{.Command}}'")
    if rc != 0:
        return []
    hits = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        cid, image, name, cmd = parts[0], parts[1], parts[2], parts[3]
        blob = ("%s %s %s" % (image, name, cmd)).lower()
        if "vllm" not in blob:
            continue
        rc2, ins, err2 = run("docker inspect %s" % cid, timeout=30)
        meta = {}
        if rc2 == 0:
            try:
                arr = json.loads(ins)
                c = arr[0] if arr else {}
                cfg = c.get("Config") or {}
                net = c.get("NetworkSettings") or {}
                ports = []
                for pkey, binds in (net.get("Ports") or {}).items():
                    try:
                        cport = int(str(pkey).split("/")[0])
                    except ValueError:
                        cport = None
                    for b in binds or []:
                        ports.append({"container_port": cport, "container": pkey,
                                      "host_ip": b.get("HostIp"),
                                      "host_port": int(b.get("HostPort") or 0)})
                meta = {"image": image, "name": name, "cmd": cfg.get("Cmd"),
                        "entrypoint": cfg.get("Entrypoint"), "env": cfg.get("Env") or [],
                        "ports": ports, "created": c.get("Created"),
                        "repo_digests": (c.get("Image") or ""),
                        "mounts": [{"src": m.get("Source"), "dst": m.get("Destination")}
                                   for m in (c.get("Mounts") or [])],
                        "working_dir": cfg.get("WorkingDir")}
                rc3, dig, _ = run("docker image inspect --format '{{json .RepoDigests}}' %s" % image)
                if rc3 == 0:
                    try:
                        meta["repo_digests"] = json.loads(dig.strip() or "[]")
                    except Exception:
                        pass
            except Exception as e:
                OUT["errors"].append("docker inspect %s: %r" % (cid, e))
        hits.append({"kind": "docker", "container": cid,
                     # docker 语义：完整命令 = Entrypoint + Cmd
                     "argv": list(meta.get("entrypoint") or []) + list(meta.get("cmd") or []),
                     "docker_meta": meta, "environ": {}})
    return hits


def health_check(port, use_docker_container=None):
    """在本机 curl 该端口验证 /health 与 /v1/models。"""
    if not port:
        return {"health_ok": False, "model": None}
    rc, out, _ = run("curl -s -m 3 http://127.0.0.1:%d/health -o /dev/null -w '%%{http_code}'"
                     % port, timeout=15)
    health_ok = rc == 0 and out.strip().startswith("2")
    model = None
    rc, out, _ = run("curl -s -m 3 http://127.0.0.1:%d/v1/models" % port, timeout=15)
    if rc == 0 and out.strip():
        try:
            arr = json.loads(out).get("data") or []
            if arr:
                model = arr[0].get("id")
        except Exception:
            pass
    return {"health_ok": health_ok, "model": model}


# 在目标环境（宿主机或容器内）执行的一次性探测源码：import 版本 + 安装来源
# + git/wheel-RECORD 补丁检测。经 base64 包裹后用 `python -c` 执行，避免引号转义。
VERSION_PROBE_CODE = r"""
import base64, glob, hashlib, json, os, subprocess
out = {"vllm": None, "torch": None, "cuda": None, "path": None, "install": {},
       "patches": {"mode": None, "commit": None, "describe": None, "dirty": None,
                   "modified_files": [], "diff": None, "n_changes": None,
                   "checked_files": 0}}
try:
    import vllm
    out["vllm"] = vllm.__version__
    out["path"] = vllm.__file__
except Exception as e:
    out["err"] = repr(e)
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
except Exception:
    pass
vpath = out["path"]
if vpath:
    pkg = os.path.dirname(vpath)
    site = os.path.dirname(pkg)
    cand = glob.glob(os.path.join(site, "vllm-*.dist-info", "direct_url.json"))
    if cand:
        try:
            with open(cand[0]) as f:
                out["install"]["direct_url"] = json.load(f)
        except Exception:
            pass

    def _run(cmd, cwd=None, timeout=30):
        try:
            p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                               timeout=timeout, cwd=cwd)
            return p.returncode, p.stdout or "", p.stderr or ""
        except Exception as e:
            return -1, "", repr(e)

    if os.path.isdir(os.path.join(pkg, ".git")):
        pat = out["patches"]
        rc, o, e = _run("git rev-parse HEAD", cwd=pkg)
        if rc == 0:
            pat["mode"] = "git"
            pat["commit"] = o.strip() or None
            rc, o, e = _run("git describe --tags --dirty --always", cwd=pkg)
            pat["describe"] = o.strip() or None
            rc, o, e = _run("git status --porcelain", cwd=pkg)
            lines = [l for l in o.splitlines() if l.strip()]
            pat["n_changes"] = len(lines)
            pat["dirty"] = bool(lines)
            rc, o, e = _run("git diff HEAD", cwd=pkg, timeout=60)
            if rc == 0 and o:
                pat["diff"] = o[:200000]
        else:
            out["git_err"] = (e or "").strip()[:200]
    elif out["vllm"]:
        recs = glob.glob(os.path.join(site, "vllm-*.dist-info", "RECORD"))
        if recs:
            pat = out["patches"]
            pat["mode"] = "wheel-record"
            bad, total = [], 0
            try:
                with open(recs[0], encoding="utf-8") as f:
                    for line in f:
                        parts = line.rstrip("\n").rsplit(",", 2)
                        if len(parts) != 3 or not parts[1].startswith("sha256="):
                            continue
                        rel, want = parts[0], parts[1][len("sha256="):]
                        if not rel.endswith(".py"):
                            continue
                        total += 1
                        p = os.path.join(site, rel)
                        try:
                            with open(p, "rb") as fh:
                                got = base64.urlsafe_b64encode(
                                    hashlib.sha256(fh.read()).digest()).rstrip(b"=").decode()
                            if got != want:
                                bad.append(rel)
                        except Exception:
                            bad.append(rel + " (unreadable)")
            except Exception as e2:
                out["record_err"] = repr(e2)
            pat["modified_files"] = bad[:50]
            pat["checked_files"] = total
print(json.dumps(out))
"""


def probe_version(exe, cwd, container=None):
    """查询 vllm/torch/cuda 版本与安装形态、补丁（目标环境内一次跑完）。"""
    info = {"vllm": None, "torch": None, "cuda": None, "install": {},
            "patches": {"mode": None, "commit": None, "describe": None,
                        "dirty": None, "modified_files": [], "diff": None,
                        "n_changes": None, "checked_files": 0}}
    b64 = base64.b64encode(VERSION_PROBE_CODE.encode("utf-8")).decode("ascii")
    cmd = "%s -c \"import base64;exec(base64.b64decode('%s').decode('utf-8'))\"" % (
        exe or "python3", b64)
    if container:
        cmd = "docker exec %s %s" % (container, cmd)
    rc, out, err = run(cmd, cwd=cwd, timeout=300)
    if rc == 0 and out.strip():
        try:
            d = json.loads(out.strip().splitlines()[-1])
            info["vllm"] = d.get("vllm")
            info["torch"] = d.get("torch")
            info["cuda"] = d.get("cuda")
            info["install"] = d.get("install") or {}
            info["patches"] = d.get("patches") or info["patches"]
            if d.get("err"):
                OUT["errors"].append("import vllm: %s" % d["err"][:200])
            if d.get("git_err"):
                OUT["errors"].append("git 探测: %s" % d["git_err"][:200])
            if d.get("record_err"):
                OUT["errors"].append("RECORD: %s" % d["record_err"][:200])
        except Exception as e:
            OUT["errors"].append("version parse: %r" % e)
    else:
        OUT["errors"].append("版本探测失败: %s" % (err or out).strip()[:200])
    return info


def main():
    cands = scan_native() + scan_docker()
    OUT["candidates"] = []
    for c in cands:
        entry = dict(c)
        entry["environ"] = {k: v for k, v in c.get("environ", {}).items()
                            if re.match(r"^(VLLM_|CUDA_VISIBLE|NCCL_|HF_|HUGGING|TRANSFORMERS_|TORCH_|PYTORCH_)", k)}
        if c["kind"] == "native":
            # native：从 argv 提取 --port（vllm serve 形态），供健康检查选中主实例
            # （bash -c 包装进程无独立 --port token，健康检查失败自然落选）
            argv = c.get("argv") or []
            for i, t in enumerate(argv):
                if t == "--port" and i + 1 < len(argv) and str(argv[i + 1]).isdigit():
                    entry["port"] = int(argv[i + 1])
                    break
                if t.startswith("--port=") and str(t[7:]).isdigit():
                    entry["port"] = int(t[7:])
                    break
        if c["kind"] == "docker":
            meta = c.get("docker_meta") or {}
            ports = [p for p in meta.get("ports", []) if p.get("host_port")]
            entry["port"] = ports[0]["host_port"] if ports else None
            entry["container_port"] = (ports[0].get("container_port")
                                       if ports else None)
            entry["docker_meta"]["env"] = [e for e in meta.get("env", [])
                                           if re.match(r"^(VLLM_|CUDA_VISIBLE|NCCL_|HF_|HUGGING|TRANSFORMERS_|TORCH_|PYTORCH_)", e)]
        OUT["candidates"].append(entry)
    # 选主实例：健康检查通过的优先，其次端口可达的
    best = None
    for c in OUT["candidates"]:
        hc = health_check(c.get("port"))
        c["health_ok"] = hc["health_ok"]
        c["model"] = hc["model"]
        if hc["health_ok"] and best is None:
            best = c
    if best is None and OUT["candidates"]:
        best = OUT["candidates"][0]
    if best is None:
        OUT["found"] = False
        print("DISCOVER_JSON:" + json.dumps(OUT))
        return
    OUT["found"] = True
    OUT["mode"] = best["kind"]
    exe = best.get("exe") or "python3"
    if best["kind"] == "native":
        # exe 用完整路径（/proc/pid/exe），保证探测到 vllm 所在 venv 的版本与补丁
        best["version"] = probe_version(exe, best.get("cwd"))
    else:
        best["version"] = probe_version("python3", None, container=best.get("container"))
    OUT["selected"] = best
    print("DISCOVER_JSON:" + json.dumps(OUT))


main()
'''


def parse_serve_args(argv):
    """从 argv 解析 vllm serve 的键值参数（--flag value / --flag=value / 开关型）。

    兼容 `vllm serve <model> ...`、`python -m vllm.entrypoints.openai.api_server ...`。
    返回 (args_dict, model)；重复出现的键取最后一次。
    """
    args, model = {}, None
    tokens = list(argv or [])
    # 定位 serve 子命令或 api_server 模块
    start = 0
    for i, t in enumerate(tokens):
        if t == "serve" or t.endswith("api_server"):
            start = i + 1
            break
    rest = tokens[start:]
    i = 0
    while i < len(rest):
        t = rest[i]
        if t.startswith("--"):
            if "=" in t:
                k, v = t[2:].split("=", 1)
                args[k] = v
                i += 1
                continue
            k = t[2:]
            if i + 1 < len(rest) and not rest[i + 1].startswith("-"):
                args[k] = rest[i + 1]
                i += 2
            else:   # 开关型
                args[k] = True
                i += 1
        elif not t.startswith("-") and model is None:
            model = t
            i += 1
        else:
            i += 1
    # api_server 形态没有位置参数 model，回退到 --model
    if model is None:
        model = args.get("model")
    return args, model


def extract_port(args) -> int:
    try:
        return int(args.get("port") or DEFAULT_PORT)
    except (TypeError, ValueError):
        return DEFAULT_PORT


def whitelist_view(args: dict) -> dict:
    """白名单参数的结构化视图（api-key 只记录有无，不记值）。"""
    view = {}
    for k in ARG_WHITELIST:
        if k in args:
            v = args[k]
            view[k] = True if v is True else (v if not isinstance(v, str) else _num(v))
    if "api-key" in args:
        view["api-key"] = "<set>"
    return view


def _num(v):
    """尽量转数字，便于后续分析。"""
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return v


def structure_discovery(raw: dict) -> dict:
    """远端事实 -> 结构化引擎档案（入库 bench_runs.engine）。"""
    sel = raw.get("selected") or {}
    args, model_pos = parse_serve_args(sel.get("argv") or [])
    port = sel.get("port") or extract_port(args)
    docker_meta = sel.get("docker_meta") or {}
    env = sel.get("environ") or {}
    if sel.get("kind") == "docker":
        env = {}
        for e in docker_meta.get("env") or []:
            if "=" in e:
                k, v = e.split("=", 1)
                env[k] = v
    version = sel.get("version") or {}
    engine = {
        "found": bool(raw.get("found")) or raw.get("mode") in ("native", "docker"),
        "mode": raw.get("mode"),
        "pid": sel.get("pid"),
        "container": sel.get("container"),
        "argv": sel.get("argv") or [],
        "cmdline_full": _join_argv(sel.get("argv") or []),
        "cwd": sel.get("cwd") or docker_meta.get("working_dir"),
        "exe": sel.get("exe"),
        "port": port,
        "container_port": sel.get("container_port"),
        "base_url": "http://127.0.0.1:%d" % port,
        "health_ok": bool(sel.get("health_ok")),
        "model_served": sel.get("model") or model_pos,
        "args_all": args,
        "args_key": whitelist_view(args),
        "env": env,
        "version": {k: version.get(k) for k in ("vllm", "torch", "cuda")},
        "install": version.get("install") or {},
        "patches": version.get("patches") or {},
        "docker": docker_meta or None,
        "candidates": [
            {"kind": c.get("kind"), "pid": c.get("pid"), "container": c.get("container"),
             "port": c.get("port"), "health_ok": c.get("health_ok"),
             "cmdline_full": _join_argv(c.get("argv") or [])}
            for c in raw.get("candidates") or []
        ],
        "errors": raw.get("errors") or [],
    }
    return engine


def _join_argv(argv):
    try:
        return " ".join(shlex.quote(a) for a in argv)
    except Exception:
        return " ".join(str(a) for a in argv)
