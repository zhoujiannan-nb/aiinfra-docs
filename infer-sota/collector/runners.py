# -*- coding: utf-8 -*-
"""命令执行通道：本地 / 系统 ssh（密钥）/ paramiko（密码）三种。"""
import os
import shutil
import subprocess
import threading
import time

# 远端临时脚本目录（GPU 服务器公约：临时脚本统一放 /home/mini-work）
REMOTE_TMP_DIR = "/home/mini-work"


class RunnerError(Exception):
    pass


def _pump_lines(p, timeout, on_line, idle_timeout=None):
    """读子进程 stdout 逐行回调；返回 (rc, 合并输出)。

    双看门狗防永久阻塞（远端断连后 ssh 可能永远等不到 EOF）：
    - 总死线 timeout：超时杀子进程，返回已收到的输出（rc=-1）；
    - 静默死线 idle_timeout：连续无新行超时同样杀掉（远端卡死可感知）。
    异常（含 Ctrl+C）时杀掉子进程再向上抛。
    """
    chunks = []
    state = {"last": time.time(), "done": False}
    idle = idle_timeout or max(timeout, 60)
    t0 = state["last"]

    def _watch():
        while not state["done"]:
            now = time.time()
            if now - state["last"] > idle or now - t0 > timeout:
                try:
                    p.kill()
                except Exception:
                    pass
                return
            time.sleep(2)

    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    killed = False
    try:
        for line in p.stdout:
            state["last"] = time.time()
            line = line.rstrip("\r\n")
            chunks.append(line + "\n")
            if on_line:
                try:
                    on_line(line)
                except Exception:
                    pass
        rc = p.wait(timeout=30)
    except BaseException:
        killed = True
        try:
            p.kill()
            p.wait(timeout=10)
        except Exception:
            pass
        raise
    finally:
        state["done"] = True
    if killed:
        return -1, "".join(chunks)
    return rc, "".join(chunks)


class LocalRunner:
    """本地执行（采集本机时使用）。"""

    mode = "local"

    def run(self, cmd, timeout=60):
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8",
                             errors="replace")
        try:
            out, err = p.communicate(timeout=timeout)
            return p.returncode, out or "", err or ""
        except subprocess.TimeoutExpired:
            try:
                p.kill()
                out, err = p.communicate(timeout=30)
            except Exception:
                out, err = "", ""
            return 124, out or "", ((err or "")
                                    + "\n[runner: 本地等待超时 %ds]" % timeout).strip()

    def run_stream(self, cmd, timeout=120, on_line=None):
        """流式执行：逐行实时回调 stdout（长任务进度可见），返回 (rc, out, err)。"""
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace")
        rc, out = _pump_lines(p, timeout, on_line, idle_timeout=600)
        return rc, out, ""

    def upload_text(self, text, local_path, remote_path=None, timeout=60):
        """本地模式：把脚本写到本地路径即可。"""
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        with open(local_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return local_path

    def cleanup(self, remote_path):
        try:
            if remote_path and os.path.isfile(remote_path):
                os.remove(remote_path)
        except OSError:
            pass

    def close(self):
        pass

    def describe(self):
        return "local"


class SshRunner:
    """基于系统 ssh.exe + 项目内 ssh 配置文件的远程执行器（密钥认证）。

    好处：完整继承 ssh 配置语义（ProxyJump/代理/known_hosts 等），
    密钥认证失败时会在 stderr 中出现 Permission denied。
    """

    mode = "ssh"

    def __init__(self, alias, config_path, connect_timeout=15):
        self.alias = alias
        self.config_path = config_path
        self.connect_timeout = connect_timeout

    def _args(self):
        ssh_bin = shutil.which("ssh")
        if not ssh_bin:
            raise RunnerError("未找到系统 ssh 命令（Windows 需启用 OpenSSH 客户端功能）")
        return [ssh_bin, "-F", self.config_path,
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"ConnectTimeout={self.connect_timeout}",
                # 应用层探活：长静默会话（压测/校准数分钟无输出）下 NAT/防火墙
                # 可能静默丢弃 TCP，本地 ssh 永远等不到 EOF -> 卡死。30s×4 次无
                # 响应即断定死连并退出，由上层按失败处理。
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=4",
                self.alias]

    def run(self, cmd, timeout=60):
        p = subprocess.Popen(self._args() + [cmd], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8",
                             errors="replace")
        try:
            out, err = p.communicate(timeout=timeout)
            return p.returncode, out or "", err or ""
        except subprocess.TimeoutExpired:
            # 超时不抛异常：杀掉 ssh 并返回已收到的输出（rc=124 语义）
            try:
                p.kill()
                out, err = p.communicate(timeout=30)
            except Exception:
                out, err = "", ""
            return 124, out or "", ((err or "")
                                    + "\n[runner: 本地等待超时 %ds，ssh 已终止]" % timeout).strip()

    def run_stream(self, cmd, timeout=120, on_line=None):
        """流式执行：逐行实时回调 stdout（stderr 并入 stdout），返回 (rc, out, err)。

        远端命令须自带 timeout 硬兜底；本地 timeout 为总死线、idle 为静默死线
        （默认 600s），看门狗超时杀 ssh 并返回已收输出。Ctrl+C 时杀 ssh 向上抛。
        """
        p = subprocess.Popen(self._args() + [cmd], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace")
        rc, out = _pump_lines(p, timeout, on_line, idle_timeout=600)
        return rc, out, ""

    def upload_text(self, text, local_path, remote_path, timeout=60):
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        with open(local_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        # 通过 stdin 管道写远端文件，避免依赖 scp/sftp 子系统
        cmd = f"mkdir -p {REMOTE_TMP_DIR} && cat > {remote_path} && echo __UPLOADED__"
        with open(local_path, "rb") as fin:
            p = subprocess.run(self._args() + [cmd], stdin=fin, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if p.returncode != 0 or "__UPLOADED__" not in (p.stdout or ""):
            raise RunnerError(f"上传脚本失败: {(p.stderr or p.stdout or '').strip()[:300]}")
        return remote_path

    def cleanup(self, remote_path):
        try:
            self.run(f"rm -f {remote_path}", timeout=15)
        except Exception:
            pass

    def close(self):
        pass

    def describe(self):
        return f"ssh:{self.alias}"


class ParamikoRunner:
    """paramiko 远程执行器：用于密码认证（密码不落盘）或系统 ssh 不可用时的兜底。"""

    mode = "ssh"

    def __init__(self, host, port=22, user="root", password=None,
                 identity_file=None, connect_timeout=15):
        try:
            import paramiko
        except ImportError:
            raise RunnerError("密码认证/兜底通道需要 paramiko：pip install paramiko")
        self._host = host
        self.client = paramiko.SSHClient()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kwargs = dict(hostname=host, port=int(port or 22), username=user or "root",
                      timeout=connect_timeout, allow_agent=True,
                      look_for_keys=password is None)
        if password:
            kwargs["password"] = password
        elif identity_file:
            kwargs["key_filename"] = os.path.expanduser(identity_file)
        self.client.connect(**kwargs)

    def run(self, cmd, timeout=60):
        _, stdout, stderr = self.client.exec_command(cmd, timeout=timeout)
        try:
            rc = stdout.channel.recv_exit_status()
        except Exception as e:
            raise RunnerError(f"远程命令超时/中断: {e}")
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        return rc, out, err

    def run_stream(self, cmd, timeout=120, on_line=None):
        """流式执行：逐行实时回调 stdout（stderr 并入 stdout），返回 (rc, out, err)。"""
        _, stdout, _ = self.client.exec_command(cmd, timeout=timeout)
        chan = stdout.channel
        state = {"done": False, "last": time.time()}
        t0 = state["last"]

        def _watch():
            while not state["done"]:
                now = time.time()
                if now - state["last"] > 600 or now - t0 > timeout:
                    try:
                        chan.close()
                    except Exception:
                        pass
                    return
                time.sleep(2)

        threading.Thread(target=_watch, daemon=True).start()
        chunks = []
        try:
            for line in iter(stdout.readline, ""):
                state["last"] = time.time()
                line = line.rstrip("\r\n")
                chunks.append(line + "\n")
                if on_line:
                    try:
                        on_line(line)
                    except Exception:
                        pass
            rc = chan.recv_exit_status()
        except Exception as e:
            raise RunnerError(f"远程命令超时/中断: {e}")
        finally:
            state["done"] = True
        return rc, "".join(chunks), ""

    def upload_text(self, text, local_path, remote_path, timeout=60):
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        with open(local_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        sftp = self.client.open_sftp()
        try:
            try:
                sftp.stat(REMOTE_TMP_DIR)
            except IOError:
                sftp.mkdir(REMOTE_TMP_DIR)
            sftp.put(local_path, remote_path)
        finally:
            sftp.close()
        return remote_path

    def cleanup(self, remote_path):
        try:
            self.run(f"rm -f {remote_path}", timeout=15)
        except Exception:
            pass

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass

    def describe(self):
        return f"ssh(paramiko):{self._host}"
