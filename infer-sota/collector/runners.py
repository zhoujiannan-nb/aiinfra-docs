# -*- coding: utf-8 -*-
"""命令执行通道：本地 / 系统 ssh（密钥）/ paramiko（密码）三种。"""
import os
import shutil
import subprocess

# 远端临时脚本目录（GPU 服务器公约：临时脚本统一放 /home/mini-work）
REMOTE_TMP_DIR = "/home/mini-work"


class RunnerError(Exception):
    pass


class LocalRunner:
    """本地执行（采集本机时使用）。"""

    mode = "local"

    def run(self, cmd, timeout=60):
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""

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
                self.alias]

    def run(self, cmd, timeout=60):
        p = subprocess.run(self._args() + [cmd], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""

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
