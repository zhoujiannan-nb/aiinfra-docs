# -*- coding: utf-8 -*-
"""极简 ssh config 解析器（格式与 ~/.ssh/config 完全一致）。"""
import os
import re
from dataclasses import dataclass


@dataclass
class HostEntry:
    alias: str
    hostname: str = ""
    user: str = ""
    port: int = None          # None 表示未显式指定（使用默认 22）
    identity_file: str = ""
    identities_only: bool = False

    @property
    def real_port(self) -> int:
        return int(self.port or 22)


def parse_ssh_config(path) -> dict:
    """解析 ssh 配置文件 -> {别名: HostEntry}

    对齐 ssh 行为:
    - Host 后可跟多个模式（空格分隔）；含 * ? 的通配模式不作为可注册主机
    - 同一别名在多个 Host 块中出现时，先出现的键值优先
    - 键名大小写不敏感；支持 # 注释；Include 行跳过
    """
    entries = {}
    if not path or not os.path.isfile(path):
        return entries
    current = []  # 当前 Host 块命中的精确别名
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if re.match(r"(?i)^include\b", line):
                continue
            parts = line.split(None, 1)
            key = parts[0].lower()
            val = parts[1].strip().strip('"') if len(parts) > 1 else ""
            if key == "host":
                current = [n for n in val.split() if "*" not in n and "?" not in n]
                for n in current:
                    entries.setdefault(n, HostEntry(alias=n))
                continue
            if not current:
                continue
            for alias in current:
                e = entries[alias]
                if key == "hostname":
                    e.hostname = e.hostname or val
                elif key == "user":
                    e.user = e.user or val
                elif key == "port":
                    if e.port is None:
                        try:
                            e.port = int(val)
                        except ValueError:
                            pass
                elif key == "identityfile":
                    if not e.identity_file:
                        e.identity_file = os.path.expanduser(val)
                elif key == "identitiesonly":
                    e.identities_only = e.identities_only or val.lower() in ("yes", "true")
    return entries
