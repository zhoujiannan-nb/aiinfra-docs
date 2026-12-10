# -*- coding: utf-8 -*-
"""vLLM benchmark 包（独立于 collector）：
discovery（实例发现/参数补丁记录）、matrix（场景矩阵：128k 共享前缀 × 新增前缀 × 并发）、
bench_client（目标机在线压测客户端）、charts（TTFT/预填充/decode 速度 SVG 曲线）、
runner（编排落库）。设计见 BENCHMARK.md。
"""