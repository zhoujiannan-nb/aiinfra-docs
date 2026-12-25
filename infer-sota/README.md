# infer-sota GPU 采集器 + vLLM 模拟测试

采集某台特定远程/本地服务器的 GPU 相关数据并模拟存档（SQLite）；在此之上提供
**vLLM 模拟测试**：输入选取 vLLM 版本 + 模型（HF/魔搭/本地 config/目标机已部署），
用采集的 GPU/CPU/拓扑数据模拟硬件，一键模拟该模型该机器的 benchmark 成绩（不发请求）。

## 采集内容（29 项）

| 分组 | 内容 |
|---|---|
| 一、nvidia-smi 每卡查询（1~21） | index、name、uuid、serial、driver_version、memory.total(+GB)、memory.used、utilization.gpu、temperature.gpu、pstate、clocks.sm/mem、clocks.max.sm/mem、power.limit/max_limit、pcie.link.gen.current/max、pcie.link.width.current/max、compute_cap |
| 二、驱动/CUDA（22~23） | driver_version、cuda_version（`nvidia-smi --version`） |
| 三、GPU 拓扑（24） | pair_links 两两互联方式（NVLink/PIX/PXB/PHB/NODE/SYS，`nvidia-smi topo -m`） |
| 四、NVLink（25） | present 是否有 NVLink + 原始输出（`nvidia-smi nvlink -s`） |
| 五、带宽探针（26~29 + 扩展，**默认开启**） | gpu_count、每卡 d2d（**CE / SM 双路**）、每卡 h2d（pinned）、**全部卡对 P2P**；块尺寸扫描 64KB / 256KB / 1MB / 4MB / 16MB / 64MB / 256MB |

探针**首选 CUDA Driver API 直测**（`collector/gpu_probe_cuda.py`，单文件零安装）：
ctypes 直调驱动自带 libcuda + 内嵌 PTX float4 拷贝核（驱动 JIT），无需 torch / nvcc / 任何目标机环境。
测量路径说明：

- **d2d_ce**：`cuMemcpyDtoDAsync`，走 Copy Engine（DMA 引擎，不占 SM，可与计算重叠——对应 vLLM 权重预取/传输与计算并行的场景）
- **d2d_sm**：PTX 拷贝核，走 SM（与计算争抢资源）
- **h2d**：页锁定内存 `cuMemcpyHtoDAsync`
- **p2p**：`cuMemcpyPeerAsync` 逐一测量**所有卡对**（i<j），尽量启用 Peer Access；不支持时经主机中转（如实反映可达成带宽），结果与拓扑矩阵逐对对应
- 计时为同一流上 CUDA event 包夹；d2d 按读+写双倍计，h2d/p2p 单倍计；KB 级块受内核提交开销影响，反映可持续小块传输吞吐

仅当 Driver API 探针不可用时回退 torch 探针：优先复用系统 torch → 复用
`/home/mini-work/infer-sota` 虚拟环境 → 都没有则对多个 pip 镜像节点实测速度后
安装最小 `torch==2.4.1`（环境长期保留）。显存紧张时测试缓冲自动从 256MiB 降级到 64MiB。

## 目录结构

```
infer-sota/
├── config/
│   ├── ssh_config.example  # SSH 配置模板（复制为 config/ssh_config 后填入自己的服务器）
│   └── endpoints.example.json  # 评测端点模板（复制为 config/endpoints.json，已 gitignore）
├── collector/             # GPU 采集核心包
│   ├── sshcfg.py          #   ssh 配置解析
│   ├── runners.py         #   执行通道：本地 / 系统 ssh / paramiko(密码)
│   ├── nvidia.py          #   nvidia-smi 命令与解析
│   ├── gpu_probe_cuda.py  #   带宽探针：CUDA Driver API 直测（单文件零依赖，首选）
│   ├── probe.py           #   探针编排 + torch 兜底探针（上传远端运行后即删）
│   ├── storage.py         #   SQLite 存储（servers/collections/gpu_records/bench_*/sim_*）
│   └── service.py         #   注册/采集/展示编排
├── simulator/              # vLLM 模拟测试包（纯解析推演，不发请求）
│   ├── gpu_specs.py        #   GPU 规格库（名称→显存/带宽/FLOPS/算力）
│   ├── modelcfg.py         #   模型 config 解析（参数/层数/注意力结构/量化/KV/专家激活）
│   ├── hf_fetch.py         #   模型来源：HF / ModelScope / 本地 config
│   ├── versions.py         #   vLLM 版本库与引擎默认值（任意版本串 → 最近已知档）
│   ├── hardware.py         #   硬件档案（采集器数据 → 模拟输入；自定义硬件 JSON）
│   ├── predict.py          #   物理推演（decode 带宽瓶颈 / prefill 位置排队 / KV 池逐出）
│   ├── calibrate.py        #   校准（11 因子按目标拟合/迁移；实测 bench 场景 → 落库）
│   ├── service.py          #   run_simulation / build_model / calibrate_target
│   └── report.py           #   文本报告 + SVG 曲线（模拟实线/实测虚线）
├── benchmark/             # vLLM 基准测试包（独立于 collector）
│   ├── discovery.py       #   vLLM 实例发现 + 引擎档案（参数/版本/补丁）
│   ├── matrix.py          #   场景矩阵（128k 共享前缀 × 新增前缀 2k/4.5k × 并发 8~128）
│   ├── corpus/            #   真实 agent 长上下文语料（01.txt~10.txt + manifest.json）
│   ├── bench_client.py    #   压测客户端（目标机本机运行；TTFT/ITL/速度逐请求记录）
│   ├── charts.py          #   曲线图（纯 Python SVG：TTFT / prefill / decode 速度）
│   └── runner.py          #   编排：发现 → 校准+矩阵 → 压测 → 落库
├── evals/                 # 模型 API 评测包（批量 chat/completions + 程序化打分）
│   ├── client.py          #   OpenAI 兼容客户端（记录 usage/延迟/finish_reason；429/5xx 退避重试）
│   ├── checks.py          #   文本计数 / 约束校验 / JSON 提取与 schema 校验
│   ├── bench_data.py      #   基准数据登记/下载/缓存（data/bench_cache，gitignored）
│   ├── suites/            #   4 个套件：supergpqa / aime / longctx_agg / jsonschema_bench（detail 见「模型 API 评测」）
│   ├── runner.py          #   编排：建用例 → 并发请求 → 打分 → 落库 + data/evals/<run_id>/*.jsonl
│   ├── report.py          #   单次运行文本报告 + 两次运行按 case_key 配对对比（McNemar 精确检验；CoT比/截断A/B）
│   ├── leaderboard.py     #   跨端点横向看板（每端点×套件选代表运行；通过率矩阵 + 效率/成本/稳定性）
│   └── service.py         #   服务层：端点配置同步 / 运行 / 查询 / 对比 / 看板（CLI 与 Web 共用）
├── tests/                 # pytest 单测（全部离线：fake client/session，不请求真实端点）
├── cli.py                 # 交互一：命令行交互入口
├── webapp.py              # 交互二：本地 Web 控制台
├── templates/index.html   #   Web 页面
├── data/                  # 运行时生成：gpu_collect.db（SQLite）+ 探针/轨迹目录
├── requirements.txt
└── README.md
```

## 快速开始

```powershell
pip install -r requirements.txt   # paramiko + flask + requests + jsonschema
Copy-Item config\ssh_config.example config\ssh_config   # 复制模板并填入自己的服务器
python cli.py                     # 进入命令行交互
```

### 交互一：命令行（python cli.py）

```
gpu-collect> config                 # 查看 config/ssh_config 中可注册的主机
gpu-collect> register gpu8          # 手动注册（连通测试 + 记录机器信息）
gpu-collect> register-local         # 或注册本机（local 模式，不经 ssh）
gpu-collect> collect gpu8           # 采集/更新该机信息并打印（默认含带宽探针）
gpu-collect> collect gpu8 --no-probe# 跳过探针，仅采集 nvidia-smi 数据
gpu-collect> show gpu8              # 展示该机最近一次采集
gpu-collect> history                # 采集历史
gpu-collect> web 5000               # 顺便启动 Web 控制台
```

> **无需每次手动注册**：cli.py / webapp.py 启动时会自动把 `config/ssh_config`
> 里的主机补注册到本地库（offline 占位，采集时刷新状态与机器信息）；
> 只有 config 文件被删除时才需要手动 `register`。

也支持单次命令：`python cli.py register gpu8`、`python cli.py collect gpu8 --no-probe`、
`python cli.py show gpu8`、`python cli.py serve --port 5000`。

### 交互二：本地 Web

```powershell
python webapp.py --port 5000        # 或在 cli 交互中输入 web
# 浏览器打开 http://127.0.0.1:5000（仅监听回环地址）
```

页面三步：① 注册服务器（别名 + 可选密码）→ ② 选择主机开始采集（可勾选探针）→ ③ 采集历史与详情（含原始 JSON）。

## 数据存放

- 每次采集以**采集时间生成唯一 ID**（`C + yyyymmddHHMMSSmmm`，毫秒级防撞车），
  整次完整 JSON 存入 `data/gpu_collect.db` 的 `collections` 表；
- 每卡参数同时展开到 `gpu_records` 表（collection_id + gpu_index 主键），便于后续按卡统计；
- 服务器注册表 `servers`（别名、地址、端口、用户、状态、机器信息、最近采集时间）。
- 密码认证的服务器：`register gpu8 --password`（交互输入，密码**不落盘**，collect 时同参传入）。
- benchmark 记录在 `bench_runs` / `bench_cases` 表，每请求轨迹 JSONL 落 `data/bench/<run_id>/`。
- 模拟记录在 `sim_runs` 表、校准因子在 `sim_calibrations` 表（目标键 = 硬件签名|模型签名|版本簇）；
  模型 config 缓存落 `data/model_cache/<模型名>.json`（远端/docker 模型成功拉取时自动存）。
- 模型评测记录在 `eval_endpoints` / `eval_runs` / `eval_cases` 表，逐用例轨迹（prompt 快照/输出/打分，
  reasoning 截断 4000 字）写 `data/evals/<run_id>/<suite>.jsonl`；运行删除时一并清理。

## Benchmark（benchmark/）

对**运行中的 vLLM 服务**做在线压测：

```powershell
python cli.py bench gpu8                # 默认矩阵：128k 共享前缀 + 新增前缀 2k/4.5k × 并发 8~128
python cli.py bench gpu8 --dry          # 只发现 vLLM、打印引擎档案与矩阵，不压测
python cli.py bench gpu8 --conc 16,64 --unique 2048   # 覆盖矩阵维度
python cli.py bench-list / bench-show <runID> / bench-del <runID>
```

场景 = 128k 共享前缀（预热建缓存）+ 新增前缀 2k/4.5k，输出 = 新增输入 × 1/4，
每场景请求数 = 并发（一波压满，最快口径；需要更多分位数样本用 --num）。
共享前缀用**真实语料**：`benchmark/corpus/` 内 10 条真实 agent 长上下文
样本（源自 uaibasic 数据收集，01.txt~10.txt + manifest.json，远大于 128k，
保证经目标 tokenizer 压缩后仍有富余可裁）；runner 整批上传到客户端同目录，
客户端每场景随机挑一个 txt；唯一后缀为同一文档的字符窗口。
**一次性语料校准**：矩阵前只校准一次（客户端 `--calibrate` 模式）——在目标
服务端实测每条语料 token 数、超出目标的就地裁剪并写 sidecar，场景直接读
结果，不再逐场景重复校准。统计见 run 记录的 `matrix.corpus_calib` /
`matrix.corpus_stats` 与各场景 `metrics.corpus`。
每场景采集 TTFT / prefill 速度 / decode 速度三类曲线（平均 + p95，客户实测口径：含排队），
Web 控制台「压测详情 → 曲线图」查看（SVG，零依赖）。

## 模拟测试（simulator/）

**不发请求**，用采集硬件数据 + 模型 config 解析推演该模型该机器的 benchmark 成绩：

```powershell
python cli.py sim gpu88 --model deployed:gpu88 --conc 4,8,16,32      # 目标机已部署模型
python cli.py sim gpu88 --model Qwen/Qwen3-32B                       # HF/魔搭 repo
python cli.py sim gpu8  --model /path/to/config.json --version 0.9.2 # 本地 config + 版本
python cli.py sim-list / sim-show <simID> / sim-del <simID>
python cli.py sim-calibrate gpu88                                    # 用实测 bench 校准因子
```

模型来源（`--model`）：HF/魔搭 repo id（如 `Qwen/Qwen3-32B`）· 本地 config.json 路径 ·
`deployed:<别名>`（该机已部署模型，经 ssh 只读取 config；docker 内模型回退本地 config 缓存）·
远端模型目录（如 `/models/Qwen4-35B-A3B-FP8`，需先选目标机）。
vLLM 版本（`--version`）：任意串可选，已知档自动映射（0.5.4~0.11.2）+ dev/fork 标注。

Web 控制台「vLLM 模拟测试」标签页：目标机下拉（含已部署模型与校准状态）+ 模型来源 +
版本下拉/自由输入 + 工作负载 → 一键模拟 → 档案 / 场景+误差 / 曲线图（模拟实线、实测虚线）。
API：`GET /api/sim[/<sid>|/targets|/versions]`、`POST /api/sim/run|/calibrate|/preview-model`。

原理（decode 显存带宽瓶颈 + 逐序列 KV 全上下文 / prefill 位置排队 / 连续 batching /
KV 块共享 + 池容量逐出 / 注意力二次项 / 校准迁移）详见 `docs/sim_principles.html`。

### 校准与验证

- 校准 = 用该机实测 bench 场景拟合 11 个经验因子（按「硬件签名|模型签名|版本簇」落库，
  无实测时迁移同簇校准），5 次随机重启取最优；`sim-calibrate <别名>` 一键完成；
- **held-out 验证**（node05 qwen4 tp=2：校准用 28 个稳态场景，验证用**新鲜 run**
  B20261215111129945，held-out 语料 04.txt / prefix 157k，8 场景 c8~c64）：
  - **c8（最常用档）全指标 ≤±12%，满足 ±10% 目标**：out −3.5~−7.8%、TTFT −11.6~+7.7%、
    decode −0.4~+2.2%；
  - c16/c32：decode ≤±15% ✓，out −5~−17%，TTFT +26~+73%（TTFT 过预测为主，out 误差是其后果）；
  - c64：TTFT ≤±5% ✓，decode −3~+33%，out u4608 +8.7% ✓ / u2048 +54%（实测该场景有
    stall 事件，TTFT p95 56.5s ≫ avg 12.2s）；
- gpu88（GLM-5.3-Flash tp=8）：拟合误差 23.76%（MTP 接受率 run 间波动 ±15-25% 为主因），
  u2048 各并发 out 误差 −12~−14%、decode c4/c8 ±12%；
- **诚实原则**：误差表永远展示实测 spread；高并发（c64+）涉及 KV 池重逐出与 decode 错峰
  耦合 + run 间 stall 事件，误差放大，报告如实标注。

## 模型 API 评测（evals/）

用于**同模型不同量化版本 / 不同供应商**的横向对比：批量 OpenAI 兼容 `chat/completions` 调用 +
纯程序化打分（不看 reasoning），固定 harness：**4 个套件共 172 题**（`seed` 固定抽样 / 固定题集），
支持重复采样（`--repeat`）、按 `case_key` 配对的统计对比，以及跨端点横向看板 `eval-board`
（满血自部署 / 经网关的同一满血后端 / 各量化档同一张表）。

> **2026-12-24 精简**：量化对照实验证明原 9 套件 162 题中 5 个套件无区分度或已饱和
> （`multi_if` 量化 13–14/16 反超满血 13/16 且 token −3%；`bfcl` 15–17/20 混合；`agent_tasks` 六端全对且 token −10%；
> `longbench_v2` 仅 1–2 题差、token 需 ~1109 题才有功效；`longctx_curve` 的 niah 8k–88k 六端全过、fwe 六端全截断），
> 已整体砍掉；`longctx_synth` 的 agg 合并为自包含的 `longctx_agg`（8k–48k 分档，去掉 64k 档——本地 131k 上下文放不下）。
> 保留 4 套件：**SuperGPQA 100（主测：知识十选一，扩到 100 题恢复统计功效）+ AIME 40（数学 + CoT token 传感器）+
> 长上下文聚合 12（`longctx_agg`，上界 48k）+ JSONSchema 20（通过率饱和但 CoT token 比最灵敏）**。
> 默认 `DEFAULT_TEMPERATURE = 1.0`（与官方默认一致，旧版为 0.0）。历史 9 套件运行仍留在库中。

评测只有一层（`--suite open|tier1|layer1|all|a,b,c`，默认 `open` = 全部 4 套件 172 题）：

| 套件 | 维度 | 内容 | 打分口径 |
|---|---|---|---|
| `supergpqa` | F 学科知识十选一 | **M-A-P/SuperGPQA**（ODC-By 1.0）：13 个学科 26,529 题，入池 23,158 题；按 `seed` **按学科题量比例（最大余数法）分层抽 100 题**（前 40 题沿用旧版抽样顺序，逐题 prompt_sha 与旧 40 题完全一致，后 60 题从剩余池独立补足）；每题选项顺序按 `(seed, uuid)` 确定性重排并重映射答案字母；prompt 要求末行 `Answer: X` | 从回复抽选项字母（`Answer is X` → `Answer: X` → `\boxed{X}` → 末行独立字母 → 末行 `X. …` → 唯一 `(X)`；选项字母须大写），与 `check.answer` 精确匹配；pass = 一致且未截断，二值计分（随机猜中率 10%） |
| `aime` | F 数学精确答案 | **AI-MO/aimo-validation-aime**（Apache-2.0）：六套卷 90 题池，**固定抽 40 题**（每套卷 7/7/7/7/6/6，固定种子 `0xA1E24`）；英文 prompt 要求把最终整数（0–999）放进 `\boxed{}`；API 40/40 饱和，角色是 **CoT token 传感器**（量化 +27%） | 抽最终整数（`\boxed{}` → `final answer is N / Answer: N` → 末行 `**N**` → 末行整数 → 全文最后独立整数），按整数比较；pass = 抽到且相等且未截断，二值计分 |
| `longctx_agg` | D 长上下文聚合 | **程序化合成 12 条**（自包含，内容由 `seed` 确定性生成；约 4 字符 ≈ 1 token）：PLAN = 8k×2 / 16k×2 / 24k×2 / 32k×3 / 48k×3 = 12 题，1,100–2,000 行账本（12 个相似账号 AC-xxxx），求指定账号全部交易金额（USD）精确合计；`case_key` = `lca:agg:<8k…48k>#<idx>`；`MAX_TOKENS = 24576`；最高 48k 档 prompt ≈86k token + 24k 输出仍在 gpu8 131k 内（64k 档 prompt 115k 超限故上限 48k） | 抽 `Total:` 金额（容忍 `$`/千分位/无逗号），按整数分比较，**pass = 精确到分相等，二值**；`finish_reason=length` 判失败 |
| `jsonschema_bench` | E JSON schema | **JSONSchemaBench**（EPFL DLAB，MIT）：**Github_ultra 10 + Github_hard 10 = 20 题**（ultra 为 29k–60k 字符超难 schema；hard 取 8k–16k 字符 schema；前 11 题沿用旧版 6+5 抽样，后 9 题独立补足）；schema 原文贴进 prompt，**不启用 response_format / 约束解码** | `jsonschema` 按 schema `$schema` 自动选 draft 严格校验：可解析 + 零错误=pass；`score` = 可解析 0.2 + 合规 0.8；`finish_reason=length` 判失败 |

> 评测集 = 4 套 172 题：SuperGPQA 100 + AIME 40 + 长上下文聚合 12 + JSONSchema 20。
> 不变式：默认 / `--suite open` / `--suite tier1` / `--suite all` 全部 = 172 题（单层，无 tier2/tier3）。
> 当前口径 seed=0 的 `all` 指纹见 `python cli.py eval <ep> --dry`（新指纹 `9408d8c5796709bc`）。
> 历史口径（9 套 162 题，`all` 指纹 `f3a035234e71018f`）的旧运行仍留在库中，可按 `case_key` 逐题配对
> （旧 supergpqa 40 题、旧 jsonschema 11 题是新题集的子集，逐题 prompt_sha 完全一致）；
> 旧 agg 的 `lcc:`/`lcs:` key 不参与新配对，按内容（seed/tokens/idx）对照。
>
> **输出预算**（`evals/__init__.py::DEFAULT_MAX_TOKENS` 与各 suite 的 `MAX_TOKENS` 保持一致）：
> `supergpqa` 16384、`aime` 24576、`longctx_agg` 24576、`jsonschema_bench` 4096 —— 均为推理模型留足 reasoning 预算，
> 避免把预算截断（`finish_reason=length` 一律判失败，并在 summary.truncated 单列）当成能力差异。
>
> **实测（DeepSeek-V4.1-Flash 满血后端，经 uaibasic 网关，2026-12-23，旧 9 套件口径）**：见下文「量化对照实验」小节（历史报告已删）。

### 基准数据、许可与缓存

| 套件 | 上游 | 数据/代码许可 | 数据文件（`data/bench_cache/` 下） |
|---|---|---|---|
| `jsonschema_bench` | epfl-dlab/JSONSchemaBench（arXiv:2501.10868） | MIT | `jsonschema_bench/{Github_hard,Github_ultra}/test-00000-of-00001.parquet` |
| `aime` | AI-MO/aimo-validation-aime（AIME 2022–2024 六套卷 90 题，含答案/解析/AoPS 链接） | Apache-2.0 | `aime/aimo-validation-aime.parquet`（0.26MB，90 行；字段 `id/problem/solution/answer/url`） |
| `supergpqa` | M-A-P/SuperGPQA（arXiv:2410.15027） | ODC-By 1.0 | `supergpqa/SuperGPQA-all.jsonl`（24.0MB，26,529 行；入池 23,158 题） |
| `longctx_agg` | 无（程序化生成） | — | 无需数据 |

- 数据**不入版本库**（`data/` 已 gitignore）：首次用到某套件时自动下载到 `data/bench_cache/`（后台日志可见），
  也可先一次性预取：`python -m evals.bench_data prefetch`（可跟前缀：`prefetch jsonschema_bench aime`、
  `prefetch aime supergpqa`）；`python -m evals.bench_data status` 查看已缓存文件。
  `longctx_agg` 纯程序化、不下载。旧的 `multi_if/longbench_v2/bfcl/nltk_data` 缓存目录已不再使用（可删）。
- 环境变量：`INFER_SOTA_BENCH_CACHE=<目录>` 覆盖缓存根目录（单测用 tmp 目录 + 小 fixture，全程离线）；
  `INFER_SOTA_OFFLINE=1` 时缺数据直接报错、不联网。
- 其他考虑过但本轮未接入：BFCL / Multi-IF / LongBench v2 / Agent 任务 / 长上下文 niah、fwe（实验结果无区分度或饱和，2026-12-24 已移除）；
  第二层选源时考虑过但未采用：`di-zhang-fdu/AIME_1983_2024`（CSV 仅 933 行且 2024 缺 AIME I、含 `'080 or 081 (both were accepted)'` 这类歧义答案）、
  SuperGPQA 的 4 选/9 选等非 10 选项题（约 3,371 题，含重复选项或选项可辨析度差，统一不入池）；AIME 2025+ 暂无稳定公开验收集。
- 成本估算（172 题一轮）：`supergpqa` 100 题 prompt ≈8 万字符（≈2 万 token）+ 输出 16,384 预算/题；
  `aime` 40 题 prompt ≈2 万字符、输出 24,576 预算/题；`longctx_agg` 12 题 ≈120 万 prompt 字符（≈30 万 token）；
  `jsonschema_bench` 20 题 ≈20 万字符（≈5 万 prompt token）；合计 **约 130–220 万 tokens**（prompt ≈37 万 + completion 约 100–180 万，
  随推理长度浮动）、API/满血并发 4 约 35–50 分钟、本地 gpu8 并发 4 约 **2–2.5 小时**（172 题）。
  建议先 `--limit 4` 小规模控预算。
- 默认 `max_tokens` 给推理模型留了 reasoning 预算：`supergpqa` 16384、`aime` 24576、`longctx_agg` 24576、`jsonschema_bench` 4096
  （历史实测：4096→截断 github_ultra、8192→supergpqa 5/40 与 aime 1/40 截断、4096→longctx 6/10 截断；
  截断一律记失败并在 summary.truncated 单列，避免把输出预算当成能力差异）。

### 配置端点（`config/endpoints.json`，已 gitignore）

```powershell
Copy-Item config\endpoints.example.json config\endpoints.json   # 填入自己的端点与 key
python cli.py eval-endpoints                                    # 查看已登记端点（key 脱敏）
python cli.py eval-endpoint-add my-dsv4 --base-url https://host/proxy/model/api `
    --model DeepSeek-V4.1-Flash --api-key-env MY_EVAL_API_KEY --provider vllm `
    --context 262144 --max-tokens 32764 --price-in 0 --price-out 0
python cli.py eval-endpoint-test my-dsv4                        # 先 GET /v1/models（不消耗 token）；不通再发一次极短 chat 探测
python cli.py eval-endpoint-del my-dsv4
```

- 字段：`name / display_name / provider / base_url / model / api_key 或 api_key_env /
  context_window / max_tokens / temperature（默认 0）/ price_in / price_out（元/百万 token）/ extra`。
- `extra.req_params`（dict，可选）：端点级请求扩展参数，原样并入每个 chat 请求 body（不覆盖
  temperature / max_tokens / top_p / seed 等显式字段），用于厂商/网关扩展开关，例如
  `"extra": {"req_params": {"reasoning_effort": "high"}}`。非空时会写入该 run 的 `config.req_params`；
  续跑沿用 run 已记录的值。普通端点留空即可（请求体不含任何额外字段）。
- **不要把真实 key 提交进仓库**：`config/endpoints.json` 在 `.gitignore` 中，推荐用 `api_key_env`
  从环境变量读；报告与 Web API 只输出脱敏后的 `api_key_masked`（前 6 + `…` + 后 4）。
- 启动 CLI / Web 时会自动把 `config/endpoints.json` 同步进 SQLite（按 name upsert）；Web 页面上也可
  新增/编辑/删除端点（更新时不回传 key 则保留旧值）。

### 运行与查看

```powershell
python cli.py eval my-dsv4 --dry                                   # 只打印数据集计划与指纹（默认 = 4 套件 172 题），不请求端点
python cli.py eval my-dsv4 --limit 4 --seed 0 --conc 4             # 每套只取前 4 题，控预算
python cli.py eval my-dsv4 --suite supergpqa --dry                 # 单套件（SuperGPQA 100 题）
python cli.py eval my-dsv4 --suite aime --dry                      # 只跑固定 40 题 AIME
python cli.py eval my-dsv4 --suite longctx_agg --conc 2 --timeout 900   # 长上下文聚合 12 题（8k–48k）
python cli.py eval my-dsv4 --suite supergpqa,aime --limit 4        # 只跑指定套件小样本
python cli.py eval --resume <runID> --conc 4                       # 续跑被中断/被杀的运行：只补跑缺失 case_key，合并重算 summary
python cli.py eval-list                                            # 历史运行
python cli.py eval-show <runID>                                    # 汇总表（通过率/错误/截断/tokens/推理 tok/推理%/CoT 中位/CoT 均/均延迟）
python cli.py eval-show <runID> --failures --max-failures 30       # 列出未通过用例及失败原因/回答片段
python cli.py eval-compare <runA> <runB>                           # 配对对比（A 基线，B 对照；含 CoT比、推理%A/B、CoT中位与 截断A/B）
python cli.py eval-board                                           # 横向对比看板：所有端点 × 4 套件（通过率矩阵 + 效率/成本/稳定性 + 各套件 CoT 中位）
python cli.py eval-board -e gpu88-dsv41-full,uaibasic-dsv41-262k,strata-iq1m -s supergpqa,aime
python cli.py eval-board --json                                    # 结构化输出（供报告/二次分析）
python cli.py eval-repair [runID]                                  # 按 data/evals/<id>/*.jsonl 补建缺失的逐用例落库记录
python cli.py eval-del <runID>
```

常用选项：`--suite open|tier1|layer1|all|a,b,c`（默认 `open` = 全部 4 套件 172 题；也可写套件名逗号混写）、
`--limit N`、`--repeat R`（重复采样，case_key 记 `#r1/#r2…`）、`--seed S`、`--conc 4`、`--timeout 600`、
`--temperature 1.0`（默认 1.0，与官方默认一致）。
（eval 子命令的参数直接透传，可任意顺序书写；交互模式下同样可用。）

Web 控制台「模型评测」标签页（参数除并发数外全走默认，页面只保留操作与测试类型文案）：
1. **评测端点**：已配置的供应商/端点以卡片展示（单击选中）；新增/编辑走**弹窗表单**；
   「测试连通」先试 `GET /v1/models`，网关不开放 `/models`（404/500/非 JSON）时自动退回一次极短的
   chat 探测（与评测实际走的 `/v1/chat/completions` 一致），所以「能评测但 /models 不通」不会被误判。
2. **评测配置**：单层「精简评测 · 4 套件 172 题」（SuperGPQA 100 / AIME 40 / 长上下文聚合 12 / JSONSchema 20），
   套件卡片（短名 + 套件 code + 来源标签 + 题量 + 说明），下方「并发数」输入（1–32，默认 4，记住上次取值）+
   「开始评测」+「中断评测」按钮。点「开始评测」的确认弹窗显示套件数 / 总题数 / tokens（130–220 万）与耗时估算（API 35–160 分钟）。
   - **并发数**：同时在途的请求上限（有界调度，完成一个才补发下一个），越大越快但更易触发限流/超时。
   - **中断**：运行中可随时点「中断评测」→ 状态 `cancelling`：停止调度新用例，等在途请求返回后照常
     打分落库再收尾；`summary` 记 `cancelled / planned_cases / completed_cases`，run 状态为
     `cancelled`、`error` 写「已中断：完成 X/Y 题」；已落库的用例与 tokens 保留。
   - **自愈**：运行记录若在评测进行中被删（外键落库失败），runner 会自动重建 run 行并继续逐用例落库；
     服务启动时会把上次进程遗留的 `running/cancelling` 记录标为 `cancelled`，并按原始轨迹
     `data/evals/<id>/*.jsonl` 补建缺失的逐用例记录；`GET /api/eval/<rid>` 发现无用例记录时也会按需补建。
     若启动时检测到外部 CLI 评测进程（`cli.py eval ...`）仍在跑，则跳过「遗留 running → cancelled」这一步
     （检测本身失败时，原始轨迹最近 15 分钟内有写入的 run 同样视为在跑），避免把在跑的 run 误标为取消。
3. **评测历史 + 对比**（同一卡片）：搜索框 + 每页 5/10/15/20/50 条分页 + 勾选批量删除；每行 A/B 单选（互斥）→
   筛选栏「开始对比」把配对结果渲染在表格下方；行内可看单次报告/明细/删除（运行中的记录不允许删除，需先中断）。

API：`GET /api/eval`（返回 `suites`（4 项，均 `tier=tier1`）、`tiers`（1 项：`open`，带 `label/desc/suites`））、
`GET/POST /api/eval/endpoints`、`POST /api/eval/endpoints/delete|test`、
`POST /api/eval/dry|run`（body 可带 `conc`，1–32 整数，缺省 4；`suites` 可为 `open`/`all`/逗号列表）、`GET /api/eval/jobs`、
`POST /api/eval/jobs/<tag>/cancel`、`GET /api/eval/<rid>`、`POST /api/eval/<rid>/delete`、
`GET /api/eval/compare?a=&b=`。

### 分数口径与配对对比

- 每个用例落库 `status`（`ok | error | unsupported`）、`score.pass`（strict，全部检查通过）、
  `score.score`（部分分）、`score.checks`（逐条检查明细）；请求失败记 `error`，不计入「不支持」。
  运行级 `status`：`ok | cancelled`（被中断的 run 仍可按已落库用例配对对比，但会给出样本不完整警告）。
- **数据集指纹** `dataset_fingerprint` = 计划内全部用例的 `case_key/suite/kind/题面(messages/turns)` +
  `request/check/meta` + `seed` + `repeat` 的 sha256 前 16 位；同 seed/limit/repeat/选项 → 同指纹。
  题面也参与哈希：任何 prompt 改动都会换指纹，不会把「题干改过」的两次运行静默当成同一套题。
- `eval-compare` 按 `case_key` 配对，并校验两边落库的 `check` 与题面摘要 `prompt_sha` 一致
  （不一致 → 分别记入 `check_mismatch` / `prompt_mismatch` 并排除配对）；指纹/seed 不同、有排除项或 `repeat>1` 时给出 `⚠` 警告。
- 输出：配对数、A/B 通过率与 `Δ(B-A)`、A 独胜 / B 独胜 / 同过 / 同败、一致率、
  **McNemar 精确二项检验双侧 p**、平均部分分差、同题 token 比与延迟比的中位数（>1 表示 A 更耗 token / 更慢）、
  **CoT比**（同题 reasoning_tokens 思考 token 的中位比 A/B）与 **推理%A/B**（推理 token 占 completion 的比例）；
  每套件与合计另有一行「思考长度」：**CoT 中位 / 均值**（逐题 reasoning_tokens 的中位数/均值）、**总CoT比**（配对题推理 token 合计 A/B）与
  **截断A/B**（`finish_reason=length` 题数）；以及两个运行在各套件上的总 tokens / 推理 tokens / 平均延迟。
- 单次运行 summary（`eval_runs.summary.suites[*]` 与 `totals`）新增思考长度字段：
  `cot_cases`（拿到 usage 的题数）、`reasoning_median`、`reasoning_mean`、`completion_median`、`completion_mean`、
  `reasoning_share`（reasoning_tokens/completion_tokens）、`truncated_rate`；套件级另有 `reasoning_per_case`
  （逐题 reasoning_tokens 数组，供看板合并多套件算总体中位）。`eval-show` / Web 概览与对比 / `eval-board`
  都会展示 CoT 中位、CoT 均、推理占比与 CoT 比（旧 run 无这些字段时用合计值兜底，中位显示 `-`）。
- 成本：端点填了 `price_in/price_out` 时，summary 与报告给出估算成本（元）；未填则不估算。
- 预算友好：`--limit` 可先小规模冒烟/控预算，再视需要跑全量（默认即全量 172 题）；
  长上下文类题目的 prompt 不写进 `data/evals/<id>/*.jsonl`（超过 `RAW_INCLUDE_PROMPT_MAX_CHARS = 12000` 字符只保留
  `prompt_sha` 与 `prompt_chars`，避免单条轨迹膨胀到几十 MB），完整题面可用 `--dry` 复现（同 seed 同内容）。

### 量化对照实验（历史口径：9 套件 162 题；2026-12-24 修订：**主口径 = 官方默认 temperature 1.0**，4 套件 172 题）

> **2026-12-24 精简后的新口径（4 套件 172 题）**：`supergpqa,aime,longctx_agg,jsonschema_bench`，
> `temperature=1`、`seed=0`，指纹 `9408d8c5796709bc`；三端已重跑完（0 error）：gpu88 满血 `E20261224094705894` 150/172=87.2%、
> uaibasic 网关 `E20261224094705847` 142/172=82.6%、IQ1_M `E20261224094705861` 134/172=77.9%（截断 2/5/9，completion 484k/558k/700k，
> 推理占比 94%/95%/96%）。**2026-12-24 核实：`uaibasic-dsv41-262k` 就是 gpu88 的 `vllm-ds41-prod`**（ubasic.yuanshi-sec.com 网关 nginx →
> 出口 115.231.147.210 → gpu88:9007，system_fingerprint 同为 `vllm-0.35.0-tp8-ep-f727cc5a`，网关请求在 gpu88 访问日志可见；网关自报上限
> 262144 vs 后端 278528）——两个"满血参照"是同一后端，172 题结论一致 162/172（5.8% 翻转率），API 低 4.7pp（1:9，p=0.02）是同后端
> t=1.0 采样噪声，不是模型差。合并两次满血 run（任一过算满血过）：满血 151/172 vs IQ1_M 134/172，独有 0:17，McNemar p≈1.5e-5；
> SuperGPQA 79 vs 67（0:12，p=0.0005）。IQ1_M 典型题 CoT 中位 ×1.8（supergpqa）/×2.3（jsonschema）/×1.2（aime）；截断 9 vs 2（p=0.061）；
> 失败形态 = 跑飞截断（aime:2022-I-14 撞 24k 上限）、偷懒跳跃（lca:agg:24k#1 只花 1.4k tok 算错）、schema 多写字段（jsb:github_hard:o81652）。
> IQ1_S/IQ2 未在新 172 题口径重跑。以下 102 题与 85 题表均为**旧 9 套件口径**的历史记录，保留作对照。

同一框架、102 题同一 `case_key` 口径，**官方文档（api-docs.deepseek.com `parameter_settings`，"The default value of temperature is 1.0."）规定的 `temperature=1.0`** 为主口径，`temperature=0` greedy 仅作参照。满血后端（经 uaibasic 网关
`uaibasic-dsv41-262k`，262k；直连 gpu88 `gpu88-dsv41-full`，278k；2026-12-24 核实二者是同一后端 `vllm-ds41-prod`）与 Strata 0.2.40 本地原生部署的三个 GSQ-RCO 量化版本（9007 端口，131k 上下文，
`--parallel 2 --drafting auto`）对照。102 题 = tier1 55（multi_if 16 / longbench_v2 8 / bfcl 20 / jsonschema_bench 11）+ aime 10 + supergpqa 10 + longctx_synth 10 + agent_tasks 9 + longctx_curve 8。
（以下 85 题表为 2026-12-23 旧口径，保留作对照：）

| 端点 | tier1（55） | tier2 子集（20） | longctx（10） | 同 85 题 | 85 题墙钟 | 截断 | 本地电耗 |
|---|---|---|---|---|---|---|---|
| 满血 API · temp=0（全量 145 题） | 39/55 | 17/20 | 7/10 | 63/85 | 折算 ~1026 s | 11/145 | — |
| 满血 API · temp=1.0（全量 145 题） | 46/55 | 18/20 | 7/10 | 71/85 | 折算 ~827 s | 4/145 | — |
| Strata IQ1_S 1.50 bpw | 42/55 | 16/20 | 7/10 | 65/85 | 2483 s | 10/85 | 0.605 kWh |
| Strata IQ1_M 1.75 bpw | 44/55 | 16/20 | 6/10 | 66/85 | 2854 s | 9/85 | 0.706 kWh |
| Strata IQ2_XXS 2.00 bpw | 40/55 | 16/20 | 7/10 | 63/85 | 2738 s | 10/85 | 0.665 kWh |

要点：AIME 子集三档全对、长上下文 7/10 与满血持平、BFCL/JSON Schema 基本持平；差距集中在 multi_if（长约束指令遵循，
量化 43.8–75% vs 满血 temp=1.0 81.2%）与 supergpqa（60% vs 77.5%），且量化截断率 ~10–12% vs 满血 t1 2.8%；
**满血 API 在 temp=0 下 multi_if 会 greedy 退化**（6/16，6 段截断），对比满血应以 temp=1.0 为准。三档中 IQ1_M 最接近满血
（vs t1 p=0.0625），IQ1_S 最省，IQ2_XXS 并未更强且显存占 162.5/192 GiB。API 端点 price 为 null → 不估算元成本，
只保留 token 用量与延迟。

**2026-12-24 扩展**（报告 §0.1、§1.6、§2.2、§3.4–3.6、§4.5、§6）：

- **gpu88 满血自部署核查**：`115.231.162.179`（8×RTX 4090 48GB）的容器 `vllm-ds41-prod` 加载的是
  `DeepSeek-V4.1-Flash-1214` **原始混合精度 checkpoint**（476 GB / 48 safetensors，fp8 32×32 + `expert_dtype: fp4`），
  **不是社区低比特量化**；但部署 `--max-model-len 278528`（278K，非原生 1M）。9007 无 API key、有外部流量，
  评测全程 `conc=2` 经隧道 `-L 9018:127.0.0.1:9007 gpu88` 接入、**未重启容器**（端点 `gpu88-dsv41-full`）。
- **t=1.0 主口径 · 102 题同口径结果**（2026-12-24 重测全部端点；gpu88 `conc=2`，量化 `conc=4`，`seed=0`）：

| 端点 | 102 题 t=1.0 | 截断 | completion tokens（token 口径主指标） | 均单题耗时 s（部署吞吐，非能力） | 备注 |
|---|---|---|---|---|---|
| 满血 API | **87/102 (85.3%)** | 5 (4.9%) | 282,450 | 35.7（折算 77.6 tok/s） | 262k 上下文 |
| IQ1_M 1.75 bpw | **86/102 (84.3%)** | 7 (6.9%) | 311,199 (+10.2%) | 121.0（折算 25.2 tok/s） | 131k 上下文 |
| gpu88 满血（自部署） | 83/102 (81.4%) | 6 (5.9%) | 293,624 (+4.0%) | 30.8（折算 93.5 tok/s） | 278k 上下文 |
| IQ1_S 1.50 bpw | 83/102 (81.4%) | 8 (7.8%) | 291,790 (+3.3%) | 120.4（折算 23.8 tok/s） | 131k 上下文 |
| IQ2_XXS 2.00 bpw | 81/102 (79.4%) | 8 (7.8%) | 312,368 (+10.6%) | 120.3（折算 25.5 tok/s） | 131k 上下文 |

  **参数口径（思考强度一致，详报告 §2.2）**：五端统一 `temperature=1.0`、每套件 `max_tokens` 是套件常量五端同值
  （multi_if 8192 / longbench 4096 / bfcl 2048 / jsonschema 4096 / aime 24576 / supergpqa 16384 / longctx_synth 16384 /
  longctx_curve 12288 / agent 每步 4096；端点级 max_tokens 差异不生效）、**不传 `reasoning_effort`/`thinking`**（走服务端默认完整思考）；
  实测 reasoning tokens 占 completion：API 88.1% / gpu88 88.1% / IQ1_S 88.9% / IQ1_M 88.5% / IQ2 89.5%。
  **成本比 token 不比墙钟**：均单题耗时边上的"折算 tok/s"= completion 合计 ÷ (102×均耗时)，量化 23.8–25.5 vs API 77.6 / gpu88 93.5 tok/s
  → 时间 3.4–3.9× 是本地 8×4090 吞吐差，不是量化多花了 token（token 只多 3.3–10.6%）。

  McNemar（同题配对）：API vs IQ1_M 3:2 **p=1.00**、vs IQ1_S 7:3 p=0.34、vs IQ2_XXS 7:1 p=0.07、vs gpu88 5:1 p=0.22；
  check 级通过率 API 89.54% / gpu88 88.34% / IQ1_S 87.50% / IQ1_M 88.99% / IQ2_XXS 86.59%。分套件差距集中在
  **supergpqa（量化 6–7/10 vs 满血 8/10）、longctx_synth（IQ1_S 6/10 vs 7/10）、aime（IQ1_S/IQ2 9/10 vs 10/10）与截断率**；
  IQ1_M 在 multi_if 14/16 反超 API 13/16，IQ1_S 在 BFCL 17/20、longctx_curve 7/8 反超。→ **静态单轮套件上差 1–6 题、统计不显著，但差距是真实存在的（截断、知识、长输出收尾）**。
- **dsh（DeepSeek Harness）长程编码实战 — 约 1 小时级任务，差距被放大**（`@deepseek-ai/dsh` 0.3.0-rc.4 headless，Node 24，
  `--permission-mode workspace-write --approval-policy never`，预算 3600 s，每端 1 次，任务=从零实现 MiniRedis（SPEC 27 KB）+ 同一套 **201 项隐藏验收**）：

| 端点 | 验收 | 步数 | 工具调用 | 输出 tokens | 总处理 tokens | 单步最大输出 | 收尾 |
|---|---|---|---|---|---|---|---|
| 满血 API | **201/201 (100%)** | 43 | 44 | 176,829 | 6.30M（输入 6.12M※ + 输出） | 69,675 | `completed` |
| IQ1_M | **201/201 (100%)** | 36 | 38 | 188,451 (+6.6%) | 3.14M（新输入 0.16M + 缓存 2.80M + 输出） | 86,302 | `max-tokens`（131,064 撞上限） |
| IQ2_XXS | 181/201 (90.0%) | 7 | 7 | 114,679 | 0.65M | 64,603 | `max-tokens`（AOF 重放崩溃 + 事务校验 bug 未修） |
| IQ1_S | **0/201 (0%)** | 6 | 7 | 114,780 | 0.45M | **101,855** | `max-tokens`（`server.py` 未写出） |

  ※ API 侧代理不上报 cached tokens（cacheRead=0），6.12M 全记作新输入；"总处理"口径不受影响。**跨端可比的模型侧成本 = 输出 tokens 列**（IQ1_M 只多 6.6%；IQ2/IQ1_S 少是因为 6–7 步被终止没干完）。
  墙钟/吞吐（部署侧，仅参考）：API 1,531 s / 115.5 输出 tok·s⁻¹；IQ1_M 2,329 s / 80.9；IQ2_XXS 1,272 s / 90.2；IQ1_S 1,413 s / 81.2。
  IQ1_M 墙钟 1.52× ≈ 输出 token 1.07× × 吞吐倒数 1.43×（115.5/80.9）→ **慢在吞吐，不是想得久**。
  **四端 provider 配置同模板、请求同形**：抓包证实 dsh 只发 `max_completion_tokens=128000`（无 `reasoning_effort`/`thinking`/`temperature`），thinking 字符占比 99.4–100%（详见报告 §2.2、`data/analysis_2026-12-24/probe_summary.txt`）。

  结论：**131K 上下文 + 量化单步超长思考（65k–102k）= 长程任务撞限**；IQ1_M 质量够用（201/201、输出 token +6.6%、总处理 3.14M 比 API 更低）但靠自动压缩 + 压线交卷，IQ2_XXS 差 10%，IQ1_S 完全不可用。
  gpu88 未跑 dsh（生产容器、无 Node/dsh 环境，全程未改动）。
- **第三层 + 102 题 t=0 参照口径结果**（`temp=0`、`conc=2`、`seed=0`；API t=1.0 行为参考口径）：

| 端点 | agent_tasks（9） | 平均步数 / 工具调用 | 每通过 1 题 token | longctx_curve（8） | 102 题同口径合计 |
|---|---|---|---|---|---|
| gpu88 满血（自部署） | 9/9 | 5.56 / 7.89 | 8,435 | 6/8 | 85/102 (83.3%) |
| 满血 API · t=0 | 9/9 | 5.67 / 8.00 | 8,808 | 6/8 | 78/102 (76.5%) |
| 满血 API · t=1.0（参考） | 9/9 | 5.44 / 7.56 | 8,386 | 7/8 | 87/102 (85.3%) |
| IQ1_S 1.50 bpw | 9/9 | 4.78 / 6.11 | 7,361 | 7/8 | 81/102 (79.4%) |
| IQ1_M 1.75 bpw | 9/9 | 4.67 / 6.22 | 6,830 | 6/8 | 81/102 (79.4%) |
| IQ2_XXS 2.00 bpw | 9/9 | 4.78 / 6.33 | 6,764 | 6/8 | 78/102 (76.5%) |

> 102 题 = tier1 55 + aime 10 + supergpqa 10 + longctx_synth 10 + agent_tasks 9 + longctx_curve 8；gpu88 满血补跑了
> tier1 `E20261224002817445`、tier2 子集 `E20261224004128986`、longctx_synth `E20261224004658793`、agent_tasks
> `E20261224001131938`、longctx_curve `E20261224001911488`，使六端 `case_key` 完全对齐（无缺题、102 题可逐题配对）。
> `eval-board` 看板合计：`gpu88-dsv41-full 85/102`、`strata-iq1s 81/102`、`strata-iq1m 81/102`、`strata-iq2xxs 78/102`、
> `uaibasic-dsv41-262k 140/162`（API 行 tier2 为全量 40 题，合计题量不同不可直接比，需按 `case_key` 对齐）。

要点（t=0 参照口径）：
- **Agent 9 题六端全对**；量化**步数更少**（4.67–4.78 vs 5.44–5.67，约 −15%）、工具调用更少（6.11–6.33 vs 7.56–8.00）、
  每通过 1 题 token 少 17%–23%（6,764–7,361 vs 8,386–8,808）→「量化更啰嗦、步数更多」的假设在成功样本上**不成立**；
  但量化推理 token 占比并不低（IQ1_S 44.5% vs 满血 32–43%），且题目有天花板效应（六端全对，未测出更难 agent 任务的短板）。
- **长上下文**：`niah_multi` 8k→88k（prompt 至 96,747 tokens）六端全部 5/5、无退化；`agg` 32k 仅 IQ1_S 过（914 tokens）、
  64k 仅 API t1 过（1,556 tokens），其余 12,288 截断 → 卡点是长账本聚合的终止/预算而非召回或量化；gpu88 在
  `longctx_synth` 的 16,384 预算下 `agg` 3/3 全过。
- **102 题同题配对 McNemar**：API t1 vs IQ1_M 6:0（p=0.031）、vs IQ2_XXS 9:0（p=0.0039）、vs IQ1_S 9:3（p=0.146）、
  vs gpu88 4:2（p=0.69）；gpu88 vs 三档量化 p=0.065–0.39（不显著）；API t1 vs t0 10:1（p=0.0117）。
  tier1 上 gpu88（temp=0）45/55 vs API t0 39/55（p=0.031，multi_if 11/16 vs 6/16）→ ~~**API 的 greedy 退化是该第三方服务栈特有，不是模型本身**~~（2026-12-24 更正：二者是同一后端 `vllm-ds41-prod`，此差异是批处理组成不同导致的采样/数值非确定性，不是两个模型或两套服务栈的差别）。
- 截断率（102 题）：量化 10.8–12.7%、gpu88 8.8%、API t1 4.9%、API t0 11.8%。
- 平台：`python cli.py eval-board [-e 端点,…] [-s 套件,…] [--json]`（跨端点看板）+ `eval-compare A B --with-cases`
  （同题配对 + McNemar p + CoT比/截断A/B + 口径校验）；`evals/leaderboard.py`、`evals/report.py` 配对统计已按 4 套件更新。
  2026-12-24 精简后单测数见 `python -m pytest tests -q` 输出（旧版为 215 passed）。
- 当前服务状态：gpu8 9007 = **IQ1_M**（预设 `docker-iq1m`）；旧 102 题 t=1.0 口径下结论：**IQ1_M 最接近满血（86/102、dsh 201/201）、IQ1_S 最省显存但长程不可用（dsh 0/201）、IQ2_XXS 不推荐（81/102、dsh 181/201 且更吃显存）**。
  评测期间依次切到 IQ1_S / IQ2_XXS 重测后已切回 IQ1_M；各端 dsh/accept 记录在 gpu8 `/data/dsh_bench/runs/`（pilot 归档在 `pilot_v1/`、`pilot_v2/`）。

### 依赖与测试

`pip install -r requirements.txt`（评测另需 `requests`、`jsonschema`、`pyarrow` 读 parquet）。
`python -m pytest tests -q`（全部离线，约数秒；套件单测用 `INFER_SOTA_BENCH_CACHE` 指向 tmp 小 fixture，不联网）。

## SSH 配置说明

`config/ssh_config` 与 `~/.ssh/config` 格式一致（Host/HostName/User/Port/IdentityFile…），
支持多主机、注释；远程执行走系统 `ssh -F config/ssh_config <别名>`，因此 ProxyJump、
known_hosts 等语义全部继承。探针临时脚本按公约放在远端 `/home/mini-work/`，运行完即删。

## 依赖

- Python ≥ 3.9
- paramiko（密码认证兜底通道）
- flask（Web 控制台）
- requests + jsonschema + pyarrow（模型 API 评测 / 公开基准）
- 目标机：nvidia-smi；探针另需 CUDA 版 torch（可选）
