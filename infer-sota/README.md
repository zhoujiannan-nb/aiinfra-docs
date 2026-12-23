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
├── evals/                 # 模型 API 评测包（批量 chat/completions + 程序化打分，无 agent loop）
│   ├── client.py          #   OpenAI 兼容客户端（记录 usage/延迟/finish_reason；429/5xx 退避重试）
│   ├── checks.py          #   文本计数 / 约束校验 / JSON 提取与 schema 校验
│   ├── bench_data.py      #   基准数据登记/下载/缓存（data/bench_cache，gitignored）+ nltk punkt
│   ├── vendor/            #   上游评分/规则代码（Multi-IF ifeval.py、BFCL ast_checker.py；许可见 vendor/__init__.py）
│   ├── suites/            #   7 个套件（两层）：第一层 multi_if / longbench_v2 / bfcl / jsonschema_bench；
│   │                      #   第二层 aime / supergpqa / longctx_synth（detail 见「模型 API 评测」）
│   ├── runner.py          #   编排：建用例 → 并发请求 → 打分 → 落库 + data/evals/<run_id>/*.jsonl
│   ├── report.py          #   单次运行文本报告 + 两次运行按 case_key 配对对比（McNemar 精确检验）
│   └── service.py         #   服务层：端点配置同步 / 运行 / 查询 / 对比（CLI 与 Web 共用）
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
纯程序化打分（不看 reasoning），不需要 agent loop；固定 harness（**两层 7 个套件共 145 题**，
`seed` 固定抽样 / 固定题集），支持重复采样（`--repeat`）与按 `case_key` 配对的统计对比。

评测分两层（`--suite` / Web「评测层」选择器）：
- **第一层 `open`**（别名 `tier1`/`layer1`，默认）：4 个公开基准 **55 题**，与原默认/指纹完全一致；
- **第二层 `tier2`**（别名 `layer2`）：AIME 40（固定）+ SuperGPQA 40（按 seed 分层抽样）+ 长上下文合成 10 = **90 题**；
- **`all`** = 7 套 **145 题**（第一层 + 第二层）。

| 套件 | 层 | 维度 | 内容 | 打分口径 |
|---|---|---|---|---|
| `multi_if` | 1 | C 指令遵循 | **Multi-IF**（Meta，cc-by-nc-2.0 数据 / Apache-2.0 代码）：3 轮累积指令 × 8 种语言（en/fr/es/pt/hi/zh/ru/it），每段最多 3 轮、逐轮带真实上下文让模型保持前面所有轮的约束；默认只从**难子集「3 轮且末轮累积 ≥4 条指令」**（约 1,457/4,501 段，各语种 ≥136 段）按语种各抽 2 段 = 16 段（`per_lang` / `hard` 可调） | 官方 IFEval 规则（vendored `ifeval.py`）逐条校验：strict/loose × prompt/instruction 四指标；**pass = 最后一轮累积指令 strict 全满足**（任一有效轮次 `finish_reason=length` 也判失败），`score` = 各轮 overall 均值 |
| `longbench_v2` | 1 | D 长文理解 | **LongBench v2**（THUDM，Apache-2.0）：真实长文四选一（single/multi-doc QA、ICL、对话、代码仓库、结构化数据），默认从 short 档（≤8 万字符/题）按 seed 抽 8 题，官方英文 prompt 模板 | 从回复抽选项字母（`The correct answer is (X)` → `answer is/: X` → 末行独立字母 → 唯一 `(X)`），与标准答案一致=pass（二值 EM）；`finish_reason=length` 记截断失败 |
| `bfcl` | 1 | E 工具调用 | **Berkeley BFCL v4**（Apache-2.0）：multiple 4 / parallel 2 / parallel_multiple 12 / irrelevance 2 = 20 题（**权重偏向最难的 parallel_multiple**；实测 live_multiple 7/7、irrelevance 易过故不占默认名额，可用 `options.bfcl.cats` 加回）；OpenAI `tools` 协议调用，函数名中的 `.` 映射为 `_`（check 内保留映射还原） | 官方 AST checker（vendored）：函数名 + 参数 AST 等价（枚举/类型/必填/多余键），multiple/parallel 按官方语义计数与无序匹配；irrelevance = 不发起任何 `tool_call` 即通过；二值计分；arguments 非合法 JSON/无 tool_call/被截断均不通过 |
| `jsonschema_bench` | 1 | E JSON schema | **JSONSchemaBench**（EPFL DLAB，MIT）：**Github_ultra 6 + 大号 Github_hard 5 = 11 题**（ultra 为 29k–60k 字符的超难 schema，池 17 条；github_hard 取 8k–16k 字符的大号 schema）；schema 原文贴进 prompt，**不启用 response_format / 约束解码**；kubernetes / snowplow / 小号 hard 实测 100% 通过，默认不占名额（可用 `options.jsonschema_bench.cats` 加回） | `jsonschema` 按 schema `$schema` 自动选 draft 严格校验：可解析 + 零错误=pass；`score` = 可解析 0.2 + 合规 0.8；超时/远程 `$ref` 等校验异常记 `unsupported`；`finish_reason=length` 判失败 |
| `aime` | 2 | F 数学精确答案 | **AI-MO/aimo-validation-aime**（Apache-2.0）：AIME 2022–2024 六套卷（I/II × 3 年）共 90 题池，**固定抽 40 题**（每套卷 7/7/7/7/6/6，固定种子 `0xA1E24`，与评测 `seed` 无关——题量有限，固定同一批便于逐题对比）；英文 prompt 要求给出推理并把最终整数（0–999）放进 `\boxed{}` | 从回复抽最终整数（`\boxed{}` → `final answer is N / Answer: N` → 末行 `**N**` → 末行整数 → 全文最后独立整数兜底），按整数比较（容忍前导零 `\boxed{004} == 4`）；pass = 抽到且相等且未截断，二值计分（1.0 / 0.0） |
| `supergpqa` | 2 | F 学科知识十选一 | **M-A-P/SuperGPQA**（ODC-By 1.0）：13 个学科 26,529 题；只保留「恰好 10 个选项、选项互不相同且非空、字母与答案文本一致」的干净题（23,158 题）；按 `seed` **按学科题量比例（最大余数法）分层抽 40 题**（seed=0：Science 15 / Engineering 12 / Medicine 4 / Literature and Arts 2 + 7 个学科各 1）；每题选项顺序按 `(seed, uuid)` 确定性重排并重映射答案字母（消除原始位置偏差）；prompt 要求末行 `Answer: X` | 从回复抽选项字母（`Answer is X` → `Answer: X` → `\boxed{X}` → 末行独立字母 → 末行 `X. …` → 唯一 `(X)`；选项字母须大写，避免 `answer is a fraction` 误抽成 A），与 `check.answer` 精确匹配；pass = 一致且未截断，二值计分（随机猜中率 10%） |
| `longctx_synth` | 2 | D 长上下文检索/聚合 | **程序化合成 10 条**（无外部数据，内容由 `seed` 确定性生成、`case_key` 固定，换 seed 换内容防背答案），约 4 字符 ≈ 1 token：`niah_multi`×4（16k/32k×2/64k）：4 个项目的 6 位验证码藏在 574–2,284 条同格式 Archive note 中，要求按给定顺序给出 4 个 token；`fwe`×3（16k/32k×2）：约 9k–18k 词文档里按固定词频（目标词 ~3.5/3.0/2.5%，其余 47 个词各 ~1.9%）找词频 top3；`agg`×3（16k/32k×2）：1,100–2,200 行账本导出（12 个相似账号 AC-xxxx），求指定账号全部交易金额（USD）精确合计 | `niah`：按「项目名 → 6 位 token」抽 4 对（容忍加粗/反引号；只回 4 行纯 token 时按题序对齐），**pass = 4 个全对，score = 命中数/4**；`fwe`：抽 `TOP3:` 行里的词表单词（兜底从末尾几行收集），**pass = 顺序全对，score = 按位命中数/3**；`agg`：抽 `Total:` 金额（容忍 `$`/千分位/无逗号），按整数分比较，**pass = 精确到分相等，二值**；三者 `finish_reason=length` 一律判失败（score 归零） |

> 评测集 = 第一层 4 个公开基准 16+8+20+11 = **55 题** + 第二层 AIME 40 + SuperGPQA 40 + 长上下文合成 10 = **90 题**，共 **145 题**。
> 不变式：默认 / `--suite open` / 不传 suite = 第一层 55 题（seed=0 指纹仍为 `aff0c3ccdc795d46`，与旧版一致）；
> `--suite tier2` = 90 题（seed=0 指纹 `216a417d81d29e2d`）；`--suite all` = 7 套 145 题。
>
> **实测（DeepSeek-V4.1-Flash，seed=0，运行 `E20261222173253320`，指纹 `aff0c3ccdc795d46`，总 344,626 tokens）**：
> `multi_if` 9/16 **56.2%**、`longbench_v2` 5/8 **62.5%**、`bfcl` 16/20 **80.0%**、`jsonschema_bench` 11/11 **100%**
> → 合计 41/55 **74.5%**（truncated 4，均为 multi_if 里要求 10 bullets / 20 placeholders 的长输出约束轮）。
> 选样过程：全池随机抽样时 multi_if 68.8–81.2%、longbench_v2 37.5%（修 max_tokens 前 3/8 截断）→ 62.5%（0 截断）、
> bfcl 85%、jsonschema_bench 90.9–100%；故默认改为「难子集」抽样（见各套件行内说明）。
> 对当前模型仍偏易的只有 `jsonschema_bench`（ultra 大 schema 也能一次写对，已饱和）与 `bfcl`（parallel_multiple 12 题仍过 8–9 成）；
> 量化/更弱模型上这两个会先掉分。若要继续压低，可 `--limit`/`options` 调 cats 或让 LongBench v2 走 medium/long 档（每题 13 万 / 50 万 token，较贵）。
>
> **第二层尚未实跑**（只做了离线构建与 dry-run 校验）：真实数据下 `aime` 池 90 题 → 固定 40 题（答案 12–928，其中 8 题答案带前导零如 `021`，37 个不同答案），
> `supergpqa` 干净池 23,158 题 → seed=0 抽 40 题覆盖 11 个学科，`longctx_synth` 10 条共约 122 万字符（≈30.5 万 prompt tokens）。
> 首次实跑建议 `python cli.py eval <端点> --suite tier2 --conc 4`（先 `--limit 2` 冒烟）。

### 基准数据、许可与缓存

| 套件 | 上游 | 数据/代码许可 | 数据文件（`data/bench_cache/` 下） |
|---|---|---|---|
| `multi_if` | facebookresearch/Multi-IF（arXiv:2410.15553） | 数据 cc-by-nc-2.0（**仅限内部评测，不得商用**）；代码 Apache-2.0 | `multi_if/multiIF_20241018.csv`（7.4MB，4,501 段×3 轮×8 语）；评分规则来自上游 `ifeval.py`（已 vendored） |
| `longbench_v2` | THUDM/LongBench-v2（arXiv:2412.15204） | Apache-2.0 | `longbench_v2/data.json`（465.5MB，503 题；流式 JSON 解析，首次约 6s） |
| `bfcl` | ShishirPatil/gorilla · BFCL v4（arXiv:2402.01817） | Apache-2.0 | `bfcl/BFCL_v4_{multiple,parallel,parallel_multiple,live_multiple,irrelevance}.jsonl` + `bfcl/possible_answer/*.jsonl` |
| `jsonschema_bench` | epfl-dlab/JSONSchemaBench（arXiv:2501.10868） | MIT | `jsonschema_bench/{Github_hard,Github_ultra,Snowplow,Kubernetes}/test-00000-of-00001.parquet` |
| `aime` | AI-MO/aimo-validation-aime（AIME 2022–2024 六套卷 90 题，含答案/解析/AoPS 链接） | Apache-2.0 | `aime/aimo-validation-aime.parquet`（0.26MB，90 行；字段 `id/problem/solution/answer/url`） |
| `supergpqa` | M-A-P/SuperGPQA（arXiv:2410.15027） | ODC-By 1.0 | `supergpqa/SuperGPQA-all.jsonl`（24.0MB，26,529 行；入池 23,158 题） |
| `longctx_synth` | 无（程序化生成） | — | 无需数据 |

- 数据**不入版本库**（`data/` 已 gitignore）：首次用到某套件时自动下载到 `data/bench_cache/`（后台日志可见），
  也可先一次性预取：`python -m evals.bench_data prefetch`（可跟前缀：`prefetch multi_if bfcl`、
  `prefetch aime supergpqa`）；`python -m evals.bench_data status` 查看已缓存文件。
  第二层新增下载：SuperGPQA 约 24MB、AIME 约 0.3MB；`longctx_synth` 纯程序化、不下载。
- 环境变量：`INFER_SOTA_BENCH_CACHE=<目录>` 覆盖缓存根目录（单测用 tmp 目录 + 小 fixture，全程离线）；
  `INFER_SOTA_OFFLINE=1` 时缺数据直接报错、不联网。
- `multi_if` 需要 `nltk` 的 `punkt/punkt_tab`（校验句数/词数）：由 `bench_data.ensure_nltk()` 下载 zip 解压到
  `<缓存>/nltk_data/`，不写系统目录、不依赖 `nltk.download()`（后者在当前环境被安全策略拦截）。
- 其他考虑过但本轮未接入：IFEval 单列（已饱和）、InFoBench / MT-Bench / ToolBench / τ-bench（需 LLM judge 或环境交互）、
  BFCL `multi_turn_*` / `memory_*` / `web_search_*`（需执行环境）、RULER / LIFBench / MultiChallenge（需额外改造）。
  第二层选源时考虑过但未采用：`di-zhang-fdu/AIME_1983_2024`（CSV 仅 933 行且 2024 缺 AIME I、含 `'080 or 081 (both were accepted)'` 这类歧义答案）、
  SuperGPQA 的 4 选/9 选等非 10 选项题（约 3,371 题，含重复选项或选项可辨析度差，统一不入池）；AIME 2025+ 暂无稳定公开验收集。
- 成本：`longbench_v2` 8 题约 53 万 prompt 字符（≈13 万 token）；`jsonschema_bench` 11 题约 9.5 万字符（≈2.5 万 token）；
  `multi_if` 16 段×3 轮、`bfcl` 20 题都是短请求；实际一轮 55 题约 21 万 prompt + 13 万 completion tokens（其中 reasoning 约 11 万）、
  并发 4 约 9 分钟。建议先 `--limit 4` 小规模控预算。
  **第二层**：`aime` 40 题 prompt 仅约 2 万字符（≈0.5 万 token）但输出预算 16,384/题（要逐步演算）；
  `supergpqa` 40 题约 3 万字符（≈0.8 万 token）；`longctx_synth` 10 条约 122 万字符（≈30.5 万 prompt token：16k×3 + 32k×6 + 64k×1）；
  合计 **约 45–75 万 tokens**（prompt ≈32 万 + completion 约 15–40 万，随推理长度浮动）、并发 4 约 **20–40 分钟**；
  `--suite all` 145 题约 **70–110 万 tokens、25–50 分钟**。
- 默认 `max_tokens` 给推理模型留了 reasoning 预算：`multi_if` 8192、`longbench_v2` 4096、`bfcl` 1024、
  `jsonschema_bench` 4096、`aime` 16384、`supergpqa` 8192、`longctx_synth` 4096（实测 4096→截断 multi_if 4/16 段、
  512→截断 longbench_v2 3/8 题、2048→截断 github_ultra；截断一律记失败并在 summary.truncated 单列，
  避免把输出预算当成能力差异）。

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
- **不要把真实 key 提交进仓库**：`config/endpoints.json` 在 `.gitignore` 中，推荐用 `api_key_env`
  从环境变量读；报告与 Web API 只输出脱敏后的 `api_key_masked`（前 6 + `…` + 后 4）。
- 启动 CLI / Web 时会自动把 `config/endpoints.json` 同步进 SQLite（按 name upsert）；Web 页面上也可
  新增/编辑/删除端点（更新时不回传 key 则保留旧值）。

### 运行与查看

```powershell
python cli.py eval my-dsv4 --dry                                   # 只打印数据集计划与指纹（默认 = 第一层 4 个公开基准 55 题），不请求端点
python cli.py eval my-dsv4 --limit 4 --seed 0 --conc 4             # 每套只取前 4 题，控预算
python cli.py eval my-dsv4 --suite tier2 --dry                     # 第二层 90 题（AIME 40 + SuperGPQA 40 + 长上下文合成 10）
python cli.py eval my-dsv4 --suite tier2 --limit 2 --conc 4        # 第二层冒烟（每套前 2 题）
python cli.py eval my-dsv4 --suite all --limit 10 --seed 0 --conc 4 # all = 7 套 145 题（第一层 + 第二层）
python cli.py eval my-dsv4 --suite multi_if,longbench_v2 --limit 4  # 只跑指定套件小样本
python cli.py eval my-dsv4 --suite aime --dry                      # 只跑固定 40 题 AIME
python cli.py eval-list                                            # 历史运行
python cli.py eval-show <runID>                                    # 汇总表（各套件通过率/平均分/错误/不支持/截断/tokens/推理 tokens/均延迟）
python cli.py eval-show <runID> --failures --max-failures 30       # 列出未通过用例及失败原因/回答片段
python cli.py eval-compare <runA> <runB>                           # 配对对比（A 基线，B 对照）
python cli.py eval-repair [runID]                                  # 按 data/evals/<id>/*.jsonl 补建缺失的逐用例落库记录（不传 runID = 全量扫描）
python cli.py eval-del <runID>
```

常用选项：`--suite open|tier1|tier2|all|a,b,c`（默认 `open` = 第一层 55 题；`tier2` = 第二层 90 题；`all` = 145 题；
也可写套件名或分组名逗号混写）、`--limit N`、`--repeat R`（重复采样，case_key 记 `#r1/#r2…`）、
`--seed S`、`--conc 4`、`--timeout 600`、`--temperature 0`。
（eval 子命令的参数直接透传，可任意顺序书写；交互模式下同样可用。）

Web 控制台「模型评测」标签页（参数除并发数外全走默认，页面只保留操作与测试类型文案）：
1. **评测端点**：已配置的供应商/端点以卡片展示（单击选中）；新增/编辑走**弹窗表单**；
   「测试连通」先试 `GET /v1/models`，网关不开放 `/models`（404/500/非 JSON）时自动退回一次极短的
   chat 探测（与评测实际走的 `/v1/chat/completions` 一致），所以「能评测但 /models 不通」不会被误判。
2. **评测配置**：顶部**评测层选择器**（第一层 · 公开基准 55 题 / 第二层 · 数学·知识·长上下文 90 题 / 全部 145 题，
   记住上次选择到 `localStorage`），下方是当前层的套件卡片（短名 + 套件 code + 来源标签 + 题量 + ≤50 字说明；
   第一层卡片青色边框、第二层卡片青色标签区分），再下方「并发数」输入（1–32，默认 4，记住上次取值）+
   「开始评测」+「中断评测」按钮。点「开始评测」的确认弹窗会按当前层显示套件数 / 总题数 / tokens 与耗时估算，
   POST 的 `suites` 即当前层的 spec（`open` / `tier2` / `all`）。
   - **并发数**：同时在途的请求上限（有界调度，完成一个才补发下一个），越大越快但更易触发限流/超时。
   - **中断**：运行中可随时点「中断评测」→ 状态 `cancelling`：停止调度新用例，等在途请求返回后照常
     打分落库再收尾；`summary` 记 `cancelled / planned_cases / completed_cases`，run 状态为
     `cancelled`、`error` 写「已中断：完成 X/Y 题」；已落库的用例与 tokens 保留（`cancelling` 期间
     不能启动新评测或删除该运行；若中断请求到达时全部用例已完成，按完整 `ok` 记录）。刷新页面会
     自动续上运行中任务的轮询与「中断评测」按钮。
   - **自愈**：运行记录若在评测进行中被删（外键落库失败），runner 会自动重建 run 行并继续逐用例落库；
     服务启动时会把上次进程遗留的 `running/cancelling` 记录标为 `cancelled`，并按原始轨迹
     `data/evals/<id>/*.jsonl` 补建缺失的逐用例记录；`GET /api/eval/<rid>` 发现无用例记录时也会按需补建。
3. **评测历史 + 对比**（同一卡片）：搜索框（ID/端点/模型/套件/通过率/指纹…）+ 每页 5/10/15/20/50 条分页
   + 勾选批量删除；每行 A/B 单选（互斥）→ 筛选栏「开始对比」把配对结果渲染在表格下方；行内可看
   单次报告/明细/删除（运行中的记录不允许删除，需先中断）。

API：`GET /api/eval`（返回 `suites`（7 项，含 `tier` / `tag`）、`tiers`（3 项：`open` / `tier2` / `all`，各带 `label/desc/suites`））、
`GET/POST /api/eval/endpoints`、`POST /api/eval/endpoints/delete|test`、
`POST /api/eval/dry|run`（body 可带 `conc`，1–32 整数，缺省 4；`suites` 可为 `open`/`tier2`/`all`/逗号列表）、`GET /api/eval/jobs`、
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
  （不一致 → 分别记入 `check_mismatch` / `prompt_mismatch` 并排除配对；早期无 `prompt_sha` 的记录退回只比 `check`）；
  指纹/seed 不同、有排除项或 `repeat>1` 时给出 `⚠` 警告，未配对用例不计入统计。
- 输出：配对数、A/B 通过率与 `Δ(B-A)`、A 独胜 / B 独胜 / 同过 / 同败、一致率、
  **McNemar 精确二项检验双侧 p**、平均部分分差、同题 token 比与延迟比的中位数（>1 表示 A 更耗 token / 更慢）、
  以及两个运行在各套件上的总 tokens / 推理 tokens / 平均延迟。
- 成本：端点填了 `price_in/price_out` 时，summary 与报告给出估算成本（元）；未填则不估算。
- 预算友好：`--limit` 可先小规模冒烟/控预算，再视需要跑全量（第一层 55 题 / 第二层 90 题 / 全量 145 题）；
  长上下文类题目的 prompt 不写进 `data/evals/<id>/*.jsonl`（超过 `RAW_INCLUDE_PROMPT_MAX_CHARS = 12000` 字符只保留
  `prompt_sha` 与 `prompt_chars`，避免单条轨迹膨胀到几十 MB），完整题面可用 `--dry` 复现（同 seed 同内容）。

### 依赖与测试

`pip install -r requirements.txt`（评测另需 `requests`、`jsonschema`、`nltk`、`langdetect`，`pyarrow` 读 parquet）。
`python -m pytest tests -q`（全部离线，约数秒；套件单测用 `INFER_SOTA_BENCH_CACHE` 指向 tmp 小 fixture，不联网）。

## SSH 配置说明

`config/ssh_config` 与 `~/.ssh/config` 格式一致（Host/HostName/User/Port/IdentityFile…），
支持多主机、注释；远程执行走系统 `ssh -F config/ssh_config <别名>`，因此 ProxyJump、
known_hosts 等语义全部继承。探针临时脚本按公约放在远端 `/home/mini-work/`，运行完即删。

## 依赖

- Python ≥ 3.9
- paramiko（密码认证兜底通道）
- flask（Web 控制台）
- requests + jsonschema + nltk + langdetect + pyarrow（模型 API 评测 / 公开基准）
- 目标机：nvidia-smi；探针另需 CUDA 版 torch（可选）
