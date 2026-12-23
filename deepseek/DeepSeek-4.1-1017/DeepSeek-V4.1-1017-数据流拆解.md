# DeepSeek-V4.1-Flash-1017 数据流拆解

> 基于官方 [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) 权重仓库自带的 `inference/model.py`（教学级注释）。
> 1017 = 10 月 17 日快照，和当年 R1-0528 一个命名套路；是 `DeepSeek-V4.1-Flash` 的 minor update——同架构但权重更新过（官方模型卡的 benchmark 两列不同），不是同一份权重。
> 源码位置：本文件夹 `inference/`（官方推理实现）+ `transformers-deepseek_v4/`（注意：这是 HF transformers 里 **V4 代** 的参考实现，`model_type=deepseek_v4`、默认指向 V4-Flash-Base，不是本仓库的 `deepseek_v41`，只能对照 mHC / compressor / indexer 等公共模块）。
> `model.py` 的行号如 [L614](inference/model.py#L614) 均指 `inference/model.py`；kernel 行号单独标注。

# 第 0 部分：设计动机——把"每层都做一遍"的事，变成"全模型做几份"

V4.1-Flash 回答的问题和当年 V3 一样：**怎么在有限资源下做大模型？** 但 V3 时代的答案是"压缩"（MLA 压 KV、MoE 压激活），V4.1 把答案升级成"共享"：凡是每层都在重复做的事情，就只做几份然后全模型共用。省出来的预算花在单通道宽度和上下文长度上。

## 0.1 第一层：注意力范围——不是看完历史，而是"窗口 + 检索"

全量注意力的成本随上下文平方涨。V4.1 让每个 query 只看两类位置：

```
可见位置 = 最近 128 个原始 token（滑窗，每层私有）
         + 512 个"压缩位置"（indexer 从全历史里选出来的）
```

滑窗保证局部连贯，检索保证"该回看的一千个 token 之前的伏笔也能看"。

## 0.2 第二层：连 KV 和索引也共享

更激进的是：压缩 KV 本身不每层算。40 层里只有 **4 层（2/8/14/20）**是"压缩源"，把这 4 层的 KV 按组池化成一份压缩序列，其余层直接读（层 0/1 纯滑窗不读）；索引器也只有 **8 个**，其余层（除层 0/1）的 top-k 选择直接复用。

| 共享对象 | 谁算 | 谁用 |
|---|---|---|
| 压缩 KV | 4 层压缩源 | 层 2–39（层 0/1 纯滑窗不读） |
| 索引 top-k | 8 个索引源层 | 其余 30 层复用（层 0/1 不用） |
| 一级候选块 | 仅层 20 | 仅其后 4 个索引源层（24/28/32/36） |

## 0.3 第三层：省下的预算花在哪

- **残差流 ×4（Hyper-Connections）**：4 条并行副本显式构成"跳 1/2/3 层"的信息通路，Sinkhorn 双随机混合保证守恒；
- **Engram 记忆**：2 张 3.84 亿行的 n-gram 查找表（≈197B 参数），常见搭配直接查表注入残差流；
- **fp4 专家**：557B 专家参数只占 ≈280GB 权重，才装得下"总参 763B、权重 510GB"；
- **512 维 head**：Q/KV 通道是 V3（128 维）的 4 倍宽，单 query 信息量更大。

## 0.4 一张表总结

| 设计 | 解决的问题 | 核心收益 |
|---|---|---|
| 滑窗 128 + 压缩 top-512 | attention O(S²) | 每 query 固定看 640 个位置 |
| 压缩 KV / 索引共享 | KV cache 与索引逐层重复 | cache ≈ V3 的 1/20（见 1.15） |
| Hyper-Connections ×4 | 单条残差路的信息瓶颈 | 显式多层跳跃通路，训练更稳 |
| Engram 2×3.84 亿行 | 词表外的事实记忆 | 查表 O(1) 拿"具体搭配"，不用泛化 |
| fp4 专家 + sqrtsoftplus 路由 | 权重体积 / 激活成本 | 510GB 装 763B，激活 ≈16B |

# 第 1 部分：全链路数据流

## 1.1 总图

![图 1：DeepSeek-V4.1-Flash 架构总图](deepseek_v4_1_architecture.svg)

### 1.1.1 逐行数据流（含精确形状）

> 单序列画法；batch 推理时张量最前面多一维 B。S = 本 chunk 序列长（prefill）或 1（decode），D = 5120。★ = 跨层共享/通信点。

```
"文本 / 图像"
    │ ① tokenizer（BPE）；图像 span 用 image_token_id 占位
    ▼
input_ids [B,S]
    │ ② 查表 embed [129280, 5120]
    ▼
h [B,S,5120]        （图像 span 的行覆盖成 ViT+Aligner 特征，见 1.12）
    │
    │ ★ Engram 注入（仅层 1、14 的 Block 入口前）：
    │    n-gram 哈希查表 → gate·value 加进 h        ← §1.11
    ▼
h → 4 份副本 H [B,S,4,5120]                  Hyper-Connections 展开
    │ pre_mix = one-hot（第一步的恒等混合）
    │
    │  ┌──────────── 重复 40 层：l = 0 … 39 ──────────────────────────────
    │  │
    │  │  H [B,S,4,5120]
    │  │      │ hc_mixes(H) → pre'/post'/comb' 三组系数（给下一个子层用）
    │  │      │ hc_pre：Σ_i pre_mix_i·H_i → x [B,S,5120]   ← 用的是上一层 FFN 留下的系数
    │  │      │ attn_norm  RMSNorm γ[5120]
    │  │      ▼
    │  │  a [B,S,5120]
    │  │      │  ┌────────── Q 路径：低秩 + 宽头 ───────────
    │  │      │  │ wq_a [1280,5120]     → qr  [B,S,1280]    ★ indexer 也借道 qr
    │  │      │  │ q_norm RMS γ[1280]
    │  │      │  │ wq_b [32768,1280]    → q [B,S,64,512]
    │  │      │  │ 尾 64 维 RoPE（YaRN：original 65K × factor 16）
    │  │      │  └──────────────────────────────────────────
    │  │      │  ┌────────── KV 路径：一条 512 维 latent ───
    │  │      │  │ wkv [512,5120]       → kv_norm → latent [B,S,512]
    │  │      │  │ 尾 64 维 RoPE → fp8 量化
    │  │      │  │ ★ 无 kv_b_proj：latent 本身就是 K 和 V
    │  │      │  │ ★ 窗口：写本层 ring buffer（128 槽，每层私有）
    │  │      │  │ ★ 压缩：读 kv_source 层共享 cache（2/8/14/20 层写入）
    │  │      │  │ ★ topk_idxs：8 个 index_source 层算，其余复用
    │  │      │  └──────────────────────────────────────────
    │  │      ▼
    │  │  sparse_attn（64 头并行）
    │  │      kv = [窗口 128 ∥ 压缩 ≤S 个位置]                一条拼接 KV
    │  │      s_h = q_h · kvᵀ / √512 + attn_sink[h]           每头 [B,S,640]
    │  │      O_h = softmax(s_h)[只在 topk_idxs 上] · kv       每头 [B,S,512]
    │  │      逆 RoPE（o 的尾 64 维）→ o [B,S,64,512]
    │  │      分 8 组 → wo_a（块对角，每组 [1024,4096]）→ [B,S,8,1024]
    │  │      flatten → wo_bᵀ [5120,8192] → A [B,S,5120]
    │  │      ▼
    │  │  hc_post：post·A + comb·H → H' [B,S,4,5120]          ← post/comb 本子层自用
    │  │  （本层注意力算出的 pre 系数 = 本层 FFN 的 hc_pre 输入）
    │  │      │ hc_pre(用 attn 的 pre 系数) → ffn_norm RMSNorm
    │  │      ▼
    │  │  b [B,S,5120]
    │  │      │ MoE（层 0-39 全部；MTP 草稿层是 128 选 3）
    │  │      │   scores = √softplus(b·Wgᵀ)        [B·S,384]   ← sqrtsoftplus，V3 是 sigmoid
    │  │      │   choice  = scores + bias（图像 token 换 bias_vl）← bias 只管"选谁"
    │  │      │   top-6 → idx [B·S,6]
    │  │      │   weights = 归一化(scores[idx]) × 1.5          ← 权重用原始分
    │  │      │   y = Σ_{e∈top6} SwiGLU_fp4_e(clamp 10)(b)·w_e  每专家 inter 2304
    │  │      │   M = y + shared_experts(b)
    │  │      ▼
    │  │  hc_post → H'' [B,S,4,5120]
    │  │  （本层 FFN 算出的 ffn_pre 随 H'' 传给下一层 Attention）
    │  │      └──────────────► 下一层
    │  └──────────────────────────────────────────────────────────────
    ▼
hc_pre 收成 1 份 → final RMSNorm γ[5120]
    │ 取每条序列最后 1 个 token
    ▼
H [B,5120]
    │ × headᵀ [129280,5120]（词表并行，all_gather 拼分片）
    ▼
logits [B,129280]
    │ Gumbel-max：argmax(p / E)，E ~ Exp(1)；T=0 时直接 argmax
    ▼
next token [B]

旁路：DSpark 3 层草稿——主干路过层 37/38/39 时存下注意力输入（4 份副本均值），decode 时草拟 5 token（§1.13）
```

几个读图要点：

- **残差流有 4 份**：token 只有一份 embedding，进主循环就复制成 4 条；每个子层前后各做一次"压缩/展开+混合"
- **一条 KV，两个来源**：窗口 KV（每层私有 ring buffer）和压缩 KV（4 层共享 cache）拼成一条 KV 序列，同一次 sparse_attn 消费
- **没有 kv_b_proj**：latent 512 维既是 K（与 q 做内积）也是 V（被加权求和），"存什么就用什么"
- **系数错位**：hc_mixes 算出的 pre 系数给下一个子层用（FFN 的 pre 传给下一层 Attention），post/comb 本子层自用
- **稀疏**：softmax 只在 topk_idxs 指向的位置上算；压缩位置索引加上窗口长度 offset 指向拼接后的 KV
- **层 0、1 无压缩**（compress_ratios=0）：纯滑窗注意力，用基础 θ=10000、无 YaRN

一句话：**token 一份、残差流四份；KV 只有滑窗是每层私有的，压缩 KV 和索引全模型只算 4 份/8 份；专家 fp4、一次点 6 个；输出前词表记忆（Engram）已在层 1、14 注入过两次。**

## 1.2 模型配置速览

| 配置 | 值 | 含义 |
|---|---:|---|
| `dim` | 5120 | 隐藏维 |
| `n_layers` | 40 | 主干层数 |
| `n_heads` | 64 | 注意力头数 |
| `head_dim` | 512 | 每头维度（V3 是 128） |
| `rope_head_dim` | 64 | 每头尾 64 维做 RoPE，448 维 nope |
| `q_lora_rank` | 1280 | Q 低秩压缩维 |
| `o_groups` / `o_lora_rank` | 8 / 1024 | 输出投影分组 LoRA |
| `window_size` | 128 | 滑窗长度（每层私有 ring buffer） |
| `index_topk` | 512 | 每 query 选中的压缩位置数 |
| `kv_source_layers` | [2,8,14,20] | 只有这 4 层算并写压缩 KV |
| `index_source_layers` | [2,8,14,20,24,28,32,36] | 只有这 8 层跑索引器 |
| `candidate_source_layer` | 20 | 一级候选块只在这层算 |
| `candidate_topk_blocks` / `block_size` | 2048 / 8 | 一级选 2048 块 × 每块 8 压缩位置 |
| `compress_ratios` | 前 2 层 0；2–19 层 2；20–39 层 1 | 每 ratio 个 token 池化成 1 个压缩位置 |
| `compress_rope_theta` | 160000 | 压缩位置专用 RoPE（比主 θ 大） |
| `n_routed_experts` / `n_activated_experts` | 384 / 6 | 路由专家 / 每 token 激活 |
| `n_shared_experts` | 1 | 共享专家 |
| `moe_inter_dim` | 2304 | 单专家中间维 |
| `score_func` | sqrtsoftplus | √softplus 路由打分 |
| `route_scale` | 1.5 | 路由权重缩放 |
| `swiglu_limit` | 10.0 | SwiGLU clamp（防 fp4/fp8 溢出） |
| `hc_mult` / `hc_sinkhorn_iters` | 4 / 20 | 残差流副本数 / Sinkhorn 迭代 |
| `engram_layer_ids` | [1, 14] | Engram 注入位置 |
| `engram_num_embeddings` | ≈3.84 亿 × 2 | 两张查找表行数 |
| `engram_compressed_vocab_size` | 99092 | n-gram 用的压缩词表 |
| `original_seq_len` / `rope_factor` | 65536 / 16 | YaRN：65K 训练长度 × 16 → 1M |
| `n_mtp_layers` | 3 | DSpark 草稿层数 |
| `dspark_block_size` | 5 | 每步草拟 5 个 token |
| `dspark_target_layer_ids` | [37,38,39] | 草稿 cross-attend 的主干层 |
| `expert_dtype` | fp4 | 专家权重 e2m1 + e8m0 scale |
| `vocab_size` | 129280 | 词表 |
| `vision_n_layers` | 32 | ViT 层数（patch 14） |

## 1.3 Embedding 与 Hyper-Connections 展开

```
input_ids [B,S]
    │ 查表 embed [129280, 5120]（词表并行）
    ▼
h [B,S,5120]
    │ unsqueeze+repeat → H [B,S,4,5120]      ← 4 条残差副本从这里开始
    │ pre_mix = one-hot（恒等混合）
```

- 代码：[Transformer.forward L1245-L1263](inference/model.py#L1245-L1263)
- 层 1、14 的 Block 在进入主循环**之前**先做一次 Engram 注入（`h = layer.engram(h, …)`），见 1.11
- 层 37/38/39 的注意力输入（4 份副本均值）被存下来给 DSpark 用（[L1267-L1269](inference/model.py#L1267-L1269)）

## 1.4 Attention：Q/KV 路径——没有 kv_b_proj 的「彻底 absorbed」

（`Attention` 类，[L614](inference/model.py#L614)）

V3 的 MLA：KV 压到 512 维 latent，`kv_b_proj` 在线展开成每头 K/V，q 的 nope 部分要先吸收 `W_K`。

V4.1-Flash 的改法：

```
wq_a: 5120 → 1280           q 走低秩，和 V3 一样
wq_b: 1280 → 64 头 × 512    q head 从 128 维 → 512 维（信息通道更宽）
wkv : 5120 → 512            只有 1 个共享 KV latent（num_key_value_heads=1）
                            = 448 nope + 64 rope，kv_norm 后存 cache
```

- **V4.1 没有 `kv_b_proj`**。V3 里 latent 要在线展开成每头的 K/V（`kv_b_proj` 16.8M 参数/层），V4.1 的 query 直接就是 512 维，和 512 维 latent 做内积——"absorbed MLA" 彻底化：cache 里存什么就用什么，"展开"这一步整个消失了
- Q 侧参数与 V3 几乎持平（wq_a+wq_b ≈ 48.5M vs V3 的 48.8M），但省掉了 kv_b_proj 的 16.8M 和展开那步的计算/带宽；代价是 head 变宽后 softmax/加权的激活内存变大——用激活换参数
- `attn_sink`：每头一个可学习标量（[L640](inference/model.py#L640)），加进 softmax

Attention 权重一览：

| 权重 | 形状 | 作用 |
|---|---|---|
| `wq_a` | `[1280, 5120]` | Q 压缩（6.6M） |
| `q_norm` | `[1280]` | RMSNorm on Q latent |
| `wq_b` | `[32768, 1280]` | Q 还原 64 头×512（41.9M） |
| `wkv` | `[512, 5120]` | KV latent 投影（2.6M） |
| `kv_norm` | `[512]` | RMSNorm on KV latent |
| `wo_a` | 8×`[1024, 4096]` | 分组块对角投影（33.5M，bf16） |
| `wo_b` | `[5120, 8192]` | 合并投影（41.9M） |
| `attn_sink` | `[64]` | 每头可学习泄压口 |

## 1.5 每个 query 到底能看见谁

```
可见位置 = 最近 128 个原始 token（窗口 ring buffer，每层私有）
         + index_topk=512 个压缩位置（跨层共享的粗粒度历史）
```

- 代码：[Attention.forward L766-L779](inference/model.py#L766-L779)
- **窗口**：`window_kv_cache [B,128,512]` ring buffer（[L664-L669](inference/model.py#L664-L669)）；prefill 时本 chunk 的 KV 直接当窗口，decode 时每步写一个槽、读整个环（`get_window_topk_idxs` 生成每 query 的窗口索引，[L409-L426](inference/model.py#L409-L426)）
- **压缩位置是什么**：`kv_source_layers`（2/8/14/20）把自己层的 KV 按 `compress_ratio` 分组池化——每 2 个（或 1 个）token 压成 1 个 512 维 latent。`shared_attn.compress_kv` 是单槽：层 2–19 读到的是最近一次 ratio 2 源写的粗粒度历史；层 20 写完后，层 20–39 读的就是它那份 ratio 1 的"全量另存"（覆盖而非叠加）
- **位置编码**：压缩 latent 代表一组 token，RoPE 位置取 `j × ratio`（组首 token 的位置），且用单独的 `compress_rope_theta=160000`（比主 θ 大，因为相邻压缩位置的真实距离更远）
- **索引偏移**：压缩位置的 topk 索引加上"窗口长度"offset（[L777](inference/model.py#L777)），才指向拼接后 KV 序列里的正确位置

## 1.6 Compressor：带门控的池化

（[L429](inference/model.py#L429)）

```
x [B,S,5120] → wkv(x), wgate(x)        各 [B,S,512]，fp32 算
分组：每 ratio 个 token 一组
latent = Σ (kv · softmax(score))       组内 softmax 加权求和 → 1 个 512 维
没凑满一组的尾巴存 kv_state/score_state，decode 时凑满才吐一个
输出前过 RMSNorm；不做 RoPE           ← indexer 要用未旋转的 latent
```

- 代码：[L458-L485](inference/model.py#L458-L485)
- ratio=1 的层（20–39）没有 wgate，直接 `norm(wkv(x))` 逐 token 存——"压缩"退化成另存一份全量
- **不做 RoPE 是刻意的**：indexer 的 key 必须是未旋转形式，Attention 拿到后再旋转（[L750-L764](inference/model.py#L750-L764) 的注释）
- 压缩 KV 的量化粒度是 fp4×16 组（e4m3 scale），索引 key 是 fp4×32 组（e8m0 scale），窗口 KV 是 fp8×128 组——三种缓存三种粒度

## 1.7 Indexer：两级 top-k 选择

（[L488](inference/model.py#L488)）

这是 V3.2 DSA lightning indexer 的升级版，核心变化是**索引也共享**：

```
第一级（candidate，只有层 20 跑，[L584-L611]）：
  index_score 分块（8 个压缩位置/块），每块取最大分
  选 2048 个候选块 → bool mask 存 shared_attn.candidates
  （最新的、没填满的块强制入选——保住最近上下文）

第二级（8 个 index_source 层各自）：
  q = fp4量化(wq_b(qr))  [B,S,32,128]，尾 64 维 RoPE
  k = 从压缩 latent 派生的 index key（只有 owns_k 的 4 个层用 wk+k_norm 算并存 cache）
  score = Σ_h weights_proj(x)·ReLU(q·k/√128)     ReLU 整流 + 32 头加权投票
  候选块之外的位置 −∞ → top-512 → 按位置排序返回
其余 30 层（层 0/1 不用）：直接复用最近一个 index_source 层发布的 topk_idxs
```

- 代码：[Indexer.forward L527-L581](inference/model.py#L527-L581)
- indexer 的 q 从 `qr`（q_lora 输出）来，不另算 q_a——省一次投影
- k 只在 `owns_k` 的层算（4 个 kv_source 层），其余 indexer 读共享 `k_cache`（长度只有 S/ratio）
- 四个运行时共享字段经 `shared_attn`（[SharedAttentionRuntime L1169](inference/model.py#L1169)）传递：`compress_kv` / `index_k` / `topk_idxs` / `candidates`
- 因果在打分阶段处理：query 看不到的压缩位置直接置 −inf

## 1.8 sparse_attn：一条拼接 KV、attn_sink、逆 RoPE、分组输出

```
kv = [窗口 128 ∥ 压缩位置]                    拼成一条 KV（[L778]）
s_h = q_h·kvᵀ/√512 + attn_sink[h]             每头 [B,S,640]
O_h = softmax(s_h)（只在 topk_idxs 上算）·kv   每头 [B,S,512]
    │ 逆 RoPE：o 的尾 64 维反旋转（inverse=True，[L782]）
    │   ——cache 统一存"已旋转"形式，输出侧把 query 的旋转摘掉
    ▼
o [B,S,64,512] → view 8 组 × 4096
    │ wo_a：块对角，每组 4096 → 1024           einsum，每组只看自己的 8 个头
    │ flatten 8192 → wo_b → 5120
    ▼
A [B,S,5120]
```

- kernel：[sparse_attn L392](inference/kernel.py#L392)
- **attn_sink**（[L640](inference/model.py#L640)）：每头一个可学习标量加进 softmax——给"都不选"留泄压口，attention sink 的参数化版本
- **逆 RoPE**：`apply_rotary_emb(..., inverse=True)` 共轭旋转，输出尾部恢复"无位置"状态
- **分组输出投影**：64 头分 8 簇，每簇 8 头共享一个 1024 维瓶颈（75.5M vs 直接 o_proj 的 167.8M，省一半多）；`wo_a` 是块对角所以用 einsum 而不是 Linear（[L784-L789](inference/model.py#L784-L789)）

## 1.9 Hyper-Connections：残差流变成 4 条

（`Block` 类，[L909](inference/model.py#L909)；思路来自 ByteDance hyper-connections，DeepSeek 首次用于主力模型）

V3 的残差流是一条：`h = h + sublayer(norm(h))`。V4.1 把残差流扩成 `hc_mult=4` 条并行副本 `H [B,S,4,D]`，每个子层前后做两次混合：

```
输入 H [B,S,4,5120]
  │ hc_mixes(H) → pre[4] / post[4] / comb[4×4] 三组系数
  │   （H 展平 [B,S,4×5120] → RMS 统计 → 投影 [24 行参数] → 一次产出三组）
  │ hc_pre ：Σ_i pre_i · H_i → x [B,S,5120]      4 份压成子层的 1 份输入
  │ x = sublayer(norm(x))                        注意力或 FFN
  │ hc_post：post·x + comb·H → H' [B,S,4,5120]   扩回 4 份 + 混合旧残差
  ▼
输出 H' [B,S,4,5120]
```

- 代码：[hc_mixes L950](inference/model.py#L950)、[hc_pre L959](inference/model.py#L959)、[hc_post L964](inference/model.py#L964)、[Block.forward L970-L996](inference/model.py#L970-L996)
- 系数不是固定参数，是**从流本身算出来的**：`hc_attn_fn/hc_ffn_fn` 各 [24, 4×5120]（各 491.5K 参数）+ base + scale，一次投影同时产出 pre/post/comb
- `comb` 经过 **Sinkhorn 迭代（20 步）** 变成双随机矩阵——每行每列和为 1：混合是"守恒"的，信号不会被某条副本无限放大（kernel：[hc_split_sinkhorn L465](inference/kernel.py#L465)）
- **错位使用**：本子层算出的 pre 系数给**下一个**子层用（FFN 用本层 Attention 的 `attn_pre`；下一层 Attention 用本层 FFN 的 `ffn_pre`），post/comb 本子层自用——避免"自己混自己"
- 为什么：4 条副本让"跳 1 层、跳 2 层、跳 3 层"的信息通路显式存在（comb 就是通路强度），深层模型的梯度/信息流动不再只靠一条加法高速路。代价：残差流显存 ×4（D=5120 的流变 20480）

## 1.10 MoE：384 专家选 6，fp4 精度

（`Gate`/`Expert`/`MoE`，[L794-L906](inference/model.py#L794-L906)）

```
scores = √softplus(x·Wgᵀ / gate_temp)     sqrtsoftplus：sigmoid/softmax 之外的第三选项
indices = top6(scores + bias)             bias 只影响"选谁"，不影响权重
weights = norm6(scores[gathered]) × 1.5   权重来自原始分数，归一化后 ×route_scale
y = Σ_{e∈top6} Expert_e(x)·w_e + shared(x)
```

- 代码：[Gate.forward L811-L829](inference/model.py#L811-L829)
- **专家是 fp4（e2m1）**：w1/w3/w2 每 32 个元素一个 e8m0 scale（kernel：[fp4_gemm L562](inference/kernel.py#L562)）。557B 专家参数只占 ≈280GB——这是"763B 总参、510GB 权重"的关键
- **SwiGLU 带 clamp**（[Expert L832-L853](inference/model.py#L832-L853)）：`swiglu_limit=10.0`，up 双边截断、gate 只截上界，防 fp4/fp8 溢出
- **图像 token 用独立路由**：`bias_vl` 是第二套 noaux_tc bias，图像 span 内的 token 换用它（`noaux_tc_for_vl`）
- **MTP 层的 MoE 更小**：128 专家选 3（`dspark_n_routed_experts`）
- 激活账：每 token 的 FFN 激活 = (6+1)×35.4M = 248M/层 × 40 层 = 9.9B；对比 V3：(8+1)×(3×7168×2048=44.0M) = 396M/层 × 58 层 = 23.0B——专家更少（6 vs 8）、更小（2304×5120 vs 2048×7168），FFN 激活不到 V3 的一半
- EP 视角：专家按 `n_local_experts = 384/ws` 切到各卡，token 走 all2all（官方单文件实现简化为 each rank 算自己分到的专家 + all_reduce，[L903-L904](inference/model.py#L903-L904)；生产框架是 DeepEP）

## 1.11 Engram：n-gram 检索式记忆

（engram.py 全文 + `Engram`/`ParallelEngramEmbedding`，[L296-L365](inference/model.py#L296-L365)）

这是 V4.1 最"出格"的模块：把一个**不可微的哈希查找表**直接接进残差流。

```
① 压缩词表：129280 个 token → 按归一化文本（NFKC+小写+去音调+空白折叠）折叠 → 99092 个"压缩 id"
   " The"/"the"/"THE" → 同一个 id
② n-gram 哈希：每位置取它和前 3 个 token（4-gram），rolling XOR 乘法哈希：
   h_0 = t·m_1；h_i = h_{i-1} XOR (t·m_{i+1})    逐 lookback 展开成 2/3/4-gram（3 列，无 1-gram）
   每个 (层, gram 长度, 头) 有独立素数桶（倍数由压缩词表大小导出，RNG 种子按层区分）
③ 查表：2 张表（层 1、层 14 各一），每张 ≈3.84 亿行 × 256 维，fp8 存（合计 ≈197B 参数）
   查 24 列（3 个 gram 长度 × 8 头）
④ wkv：24×256=6144 → D×(hc+1)=5120×5    157.3M
   拆成 key [B,S,4,5120] + value [B,S,5120]
⑤ 门控：gate = sigmoid(sign(⟨h, q·k⟩/√D)·√|⟨h,k⟩|)     归一化点积 → 带符号开方 → sigmoid
   h += gate · value                        图像位置 gate=0（不参与 n-gram）
```

- 代码：[Engram.forward L350-L365](inference/model.py#L350-L365)
- 直觉：Engram 是一个**可学习的"搜索引擎缓存"**——训练语料里的常见 n-gram 组合被直接存进表里，推理时命中就把"这个 n-gram 通常接着什么语义"灌进残差流。3.84 亿行意味着它能记住海量具体搭配（人名、代码 API、术语），而不需要 MoE 专家或注意力去"泛化"出这些记忆。代价是表极大但查找 O(1)，且不影响激活 FLOPs（157M 的 wkv 才是每 token 成本）
- 门控按 (token, hc 副本) 逐对归一化（`q_weight·k_weight` 只是逐元素乘的缩放）；decode 时 n-gram 沿 `NgramHashState.cache` 跨步滚动；图像 token 标记为 DEAD，n-gram 永不跨越图像边界

## 1.12 VL：视觉路径

（vision.py / image_processor.py）

```
patch 14×14 → ViT（32 层，dim 1024，wqkv 合一）→ [n_patch, 1024]
Aligner：每 3 行 patch 并 1 行（downsample_ratio 3）+ newline 嵌入 → [n_tok, 5120]
图像 span 在 input_ids 里是 image_token_id 占位（<｜deepseek_image｜>），
forward 里把占位行覆盖成 ViT 特征（merge_image_embeddings，[L1231-L1242]）；
span 首尾/换行用可学习的 image_start/end/newline 嵌入
```

图像 token 对主模型的特殊处理只有两处：MoE 用 `bias_vl` 路由；Engram gate 置 0。注意力、超连接一视同仁。

## 1.13 MTP / DSpark：投机解码

V3 的 MTP 是 1 层草稿；V4.1 叫 **DSpark**，3 层草稿层（mtp.0/1/2）+ 5 token 一组 + 马尔可夫偏置 + 置信度头：

```
主干 forward 时：路过第 37/38/39 层时把"注意力子层的输入"（hc 4 份副本的均值）存下来
main_hidden [B,S,3×5120] → main_proj → main_norm → main_x

草稿（forward_spec，decode 时才跑，[L1278](inference/model.py#L1278)）：
  输入 token = [真 token, noise×4]        （5 个槽，第 0 槽是刚采样出的 token）
  mtp.0 embed → 3 × DSparkBlock
    DSparkAttention（[L1034-L1077]）：除常规滑窗外，还把主干层的注意力输入
    算成 main_kv 存进自己的窗口 cache，草稿 query 对它做注意力
  最后一层 forward_head（[L1140-L1159]）：
    logits[i] += markov_head(已草拟 token)    # 256 秩的词表往返偏置
    逐槽采样出 5 个草稿 token
    confidence = confidence_head([hidden ∥ markov_embed])   # 每槽一个置信分
```

- 代码：[DSparkBlock L1103](inference/model.py#L1103)
- 和 V3.2 的区别：草稿不只看主干隐状态，还用一个**极小的马尔可夫头**（rank 256 的词表往返）直接给"下一个高频 token"加 logit 偏置——高频词走查表，低频词走主干，和 Engram 一个思路在投机层的翻版

## 1.14 采样与输出

```
H'' [B,S,4,5120]
    │ hc_pre 收成 1 份（最后一个 FFN 的 pre_mix）→ final RMSNorm
    ▼
h_final [B,S,5120]
    │ 取每条序列最后 1 个 token → ParallelHead
    │   每卡算 129280/ws 列 logits → all_gather 拼接（[L1010-L1019]）
    ▼
logits [B,129280]
    │ sample（[L1288-L1295]）：p / Exp(1) 再 argmax，等价按概率抽样，无 GPU-CPU 同步
    ▼
next token [B]
```

- embed 和 head 是**两份独立权重**（各 [129280,5120]，不共享——GLM-5.3 同样不共享，config `tie_word_embeddings: false`，两家都不 tie）
- head 权重保持 f32，logits 直接以 fp32 出

## 1.15 KV cache 显存账

每部分的"形状"不同，要分开算：

```
V3 (MLA)：        每层 576 数/token，61 层线性增长

V4.1 窗口：       每层 128 槽 × 512 数，40 层 = 2.6M 数（固定，不随 S 增长）
V4.1 压缩 KV：    4 份共享 cache：
                    层 2/8/14 各 ⌈S/2⌉ 个位置（ratio 2）
                    层 20   S   个位置（ratio 1）
                  → (3·S/2 + S) × 512 = 1280·S 数
V4.1 索引 k：     同 4 层 → (3·S/2 + S) × 128 = 320·S 数
```

以 32K 上下文算总量：

| | V3（61 层 × 576 × 32K） | V4.1（40 层窗口 + 共享压缩/索引） |
|---|---:|---:|
| 数量 | ≈1.15G | 2.6M + 42M + 10.5M ≈ **55M** |
| 倍率 | 1× | **≈1/20** |

1M 上下文时：V4.1 ≈ 2.6M + 1.6G ≈ 1.6G 数（fp8 存储 ≈1.6GB/请求），同口径 V3 要 ≈35GB——这就是"Flash"敢上 1M 上下文的底气。注意三种缓存的量化粒度不同：窗口 fp8-128 组、压缩 KV fp4 值粒度-16 组、索引 key fp4-32 组（上面的 1.6GB 是按 fp8 字节口径；官方单文件实现的 cache buffer 实际是 bf16、inplace 量化后反量化回写，按 buffer 算约 3.2GB）。

# 第 2 部分：和 V3 / V3.2 的对照（演变脉络）

| 机制 | V3 (2024-12) | V3.2-Exp (2025-09) | V4.1-Flash (本文) |
|---|---|---|---|
| KV 压缩 | MLA latent 576 | MLA + DSA top-k 2048 | 滑窗 128 + 压缩 KV top-512 |
| 压缩 KV 本体 | 无 | 无（token 级索引） | **池化 latent（compressor）** |
| 索引共享 | 无 | 每层自己的 indexer | **8:1 共享 + 两级候选** |
| 残差流 | 1 条 | 1 条 | **4 条超连接** |
| 词表外记忆 | 无 | 无 | **Engram 2×3.84 亿行** |
| Q head 维度 | 128+64 | 128+64 | **512（448+64）** |
| 输出投影 | 全矩阵 | 全矩阵 | **8 组 LoRA** |
| 专家精度 | bf16 | fp8 | **fp4** |
| 打分函数 | sigmoid | sigmoid | **sqrtsoftplus** |
| 投机 | MTP×1 | MTP×1 | **DSpark×3 + 马尔可夫头** |
| 总参/激活 | 671B/37B | 671B/– | **763B/≈16B** |

激活参数账（safetensors 索引精确统计，总参数 763.2B）：

```
注意力        126.6M/层 × 40   =  5.1B
hc 系数        1.0M/层  × 40   =  0.04B
MoE 路由      247.7M/层 × 40   =  9.9B      （6 路由 ×35.4M + 共享 35.4M）
Engram wkv    157.3M   × 2     =  0.31B
索引器+压缩器                  ≈  0.07B    （索引器 8×6.1M + 压缩器 4 层 ≈18M）
lm_head                        =  0.66B
────────────────────────────────────────
每 token 激活               ≈ 16.1B    （557B fp4 专家是"存量"，不是"流量"）
```

一句话总结 V4.1 的设计哲学：**把"每层都做一遍"的事（KV、索引、残差混合、记忆）尽量变成"全模型做几份然后共享"，把省下的预算花在单通道宽度（512 维 head）和上下文长度上。**

# 第 3 部分：学习路径建议（按依赖顺序读源码）

1. `inference/model.py` 的 `Transformer.forward`（[L1245](inference/model.py#L1245)）——先看主干骨架：Engram 注入点、hc 展开、层循环、DSpark 旁路
2. `Block`（[L909](inference/model.py#L909)）——超连接怎么包住 attn/ffn，pre 系数怎么错位
3. `Attention`（[L614](inference/model.py#L614)）+ `Compressor`（[L429](inference/model.py#L429)）+ `Indexer`（[L488](inference/model.py#L488)）——本模型的灵魂
4. `kernel.py` 的 `sparse_attn`（[L392](inference/kernel.py#L392)）和 `hc_split_sinkhorn`（[L465](inference/kernel.py#L465)）——两个核心 kernel
5. `engram.py` 全文——哈希查找表怎么接进网络
6. `MoE`/`Gate`（[L794](inference/model.py#L794)）——fp4 专家与 VL 路由
7. `DSparkBlock`（[L1103](inference/model.py#L1103)）——投机解码
8. 注意 `transformers-deepseek_v4/modeling_deepseek_v4.py` 是 HF 的 **V4 代**（`deepseek_v4`）参考实现、不是 V4.1 的（缺 Engram / DSpark / 两级候选 / 共享源，compressor 是 overlap rate 4/128），只能对照 mHC / compressor / indexer 等共通模块；V4.1 的行为以 `inference/model.py` 为准

架构总图见 [deepseek_v4_1_architecture.svg](deepseek_v4_1_architecture.svg)。
