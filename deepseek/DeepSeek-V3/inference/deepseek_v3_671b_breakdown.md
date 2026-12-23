# DeepSeek-V3 671B 模型拆解（数据流图版）

# 第 0 部分：设计动机——在有限资源下做“大而强”的模型

DeepSeek-V3 要回答的核心问题不是“怎么把参数堆到 671B”，而是：

> 在有限的训练和推理资源下，怎么同时拿到大容量和强能力？

它的答案可以拆成三层。

## 0.1 第一层：容量大，但不每次激活全部参数（MoE）

普通 Dense 模型每个 token 都经过同一套 FFN。想增加容量，通常要把 FFN 做大；FFN 越大，每个 token 的计算量也越大。

DeepSeek-V3 换成稀疏激活：

- 256 个路由专家（routed experts）
- 每个 token 只选 top-8
- 另有 1 个始终激活的共享专家（shared expert）

| 指标 | 值 |
|---|---:|
| 总参数 | 671B |
| 每 token 激活 | ≈37B |
| 路由专家 | 256，选 8 |
| 共享专家 | 1，始终激活 |

不同 token 可以选择不同专家，形成不同的计算路径：

```
Token A → 专家 3, 8, 15, …
Token B → 专家 2, 9, 21, …
```

所以 MoE 的关键不是“少算”，而是：

> 用稀疏激活，换取更大的参数容量。

需要强调：256 个专家不等于 256 种人工规定的能力。专家具体学到什么，是训练过程中形成的（见 1.11 与 0.3）。

## 0.2 第二层：长上下文不被 KV Cache 拖垮（MLA）

普通 MHA 会缓存每个 token 的完整 K/V：

```
M_KV ∝ L × T × H_KV

L     = 层数
T     = 历史 token 数
H_KV  = 每 token 每层的 KV 大小
```

上下文越长，cache 线性增长；并发越高，显存压力越大。

MLA 把每层每 token 的缓存压成：

```
c_kv' [B,T,512] + k_pe' [B,T,64] = 576 个数
```

对比 naive 口径：

| 口径 | 每 token 每层 | 61 层 bf16 | 压缩比 |
|---|---:|---:|---:|
| 概念：128 头 × (128 K + 128 V) + 64 | 32,832 | ≈3.82 MiB | ≈57× |
| 代码：k_pe 按头展开 | 40,960 | ≈4.77 MiB | ≈71× |
| MLA absorb | 576 | ≈68.6 KiB | 1× |

直接意义：

- 同样显存，可以容纳更多并发请求；
- 同样请求，可以支持更长上下文；
- 降低推理服务的 KV Cache 显存压力。

所以 MLA 不只是数学压缩，它直接影响部署成本和服务吞吐（见 1.5–1.8、2.5）。

## 0.3 第三层：压缩和稀疏之后，能力靠什么保住

压缩结构本身不保证效果，关键是训练让模型学会使用这些结构。

**① 低秩表示是学出来的**

MLA 的 512 维 latent 不是把 32768 个数随便截断，而是训练出的压缩：

```
X → C_KV → K, V
```

投影矩阵和 latent 都参与训练，模型会尽量让压缩表示保留 attention 需要的信息。但低秩可能有信息损失，是否够用要靠训练和评测验证，不是数学上完全无损。

**② 专家分工是训练形成的**

路由器学习：

```
X → Router → Top-K
```

被选中的专家通过反向传播更新参数，逐渐形成不同的特征变换。不是人工规定“专家 1 管数学、专家 2 管代码”，而是训练中涌现的专业化倾向。

**③ 共享专家保留通用能力**

如果只有路由专家，不同 token 可能完全走不同路径。共享专家提供一条所有 token 都经过的 FFN，帮助保留通用特征处理能力。

**④ 训练体系决定最终能力**

DeepSeek-V3 不只是架构创新：预训练约 14.8T tokens，之后还有监督微调、强化学习等阶段。架构提供效率，训练决定模型最终学到什么。

## 0.4 一张表总结

| 设计 | 解决的问题 | 核心收益 |
|---|---|---|
| MLA | KV Cache 太大 | 降低推理显存，支持更长上下文 / 更高并发 |
| MoE | 每 token 计算量太大 | 增大总参数容量，同时稀疏激活 |
| 训练体系 | 高效架构如何获得强能力 | 学出有效压缩、专家分工和推理能力 |

# 第 1 部分：全链路数据流

## 1.1 总图

![图 1：DeepSeek-V3 671B 架构总图](deepseek_v3_architecture.svg)

### 1.1.1 逐行数据流（含精确形状）

> 单序列画法；batch 推理时张量最前面多一维 B。N = 本次输入的 token 数，S = 批内序列数，T = 注意力可见长度（已缓存 + 当前 chunk）。图中 `W_K_h` / `W_V_h` 是 `wkv_b [32768,512]` 重排成 `[128,256,512]` 后每个头的切片。

```
"文本"
    │ ① apply_chat_template → tokenizer（BPE）
    ▼
input_ids [N]                          ← 模型输入：整数 token id
    │ ② Embedding 查表 E [129280, 7168]
    ▼
h₀ [N, 7168]
    │
    │  ┌──────────── 重复 61 层：l = 0 … 60 ─────────────────────────────
    │  │
    │  │  h_{l,0} [N,7168]
    │  │      │ attn_norm  RMSNorm γ[7168]
    │  │      ▼
    │  │  a [N,7168]
    │  │      │
    │  │      │  ┌────────── Q 路径：低秩投影 + 分头 ──────────────
    │  │      │  │ wq_a [1536,7168]        → q_lat  [N,1536]
    │  │      │  │ q_norm RMSNorm γ_q      → q_lat' [N,1536]
    │  │      │  │ wq_b [24576,1536]       → q      [N,24576]
    │  │      │  │ view(N,128,192)         ★ 128 头 × 192 维
    │  │      │  │ split([128,64])
    │  │      │  │   q_nope [N,128,128]    ← 内容，不旋转
    │  │      │  │   q_pe   [N,128,64]     ← 位置，RoPE → q_pe'
    │  │      │  └─────────────────────────────────────────────
    │  │      │
    │  │      │  ┌────────── KV 路径：压缩，不分头 ─────────────
    │  │      │  │ wkv_a [576,7168]        → kv_a [N,576]
    │  │      │  │ split([512,64])
    │  │      │  │   c_kv [N,512] → kv_norm → c_kv'
    │  │      │  │        └── 写 kv_cache [B,T,512]
    │  │      │  │   k_pe [N,64]  → RoPE   → k_pe'
    │  │      │  │        └── 写 pe_cache [B,T,64]
    │  │      │  │ ★ 128 个头共用同一份 c_kv' / k_pe'
    │  │      │  └─────────────────────────────────────────────
    │  │      ▼
    │  │  Attention（128 头，absorb；每个头 h 独立算）
    │  │      q_abs_h = q_nope_h · W_K_h              [N,512]
    │  │      s_k     = q_abs_h · kv_cacheᵀ            [N,T]
    │  │      s_p     = q_pe'_h · pe_cacheᵀ            [N,T]
    │  │      A_h     = softmax((s_k+s_p)·scale + mask) [N,T]
    │  │      o_h     = A_h · kv_cache                 [N,512]
    │  │      out_h   = W_V_h · o_h                    [N,128]
    │  │      │ 128 头 concat → O [N,16384]
    │  │      │ · woᵀ [7168,16384]
    │  │      ▼
    │  │  A [N,7168]
    │  │      │ (+) ◄── h_{l,0}                        ← 残差 1
    │  │      ▼
    │  │  h_{l,1} [N,7168]
    │  │      │ ffn_norm  RMSNorm γ[7168]
    │  │      ▼
    │  │  b [N,7168]
    │  │      │
    │  │      ├─ l = 0,1,2：Dense FFN ───────────────────────────
    │  │      │     g = b·w1ᵀ [18432,7168] → SiLU
    │  │      │     u = b·w3ᵀ [18432,7168]
    │  │      │     F = SiLU(g) ⊙ u                [N,18432]
    │  │      │     M = F·w2ᵀ [7168,18432]         [N,7168]
    │  │      │
    │  │      └─ l = 3…60：MoE ──────────────────────────────────
    │  │            Gate：
    │  │              scores = b·Wgᵀ [256,7168]        [N,256]
    │  │              sigmoid + bias（仅 671B）
    │  │              8 组 × 32：组内 top-2 求和 → 选 top-4 组
    │  │              全局 top-8 → idx [N,8]，w [N,8] × 2.5
    │  │            共享专家：
    │  │              z = SwiGLU_2048(b)              [N,7168]
    │  │            路由专家（256 个，每 token 只算 8 个）：
    │  │              每个专家 w1/w3 [2048,7168]，w2 [7168,2048]
    │  │              h_e = SiLU(b_e·w1ᵀ) ⊙ b_e·w3ᵀ    [N_e,2048]
    │  │              y_e = h_e·w2ᵀ                    [N_e,7168]
    │  │              y[idx] += y_e × w
    │  │            M = y + z                          [N,7168]
    │  │      ▼
    │  │  h_{l,2} = h_{l,1} + M [N,7168]              ← 残差 2
    │  │      │
    │  │      └──────────────► 下一层
    │  └───────────────────────────────────────────────────────────────
    ▼
h₆₀,₂ [N,7168]
    │ final RMSNorm γ[7168]
    ▼
h_final [N,7168]
    │ 取每条序列最后 1 个 token
    ▼
H [S,7168]
    │ · W_headᵀ   W_head [129280,7168]（与 embedding 不共享）
    ▼
logits [S,129280]
    │ ① ÷T   ② softmax → p   ③ argmax(p / E)，E ~ Exp(1)
    ▼
next token [S]
```

几个读图要点：

- **Q 的分头**：`q [N,24576]` → `view(N,128,192)`，每头 192 = 128 `nope` + 64 `rope`
- **KV 不分头**：`c_kv [N,512]` + `k_pe [N,64]` 是所有头共用的一份压缩表示，写进 cache
- **每个头的 K/V**：用该头自己的 `W_K_h` / `W_V_h` 从 `c_kv'` 现投，不单独缓存
- **Attention**：`scores_h` 是 `[N,T]`，128 个头并行；`mask` 只在 prefill 的 `j > i` 位置加 `−∞`
- **MoE**：只有 `l ≥ 3` 的 58 层走 MoE；每 token 从 256 个专家里选 8 个，再叠加 1 个共享专家
- **残差**：两个子层各一条，`h_{l,1}`、`h_{l,2}` 的形状始终是 `[N,7168]`

一句话：**Embedding → 61 个 pre-norm Block（前 3 层 Dense、后 58 层 MoE）→ 最终 norm → 只对末位 token 做 lm_head**。

## 1.2 模型配置速览

| 配置 | 值 | 含义 |
|---|---:|---|
| `dim` | 7168 | 隐藏维 |
| `n_layers` | 61 | Transformer 层数 |
| `n_dense_layers` | 3 | 前 3 层用普通 MLP，其余用 MoE |
| `n_heads` | 128 | 注意力头数 |
| `vocab_size` | 129280 | 词表大小 |
| `inter_dim` | 18432 | Dense MLP 中间维 |
| `moe_inter_dim` | 2048 | 单个专家的中间维 |
| `n_routed_experts` | 256 | 路由专家总数 |
| `n_shared_experts` | 1 | 共享专家个数 |
| `n_activated_experts` | 8 | 每个 token 激活的专家数 |
| `n_expert_groups` | 8 | 专家分组数 |
| `n_limited_groups` | 4 | 每个 token 最多选几组 |
| `route_scale` | 2.5 | 路由权重缩放 |
| `score_func` | sigmoid | 路由打分函数 |
| `q_lora_rank` | 1536 | Q 的低秩压缩维度 |
| `kv_lora_rank` | 512 | KV 的压缩维度 |
| `qk_nope_head_dim` | 128 | 每头不含位置编码的 QK 维 |
| `qk_rope_head_dim` | 64 | 每头携带 RoPE 的 QK 维 |
| `v_head_dim` | 128 | 每头 V 维 |
| `dtype` | fp8 | 权重以 FP8 存储 |

注意：config 里没写 `max_seq_len`，所以用的是 `ModelArgs` 默认值 **16384**。模型本身支持 128K，要跑长上下文需在 JSON 里加 `"max_seq_len": 131072`。

## 1.3 Embedding

```
input_ids [N]
    │ 查表 E [129280, 7168]
    ▼
h₀ [N, 7168]
```

- 代码：[ParallelEmbedding](model.py#L89)
- TP 时按**词表维**切分：每卡只存 `129280 / TP` 行，查表后 `all_reduce` 得到完整 hidden
- 与 Qwen 不同，**`lm_head` 和 embedding 不共享权重**

## 1.4 RMSNorm 与残差（pre-norm）

```
h_{l,0} [N, 7168]
    │ 逐行：rms(x) = √(mean(x²) + ε)，ε = 1e-6
    ▼
x / rms(x) [N, 7168]
    │ ⊙ γ    γ [7168]
    ▼
RMSNorm(x) [N, 7168]
```

每个 Block 的结构是标准 pre-norm：

```
h_{l,1} = h_{l,0} + MLA( RMSNorm(h_{l,0}) )
h_{l,2} = h_{l,1} + FFN( RMSNorm(h_{l,1}) )
```

- 代码：[RMSNorm](model.py#L270)、[Block.forward](model.py#L720-L735)
- 官方实现**没有融合残差**，就是先算子层、再逐元素加，读起来最直观
- 残差绕过的是整个注意力/FFN 子层，给 61 层提供信息与梯度的高速通路

## 1.5 MLA 前半：Q 的低秩投影与「分头」

注意力子层的入口是归一化后的 `a`：

```
h_{l,0} [N, 7168]
    │ attn_norm  RMSNorm γ [7168]
    ▼
a [N, 7168]
    │
    │ × wq_aᵀ                              wq_a [1536, 7168]
    ▼
q_lat [N, 1536]
    │ RMSNorm γ_q [1536]                    ← 注意：在 1536 维 latent 上做
    ▼
q_lat' [N, 1536]
    │
    │ × wq_bᵀ                              wq_b [24576, 1536]
    ▼
q [N, 24576]
    │
    │ view(N, 128, 192)                     ← ★ 分头就发生在这一行
    ▼
╔════════════════════════════════════════════════════════════════════╗
║  q [N, 128, 192]                                                   ║
║                                                                    ║
║    head 0      head 1      head 2      …      head 127            ║
║    ┌────────┐  ┌────────┐  ┌────────┐         ┌────────┐           ║
║    │ 192 维 │  │ 192 维 │  │ 192 维 │   …     │ 192 维 │           ║
║    └────────┘  └────────┘  └────────┘         └────────┘           ║
║                                                                    ║
║    24576 = 128 头 × 192 维；每头连续占 192 个输出通道               ║
╚════════════════════════════════════════════════════════════════════╝
    │
    │ split([128, 64], dim=-1)               ← 每个头内部再拆成两段
    ├───────────────────────┬────────────────────────────────────────┐
    ▼                       ▼                                        ▼
q_nope [N,128,128]      q_pe [N,128,64]
（内容部分，不旋转）      （位置部分，做 RoPE）
                            │
                            │ RoPE（1.7，只旋转这 64 维）
                            ▼
                        q_pe' [N,128,64]
```

**「分头」到底发生在哪**

- 不是 128 个独立的 Linear，而是**一次 GEMM 投出 24576 维，再 reshape**
- `wq_b` 的行按头排列：`[head0 的 192 行 | head1 的 192 行 | … | head127 的 192 行]`
- `view(N, 128, 192)` 只是改视图，不复制数据
- 每个头内部：前 128 维是 `nope`（无位置编码），后 64 维是 `rope`

```
24576 = 128 × 192
192   = 128 (nope) + 64 (rope)
```

**为什么 Q 要先压到 1536 再还原**

| 方案 | 参数 |
|---|---:|
| 直接从 7168 投到 24576 | 176,160,768 |
| 低秩：7168→1536→24576 | 11,010,048 + 37,748,736 = 48,758,784 |

省约 3.6 倍参数，还让 Q 和 KV 共享同一种「低秩压缩」的思路。

- 代码：[MLA.__init__](model.py#L424-L429)、[MLA.forward](model.py#L461-L467)
- `q_lora_rank = 1536`。16B 配置里 `q_lora_rank = 0`，此时退化成一步投影 `wq [n_heads×192, dim]`
- **`q_norm` 作用在 1536 维的 latent 上，不是每个头单独 norm**，和 Qwen 的 per-head QK-Norm 不一样

## 1.6 MLA 后半：KV 压缩——这里没有「KV 头」

```
a [N, 7168]
    │ × wkv_aᵀ                          wkv_a [576, 7168] = 512 + 64
    ▼
kv_a [N, 576]
    │
    │ split([512, 64], dim=-1)          ← 只有两段，没有「头」这一维
    ├──────────────────────────────┬────────────────────────────────┐
    ▼                              ▼
c_kv [N, 512]                  k_pe [N, 64]
（内容压缩向量）                （位置分量）
    │ RMSNorm γ [512]              │ unsqueeze(2) → [N, 1, 64]
    ▼                              │ RoPE
c_kv' [N, 512]                     ▼
                               k_pe' [N, 1, 64]
    │                              │
    └───────────────┬──────────────┘
                    ▼
         写入 Cache（每层一份，所有头共用）
         ┌─────────────────────────────────────────────┐
         │ kv_cache[b, pos:pos+N] = c_kv'   [B,T,512]  │
         │ pe_cache[b, pos:pos+N] = k_pe'   [B,T,64]   │
         └─────────────────────────────────────────────┘
```

**这是 MLA 和 GQA 最大的区别**：576 维里没有「头」这个维度。128 个注意力头共用同一份 `c_kv`，也共用同一份 `k_pe`。

每个头各自的 K/V 不是缓存出来的，而是用 `wkv_b` 里的专属矩阵从 `c_kv` 现投：

```
wkv_b [32768, 512]
    │
    │ view(128, 256, 512)
    ▼
╔═══════════════════════════════════════════════════════════════════╗
║  wkv_b 重排成 [128 头, 256, 512]                                  ║
║                                                                   ║
║  head 0:    [ W_K_0   (128×512) │ W_V_0   (128×512) ]             ║
║  head 1:    [ W_K_1   (128×512) │ W_V_1   (128×512) ]             ║
║  ...                                                              ║
║  head 127:  [ W_K_127 (128×512) │ W_V_127 (128×512) ]             ║
║                                                                   ║
║  每头 256 行 = 128 行 K 投影 + 128 行 V 投影                      ║
╚═══════════════════════════════════════════════════════════════════╝
```

naive 模式下会真的把每头 K/V 物化出来：

```
c_kv' [N, 512]
    │ 每个头 h 用自己那组 W_K_h / W_V_h
    ├──────────────────────┬────────────────────────┐
    ▼                      ▼
k_nope [N,128,128]         v [N,128,128]
    │ + k_pe' 广播到 128 头（所有头加同一个 64 维）
    ▼
k [N,128,192]
```

- 只有 naive 模式会物化 `k` / `v`；absorb 模式直接拿 `c_kv'` 算，见 1.8
- 位置编码只加在 `k_pe` 上，**不碰 `c_kv`**，这就是「解耦 RoPE」
- `k_pe` 是**所有头共享**的一份 64 维向量；naive 里的 `expand` 只是把它复制到每个头

**GQA 和 MLA 的 KV 到底怎么分**

| | Qwen3-4B（GQA） | DeepSeek-V3（MLA） |
|---|---|---|
| Q | 32 头 × 128 | 128 头 × 192 |
| K/V | 8 个 KV 头 × 128 | **没有 KV 头**：1 个 512 维 latent + 1 个 64 维 rope |
| 共享方式 | 每 4 个 Q 头共享 1 组 K/V | 128 个 Q 头全部共享同一份 `c_kv` / `k_pe` |
| 每 token 每层 cache | 8×(128+128)=2048 个数 | 512+64=576 个数 |
| 每头 K/V 从哪来 | 已按 KV 头存好 | 用该头的 `W_K_h` / `W_V_h` 从 `c_kv` 现投 |

一句话：**GQA 是「减少 KV 头的数量」，MLA 是「把所有 KV 头压成一个低秩向量，再让每个头用自己的矩阵还原」**。

MLA 权重一览：

| 权重 | 形状 | 作用 |
|---|---|---|
| `wq_a` | `[1536, 7168]` | Q 压缩 |
| `q_norm` | `[1536]` | 对 Q latent 做 RMSNorm |
| `wq_b` | `[24576, 1536]` | Q 还原成 128×192 |
| `wkv_a` | `[576, 7168]` | 一次产出 `c_kv`(512) + `k_pe`(64) |
| `kv_norm` | `[512]` | 对 `c_kv` 做 RMSNorm |
| `wkv_b` | `[32768, 512]` | 还原每头 K(128) + V(128) |
| `wo` | `[7168, 16384]` | 128 头 × 128 维输出投影 |

## 1.7 RoPE 与 YaRN

只有每个头里那 64 维「位置部分」参与旋转：

```
q_pe [N,128,64]                     k_pe [N,1,64]
（每个头一份）                      （所有头共用一份）
    │ 相邻两维配对                    │
    │ (0,1), (2,3), …, (62,63)       │
    ▼                                ▼
q_pe' [N,128,64]                 k_pe' [N,1,64]
    │                                │
    └────── attention 时广播到各头 ───┘
```

这一版代码用**复数乘法**实现 RoPE，配对方式是**相邻两维**：

```
x1 = x[..., 0::2]      (第 0,2,4,… 维)
x2 = x[..., 1::2]      (第 1,3,5,… 维)

θ_i = base^(-2i/dim_rope),  i = 0 … 31
     base = 10000, dim_rope = 64

y[2i]   = x[2i]·cos(mθ_i) − x[2i+1]·sin(mθ_i)
y[2i+1] = x[2i]·sin(mθ_i) + x[2i+1]·cos(mθ_i)
```

- 代码：[precompute_freqs_cis](model.py#L297-L375)、[apply_rotary_emb](model.py#L378-L393)
- 配对是 `(2i, 2i+1)`（GPT-J 风格交错布局），**不是** Llama/Qwen 的 `rotate_half`（第 i 维和第 i+32 维配对）
- 只对 `q_pe` / `k_pe` 这 64 维做 RoPE，`q_nope`、`c_kv` 不动

**YaRN 长上下文外推**（`max_seq_len > original_seq_len` 时启用）：

```
freqs = 1 / base^(arange(0, 64, 2)/64)     # 32 个频率
if max_seq_len > 4096:
    # beta_fast=32, beta_slow=1 决定混合区间
    smooth = 1 - clamp((i - low)/(high - low), 0, 1)
    freqs  = freqs/40 · (1 - smooth) + freqs · smooth
```

- `rope_factor = 40`，`original_seq_len = 4096`，意味着默认就把 4K 扩到 16K/128K
- 同时修正注意力温度：`mscale = 0.1·1·ln(40)+1 ≈ 1.3689`，`softmax_scale = 192^-0.5 · mscale² ≈ 0.1352`
- 代码：[MLA.__init__ 中的 softmax_scale](model.py#L434-L437)

## 1.8 Attention：逐头计算（absorb 模式）

> 设计动机见 0.2 节；KV 账本见 2.5 节。

`attn_impl = "absorb"` 是模块级常量（[model.py:17](model.py#L17)），默认走吸收实现。

先只看一个头，记 `h = 0 … 127`：

```
（head h）

q_nope_h [N,128]                        c_kv' [B,T,512]
    │                                   ┌── 所有头共用同一份
    │ × W_K_h                           │
    │ W_K_h [128,512]                    │
    ▼                                   │
q_abs_h [N,512]                         │
    └───────────────┬───────────────────┘
                    ▼
        s_k = q_abs_h · c_kv'ᵀ          [N,T]

q_pe'_h [N,64]      │                   k_pe' [B,T,64]
    │               │                   ┌── 所有头共用同一份
    └───────────────┴───────────────────┘
                    ▼
        s_p = q_pe'_h · k_pe'ᵀ          [N,T]
                    │
        scores_h = (s_k + s_p) × scale   [N,T]
                    │  + 因果掩码（prefill 时 j > i 置 −∞）
                    ▼
        A_h = softmax(scores_h)          [N,T]
                    │
                    ▼
        o_h = A_h · c_kv'                [N,512]
                    │ × W_V_h    W_V_h [128,512]
                    ▼
        out_h [N,128]
```

128 个头各算各的，最后拼回去：

```
out_0 [N,128]   out_1 [N,128]   …   out_127 [N,128]
    │               │                     │
    └───────────────┼─────────────────────┘
                    │ concat / flatten(1,2)
                    ▼
              O [N,16384]                    (= 128 × 128)
                    │ × woᵀ       wo [7168,16384]
                    ▼
              A_out [N,7168]
                    │ (+) ◄── h_{l,0} [N,7168]
                    ▼
              h_{l,1} [N,7168]
```

**逐头形状表**

| 张量 | 形状 | 说明 |
|---|---|---|
| `q_abs` | `[N,128,512]` | `q_nope` 吸收 `W_K` 之后 |
| `s_k` / `s_p` | `[N,128,T]` | 每个头一个分数向量 |
| `scores` | `[N,128,T]` | 内容分 + 位置分 |
| `A` | `[N,128,T]` | softmax 后每行和为 1 |
| `o_lat` | `[N,128,512]` | 注意力加权和，仍在 latent 空间 |
| `out` | `[N,128,128]` | 每个头的输出 |
| `O` | `[N,16384]` | 128 头 × 128 维拼回 |

**为什么可以「吸收」**

```
naive:   scores_h = q_nope_h · (W_K_h · c_kv)ᵀ
absorb:  scores_h = (q_nope_h · W_K_h) · c_kvᵀ
```

矩阵乘法满足结合律：先乘 `W_K_h` 还是先乘 `c_kv`，结果一样。absorb 选择先算 `q_nope_h · W_K_h`，于是：

- KV cache 只存 `c_kv` / `k_pe`，不存每头的 128 维 K
- 新 token 的 K/V 不需要物化，也不需要写进 cache
- 代价是 Q 侧每个头多乘一次 `[128,512]` 矩阵

输出侧同理：`A_h · c_kv · W_V_hᵀ` 先算 `A_h · c_kv` 得到 512 维，再乘 `W_V_h` 还原成 128 维。

**掩码与温度**

- prefill：`mask[i][j] = −∞ if j > i`，加在 softmax 之前
- decode：seqlen = 1，没有未来位置，不需要掩码
- `softmax_scale = 192^-0.5 × mscale² ≈ 0.1352`（默认 16K 配置，见 1.7）

### naive 分支对照

把 `attn_impl` 改成 `"naive"`（[model.py:439](model.py#L439)）会物化完整 K/V：

```
c_kv' [N,512]
    │ wkv_b（每头 W_K_h / W_V_h）
    ▼
[N,128,256] ──split──► k_nope [N,128,128],  v [N,128,128]
    │ + k_pe 广播到 128 头
    ▼
k [N,128,192]
    │
    ▼
k_cache [B,T,128,192]      v_cache [B,T,128,128]

Scores = q [N,128,192] · k_cacheᵀ        [N,128,T]
O      = softmax(Scores) · v_cache        [N,128,128]
```

| | naive | absorb（默认） |
|---|---|---|
| 每 token 每层缓存 | K `128×192` + V `128×128` | `c_kv` 512 + `k_pe` 64 |
| 缓存形状 | `k_cache[B,T,128,192]` + `v_cache[B,T,128,128]` | `kv_cache[B,T,512]` + `pe_cache[B,T,64]` |
| 61 层每 token | ≈ 4.77 MiB | ≈ 68.6 KiB |
| 压缩比 | 1× | ≈ 71× |
| TP 切分 | 按头切，cache 也切开 | cache 在每个 rank **完整复制** |

两种实现数学等价，只是矩阵乘的结合顺序不同。**建议对照读**，这是理解 MLA 最有效的方式。

对应代码（absorb）：

```python
# model.py:480-495
wkv_b = self.wkv_b.weight.view(self.n_local_heads, -1, self.kv_lora_rank)
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
self.kv_cache[:bsz, start_pos:end_pos] = self.kv_norm(kv)
self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
          torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos]))
x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])
x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
```

## 1.9 O 投影 + 残差

```
O [N,16384]
    │ × woᵀ        wo [7168,16384]（RowParallel：输入维切分）
    ▼
A_out [N,7168]
    │ (+) ◄── h_{l,0} [N,7168]
    ▼
h_{l,1} [N,7168]
```

- `wo` 是 RowParallelLinear：每卡算部分和，然后 `all_reduce`
- 逐元素相加，形状不变

## 1.10 Dense FFN（第 0–2 层）

```
b [N,7168]
    │ × w1ᵀ        w1 [18432,7168]   ← gate
    │ × w3ᵀ        w3 [18432,7168]   ← up
    ├──────────────┬─────────────────┐
    ▼              ▼
g [N,18432]    u [N,18432]
    │ SiLU          │
    ▼               │
silu(g)             │
    └──────┬────────┘
           │ ⊙ 逐元素乘
           ▼
      F [N,18432]
           │ × w2ᵀ        w2 [7168,18432]   ← down
           ▼
      M [N,7168]
           │ (+) ◄── h_{l,1}
           ▼
      h_{l,2} [N,7168]
```

- 公式：`M = (SiLU(b·w1ᵀ) ⊙ (b·w3ᵀ)) · w2ᵀ`
- 代码：[MLP](model.py#L500-L532)、[Block 里的选择](model.py#L716)
- 只有 `layer_id < n_dense_layers`（0、1、2）走这里，其余 58 层全是 MoE

## 1.11 MoE（第 3–60 层，共 58 层）

> 设计动机见 0.1 节；总参数 / 激活参数见 2.2 节。

每个 token 同时走「共享专家」和「路由专家」两条路：

```
b [N,7168]
    ├──────────────────────────────────────┐
    │ Gate                                  │ shared_experts
    ▼                                       ▼
scores [N,256]                          z [N,7168]
    │ sigmoid                              （1 个共享 MLP，
    │ + bias（仅 671B 有）                   inter_dim = 1×2048）
    │ 分组：view(N,8,32)
    │   每组取 top-2 之和 → 组分数 [N,8]
    │   选 top-4 组，其余组分数置 −∞
    │ 全局 top-8 → idx [N,8]
    │ 权重取原始 sigmoid 分数 → 归一化 → ×2.5
    │
    ├─ 对每个本卡专家 i：
    │     x_e = b[idx == i]            [N_e,7168]
    │     h_e = SiLU(x_e·w1ᵀ) ⊙ x_e·w3ᵀ [N_e,2048]
    │     y_e = h_e·w2ᵀ                [N_e,7168]
    │     y[idx == i] += y_e × w
    ▼
 y [N,7168]
    │ all_reduce（TP 各卡专家不同）
    ▼
 M = y + z
    │ (+) ◄── h_{l,1}
    ▼
 h_{l,2} [N,7168]
```

**Gate 细节**（[Gate](model.py#L535-L598)）：

```
scores = b · Wgᵀ                    [N,256], Wg [256,7168]
s = sigmoid(scores)
s_sel = s + bias                    ← bias 只用于选专家，不进权重
分组：s_sel.view(N,8,32)
组分数 = 组内 top-2 之和
保留 top-4 组 → 其余位置 −∞
全局 top-8 → indices
weights = s.gather(indices)          ← 注意用未加 bias 的原始分数
if sigmoid: weights /= weights.sum(dim=-1, keepdim=True)
weights ×= route_scale (2.5)
```

- `bias`（HF 里叫 `e_score_correction_bias`）只在 `dim == 7168` 时存在（[model.py:564](model.py#L564)），是训练时**无辅助损失负载均衡**留下的修正项，推理阶段只影响“选哪些专家”，不影响加权系数
- 分组路由限制每个 token 最多跨 4 组，目的是让专家分布更均匀、降低跨卡通信
- 每个专家：`w1/w3 [2048,7168]`、`w2 [7168,2048]`，单个专家约 44.0M 参数
- 每卡只放 `256/TP` 个路由专家；路由结果在所有 rank 上一致，各卡只算自己那部分，最后 `all_reduce`
- 共享专家：`MLP(7168, 1×2048)`，所有 token 都过
- 实现是 `bincount` + Python 循环（[model.py](model.py#L683-L689)），清晰但不高效；生产引擎会用 grouped GEMM

**激活参数**：每个 token 只激活 8/256 个路由专家 + 1 个共享专家，所以总参数 671B、每 token 激活约 37B。

## 1.12 最终归一化 + lm_head + 采样

```
h₆₀,₂ [N,7168]
    │ final RMSNorm  γ [7168]
    ▼
h_final [N,7168]
    │ 取每条序列最后 1 个 token      ← 注意：只对末位做 head
    ▼
H [S,7168]
    │ × W_headᵀ    W_head [129280,7168]（不与 embedding 共享）
    ▼
logits [S,129280]
    │ ① ÷ T
    │ ② softmax(dim=-1) → p
    │ ③ argmax(p_i / E_i)，E_i ~ Exp(1)
    ▼
next token [S]
```

- 代码：[Transformer.forward](model.py#L772-L798)、[sample](generate.py#L14-L27)
- **不共享词嵌入**：`embed` 和 `head` 是两份独立的 `[129280, 7168]`
- `head` 是 ColumnParallelLinear：每卡只算自己词表分片的 logits，最后 `all_gather` 拼成完整 `[S,129280]`
- 采样用 `p / Exp(1)` 再 `argmax`，等价于按概率抽样；`temperature ≤ 0` 时直接用 `argmax`

## 1.13 Decode 循环

官方 Demo 的生成循环非常朴素（[generate](generate.py#L30-L78)）：

```
prompt [L] ──prefill──► KV cache + 末位 logits ──sample──► t1
                                                           │
        ┌──────────────────────────────────────────────────┘
        ▼
 t1 ──decode(1 token)──► logits ──sample──► t2 ──► … ──► EOS / max_new_tokens
        │
        └── 每步只把新 token 的 K/V 写进 cache，位置 = 当前上下文长度
```

| | Prefill | Decode |
|---|---|---|
| 输入 | `[N]` 整段 prompt | `[S]` 每序列 1 个 |
| 是否算全部 token | 是 | 每条 1 个 |
| KV | 写入 | 读取 + 追加 |
| 掩码 | 下三角因果掩码 | 无需掩码 |
| 瓶颈 | O(N²) 算力 | 读 KV cache 带宽 |

几个实现层面的点：

- `model.forward(tokens[:, prev_pos:cur_pos], prev_pos)`：第一次喂整段 prompt，之后每次只喂 1 个新 token
- KV cache 是每层预分配的 `[max_batch_size, max_seq_len, ...]`，**没有 paged attention**，批内序列长度不齐时逐步喂 token（[generate.py:60-L69](generate.py#L60-L69)）
- `max_seq_len` 默认 16384；128K 需要改配置
- 推理时 `head` 只算最后一个位置，训练时才会对全部 N 个位置算