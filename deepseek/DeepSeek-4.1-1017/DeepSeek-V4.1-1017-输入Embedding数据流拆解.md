# DeepSeek-V4.1-1017 输入处理（文本 + 图片）数据流拆解

> 范围：从用户消息到第一个 Block 的输入 `h [B, S, hc_mult=4, 5120]`。
> 不展开注意力 / MoE / Engram 内部。
>
> 源码：`encoding/encoding.py`、`inference/image_processor.py`、`inference/vision.py`、`inference/model.py`、`inference/generate.py`。
> 配置：`inference/config.json`（推理侧）、`config.json`（HF 侧，字段名不同但数值一致）。

---

## 0. 一页总览

```
消息 JSON / 带 <image> 的 TXT
        │  encoding.py: encode_case / parse_tagged_text
        ▼
prompt 字符串
  "<BOS><｜User｜>……<｜deepseek_image｜>……<｜Assistant｜></think>"
        │  tokenizer.encode
        ▼
prompt_ids [S_text]           每个 <｜deepseek_image｜> = 1 个 id(129264)
        │  image_processor.prepare_vl_inputs：把每个占位 token 展开成图像 span
        ▼
input_ids [B,S]  +  token_types [B,S]          （B=1，VL 路径逐条生成）
        │                                   │
        │ ParallelEmbedding                 │ 图片字节 → PIL → patch → ViT×32 → Aligner
        ▼                                   ▼
h [B,S,5120]  ◄── merge_image_embeddings 用 Aligner 行覆盖图像 span
        │
        ▼ unsqueeze + repeat
h [B,S,4,5120] ──► 40 层 Block
```

三条主线：

1. **文本**：消息 → 模板字符串 → `prompt_ids`，长度记为 `S_text`。
2. **图片**：在字符串里只占 **1 个占位 token**；`prepare_vl_inputs` 把它展开成
   `1 + n_llm_h×(n_llm_w+1) + 1` 个位置，同时把图片字节送进 ViT + Aligner，得到
   `[n_llm_h×n_llm_w, 5120]` 的特征。
3. **汇合**：`embed(input_ids)` 得到 `[B,S,5120]`，再把图像 span 对应的行**原地覆盖**成
   ViT/Aligner 特征；span 里所有位置在 `input_ids` 里都是 `image_token_id=129264`，
   角色（START / IMAGE / NEWLINE / END）只由 `token_types` 区分。

关键数字：

| 项 | 值 | 来源 |
|---|---|---|
| 词表 | 129280 | `config.json` |
| hidden | 5120 | 同上 |
| hc_mult | 4 | 同上 |
| image_token_id | 129264 | `inference/config.json` / `ModelArgs` |
| patch | 14×14 | `vision_patch_size` |
| ViT | 32 层，dim 1024，16 头，inter 2816 | `vision_*` |
| Aligner 下采样 | 3×3（9 个 patch → 1 个 token） | `vision_downsample_ratio=3` |
| 单图 token 上限 | 1024（含 START/END/NEWLINE） | `vision_max_n_token` |
| 最小像素 | 544×544 | `vision_min_pixels=295936` |

---

## 1. 文本路径

### 1.1 消息 → prompt 字符串

入口在 [encoding.py L810-L845](encoding/encoding.py#L810-L845)（`encode_messages`）：

```
messages / content blocks
   → process_image_messages：把 image block 换成 {"type":"text","text":"<｜deepseek_image｜>"}
   → _encode_messages_text：逐条 render_message 拼接
   → prompt 字符串
```

特殊 token（[encoding.py L29-L40](encoding/encoding.py#L29-L40)）：

| 用途 | 字符串 |
|---|---|
| BOS | `<｜begin▁of▁sentence｜>` |
| EOS | `<｜end▁of▁sentence｜>` |
| 用户 | `<｜User｜>` |
| 助手 | `<｜Assistant｜>` |
| 系统 | `<｜System｜>` |
| 思考 | `<think>` / `</think>` |
| 图片占位 | `<｜deepseek_image｜>` |
| 工具 | `<｜DSML｜ calls>` 等 |

`render_message` 的关键拼接规则（[encoding.py L585-L747](encoding/encoding.py#L585-L747)）：

- 第 0 条且是 system（或 thinking 模式带 reasoning effort）时，最前面加 `<｜System｜>`。
- user：`<｜User｜>` + 内容；如果内容是多 block，**block 之间用 `\n\n` 连接**，图片占位符就是一个文本 block。
- 生成头：user 之后追加 `<｜Assistant｜>`；chat 模式追加 `</think>`，thinking 模式追加 `<think>`。
- assistant：`{reasoning}{content}{tool_calls}` + EOS；thinking 模式下 reasoning 包在 `<think>…</think>` 里。

单轮 chat 的最终字符串就是：

```
<｜begin▁of▁sentence｜><｜User｜>你好<｜Assistant｜></think>
```

thinking 模式（默认 `reasoning_effort=high`）：

```
<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)

<｜User｜>你好<｜Assistant｜><think>
```

带两张图的 user 内容（harmony / TXT 两条入口最终一致）：

```
<｜begin▁of▁sentence｜><｜User｜>第一张图

<｜deepseek_image｜>

和第二张图

<｜deepseek_image｜>

中分别是什么食材？<｜Assistant｜></think>
```

注意 `\n\n` 是**真的拼进字符串**的，随后会被 tokenizer 编码，所以图片占位符前后的空行也占 token。

### 1.2 字符串 → token ids

[`prepare_vl_inputs` L154-L155](inference/image_processor.py#L154-L155)：

```python
prompt_tokens = tokenizer.encode(prompt)
```

- BOS 已经在字符串里（`encoding` 侧 `add_default_bos_token=True`）；`tokenizer_config.json` 声明
  `add_bos_token=false`、`add_eos_token=false`，意图是不再重复补特殊 token。
  （本地缺少 `tokenizer.json`，无法进一步检查 fast tokenizer 的 post-processor；按官方链路
  应当只有一个 BOS。）
- `<｜deepseek_image｜>` 是词表里的单个特殊 token；`prepare_vl_inputs` 会做交叉断言：
  `tokenizer.convert_tokens_to_ids("<｜deepseek_image｜>") == args.image_token_id`（129264）。
- 输出 `prompt_ids`，长度 `S_text`。
- 本地这份仓库没有 `tokenizer.json`，无法列出 `<｜User｜>` / `<｜Assistant｜>` 的具体 id；
  能确认的只有 BOS=0、EOS=1、image=129264。

### 1.3 占位符 → 图像 span

[`prepare_vl_inputs` L161-L173](inference/image_processor.py#L161-L173) 顺序扫描 `prompt_ids`：

```
遇到普通 token       → tokens.append(tok), token_types.append(TEXT)
遇到 image_token_id  → 读下一张图 → 生成 span 布局 → tokens += [129264] * span_len
```

span 布局（[`image_token_types` L132-L137](inference/image_processor.py#L132-L137)）：

```
[IMAGE_START] + ( [IMAGE] × n_llm_w + [IMAGE_NEW_LINE] ) × n_llm_h + [IMAGE_END]
```

长度：

```
span_len = 1 + n_llm_h × (n_llm_w + 1) + 1
         = n_llm_h × (n_llm_w + 1) + 2
```

`token_types` 的取值（[L22-L23](inference/image_processor.py#L22-L23)）：

| 值 | 含义 | 是否有图像特征 |
|---|---|---|
| `TEXT = -1` | 普通文本 | 否（用 embedding） |
| `IMAGE_START = 0` | 图像 span 起点 | 学到的 `image_start` |
| `IMAGE = 1` | 一个 Aligner 行 | 是 |
| `IMAGE_NEW_LINE = 2` | 每行末尾的换行锚点 | 学到的 `image_newline` |
| `IMAGE_END = 3` | 图像 span 终点 | 学到的 `image_end` |

于是最终序列长度：

```
S = S_text - n_img + Σ span_len_i
```

例如一张 1024×768 的图，`span_len=496`，那么图片占位符 1 个 token 变成了 496 个位置，
`S = S_text + 495`。

约束：

- 图片 span 必须**完整落在第一个 prefill chunk** 里（[model.py L1258](inference/model.py#L1258) 断言 `start_pos == 0`；
  [generate.py L60-L62](inference/generate.py#L60-L62) 断言 span 结束位置不超过最短 prompt）。
- 因此非交互 VL 推理是**一条 prompt 一条 prompt 地生成**（[generate.py L181-L186](inference/generate.py#L181-L186)），
  不做混合 batch。

### 1.4 token ids → embedding

[`ParallelEmbedding` L152-L178](inference/model.py#L152-L178)：

```python
h = self.embed(input_ids)          # [B,S] → [B,S,5120]
```

- 权重 `embed.weight` 形状 `[129280, 5120]`，bf16；按词表维切到各 rank（`vocab_size % world_size == 0`），
  每个 rank 持有一段的 embedding 行，查完 `all_reduce`。
- 这是纯 token 查表，**没有位置 embedding**；位置信息由后面每层的 RoPE 提供。
- 注意：图像 span 里的位置在 `input_ids` 里也是 `129264`，所以它们**先查了一次 129264 这一行**，
  随后在 `merge_image_embeddings` 里被覆盖掉。这次查表是浪费的，但只占一次 gather。

### 1.5 图像特征覆盖残差流

[`merge_image_embeddings` L1231-L1242](inference/model.py#L1231-L1242)：

```python
span = h[i, img.start : img.start + types.numel()]   # [span_len, 5120] 的 view
span[types == IMAGE_START]   = self.image_start      # [5120] 学到的参数
span[types == IMAGE_END]     = self.image_end        # [5120]
span[types == IMAGE_NEW_LINE]= self.image_newline    # [5120]
span[types == IMAGE]         = embeds                # [n_llm_h*n_llm_w, 5120]
```

- `span` 是 view，赋值直接写回 `h`。
- `IMAGE` 槽按**行优先阅读顺序**填 Aligner 行；`n_llm_h×n_llm_w` 个槽正好对上 Aligner 的 `L` 行。
- START / END / NEWLINE 三行不来自 ViT，而是三个独立可学习的 `[5120]` 向量
  （checkpoint 里的 `image_start` / `image_end` / `image_newline`）。
- 覆盖发生在 hc 展开之前，之后：

```python
h = h.unsqueeze(2).repeat(1, 1, hc_mult, 1)    # [B,S,5120] → [B,S,4,5120]
```

这 4 份副本是 Hyper-Connections 的残差流副本，内容完全相同；第一层 Block 开始才分化。

---

## 2. 图片路径

### 2.1 字节 → RGB

[`load_image_bytes` L70-L98](inference/image_processor.py#L70-L98) 支持四种来源：

- 原始 bytes；
- base64 字符串（`data` 字段）；
- Anthropic 风格 `{"source": {"data": ...}}` 或 `{"source": {"url": ...}}`；
- `data:` URL、`http(s)://` URL、或本地路径。

然后 [`load_image` L115-L129](inference/image_processor.py#L115-L129)：

```python
with Image.open(io.BytesIO(bytes)) as source:
    image = source.convert("RGB")
```

只做 RGB 转换；没有 EXIF 旋转处理，也没有 alpha 处理（alpha 会被丢弃/合成到 RGB）。

### 2.2 尺寸规划：先保比例，再压到 1024 token

[`plan_image_grid` L101-L112](inference/image_processor.py#L101-L112)：

```
1) 可选 max_wh_ratio 裁剪（本模型配置为 None，不生效）
2) 面积 < min_pixels(544×544) → 按 sqrt(min_pixels/area) 放大
3) best_w/h = ceil(w/14)*14，向上取整到 patch 的整数倍
4) safe_resize：若 token 数 > 1024，解方程缩到上限以内
```

token 数公式（[L35-L36](inference/image_processor.py#L35-L36)）：

```
num_image_tokens(n_llm_h, n_llm_w) = n_llm_h × (n_llm_w + 1) + 2
```

其中：

```
n_vit_h = best_h // 14,   n_vit_w = best_w // 14        # patch 网格
n_llm_h = ceil(n_vit_h / 3), n_llm_w = ceil(n_vit_w / 3) # Aligner 网格
```

[`solve_resize_ratio` L46-L57](inference/image_processor.py#L46-L57) 用二次方程近似解出满足
`n_llm_h(n_llm_w+1)+2 ≤ max_n_token` 的最大宽高，再向下取整到 14 的倍数；极端长宽比有两个
退化分支（单列 / 单行）。

缩放方式（[L122-L125](inference/image_processor.py#L122-L125)）：本配置 `max_wh_ratio=None`，
所以走 `ImageOps.pad`——**保持比例，短边用灰色 (127,127,127) 填充**到 `best_w × best_h`。
灰色 127 归一化后约为 0，相当于补零。

三个典型例子：

| 原图 (W×H) | 规划后像素 | patch 网格 | Aligner 网格 | span token 数 |
|---|---|---|---|---|
| 200×200 | 546×546 | 39×39 = 1521 | 13×13 = 169 | 13×14+2 = **184** |
| 1024×768 | 1036×770 | 74×55 = 4070 | 25×19 = 475 | 19×26+2 = **496** |
| 2000×2000 | 1302×1302 | 93×93 = 8649 | 31×31 = 961 | 31×32+2 = **994** |

最后一行就是上限附近的情况：`max_n_token=1024`，方形图最大只能到 31×31 个 LLM token，
对应 1302×1302 像素、93×93 个 patch。

### 2.3 patch 化

[L126-L129](inference/image_processor.py#L126-L129)：

```python
x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2,0,1) / 255
x = ((x - 0.5) / 0.5).to(torch.bfloat16)          # [3, H, W]，值域 [-1,1]
patches = x.reshape(3, n_vit_h, p, n_vit_w, p) \
           .permute(1,3,0,2,4) \
           .reshape(n_vit_h*n_vit_w, 3, p, p)      # [N,3,14,14], N=n_vit_h*n_vit_w
```

没有 CLS token，也没有可学习的绝对位置 embedding；位置信息在 ViT 内部用 2D RoPE 注入。

### 2.4 ViT：单图内部双向注意力

[`ViT` L87-L103](inference/vision.py#L87-L103)，每张图**单独** forward，图与图之间在 ViT 里不可见。

| 阶段 | 形状 | 说明 |
|---|---|---|
| patches | `[N, 3, 14, 14]` | N = n_vit_h × n_vit_w |
| PatchEmbed | `[N, 1024]` | `flatten(1)` → Linear(588→1024) + bias |
| Block × 32 | `[N, 1024]` | 双向注意力 + MLP |
| final RMSNorm | `[N, 1024]` | `vision.norm` |

单个 Block（[vision.py L74-L84](inference/vision.py#L74-L84)）：

```
x = x + Attn(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```

Attention（[L46-L60](inference/vision.py#L46-L60)）：

- `wqkv: Linear(1024 → 3072)`，一次算 q/k/v，再 split；
- 16 头 × 64 维；
- q/k 做 **2D RoPE**：`rope_dim = 1024/16/2 = 32`，由 (h,w) 两个坐标各 16 个频率拼成 32 维 cos/sin；
- `F.scaled_dot_product_attention` **无 causal mask**，所以一张图内部所有 patch 互相可见；
- `wo: Linear(1024 → 1024)`。

MLP（[L63-L71](inference/vision.py#L63-L71)）：

```
w1: 1024 → 5632 = 2 × 2816，chunk 成 gate/up
w2: 2816 → 1024
out = w2(silu(gate) * up)
```

### 2.5 Aligner：3×3 下采样到 LLM 维度

[`Aligner` L106-L119](inference/vision.py#L106-L119)：

```python
x = x.view(n_h, n_w, 1024).permute(2,0,1)      # [1024, n_h, n_w]
x = F.pad(x, (0, -n_w % 3, 0, -n_h % 3))       # 右/下补 0，使能被 3 整除
x = F.unfold(x.unsqueeze(0), 3, stride=3)      # [1, 1024*9, L]
     .squeeze(0).transpose(0,1)                # [L, 9216]
x = w2(gelu(w1(x)))                            # 9216 → 5120 → 5120
```

- 下采样是 **3×3 不重叠窗口**，不是常见的 2×2；一个 LLM token 吃掉 9 个 ViT patch。
- `F.unfold` 的窗口顺序是窗口内行优先，拼接后的 9216 维顺序由 `w1` 学习。
- 输出 `[L, 5120]`，`L = n_llm_h × n_llm_w`，正好对应 span 里的 `IMAGE` 槽数。
- 如果 `n_vit_h` 或 `n_vit_w` 不是 3 的倍数，右/下补零，所以 Aligner 行数用 `ceil(n_vit/3)`。

### 2.6 图像特征与 span 的对应

```
Aligner 行（行优先）           span 布局
  0   1   2  ... n_w-1    →   IMAGE × n_llm_w
  ...                     →   IMAGE_NEW_LINE
  (第 2 行)               →   IMAGE × n_llm_w
  ...                     →   IMAGE_NEW_LINE
                              IMAGE_END
```

`IMAGE_NEW_LINE` 是每行图像特征之后的**显式二维换行锚点**，弥补 LLM 只有一维序列、
看不到 patch 二维结构的问题。START/END 则告诉模型图像 span 的边界。

---

## 3. 汇合与下游：图像 token 在模型里怎么被区别对待

汇合后的 `h [B,S,4,5120]` 进入 40 层 Block。对图像 token 的特殊处理只有三处：

| 模块 | 对图像 token 的处理 | 代码 |
|---|---|---|
| Attention | **无特殊处理**，和文本 token 一样走因果注意力；图像内部的双向性已经在 ViT 里完成 | `Block.forward` |
| MoE Router | 用 `bias_vl` 替代 `bias` 选专家；专家权重仍来自原始 score | [L811-L829](inference/model.py#L811-L829) |
| Engram | 图像位置标 `DEAD`，n-gram 不跨图像边界；gate 置 0 | [model.py L1252-L1255](inference/model.py#L1252-L1255)、[engram.py L160-L174](inference/engram.py#L160-L174) |

`image_mask` 的来源（[model.py L1252-L1255](inference/model.py#L1252-L1255)）：

```python
image_mask  = token_types >= 0       # TEXT=-1，图像 span 的 0..3 都是 True
engram_mask = ~image_mask            # 只有文本位置参与 n-gram
```

一句话：**图像特征在 ViT 里双向编码，进入 LLM 后就是一段普通的因果 token 序列；模型只通过
`bias_vl` 和 Engram 的 mask 知道"这里是图"。**

### prefill / decode 的差异

- prefill：`images` 和 `token_types` 都传入，图像 span 被覆盖，`image_mask` 生效。
- decode：`with_images = images is not None and prev_pos == 0`（[generate.py L68](inference/generate.py#L68)），
  第一步之后不再传 `images` / `token_types`。图像特征已经进入 KV cache；后续文本 token
  通过注意力读它，同时 Engram 的 cache 里图像位置仍是 `DEAD`，所以 n-gram 也不会跨回去。

---

## 4. Shape 总表（以一张 1024×768 的图为例）

| 阶段 | 张量 | 形状 |
|---|---|---|
| 原图 | RGB | `[768, 1024, 3]` |
| 规划后 | RGB | `[770, 1036, 3]` |
| patch 化 | patches | `[4070, 3, 14, 14]` |
| PatchEmbed | x | `[4070, 1024]` |
| ViT ×32 | x | `[4070, 1024]` |
| Aligner 输入 | x | `[1024, 55, 74]` → pad → `[1024, 57, 75]` |
| Aligner 输出 | embeds | `[475, 5120]`（19×25） |
| 序列侧 | input_ids | `[B, S]`，其中该图占 496 个位置 |
| 序列侧 | token_types | `[B, S]`，该图 span 内为 0/1/2/3 |
| token embedding | h | `[B, S, 5120]` |
| 图像覆盖后 | h | 同上，span 内 496 行被替换 |
| hc 展开 | h | `[B, S, 4, 5120]` |

序列长度关系：`S = S_text - 1 + 496 = S_text + 495`。

---

## 5. 权重 / 配置速览

### 5.1 视觉与投影

| 权重 | 形状 | 参数量 |
|---|---|---|
| `vision.patch_embed.proj.weight` | `[1024, 588]` | 0.60M |
| `vision.patch_embed.proj.bias` | `[1024]` | — |
| `vision.blocks.{0..31}.attn.wqkv.weight` | `[3072, 1024]` | 3.15M/层 |
| `vision.blocks.*.attn.wqkv.bias` | `[3072]` | — |
| `vision.blocks.*.attn.wo.weight` | `[1024, 1024]` | 1.05M/层 |
| `vision.blocks.*.attn.wo.bias` | `[1024]` | — |
| `vision.blocks.*.norm1/2.weight` | `[1024]` | — |
| `vision.blocks.*.mlp.w1.weight` | `[5632, 1024]` | 5.77M/层 |
| `vision.blocks.*.mlp.w2.weight` | `[1024, 2816]` | 2.88M/层 |
| `vision.norm.weight` | `[1024]` | — |
| `aligner.w1.weight` | `[5120, 9216]` | 47.19M |
| `aligner.w1.bias` | `[5120]` | — |
| `aligner.w2.weight` | `[5120, 5120]` | 26.21M |
| `aligner.w2.bias` | `[5120]` | — |
| `image_start` / `image_end` / `image_newline` | `[5120]` ×3 | 15K |
| `embed.weight` | `[129280, 5120]` | 661.9M |
| `head.weight`（对照） | `[129280, 5120]` | 661.9M |

视觉塔 + Aligner ≈ **485M 参数**（32 层 × 12.85M + patch + Aligner）。
`tie_word_embeddings=false`，所以 `embed` 和 `head` 是两份独立的 `[129280, 5120]` 权重。
`convert.py` 对 `vision.*` / `aligner.*` 不做 dtype 转换，按 checkpoint 原样加载（通常是 bf16；
本地没有权重文件，无法逐 tensor 核实）。`embed` 同样原样加载；`head` 的代码注释明确写着
"bf16 in the checkpoint, kept as fp32 here"（[L1007](inference/model.py#L1007)）。
LLM 主体的专家/注意力权重才是 fp8/fp4。

### 5.2 配置对照

| HF `config.json` | 推理 `inference/config.json` | 值 |
|---|---|---|
| `vision_config.num_hidden_layers` | `vision_n_layers` | 32 |
| `vision_config.hidden_size` | `vision_dim` | 1024 |
| `vision_config.num_attention_heads` | `vision_n_heads` | 16 |
| `vision_config.intermediate_size` | `vision_inter_dim` | 2816 |
| `vision_config.patch_size` | `vision_patch_size` | 14 |
| `vision_config.downsample_ratio` | `vision_downsample_ratio` | 3 |
| `vision_config.max_image_tokens` | `vision_max_n_token` | 1024 |
| `vision_config.min_pixels` | `vision_min_pixels` | 295936 (=544²) |
| `image_token_id` | `image_token_id` | 129264 |

---

## 6. 容易踩的坑

1. **3×3 不是 2×2。** Aligner 用 `downsample_ratio=3`，一个 LLM token 对应 9 个 14×14 patch；
   9×1024=9216 是 `aligner.w1` 的输入维度。

2. **1024 上限包含 START / END / NEW_LINE。** 公式是 `n_h(n_w+1)+2`，不是只有 `n_h·n_w`。
   方形图最多 31×31 个 IMAGE 槽。

3. **图像 span 里的 token id 全是 129264。** 没有独立的 START/END 特殊 token id；
   边界信息只在 `token_types` 里，`input_ids` 本身看不出来。

4. **图像 token 先查了一次 embedding 再被覆盖。** `h = embed(input_ids)` 对所有位置都执行，
   图像位置查到的 129264 行随后被 Aligner 特征替换；这是可忽略的浪费，但读代码时容易疑惑
   "为什么 129264 这行还有梯度/权重"。

5. **图片 span 必须在 prefill 一次性喂进去。** `merge_image_embeddings` 有
   `assert start_pos == 0`；generate 也断言 span 不超过最短 prompt。所以 VL 推理逐条进行。

6. **decode 阶段不再传 `token_types`。** 图像 mask 只影响 prefill；decode 靠 KV cache +
   Engram cache 里的 `DEAD` 保持边界。

7. **图片在 ViT 里互不可见。** 每张图单独 forward；多图只在 LLM 的因果注意力里相遇。

8. **HF `transformers-deepseek_v4/modeling_deepseek_v4.py` 里没有任何 vision/image 代码**
   （grep 计数为 0），checkpoint 里却有完整的 `vision.*` / `aligner.*` / `image_*` 权重。
   视觉路径目前只有官方 `inference/` 实现；另外这份 HF 代码是 V4 代（`model_type=deepseek_v4`、
   面向 DeepSeek-V4-Flash-Base）的参考实现，不是本 checkpoint 的 `deepseek_v41`，HF 代码路径
   是纯文本、也不是 V4.1 的加载路径。这是又一条 checkpoint ↔ 代码不一致的坑。

9. **灰色 pad。** `max_wh_ratio=None` 时用 `ImageOps.pad` 灰边填充，不是拉伸；127 归一化后约等于 0。

10. **本地没有 `tokenizer.json` / 权重文件。** 只有 index、config 和源码；涉及具体 token id
    的结论只能依赖 config 声明 + `prepare_vl_inputs` 的交叉断言。

---

## 7. 学习路径

1. 先读 [image_processor.py L140-L173](inference/image_processor.py#L140-L173)（`prepare_vl_inputs`）：
   理解"1 个占位 token → 一段 span"的展开。
2. 再读 [image_processor.py L101-L137](inference/image_processor.py#L101-L137)：
   尺寸规划、patch 化、span 布局。
3. 读 [vision.py 全文](inference/vision.py)：ViT 的 2D RoPE、双向注意力、3×3 Aligner。
4. 最后读 [model.py L1227-L1262](inference/model.py#L1227-L1262)：
   `encode_image` → `merge_image_embeddings` → hc 展开，确认汇合点。
5. 对照 [generate.py L46-L74](inference/generate.py#L46-L74)：prefill 与 decode 的分界。
