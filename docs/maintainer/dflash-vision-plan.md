# DFlash 与 Vision 联合支持实施计划

日期：2026-11-27。状态：**待实施；本文件不代表已有联合支持或性能资格**。

本文件记录用户要求、已检查的源码入口、技术方案与验收条件。后续可以直接要求“按本文件开始实施”，无需重新访谈方案。执行前仍须读取当前 `AGENTS.md`，核对相关实现是否变化；本文的符号和文件路径比行号更稳定。

## 1. 用户目标与交付范围

在 NInfer V100 优化引擎中同时启用 DFlash 与 Vision，使**实际带图片、视频的请求也使用 DFlash 草稿和主模型验证**，尽量保持质量和推理性能。

交付须覆盖：

- `--vision --spec dflash` 能启动；直接调用 Engine、CLI、HTTP serving、GUI/TUI 的准入一致。
- 同一 Engine 能处理纯文字、图片、视频请求；支持已有调度框架下的顺序请求和文字/视觉混合并发。
- 视觉请求经过真实的 DFlash propose / target verify / accept / commit，不以仅允许双开或静默改用 None/MTP 作为完成。
- 正确维护 target KV、GDN、DFlash context、提交边界、位置语义，以及联合模式所承诺的前缀复用。
- 实测并说明质量、显存、实际容量、TTFT、已提交 decode tok/s 和完整请求耗时；不能仅交付可运行的开关。

首个实测目标：**两张 Tesla V100-SXM2 16 GB，CUDA 12.8，sm_70，TP2/PP1，Qwen3.8-27B QUASAR v3 `nvfp4-full`，完整 INT8 group-64 KV，native RoPE**。使用包含完整 Vision 和可选 DFlash2 组件的明确 `.ninfer` 文件。

官方 Qwen3.8-27B NVFP4 v3 使用同一实现，但独立做对应 artifact 的联合资格检查。代码结构共享不等于实测资格共享；若缺少其明确 artifact 或 GPU 环境，写明未验证，不扩大声明。35B-A3B、TP4、PP2、GGUF Vision、RAM-KV、YaRN，以及 DFlash 尚不支持的 long-attention/fast-decode 组合不因本任务自动获得支持。家族代码改动仍须保护已有受影响行为。

## 2. 性能预估：哪些有证据，哪些只是目标

### 2.1 已有证据：文字结果不能当成视觉预测

来源：[performance.md 的 QUASAR v3 stop-aware task matrix](../performance.md#quasar-v3-stop-aware-task-matrix)。测量日期为 2026-10-03，TP2，98304 context/KV capacity，chunk 1024，完整 INT8-G64 KV，greedy CUDA Graphs，关闭 Vision 和 prefix reuse。对照为 **DFlash7/full head 与 MTP3/optimized head**，不是 MTP4，也不是当前代码重新跑出的结果。

85000 实际输入 token 下：

| 任务 | DFlash7 committed decode tok/s | MTP3 committed decode tok/s | DFlash 相对 MTP3 |
|---|---:|---:|---:|
| 32 条固定 JSONL | 152.72 | 111.73 | 约 +36.7% |
| 逻辑题 | 127.43 | 105.94 | 约 +20.3% |
| 英译中 | 87.06 | 93.29 | 约 -6.7% |
| 中文故事 | 39.26 | 61.28 | 约 -35.9% |

这些 85K 点每项只有一次测量。DFlash 在该矩阵中的预填充均更慢；85K JSONL 完整请求为 79.794 / 79.895 秒，几乎没有整体收益；逻辑题虽然 decode 更快，完整请求反而更慢。不能据此宣称“开 DFlash 普遍加速”或“视觉也能快 37%”。

### 2.2 联合模式的工程估计

**当前没有视觉 DFlash 联合实测，无法给出可信的统一加速百分比。** 以下用于安排工作优先级，不是统计区间、性能保证或固定验收门槛：

| 场景与对照 | 规划时采用的判断 |
|---|---|
| 纯文字：现有 DFlash vs 启用 Vision 后的 DFlash | 目标保持原有稳态 decode；不增加每 token 的视觉计算。将超过约 3% 且超出重复测量波动的回退作为调查信号，非已证实开销上限。显存可用容量另行报告。 |
| OCR 转结构化结果、图表转 JSON 等长输出：Vision+DFlash vs Vision+MTP | 可将 **decode +10%～30%** 作为待验证的优化目标；依据仅是上述高接受率文字任务表现，视觉 drafter 接受率未测，实际可能无收益甚至倒退。 |
| 通用看图问答、自由描述、长视频 | 先按 **0% 收益**安排预期，不承诺加速；文字低接受率案例已出现约 36% decode 退步，视觉没有已知下界。 |
| 冷请求、短回答、图片/视频编码或长预填充占主导 | 完整请求收益可能接近 0 或为负；DFlash 不加速视觉塔，而且多一段 drafter context 构建。 |

相对当前推荐的 Vision+MTP4 的提升必须重新测量；不能把历史 MTP3 比例套过去。核心可确定交付是能力共存和状态正确，而非统一的 tok/s 增幅。

用阶段耗时解释收益：令 `T_fixed` 为本次请求中除 decode 外的耗时，`T_decode` 为原 decode 时间，`s` 为 decode 吞吐加速倍数，`Delta` 为联合路径额外时间，则 `T_new ≈ T_fixed + T_decode / s + Delta`。若原请求 decode 只占 20%，即使 decode 快 30%，在 `Delta=0` 的理想条件下，总延迟也只下降约 4.6%。

## 3. 已定位的执行缺口与代码地图

路径均相对仓库根目录；行号是 2026-11-27 工作树的导航提示。

| 位置 | 当前行为/用途 | 计划改动 |
|---|---|---|
| `src/targets/qwen3_6/impl/runtime/text_prefill_impl.h`，`make_dflash_prefill_sink`、`prefill_text_chunk`、`prefill_multimodal_chunk`，约 16/84/97 行 | 文字安装 sink；视觉遇到 DFlash 直接抛错 | 为视觉复用同一 sink 和 context append 机制 |
| `src/targets/qwen3_6/impl/runtime/text_context.h` 与 `text_context_impl.h`，multimodal `prefill_chunk`，约 1554 行 | 对外 multimodal overload 使用 NullTap/null sink；底层 TP2 实现已有 multimodal 与 sink 参数 | 补全类型化调用，保留现有视觉 composition 与实际 chunk 返回值 |
| `src/targets/qwen3_6/impl/runtime/dflash_impl.h`，`dflash_decode_batch_body`、`verify_view`，约 384/473 行 | target verifier 的 `cache_positions` 和 `rope_positions` 共用 `proposal_positions` | 分离 target cache 与 RoPE 位置；drafter 位置保持独立 |
| `src/targets/qwen3_6/export/ninfer/targets/qwen3_6/round_state.h`，`DFlashDecodeIngress` / layout / state，约 89 行 | DFlash ingress 无逐 lane `rope_deltas`，MTP 已有 | 补必要的 ingress、tensor region 与视图 |
| `src/targets/qwen3_6/impl/state/round_state.cpp` | ingress backing、layout 和视图构造 | 同步新增字段与持久化位置缓冲 |
| `src/targets/qwen3_6/impl/runtime/program_impl.h`、`request_plan_impl.h` | batch ingress、Graph/state、frontier/rewrite/commit 管理；Program 也有双开拒绝 | 贯通逐请求位置与联合状态，保护生命周期 |
| `src/targets/qwen3_6/impl/runtime/layouts_impl.h`，`workspace_capacity` 相关与 `validate_target_options` | workspace 取各阶段峰值；约 777 行拒绝双开 | 重算新生命周期；只开放已实现组合 |
| `src/targets/qwen3_6_27b/impl/load/bindings.cpp`，`bind_artifact`，约 949 行 | artifact 绑定拒绝双开；另管权重放置和不支持组合 | 联合组件加载与显存计划，保持结构化 inventory 判定 |
| `apps/cli/options.cpp` 约 351 行、`src/serve/serve_options.cpp` 约 451 行 | 参数双开直接拒绝 | 执行路径具备后统一准入 |
| `tools/v100/ninfer_gui.py` 约 883 行、`ninfer_tui.py` 约 247 行及相关帮助/联动 | Vision 限 None/MTP；可能自动改写其他选项 | 允许已资格组合，不静默切换 backend/媒体预算 |

现有 `.ninfer` 路线和家族 runtime 可以承载这一变更；不需要新容器格式、运行时模型选择、第二套视觉塔、权重重新量化或复制一套 Program。组件是否存在以完整结构 inventory 为准，不能靠文件名或模型标签决定。

## 4. 不可破坏的语义与质量边界

1. **target 仍消费完整的已准入视觉条件。** 保持原始权重 codes/scales/divisors、媒体网格/帧、视觉 preprocessing、MRoPE、GDN 和完整 target KV。不得为了跑分减少图片分辨率、丢帧、截断历史或更换量化。
2. **位置不是同一个概念。** target prefill 的三轴 MRoPE、target decode 的 `logical_position + rope_delta`、KV 的逻辑 token 位置，以及 drafter 的一维位置分别保有自身语义。不能把 target 三轴坐标或 offset 一股脑加到 drafter KV/滑窗位置上。
3. **DFlash 使用实际 target 特征。** 视觉 embedding 注入后，在注册 tap 层收集特征，涵盖文字与视觉列；feature append 的位置和列数必须与真实处理范围一致。
4. **只有 target 验证许可的 token 能提交。** 沿用现有 greedy/采样接受与重采样契约；drafter 分布失配不能绕过验证。数值批量路径仍须独立验证，不能把 speculative decoding 的理论分布性质当成实现已正确的证据。
5. **BF16/INT8 等显式边界保持。** 本次接线不引入新数值 profile；若需要改动 Op，先确定完整数学 oracle、public operands、显式 cast/state 边界与输出阈值。不能以复刻生产 reduction tree 代替独立 oracle。
6. **状态以已提交边界为准。** 拒绝草稿、部分提交、stop/cancel 后，target KV/GDN、DFlash pending features/context/local KV 和 rewrite checkpoint 不能各走各的 frontier。
7. **保持 startup-fixed Engine 和 family ownership。** 不新增逐请求切 None/MTP 的隐式 fallback；混合请求使用统一 DFlash backend 与现有 compact batch。不要按是否有图额外拆成两个 Engine。
8. **不改媒体预算策略。** 邻近的 [Vision/media budget 设计](vision-media-budget-policy.md) 是独立待实施工作；本任务保护当前有效行为，不顺带实施、覆盖或声称已完成该设计。

## 5. 实施顺序与每步完成条件

### A. 固定可比较的基线与资源输入

- 先读当前 `AGENTS.md`、本文件和上表相关实现；检查工作树，保留用户已有未提交文件。无需重新做全仓审计。
- 在实际 maintainer/GPU 环境明确 repo、build dir、Python 3.11、GPU domain、artifact 绝对路径；不得 glob/mtime 选择“最新”权重，不下载/转换大 artifact 来代替缺失前提。
- 记录同一 artifact 的 Vision+None、Vision+MTP（部署基准优先 MTP4）与文字 DFlash 基线。历史 MTP3 表仅作背景，不代替本轮基线。
- 固定代表性 media bytes、prepared token IDs/网格、prompt occupancy、sampling、输出预算、prefix 状态与请求并发；两边允许按各自合法 draft window 运行，并明确窗口区别。
- 起步使用小 context（如 4096/8192）、chunk 1024、合理且明确的媒体预算，先使正确性检查可跑；此配置不代表最终容量。测量时不暗改配置来保证装得下。

完成：基线可重跑；现有已知失败被标注。`tests/README.md` 已记录官方 NVFP4 的 visual-prefix bridge 旧失败，不能把它混入 QUASAR 结论，也不能靠删除测试或放宽阈值掩盖。

### B. 接通 multimodal prefill 的 DFlash feature sink

- 在 `TextContext` 的视觉 overload 接收现有类型化 feature sink，复用底层 TP2/single-device 结构，避免复制 forward。
- 通过 `prefill_multimodal_chunk` 安装 sink，将实际视觉条件下的 tap 特征追加到 drafter。
- 处理视觉 prepare/scatter 导致的 chunk 缩短、checkpoint 切分和 `processed_tokens`；不能以 nominal length 代替实际消费列。
- 审核 tap 输出、Vision embedding、prefill hidden 和 work arena 的存活区间；context append 重用 workspace 时不能覆盖尚待使用的 target/视觉数据。

完成：图片/视频列与文字列都按真实顺序进入 DFlash；无重复/漏列；原文字和 Vision+None/MTP 保持支持。

### C. 分离位置并贯通 Graph/peer

- 给 DFlash batch ingress 增加逐 lane 所需 `rope_delta`，增加独立 target RoPE 位置存储；逻辑 KV/滑窗/proposal 位置继续按原语义维护。
- 在既有位置准备步骤中生成 verifier 所需位置，优先复用或合理扩展已有语义 Op；避免无必要的 per-token host round-trip、device allocation 或同步。
- 两个 TP rank 都持有正确的 verifier 输入；更新 Program ingress、layout、frame view、warmup/capture/replay 和 Graph cache 的相关条件。
- 纯文字 offset=0；批内不同媒体/不同 delta 按各自 lane 处理。复用地址时输入值可变化，不依赖 capture 时的媒体值。

完成：同一 captured Graph 能在合法相同 shape 下重放变化的请求位置/输入；lane 交换与复用不会串位置；target verifier 的位置不再冒用 drafter 位置。

### D. 闭合联合状态、显存与容量

- 对 accepted/rejected features、context frontier、local KV、GDN replay/fold、tail hidden、stop/cancel/部分提交做统一审阅，改动只服务联合路径。
- 使已有适用的 exact-frontier、append 与 turn/response rewrite reuse 在视觉 DFlash 下成立；测试相同、改变、追加媒体和复用点落在视觉相关边界的情况。未实现的历史分支/通用 checkpoint 能力不扩大声明。
- 保持请求私有可写 GPU 状态；媒体 embedding 引用在 sink/context 消费完成前不能释放。
- 核算每卡的主模型、drafter、Vision 权重、KV、persistent frame、embedding transient、workspace 和 Graph allowance。既有 workspace 的阶段峰值复用必须由真实生命周期支持。
- 优先保持 GPU Vision 的现有布局和一份常驻权重。若共驻显存使目标容量不可用，先区分不可避免的 resident 成本与可消除的重复/临时峰值；不为未经测量的显存假设重构整个 drafter placement。
- CPU Vision 继续是显式选项，独立记录质量与编码时间；不得自动切 CPU。98304 是历史文字 DFlash 的资格配置，不是联合模式容量承诺；180000 更不能自动继承。

完成：小 context 联合执行正确；安全容量实测并公开；无法满足的容量配置明确拒绝或报告分配失败，不静默缩减内容。

### E. 统一开放 Engine、CLI、服务和启动器

- 在同一实现中替换联合模式的拒绝项，保留其他不支持组合/缺失组件的拒绝。
- 加载计划同时选择 Vision 与 DFlash2 对象，验证 GPU/CPU Vision 的放置；不要把验证专用对象变成可执行能力。
- 同步 CLI/serve 参数测试、GUI/TUI 校验、帮助和选项联动，确保请求不会被静默改成别的 backend。
- HTTP 沿现有媒体 acquisition / owning input / Engine 路线工作；保留各协议当前的媒体类型边界，例如不能顺带声称 Anthropic 视频已支持。

完成：双开能启动，文字/图片/视频走已实现路径；模型 inventory 缺失、TP4/PP2 等非法组合继续清晰拒绝。

### F. 质量、状态与性能联合验收

按第 6、7 节执行。先排正确性错误，再做必要的性能定位；profile 仅用于能够改变当前实现决策的瓶颈。不要把验收扩成无边界 benchmark 或硬件调优；不改 power limit/clock。

完成后将稳定契约整合到已有 active references：`AGENTS.md`、`docs/cli.md`、`docs/serving.md`、`docs/gui.md`、`docs/tui.md`、artifact/并发运行时相关维护文档、`tests/README.md` 与 `docs/performance.md`；只更新受影响内容。按仓库文档生命周期规则移除本临时计划及其索引，不留下另一份长期事实源。

## 6. 正确性与质量验收矩阵

### 6.1 复用的测试入口

| 现有文件/目标 | 需保护或扩展的观察行为 |
|---|---|
| `tests/test_cli_options.cpp`、`test_serve_options.cpp`、`test_ninfer_tui.py` | 合法双开和保留的非法组合；启动器不静默改配置 |
| `tests/targets/qwen3_8_27b/test_quasar_load_plan.cpp` | 联合加载、GPU/CPU Vision placement、显存对象 inventory |
| `tests/targets/qwen3_6_27b/test_dflash2_v3_load_plan.cpp` | 可选 DFlash2 组件在联合开关下正确放置；缺包仍拒绝 |
| `test_engine_v100x2_real.cpp` | DFlash Graph/eager、采样、独立 target teacher-forced 验证；加入媒体和真实混合 batch |
| `test_engine_v100x2_prefix_real.cpp` | DFlash frontier/rewrite/stop/replay 的多模态扩展 |
| `test_engine_prefix_real.cpp` | 已有跨 chunk 图片、相同/变化/追加媒体、视觉边界和 MTP 基准；不能直接把 MTP bridge 当 DFlash 正确性 oracle |
| `tools/v100/check_vision_http.py` 与既有 serving contract smoke | 真实图片/视频 ingress、streaming、混合请求、实际多行 decode 证据 |

只扩展有实际回归风险的检查；如既有 fixture 不适合表达联合行为，可新建一个有界 real integration 测试并接入 CMake，不要求为了保留文件结构而扭曲测试。GPU/权重缺失导致 skipped 必须单列，不算通过。

### 6.2 必测行为

- **目标模型数学与位置**：保留既有独立 Op oracle；若位置转换/Op 有改变，增加独立的精确位置 oracle。相同视觉 prompt 和强制 token 下，对 verifier 的 target logits/argmax/state 与非 speculative target 做对应边界比较，沿用适用数值准则。pairwise Graph/eager 或 token 看似合理不能替代数学检查。
- **位置样例**：非零 `rope_delta`、多图、视频时间轴、视觉 span 跨 chunk；同一 batch 不同 delta；相同 Graph 重放变更媒体/位置，lane reuse。
- **提交事务**：零/部分/全部 draft 接受，剩余预算不足一轮、EOS/stop 在轮中、取消、失败后后续请求、context 末端。检查许可/发布 token、KV/GDN、DFlash frontier；不能只比较最后一句话。
- **reuse**：cold、exact hit、稳定 append、改变/追加媒体、turn/response rewrite、stop 后继续；按实际重算量报告 cached tokens。只覆盖最终明确承诺的复用种类。
- **调度**：单请求、C2 文字+图片、C2 文字+视频，至少一组不同采样/不同 delta 的真实重叠执行；若改动涉及批容量，补代表性更大 batch 的状态检查。不能用两个 HTTP 200 代替真实 batch/状态隔离证据。
- **既有路径**：文字 DFlash、Vision+None/MTP 和受影响的 peer family 行为无已知回归；不要求对所有不相关平台做全套审计。

### 6.3 视觉质量证据

固定可复现样例，至少包含 OCR 精确字段、图表读数/关系、多图关联、视频时间顺序及自由描述。优先采用已有本地样例与评分工具；无必要不下载新评测集。

对可精确评分任务检查正确答案，对自由回答使用明确问题相关评分；并列 Vision+None、MTP4 与 DFlash 的结果。高温采样用预先固定的种子集合和一致参数，不把单次文本差异直接判作质量下降。数量和重复次数以能够识别显著退步为限，结论仅覆盖被测范围。

严禁将 smoke tests、保存 packed bytes、target 理论验证机制或若干相同 token，宣传为完整模型无损/新 GPQA 成绩。不得通过重写黄金输出、放宽既有数值阈值来消除失败。

## 7. 性能测量与优化决策

### 7.1 必测收益与倒退场景

性能验收同时包含有望加速和可能倒退的场景。下面每个 ID 都是**必测项**，不能因接受率低、结果为负或不利于总体数字而省略。每项选取少量代表性 fixture，复用同一输入覆盖相关指标，不做所有维度的笛卡尔积。此处规定的是实施后的 benchmark 验收，不表示已经新增或运行了 GPU 测试。

先区分两类对照：

- **实现回归**：改前 vs 改后，在同一原本支持的 backend/config 下比较。保护文字 DFlash 与 Vision+None/MTP4，不能只比较改后 DFlash 和 MTP。
- **联合能力的取舍**：改后 Vision+DFlash vs 同 artifact、同媒体条件的 Vision+MTP4；保留 Vision+None 控制。改前不存在 Vision+DFlash，不能虚构其改前基线，也不能把 DFlash 已有的任务劣势全部归因于本次改动。

| ID | 必测场景 | 对照和负面结果判定重点 |
|---|---|---|
| PERF-01 | 纯文字的高接受率结构化输出与低接受率自由生成各一例 | 文字 DFlash 改前/改后均关闭 Vision；改后再测 Vision OFF/ON。分别暴露共有代码回归和共驻开销；确认 idle tower 不进入 decode。记录显存/容量，不能只挑高接受率 JSONL。 |
| PERF-02 | 原有视觉 backend 的性能保护 | 同一单图长输出与短视频 fixture，在 Vision+None/MTP4 下做改前/改后对照。确认 sink、位置处理或布局的共享改动没有拖慢未使用 DFlash 的路径；不将 DFlash 新增常驻显存算进 MTP 的原配置。 |
| PERF-03 | 单图/图表转 JSON 或 OCR 精确字段的长输出 | Vision+DFlash7 vs MTP4，并有一个 None 控制；检验待验证的 10%～30% decode 目标。记录自然输出长度、质量和总时间，不能只报告最快的一项。 |
| PERF-04 | 看图自由描述、据图创作故事、图片中文字的翻译等可能低接受率的输出 | 在合理长输出预算下比较 DFlash7/MTP4；使用自然任务，不人工破坏 drafter。至少覆盖自由描述/故事与翻译两类；记录实际接受率、每轮提交量和速度。若这些样例接受率并不低，如实记录，不能声称已覆盖低接受率；再补一个有代表性的自然难例，或明确低接受率证据仍缺失。 |
| PERF-05 | 冷视觉请求的极短回答、轮尾草稿浪费 | 同一图片问题分别用 1、8、32 token 输出预算，另保留自然停止短问答。比较 DFlash7/MTP4 的 TTFT、context 构建、total 与实际输出量，检验额外草稿工作是否使短请求变慢；仅 1 个输出 token 时 decode tok/s 标为不适用。 |
| PERF-06 | 视觉编码/长预填充占主导，或视觉证据距离回答较远 | 选择一个多图或多帧视频输入，加一组长文字背景中的视觉问题：视觉证据与回答的逻辑 token 距离超过该 artifact 的 drafter 局部窗口，target 仍保有完整输入。比较同媒体质量下 DFlash7/MTP4 的编码、prefill、decode 和 total，并检查答案。长占用优先实际 85K；超出联合容量则使用明确可运行的较长点并报告容量差距。不得用高 capacity 的短 prompt 代替。 |
| PERF-07 | 多轮前缀复用与失效 | 同一带图会话测 cold、exact hit、稳定文字 append、追加媒体、改变媒体，分别比较 DFlash/MTP4，并与各自适用的改前基线核对。记录 cached/computed tokens、实际重编码和重预填充时间；防止用命中率下降换取局部 decode 加速。 |
| PERF-08 | 一个请求生成时，另一个请求进行冷视觉预填充 | C2 文字+图片与文字+视频各一组；复用上述 fixture。比较联合 DFlash 与 MTP4 的聚合吞吐、整组完成时间、两个请求各自延迟及进行中文字流的停顿。流式时间戳报告最大 token 间隔，数据足够时再报 p95；不能只报聚合 decode 掩盖卡顿。记录实际 batch、队列/预填充等待，不把 offered concurrency 当实际 batch。 |
| PERF-09 | 显存压力与 Graph 持续使用 | 在已公开准入的较高媒体预算/较长实际占用下验证可用容量和每卡峰值；复用代表性 Graph fixture，分别记录首轮 priming 与同 shape 变更媒体/位置后的 warm replay。检查意外 eager 执行、重复 capture、重复编码/分配或额外同步；不能把 priming 混入稳态对照，也不能以小配置可跑声称部署容量保持不变。 |

所有对照固定媒体质量、实际输入、sampling、输出预算和 prefix 条件。固定长度的计时探针用于隔离速度，自然停止任务用于质量和用户延迟；输出长度差异必须公开。初始数值/状态基线为 greedy；另复用 PERF-04 的一个代表性案例，用当前产品支持的非零 temperature/采样配置和预先固定种子集合比较，避免只测 greedy 而遗漏 sampled acceptance 的代价。不要求每个性能 fixture 都再测一遍采样。

GPU Vision 是主性能基准；另用 PERF-05 和 PERF-06 的代表性输入对显式 CPU Vision 做有界检查，分开记录 CPU 编码与 GPU decode，不跨编码设备声称等价提速。只承诺实测的设备组合，不为扩充表格跑无关平台。

模型加载/Graph priming 是否计时必须一致；cold 与 reused-prefix 分开。对照按交替顺序少量配对重复，报告重复次数与波动；约 3% 级小差异不稳定时才增加重复。长视频、85K 或高媒体预算若因当前资源不可运行，保留该行并标为容量受限/未测，说明实际占用和受限原因，不能直接删除或记作通过。

### 7.2 记录项

- 描述性 artifact 身份、硬件/软件环境和明确运行命令；不要求固定 hash 或全量原始 profiler dump。
- 实际 text/media/prompt token、图像网格/视频帧、输出与自然停止 token、draft window、采样、请求并发和实际 batch。
- Vision encode、drafter context/prefill（可辨识时）、主模型 prefill、TTFT、decode wall、total request；记录阶段是否重叠，不能机械相加。
- committed wall decode tok/s = `(published_tokens - 1) / (total_seconds - first_token_seconds)`，或使用既有公开计量契约；并发场景遵循现有聚合口径，不累计重叠墙钟。
- accepted/proposed drafts、各轮提交数/回退计数；报告额外验证/草稿成本与真实收益。
- 每卡显存峰值与主要 reservations、实际支持的 context/KV capacity；CPU Vision 另记 host RAM 和编码开销。
- 每个 PERF ID 的状态（已测/容量受限/环境缺失）、各对照配置、质量检查结果；改前/改后的实现回归与改后 DFlash/MTP 的 backend 取舍分列。
- 对每个可比较项同时给出 `吞吐变化 = (R_candidate / R_control - 1) × 100%` 和 `延迟变化 = (T_candidate / T_control - 1) × 100%`，后者正值表示变慢；无适用 decode 阶段时不计算吞吐比例。提供最差退步项，不用简单平均数掩盖它。

### 7.3 如何对待性能倒退

- **原有路径的实现回归**：改前/改后或文字 DFlash 的 Vision OFF/ON 若出现超出重复测量波动的稳定回退，定位其原因；约 3% 是触发调查的参考，不是允许忽略小回退或放宽正确性阈值的豁免线。先排除新增同步、重复位置计算/拷贝、Graph 不命中、错误布局和显存压力。可消除且由本次改动引入的显著回归须解决后再关闭对应验收项；无法消除的共驻资源成本单独量化，不靠降低媒体质量补数字。
- **DFlash 的任务取舍**：视觉 decode 接受率低、或 DFlash7 的 total 稳定劣于 MTP4 时，在最差的代表性失败 fixture 上比较合法草稿窗口 K=1/3/7（预算不足的情况按产品规则执行），保持同一媒体/任务和采样配置；选择有证据的配置建议。先保留默认窗口的负面结果，不能只保留调优后最快的数。
- **阶段与尾延迟退步**：只有预填充更慢时，确认必要的 context append 和 feature 生命周期，再判断是否存在冗余；只有混合请求卡顿时，区分视觉编码、prefill 调度、Graph 与 decode 工作。不要以局部/聚合 decode 快掩盖 TTFT、total 或进行中文字流的停顿变差。
- 不保证每类任务都优于 MTP。若最终某类任务稳定更慢，交付已验证的联合能力和适用配置/限制，保留用户显式选择；不得隐式更换 backend。动态草稿策略或新的 MTP fallback 只有实测表明是必要且用户目标允许时才另作明确设计，不能悄悄加入本轮。

最终性能结果必须逐项保留 PERF-01～09、最差退步和未测原因；已测、存在已知退步、受资源阻塞是不同状态，不能都记作“通过”。性能比较留在 benchmark/资格报告，不将噪声敏感的 tok/s 阈值塞进日常 CTest。

## 8. 恢复执行步骤与命令起点

以后接手时按以下顺序直接开展，无需重新确认普通实现选择：

1. 读 `AGENTS.md` 与本文件，`git status --short`；核对第 3 节的关键拒绝和执行缺口是否仍存在。
2. 明确本轮 maintainer/GPU 环境和现成 artifact。**本文件编写于 Windows checkout，仅做了源码/历史文档检查，没有运行 CUDA，也不假定当前终端存在 Linux GPU、CUDA 或模型文件。** 缺失环境时可先完成代码/host checks，GPU 资格与测量保持未完成并说明所需资源，不能伪造路径或结果。
3. 依次完成 A～F；以该阶段的源码变化和实际行为为准更新进度。不要把重读全仓或再写计划作为启动条件。
4. 构建时控制总 host CPU 使用在用户约 85% 上限以内；GPU 测量保持必要的 health 日志，发生中断只补缺失有效 case，不改功耗/频率。
5. 实现后给用户已完成能力、质量/数值证据、性能变化、容量与未验证限制。用户未要求时不创建 commit、不 push。

现有 CTest 名称（先用 `ctest --test-dir <build> -N` 核对，不将 skipped 当通过）：

```text
ninfer_qwen3_8_27b_dflash2_v3_load_plan_test
ninfer_quasar_load_plan_test
ninfer_qwen3_8_27b_v100x2_real_test
ninfer_qwen3_8_27b_v100x2_prefix_real_test
ninfer_qwen3_6_27b_prefix_real_test
ninfer_qwen3_6_27b_vision_tp2_real_test
```

以下是**已有文字 DFlash gate 的 Linux 命令起点**，不是尚未实现的联合测试命令。`NINFER_V100X2_ARTIFACT` 必须设置为执行环境中核实过的完整路径；构建目录按该环境调整：

```bash
: "${NINFER_V100X2_ARTIFACT:?set the verified absolute .ninfer artifact path}"
NINFER_V100X2_SPEC=dflash \
  ctest --test-dir build-v100 \
  -R 'ninfer_qwen3_8_27b_v100x2_(real|prefix_real)_test' \
  --output-on-failure
```

现有视觉 fixture 使用另一套入口：`NINFER_QWEN3_6_27B_NVFP4_WEIGHTS=<明确 artifact>`、`NINFER_TEST_TP2=1`、`NINFER_TEST_MTP_DRAFTS=4`。它当前固定 MTP，不能仅设置 `NINFER_V100X2_SPEC=dflash` 就声称跑过视觉 DFlash；实现时必须补真正的联合测试选择/入口并更新有效命令。

HTTP 基础检查入口是 `tools/v100/check_vision_http.py`；使用选定的 Python 3.11 和专用测试服务。现有脚本的图片并发检查不能代替新增文字+视觉 DFlash 混合 batch 验证。Python 改动做相关 `py_compile` 和有意义的 tests；C++/CUDA 按实际改动构建相关 targets、跑对应 oracle/real gates。无需安装或升级无关依赖。

## 9. 完成条件与当前进度

完成条件：

- [ ] 真实图片/视频请求使用 DFlash，所有相关准入与 active docs 一致。
- [ ] 多模态 feature capture、target/drafter 位置、Graph/peer 和提交状态闭合。
- [ ] 代表性数值/teacher-forced、Graph/eager、reuse、stop/cancel 与混合并发检查通过；缺失 artifact/硬件的项目明确标注未验证。
- [ ] 现有文字 DFlash、Vision+None/MTP 的相关回归检查通过。
- [ ] 提供有边界的视觉质量对照，未用“能出字”代替质量证据。
- [ ] PERF-01～09 全部有明确结果/状态，包含低接受率自然任务、短回答、重编码/长预填充、前缀命中失效、混合请求卡顿及显存/Graph 压力；资源受限项保留未验证说明，不能记通过。
- [ ] 提供原有路径改前/改后的性能保护结果，以及同配置下纯文字双开开销、视觉 MTP4/DFlash 的阶段/端到端性能及容量；报告最差退步、必要的 K=1/3/7 对照和配置建议，不用平均数隐藏负面结果。
- [ ] 本次改动引入的可消除显著性能回归已处理；DFlash 原有任务劣势和不可避免的共驻成本有明确证据与适用范围，不静默切 backend 或降低媒体质量。
- [ ] 清除被替代的联合互斥/测试表述；不删除其他有效限制，不覆盖独立的媒体预算设计。
- [ ] `git diff --check` 和相关 active-link 检查通过；结果满足仓库完成条件，不扩张无关工作。
- [ ] 稳定结论已并入现有 active references，本临时计划及其索引按生命周期移除；未经要求不提交。

本次已完成：源码可行性分析、历史性能证据核对、实施/验收计划落盘。**尚未修改运行时代码、构建、执行 GPU/质量/性能联合测试。**
