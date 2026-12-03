# Gather + QSMLA CSA 融合算子（656B KV）

面向 Ascend 950 的 CATLASS Python DSL 算子：把 **KV 记录 gather/refill（Host ↔ Hot）**
与 **QSMLA / CSA 注意力**（128-token 因果窗口 + sparse top-k 2048）融合进一次 kernel
launch。上游 solve（如 vLLM-Ascend `hisparse_resolve_residency`）给出的 resolved/miss
可以直接喂给算子，调用内不再做 descriptor 计算。

- 输入 `q: [T, H, 576]` bf16（TND），`H ∈ {8,16,32,64}`
- 输出 `out: [T, H, 512]` bf16，`lse: [1, T, H]` fp32
- KV 记录 656B：512B FP8-E4M3 + 64 bf16 RoPE（128B）+ 4 fp32 scale（16B），页大小 128 token
- 支持 `cmp_ratio ∈ [1,128]`、`mask_mode ∈ {0,3}`、
  布局 `PA_BSND / PA_BBND / PA_BNBD / PA_BLNBD`
- 融合单 kernel 路径 + 多 kernel 对照路径；支持 eager、NPUGraph capture/replay、
  `torch.compile(backend="npugraph_ex")`

## 目录与模块

| 文件 | 作用 |
|---|---|
| `solved_graph.py` | **生产推荐入口**：solve 直供 descriptor（`pack_window` / `pack_cmp` / `attention`） |
| `csa.py` | host 侧入口 `run_csa` / `run_csa_prebuilt`，kernel 声明与 launch 参数 |
| `mode2_base.py` | 融合 kernel 主体（gather/refill、QK、softmax、PV、LSE） |
| `window.py` | 全功能研究入口 `window.run`（多 kernel / 融合、ratio、布局） |
| `gather_rows.py` | 独立 656B gather/refill kernel（多 kernel 对照基线） |
| `graph.py` | `StaticGatherCSA`：定长图 capture/replay（旧入口） |
| `model_graph.py` | `torch.library` 化的 modelgraph 入口（内部重建 descriptor） |
| `registration.py` | flash-infer custom kernel 注册与 `run` |
| `plan.py` | host 侧 gather plan 构建（多 kernel 路径） |

## 入口选择

| 场景 | 入口 |
|---|---|
| **生产推荐**：solve 已给出 resolved/miss | `solved_graph.attention` + `pack_window` / `pack_cmp` |
| 旧 modelgraph 兼容 | `model_graph.attention`（每步在 device 上重建 descriptor，慢） |
| flash-infer registration | `registration.run`（`KERNEL_ID = custom/attention/mixed_quant_sparse_flash_mla_gather/Ascend950`） |
| 研究/对照 | `window.run`（fused / 多 kernel、全布局） |
| 定长图（旧） | `graph.StaticGatherCSA(fused_single=True)` |

**性能关键**：descriptor（每行每个 KV 槽位读 Hot 还是 Host 的映射）必须由 solve
提供或预构建。在融合调用里每步重建会额外引入 ~0.05–0.11ms 的 device 小算子 + host
开销，这是之前融合反而不如“小算子拼接”的根因。

## 数据契约

### q
- `[T, H, 576]`、bf16、连续，**TND**（唯一支持的 q layout；NTD 需在入口转置）。
- `H ∈ {8,16,32,64}`；H=8 在 kernel 内映射到 M=16（cube 最小）。调试可用
  `MQLS_PAD_HEADS=1` 回退到 M=64 补零路径。
- 每个 sequence 的 query 行数相同（等 span）；不同 batch 的 KV 长度可以不同（varlen）。

### KV / 页表（Hot cache）
- `PA_BSND` / `PA_BBND`：`[P,128,1,656]`；`PA_BNBD`：`[P,1,128,656]`；
  `PA_BLNBD`：`[P,L,1,128,656]`（`layer_id` 选层）。
- dtype `uint8` / `float8_e4m3fn`，连续。
- `ori_block_table` / `cmp_block_table`：int32 `[B, width]`；逻辑页 → 物理页。
- `seqused_ori_kv` / `seqused_cmp_kv`：int32 `[B]`。
- `cmp_sparse_indices`：int32 `[T,2048]`（或 `[T,1,2048]`）。

### Host cache
- 每行 656B 的 Host 数组，需 `aclrtHostRegister` 注册，把返回地址作为
  `ori_host_address` / `cmp_host_address` 传入。
- `ori_host_row_by_token` / `cmp_host_row_by_token`：int32 `[total_tokens]`，
  **-1 = hit（读 Hot），≥0 = miss（读该 Host 行）**。

### solve 输出（cmp/sparse 部分）
- `cmp_device`：int32 `[T,2048]`，Hot 物理行（solve 的 `attention/output`）。
- `cmp_resolved`：int32 `[T,2048]`，Host 行。
- `cmp_miss`：uint8/bool/int32 `[T,2048]`，非 0 = miss；
  `host_desc = where(miss, resolved, -1)`（不要用 `resolved>=0` 推断 miss）。

## 描述符语义

Kernel 需要两块 int32 张量，形状均为 `[T, 128 + 2048]`：

| 张量 | 含义 |
|---|---|
| `desc[:, :128]` | 128-token 因果窗口的 Hot 物理行；-1 = 无效 |
| `desc[:, 128:]` | top-k 槽位的 Hot 物理行；-1 = 无效 |
| `host_desc` 同布局 | **-1 = hit（读 Hot），≥0 = miss（读 Host 行）** |

### 推荐用法（solve 直供）

```python
import torch
from flashinfer.catlass_dsl.attention.mixed_quant_sparse_flash_mla_gather import solved_graph as sg

T, H = q.shape[0], q.shape[1]
desc = torch.empty((T, 128 + 2048), dtype=torch.int32, device="npu")
host = torch.empty_like(desc)

# 长度变化时刷新 128-token 窗口（可缓存）；span = 每序列 query 行数
sg.pack_window(q, ori_block_table, ol, ori_host_row_by_token,
               span, ori_pages=len(ori_hot), desc=desc, host_desc=host)

# 每个 step（solve 之后）：只写 cmp 段，2 次 copy + 1 次 where
sg.pack_cmp(desc, host, cmp_device, cmp_resolved, cmp_miss)

# 融合调用（不做 descriptor pass）
out, lse = sg.attention(q, ori_hot, cmp_hot, desc, host,
                        ori_host_address, cmp_host_address,
                        layout_kv="PA_BSND", layer_id=0, lse=True)
```

一次性打包（调试/兼容）：

```python
desc, host = sg.pack_descriptors(
    q, ori_block_table, cmp_block_table, cmp_sparse_indices, ol, cl,
    ori_host_row_by_token, cmp_host_row_by_token, span,
    ori_pages=len(ori_hot), cmp_pages=len(cmp_hot),
    cmp_device=cmp_device, cmp_resolved=cmp_resolved, cmp_miss=cmp_miss)
```

`pack_cmp` 实测约 0.08–0.10ms；完整 `pack_descriptors` 在 eager torch 下约 0.55–0.69ms
（小算子 dispatch 主导）。若 solve 能直接产出 packed `desc/host_desc`，可跳过打包。

### 入图

```python
# 手动 capture / replay
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    out, lse = sg.attention(q, ori_hot, cmp_hot, desc, host,
                            ori_host_address, cmp_host_address, lse=True)
# 每步 sg.pack_cmp(...) 更新同一块 desc/host 显存后：
graph.replay()

# 或 npugraph_ex
forward = torch.compile(sg.attention, backend="npugraph_ex",
                        fullgraph=True, dynamic=False,
                        options={"clone_input": False})
```

注意：
- shape、Host 地址在图捕获前后必须固定；长度变化时只更新 `desc/host` 的内容，
  不要重新分配。
- op 名为 `qsmla_gather_solved::attention`（fake 已注册）。

## 典型性能

测量口径：8 卡并行、单进程单例；`device` 为 `torch_npu.profiler Level1` 的 kernel
时间（按 Step Id 求和/重复次数），`e2e` 为含 host 的墙钟中位数（3 warmup + 10 reps）。
基线“拼接”= 2 个独立 `gather_rows` kernel + CSA kernel（功能等价，gather plan 预构建）。

### H=64，miss=0，设备时间（ms）

| B | KV | ref 小算子 | 小算子拼接 | 融合（每步重建） | 融合（solve 直供） |
|---:|---:|---:|---:|---:|---:|
| 1 | 64K | 0.0419 | 0.0411 | 0.0978 | **0.0365** |
| 8 | 64K | 0.0767 | 0.0801 | 0.1737 | **0.0702** |
| 40 | 64K | 0.2422 | 0.2654 | 0.4529 | **0.2375** |
| 40 | 128K | 0.2518 | 0.2725 | 0.4612 | **0.2388** |
| 40 | 1M | 2.3439 | 1.6507 | 2.4685 | **1.5599** |

### 图 e2e（ms，含 host）

| B | KV | 小算子拼接 | 融合（solve 直供） |
|---:|---:|---:|---:|
| 1 | 64K | 0.0795 | **0.0702** |
| 8 | 128K | 0.1402 | **0.1173** |
| 40 | 128K | 0.4189 | **0.3737** |
| 40 | 1M | 2.4880 | **2.3590** |

### miss 比例的影响（B=40，H=64，设备时间 ms，NPU 驻留 Host）

| KV | miss 0% | miss 50% | miss 90% | miss 100% |
|---:|---:|---:|---:|---:|
| 拼接 128K | 0.2725 | 0.7295 | 0.9038 | 0.9216 |
| 融合 128K | **0.2388** | **0.3331** | **0.3320** | **0.3149** |
| 拼接 1M | 1.6507 | 2.4137 | 3.0031 | 3.1476 |
| 融合 1M | **1.5599** | **1.5784** | **1.5847** | **1.5796** |

- 336 个配置（B 1–40 × KV 64K/128K/1M × miss 0/50/90/100% × H 8/16/32/64）中，
  融合（solve 直供）在 **device 332/336、图 e2e 333/336** 不劣于等价小算子拼接；
  其余为 ≤0.005ms 的噪声级差值。device 加速比中位 **1.58×**、最大 3.58×。
- 入图相比 eager：B=1/64K 0.31ms → 0.07ms；大 shape 两者收敛。
- miss 越高融合优势越大（gather/refill 与 QK/PV 重叠，拼接是 3 个串行 kernel）。
- CPU Host DVA + 高 miss 受 DMA 带宽限制（B=40/128K、100% miss 时 device ~3.3–3.9ms）；
  部署尽量把 Host 缓存放设备侧或降低 miss。
- H<64 计算量确实随 H 缩小且逐位正确，但 656B gather 占主导，device 仅快 3–5%。
- KV=1M + 大 B（≥16）受 HBM/TLB 局部性影响变陡；拼接/参考同样变陡。

## 限制与注意事项

- q 只支持 TND；NTD 需入口转置。
- 等 query span；KV 长度可 varlen。一般 varlen（每 batch query 行数不等）需用
  `cu_seqlens` 调用 `pack_window`（已支持）并自行按行组织 q。
- `model_graph.attention` / `registration.run` 仍走旧的每步重建路径，尚未迁移到
  `solved_graph`。
- 尚未与真实 `hisparse_resolve_residency` 联调（当前用内部 descriptor 生成器
  模拟 solve 输出做逐位验证）。
- M=8 不支持（cube 最小 16）；H=8 用 M=16。
- 已逐位验证的覆盖：H=8/16/32/64；ratio 1–128 全量；varlen；B 1/8/40/64/80；
  KV 16K–1M；PA_BSND/BNBD/BLNBD。B>80 与 1M 的 B>40 未覆盖。

## 验证与性能证据

开发工作区 `/home/w00882800/mqls_gather_fused/`：

- `INTEGRATION.md`：更详细的接入说明；
- `STATUS.md`、`HEAD_GENERALIZATION_DEBUG.md`：实现状态与调试记录；
- `tools/solved_graph_smoke.py`：solve 直供入口逐位验证（eager / 图 / npugraph_ex /
  长度更新）；
- `tools/head_sweep*.py`：H<64 与 ratio/varlen/B 覆盖；
- `tools/bench_grid.py`、`run_grid_shards.sh`、`summarize_grid.py`：336 配置性能网格；
- `evidence/benchmark/perf_grid_20261203.{md,json,csv}`、`perf_grid_highlights.md`。
