# Formulas and sources

This page explains every number Tensorfit reports. The code follows these formulas exactly. The inputs and assumptions are visible in the output so you can check or change them.

## Units and rounding

- Memory is counted in bytes. Reports show GiB: `1 GiB = 2^30 bytes`, `1 MiB = 2^20 bytes`.
- Memory bandwidth is in decimal GB/s: `1 GB/s = 10^9 bytes/s`.
- Catalog field `vram_mib` uses binary units, like `nvidia-smi`. A 24 GB card is `24,576 MiB`.
- Weight payload and quant metadata round up to whole bytes. Group counts also round up, because a partial last group still needs one set of metadata.
- Reserve bytes round up. The activation result rounds up.

## Weight memory

For a model with `P` parameters and a format with `b` bits per weight:

```
payload bytes  = ceil(P * b / 8)
effective bits = b + 8 * (scale_bytes + zero_bytes) / group_size      (when group_size > 0)
metadata bytes = ceil(P / group_size) * (scale_bytes + zero_bytes)    (when group_size > 0)
weights bytes  = payload bytes + metadata bytes
```

When `group_size` is 0, the format has no group metadata and `effective bits = b`.

With `P = 1,000,000,000`:

| Format | Bits | Group | Scale + zero bytes | Payload | Metadata | Total | Effective bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` | 16 | 0 | 0 | 2,000,000,000 | 0 | 2,000,000,000 | 16.00 |
| `int8` | 8 | 128 | 2 | 1,000,000,000 | 15,625,000 | 1,015,625,000 | 8.125 |
| `q4` | 4 | 128 | 2 + 2 | 500,000,000 | 31,250,000 | 531,250,000 | 4.25 |
| `q5` | 5 | 128 | 2 + 2 | 625,000,000 | 31,250,000 | 656,250,000 | 5.25 |

`effective bits` is arithmetic on the whole group: each 128 weights add 32 bits (4 bytes) for q4 and q5, and 16 bits (2 bytes) for int8. The total byte count rounds payload and each group separately, so for small, non-divisible parameter counts it can be a few bytes larger than `P * effective_bits / 8`.

This is a generic packed group-quantization model: `b` bits per weight plus one scale and optionally one zero point per group of weights. It is not a byte-exact layout of any one kernel format. Real GGUF K-quants use superblocks with packed scales and minimums; some 4-bit formats use different group sizes or keep some layers at higher precision. Edit `catalogs/quants.json` to match the format you deploy. For example, a format measured at 4.5 effective bits per weight can be entered as 4 bits with 4 bytes of metadata per 64 weights (`4 + 32/64 = 4.5`).

Block-wise quantization constants come from QLoRA ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)). Group-wise scaling is also used by AWQ ([Lin et al., 2024](https://arxiv.org/abs/2306.00978)); group size 128 is a common default in AWQ and GPTQ tooling. See the [llama.cpp quantize documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) for the layouts used by GGUF files.

## KV cache

Each token stores one key vector and one value vector per KV head in every layer. With grouped-query attention, the number of KV heads is smaller than the number of query heads.

```
KV bytes for one layer, one token, one sequence = 2 * kv_element_bytes * kv_heads * head_dim
```

`kv_element_bytes` is fixed at 2 for FP16 in this version. For `B` sequences and context `C`:

```
KV = B * 2 * 2 * kv_heads * head_dim * [ (L - L_local) * C + L_local * min(C, window) ]
```

- `L` is the number of layers.
- `L_local` is the number of local sliding-window layers. Set it to 0 for an all-global model.
- `window` is the sliding-window size. When `C` is at or below the window, local and global layers hold the same number of tokens. Above the window, local layers stop growing.

Examples:

- **Llama 3.1 8B:** `2 * 2 * 8 * 128 = 131,072` bytes per token. At 8,192 tokens that is `1,073,741,824` bytes, or 1 GiB. Batch 4 at 4,096 tokens is 2 GiB.
- **Gemma 2 27B:** 23 local layers with a 4,096-token window and 23 global layers. Each layer-token takes `2 * 2 * 16 * 128 = 8,192` bytes. At 8,192 tokens: `8,192 * (23 * 4,096 + 23 * 8,192) = 2,315,255,808` bytes, about 2.16 GiB.

The KV cache does not depend on the number of query heads, the hidden size, or the vocabulary. Sources: the KV cache calculation in the PagedAttention paper ([Kwon et al., SOSP 2023](https://arxiv.org/abs/2309.06180)) and [Dive into Deep Learning, section 11.3](https://d2l.ai/chapter_transformers/kv-cache.html).

## Activations

Tensorfit estimates the peak activation working set of one forward pass:

```
activation bytes = ceil(B * min(C, prefill_chunk) * hidden_size * activation_elements_per_hidden * 2)
```

Defaults: `prefill_chunk = 512`, `activation_elements_per_hidden = 12`, and 2 bytes per element (FP16/BF16).

- The `min(C, prefill_chunk)` term reflects chunked prefill: one pass holds at most one chunk of tokens, not the whole context. A decode pass holds one token per sequence, which is smaller.
- The factor 12 is a transparent heuristic. A gated MLP with intermediate width about `3.5 * hidden_size` has roughly `hidden_size + 3 * intermediate_size ≈ 11.5 * hidden_size` live elements at its peak (input, gate projection, up projection, and their product). Tensorfit rounds that to 12. Flash-attention-style kernels avoid materializing the full `C x C` score matrix, so that term is left out.
- This factor is not measured on a specific engine. Attention scratch space, fused-kernel choices, sequence parallelism, and temporary buffers differ by runtime. Use `-activation-factor` and `-prefill-chunk` or the API options to match measurements from your engine.
- Logits are not modeled as a full `B * C * vocab` buffer. Chunked-prefill engines such as vLLM compute logits only for selected positions.

Each tensor-parallel rank is charged the full activation figure. Some activations are sharded in real tensor parallelism, so this is conservative.

## Framework overhead and reserve

```
framework overhead per GPU = framework_overhead_mib * 2^20 bytes       (default 512 MiB)
reserve_i                  = ceil(VRAM_i * reserve_percent / 100)        (default 5%)
```

Framework overhead covers CUDA context, allocator retention, communication buffers, and graph capture. The 512 MiB default is an assumption, not a measurement; change it with `-overhead-mib` or `framework_overhead_mib`.

The reserve is capacity held back, not memory the model uses. The total footprint is therefore `used + reserve`, and a plan fits only when that footprint is no larger than VRAM.

## Tensor-parallel split and fit

For a setup with `N` ranks, total weights `W`, and total KV cache `KV`:

```
s_i(X) = floor(X / N) + 1   if i < X mod N
         floor(X / N)       otherwise
```

Rank `i` gets `s_i(W)` weight bytes and `s_i(KV)` KV bytes. The parts always add back to the total.

```
A_i = activation bytes (full, not split)
O_i = framework overhead per GPU
U_i = s_i(W) + s_i(KV) + A_i + O_i
T_i = U_i + reserve_i
fits_i = T_i <= VRAM_i
fits = true only when fits_i is true for every rank
```

The whole-set memory breakdown sums each line over all ranks:

```
weights + kv cache + (N * A_i) + (N * O_i) + reserve = total
headroom = sum(VRAM_i) - total
```

A mixed setup can have positive total headroom and still fail, because each rank must fit in its own card. For example, an 8 GiB card plus a 15 GiB card with equal shards can have positive total headroom while the 8 GiB rank is over its limit. Tensorfit checks each rank, not just the total.

Tensor parallelism in real serving engines also replicates some parameters (norms, sometimes embeddings) and uses different layouts for weights and KV cache. Tensorfit's even split is an approximation.

## Largest context that fits

For each selected format, Tensorfit checks context 1. If that fails, `max_context` is 0 and `fits` at the requested context is false. Otherwise it binary-searches the interval `[1, model.max_context]` with the same per-rank fit check.

The footprint never decreases as context grows: activation memory is non-decreasing, and KV memory never decreases; its slope drops for local layers at the sliding-window boundary (it is flat there only when every layer is local). That makes binary search valid. The result is an exact token count under this model, capped at the model's `max_context`.

`speed` is reported only when the requested context fits. A format can fail at the requested context, still have a positive `max_context`, and still have a cheapest set at the requested context.

## Decode speed estimate

Decode is treated as memory-bandwidth bound. One decode step reads every weight once and the KV cache for each sequence once. For rank `i`:

```
bytes_i  = s_i(W) + s_i(KV at the requested context and batch)
time_i   = bytes_i / (bandwidth_gbs_i * 10^9 * tp_efficiency^(N - 1))
t_step   = max(time_i over all ranks)
per-sequence tokens/s = 1 / t_step
aggregate tokens/s    = batch * (1 / t_step)
```

- `tp_efficiency` defaults to 0.9 and must be between 0.1 and 1. One rank has no penalty (`0.9^0 = 1`). Two ranks use 0.9; eight ranks use `0.9^7 = 0.478`. This is a simple allowance for tensor-parallel communication and smaller per-GPU matrices, not a measured curve.
- For mixed cards, the slowest rank sets the step time, because each rank holds an equal shard.
- For batch greater than 1, weights are read once and shared, while KV reads grow with batch. The `tokens_per_sec` field is aggregate output tokens per second across all sequences. `tokens_per_sec_per_sequence` is the single-sequence rate.

Example: Llama 3.1 8B in q4 on one RTX 4090 at 8,192 tokens, batch 1:

```
weights = 4,266,076,288 bytes
KV      = 1,073,741,824 bytes
bytes   = 5,339,818,112
rate    = 1,008e9 / 5,339,818,112 = 188.77 tokens/s
```

This is a roofline ceiling. Prefill, compute limits, memory latency, kernel efficiency, batching overhead, and quantization kernel cost can all lower the real rate. The approach follows the memory-bound decode analysis in [Dive into Deep Learning, section 11.3](https://d2l.ai/chapter_transformers/kv-cache.html) and NVIDIA's [inference optimization overview](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/).

## Cheapest set that fits

For each selected format, Tensorfit tests every candidate GPU at sizes 1 through `max_gpus`:

1. Build a homogeneous set of that size.
2. Apply the same per-rank fit check at the requested context and batch.
3. If it fits, estimate its aggregate tokens/s.
4. Keep the set with the lowest total price (`count * price_usd`). Ties go to higher estimated tokens/s, then fewer GPUs, then the GPU id in lexicographic order.

The plan-level `cheapest_fit` compares each format's winning set. Ties go to higher estimated tokens/s, then fewer GPUs, then the format order in the quant catalog. Price and token/s comparisons use a tiny tolerance (1e-9 USD and 1e-12 tokens/s) so floating-point noise does not break ties. If no set fits, the result is `null` in JSON and `none` in the table.

Only homogeneous sets are searched. Mixed sets can be cheaper or fit differently because of per-rank limits and bandwidth; evaluate one directly with `-gpus`. The default candidates are all GPUs in the GPU catalog. Use `-candidates` or the API `candidates` field to restrict the search. Prices are rough USD street estimates set in December 2026, not vendor quotes.

## Catalog sources

### Models

| Model id | Source config | Notes |
| --- | --- | --- |
| `llama-3.1-8b` | [meta-llama/Llama-3.1-8B-Instruct config.json](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/config.json) | 32 layers, 32 query heads, 8 KV heads. `head_dim` is `hidden_size / attention_heads = 128`. Parameter count from BF16 tensor metadata. |
| `qwen2.5-7b` | [Qwen/Qwen2.5-7B-Instruct config.json](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) | 28 layers, 4 KV heads. Context uses the native config value of 32,768. |
| `mistral-7b-v0.3` | [mistralai/Mistral-7B-Instruct-v0.3 config.json](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/blob/main/config.json) | 32 layers, 8 KV heads, no sliding window in this config. |
| `gemma-2-27b` | [google/gemma-2-27b config.json](https://huggingface.co/google/gemma-2-27b/blob/main/config.json) | 46 layers, 16 KV heads, `head_dim = 128`. Alternating attention: 23 local layers with a 4,096-token window and 23 global layers, matching the [Gemma 2 report](https://arxiv.org/abs/2408.00118) and the [reference config](https://github.com/google/gemma_pytorch/blob/main/gemma/config.py). The report lists vocabulary 256,128; the HF `config.json` lists 256,000, which is the value used here. Vocabulary does not enter the memory formulas. |
| `qwen2.5-32b` | [Qwen/Qwen2.5-32B-Instruct config.json](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json) | 64 layers, 40 query heads, 8 KV heads. The model card supports 131,072 tokens with YaRN, but its `config.json` is set to 32,768. Tensorfit uses the native config value and does not model YaRN. |
| `llama-3.3-70b` | [meta-llama/Llama-3.3-70B-Instruct config.json](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/main/config.json) | 80 layers, 64 query heads, 8 KV heads, `head_dim = 128`. Parameter count from BF16 tensor metadata. |

Parameter counts are the sum of BF16 tensor sizes in each model repository divided by two bytes. They match the parameter totals reported in the model cards.

### GPUs

VRAM and bandwidth are vendor peak figures. `vram_mib` follows the marketed memory capacity in binary units. Prices are rough estimates and are not from vendors.

| GPU id | VRAM (MiB) | Bandwidth (GB/s) | Class | Source |
| --- | ---: | ---: | --- | --- |
| `rtx-3060` | 12,288 | 360 | consumer | [NVIDIA RTX 3060](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/) (192-bit GDDR6 at 15 Gbps) |
| `rtx-4060-ti-16gb` | 16,384 | 288 | consumer | [NVIDIA RTX 4060 Ti](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti) |
| `rtx-3090` | 24,576 | 936 | consumer | [NVIDIA RTX Blackwell architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [RTX 3090 page](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3090-3090ti) |
| `rtx-4090` | 24,576 | 1,008 | consumer | [NVIDIA RTX Blackwell architecture whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) |
| `rtx-5090` | 32,768 | 1,792 | consumer | [NVIDIA GeForce RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) |
| `l4` | 24,576 | 300 | datacenter | [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4) |
| `rtx-a6000` | 49,152 | 768 | workstation | [NVIDIA RTX A6000 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf) |
| `l40s` | 49,152 | 864 | datacenter | [NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s) |
| `a100-40gb` | 40,960 | 1,555 | datacenter | [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) |
| `a100-80gb` | 81,920 | 2,039 | datacenter | [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) (80GB SXM) |
| `h100-80gb` | 81,920 | 3,350 | datacenter | [NVIDIA HGX H100/H200 reference architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) (80GB HBM3) |
| `h200-141gb` | 144,384 | 4,800 | datacenter | [NVIDIA HGX H100/H200 reference architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) (141GB HBM3e) |
| `mi300x-192gb` | 196,608 | 5,300 | datacenter | [AMD Instinct MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html) |

### What is not modeled

Tensorfit does not model compute-bound prefill, attention kernel time, communication volume beyond the `tp_efficiency` factor, quantization kernel overhead, paged KV blocks, prefix caching, KV quantization, CPU offload, or pipeline parallelism. It also assumes every parameter uses the same weight format. See the limitations in the [README](../README.md#limitations).
