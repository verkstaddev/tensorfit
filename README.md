# Tensorfit

[![CI](https://github.com/verkstaddev/tensorfit/actions/workflows/ci.yml/badge.svg)](https://github.com/verkstaddev/tensorfit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Tensorfit answers one question: **which quantized versions of a language model fit on a given GPU setup, at what context length, and how fast can they decode?**

It gives a line-by-line memory budget, the largest context that fits, a memory-bandwidth decode estimate, and the cheapest GPU set that fits. One Go library powers both the CLI and the HTTP API.

## Install

```sh
go install github.com/verkstaddev/tensorfit/cmd/tensorfit@latest
```

Tensorfit needs Go 1.24 or newer and has no third-party dependencies.

## Worked example

Ask whether a 70B model fits on two 32 GB cards at a 16,384-token context:

```sh
tensorfit plan -model llama-3.3-70b -gpus rtx-5090:2 -context 16384
```

![Tensorfit CLI output for Llama 3.3 70B on two RTX 5090 cards](docs/tensorfit-plan.png)

How to read the result:

- **FP16 and INT8 do not fit** on 2x RTX 5090. Their total footprints are 140.80 GiB and 76.12 GiB against 64.00 GiB of VRAM.
- **4-bit fits with 19.70 GiB of headroom.** The requested context is 16,384 tokens. The largest context that fits is 80,953 tokens, under the model limit of 131,072. The decode estimate is 75.3 tokens/s.
- **5-bit fits with 11.49 GiB of headroom.** Its limit is 54,039 tokens at an estimated 62.4 tokens/s.
- **Cheapest overall: 4-bit on 4x RTX 3060 for $1,120**, at an estimated 24.5 tokens/s. This search uses the rough prices in `catalogs/gpus.json` and tries homogeneous sets of up to 8 cards. Use `-candidates` to restrict it to cards you would actually buy.
- The bottom table shows the tensor-parallel split per card. Weights and KV cache are divided evenly. Activations and framework overhead are charged in full to each rank.

Other GPU list forms: `-gpus rtx-4090,rtx-3090` for a mixed setup, or `-gpus rtx-4090:2` for two identical cards.

Add `-json` to get the same plan as machine-readable JSON. Add `-quant q4` to evaluate one format. Run `tensorfit plan -h` for every flag.

Exit codes: 0 on success, 2 for a malformed flag or an out-of-range option value, and 1 for catalog loading or planning errors such as an unknown model or quant, a context above the model limit, or a bad catalog file.

## What is in the catalogs

| Model id | Parameters | Layers | KV heads | Head dim | Vocab | Max context | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `llama-3.1-8b` | 8,030,261,248 | 32 | 8 | 128 | 128,256 | 131,072 | GQA |
| `qwen2.5-7b` | 7,615,616,512 | 28 | 4 | 128 | 152,064 | 32,768 | Native config context |
| `mistral-7b-v0.3` | 7,248,023,552 | 32 | 8 | 128 | 32,768 | 32,768 | GQA |
| `gemma-2-27b` | 27,227,128,320 | 46 | 16 | 128 | 256,000 | 8,192 | 23 local sliding-window layers at 4,096 tokens |
| `qwen2.5-32b` | 32,763,876,352 | 64 | 8 | 128 | 152,064 | 32,768 | Native config context |
| `llama-3.3-70b` | 70,553,706,496 | 80 | 8 | 128 | 128,256 | 131,072 | GQA |

Four weight formats are included:

| Quant id | Bits | Group size | Scale bytes | Zero bytes | Effective bits per weight |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp16` | 16 | 0 | 0 | 0 | 16.00 |
| `int8` | 8 | 128 | 2 | 0 | 8.125 |
| `q4` | 4 | 128 | 2 | 2 | 4.25 |
| `q5` | 5 | 128 | 2 | 2 | 5.25 |

The GPU catalog has 13 cards, from the RTX 3060 12GB to the H200 141GB and MI300X 192GB. Each entry has VRAM, memory bandwidth, a compute class, and a rough USD price.

All three catalogs are small JSON files in [`catalogs/`](catalogs). Override any of them at run time:

```sh
tensorfit plan -model-catalog my-models.json -gpu-catalog my-gpus.json -quant-catalog my-quants.json ...
```

The binary embeds the default catalogs, so no files are needed for a normal run. The sources for the catalog numbers and every formula are in [docs/formulas.md](docs/formulas.md).

## HTTP API

Start the server:

```sh
tensorfit serve -addr 127.0.0.1:8080
```

There is one endpoint: `POST /v1/plan`.

```sh
curl -s http://127.0.0.1:8080/v1/plan \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "llama-3.1-8b",
    "gpus": [{"id": "rtx-4090", "count": 1}],
    "context": 8192,
    "quant": "q4"
  }'
```

Request fields:

| Field | Required | Default | Meaning |
| --- | --- | --- | --- |
| `model` | yes | - | Model id from the model catalog |
| `gpus` | yes | - | List of `{ "id": "...", "count": N }`; `count` defaults to 1 |
| `context` | yes | - | Context length in tokens, from 1 to the model maximum |
| `batch` | no | `1` | Number of concurrent sequences |
| `quant` | no | `"all"` | Format id, or `"all"` |
| `candidates` | no | whole GPU catalog | GPU ids used by the cheapest-set search |
| `max_gpus` | no | `8` | Largest homogeneous set tried by the search (1 to 64) |
| `options` | no | defaults | Any subset of the five options below |

`options` accepts `reserve_percent` (5), `framework_overhead_mib` (512), `prefill_chunk` (512), `activation_elements_per_hidden` (12), and `tp_efficiency` (0.9).

The response is the same structure that `tensorfit plan -json` prints. Top-level keys are `schema_version`, `model`, `request`, `setup`, `results`, and `cheapest_fit`. Each result has `quant`, `fits`, `max_context`, `tokens_per_sec`, `tokens_per_sec_per_sequence`, `memory`, `split`, and `cheapest`. Look at `results[].memory` for each memory line, `results[].split` for per-rank usage, and `cheapest_fit` for the lowest-cost option across formats. When the cheapest-set search finds no fitting candidate set, the corresponding `cheapest` or `cheapest_fit` field is `null`. A format can have `fits: false` at the requested context and still have a cheapest set. Each `results[].cheapest` object omits `quant`; the top-level `cheapest_fit` includes it.

Bad requests return `{"error":{"code":"invalid_request","message":"..."}}` with status 400. Unknown fields and trailing JSON are rejected. Request bodies are limited to 1 MiB. Other paths return 404; other methods on `/v1/plan` return 405 with `Allow: POST`.

## How the math works

The full derivation, worked numbers, assumptions, and sources are in [docs/formulas.md](docs/formulas.md). In short:

- **Weights:** packed payload bytes plus group scale and zero-point metadata.
- **KV cache:** `2 * KV heads * head dim * 2 bytes` per layer per token per sequence, times layers, batch, and context. Local sliding-window layers are capped at their window.
- **Activations:** `batch * min(context, prefill chunk) * hidden size * 12 * 2 bytes`, charged in full to each rank.
- **Overhead and reserve:** 512 MiB per GPU plus 5% of each GPU's VRAM held back as headroom.
- **Fit:** each tensor-parallel rank must hold its share of weights and KV cache plus full activations and overhead, fit inside its own VRAM, and stay within the reserve.
- **Max context:** binary search for the largest context that passes the fit check, capped at the model maximum.
- **Decode speed:** bytes read per step divided by memory bandwidth, with a 0.9 efficiency factor for each extra tensor-parallel rank.
- **Cheapest set:** lowest total price among homogeneous candidate sets that fit; ties go to the higher estimated tokens/s, then fewer GPUs.

## Limitations

Tensorfit is a planner, not a benchmark. Read the estimates as a quick first pass:

- Decode speed is a memory-bandwidth ceiling. It does not model compute limits, prefill time, scheduling, kernel efficiency, or quantization kernel slowdown.
- KV cache is FP16 and dense. Paged-attention block tables, prefix sharing, and KV quantization are not modeled.
- All parameters are treated as quantized with one format. Runtimes that keep embeddings, norms, or the output head at higher precision will use more memory.
- The activation formula is a transparent heuristic. Tune `prefill_chunk` and `activation_elements_per_hidden` if you know your engine's real peak.
- The cheapest-set search only tries homogeneous sets. A mixed set can be cheaper or fit better; evaluate it directly with `-gpus`.
- Context is capped at each model's native `max_context`. For example, Qwen2.5 models support longer contexts with YaRN scaling, which is not modeled here.
- GPU prices are rough, editable estimates, not quotes.

## Development

```sh
go vet ./...
go test -race ./...
go test -run '^$' -bench . -benchmem ./...
```

The test suite includes table-driven cases with hand-checked byte counts, a golden table render, HTTP handler tests, and end-to-end tests that build the binary, run the CLI, and call a live `serve` process. The benchmark command above runs the planner benchmarks.

## License

MIT. See [LICENSE](LICENSE).
