# Video RSS Aggregator (v2)

Local-first video RSS pipeline: poll feeds → acquire video (yt-dlp) →
transcript (subtitles, Qwen3-ASR) → scene-aware frames (single ffmpeg
decode pass) → summary by a local Qwen 3.5 vision model → publish as RSS.
One durable SQLite job queue drives everything.

**Native-optimal serving per platform, zero portability tax.** VRA keeps
exactly one thin wire contract (OpenAI-compatible `/v1/chat/completions`
and `/v1/audio/transcriptions`), so **each host runs its own native fastest
inference framework** instead of sacrificing throughput for one universal
runtime: MLX (`oMLX` / `mlx-vlm` + `mlx-audio`) on Apple Silicon, CUDA
Tensor-Core engines (`vLLM` / `SGLang` / `TensorRT-LLM`) on NVIDIA GPUs,
and `vLLM` (ROCm/HIP) on AMD GPUs — no custom quantization fork required.

## Positioning & non-goals

This repository is intentionally scoped as a **headless "Video RSS →
local VLM (scene frames + transcript) → RSS 2.0" middleware** that plugs
between feed producers (`RSSHub`, YouTube/channel feeds) and standard RSS
readers / bookmarking tools (`FreshRSS`, `Miniflux`, `Karakeep`).

Use mature existing open-source tools instead if your primary goal is:
- **On-demand single-video AI notes** (URL → Markdown): `JefferyHcool/BiliNote`, `lycohana/BiliSum`, `martinopiaggi/summarize`
- **Video archiving / self-hosted media / podcast feeds**: `tubearchivist/tubearchivist`, `kieraneglin/pinchflat`, `jmbannon/ytdl-sub`, `mxpv/podsync`
- **Feed generation & reading**: `DIYgod/RSSHub`, `FreshRSS/FreshRSS`, `karakeep-app/karakeep`

Non-goals for this repo: building a full RSS reader UI, a permanent video
library, or bespoke model quantization research (`GSQ/RCO` notes in
`docs/v2/RESEARCH.md` are retained as historical reference only and do
not block deployment).

## Status

- **Framework: complete.** store/service (SQLite WAL + durable queue),
  inference contracts, API/CLI/GUI, RSS builder — all merged; legacy v1
  deleted; 211 tests green (incl. end-to-end integration).
- **Model serving: platform-native optimal.** Run each host's fastest native
  OpenAI-compatible server (`oMLX`/`mlx-vlm` on Apple Silicon,
  `vLLM`/`SGLang`/`TensorRT-LLM` on NVIDIA CUDA, `vLLM` ROCm on AMD) and
  verify connectivity with `vra doctor` (`vra engine`); self-quantization
  and cross-platform lowest-common-denominator runtimes are dropped from
  the roadmap.

## Quick start

```bash
uv sync --extra dev        # or: pip install -e .
vra engine                 # recommended per-platform launch commands + reachability check
vra serve --bind 127.0.0.1:8080
```

Setup studio: `http://127.0.0.1:8080/` (diagnostics + config generator).

```bash
vra ingest https://example.com/channel/videos.xml   # poll a feed once
vra status                                          # counts + jobs
curl -s localhost:8080/rss?limit=20                 # consume the output
```

## Queue deadlines

New job deadlines accept datetimes or ISO-8601 strings and are stored in UTC
with six-digit microsecond precision. Naive values are interpreted as UTC;
invalid values are rejected even when the payload matches an existing job.
This prevents timezone offsets from changing when a job becomes due.

Existing database rows are not rewritten by this change. Historical non-UTC
`run_at` values require a separately reviewed, transactional normalization
before replay; no automatic migration or database reset is performed.

## The stack (one posture — `vra engine` prints these exact commands)

| host platform | native optimal engine | recommended VLM + ASR stack |
|---|---|---|
| **macOS · Apple Silicon** | **`oMLX` / `mlx-vlm` + `mlx-audio`** (Metal + unified memory + native MTP) | `Qwen3.5-9B` MLX 4-bit/8-bit + `Qwen3-ASR-1.7B` MLX |
| **Linux / Windows · NVIDIA CUDA** | **`vLLM` / `SGLang` / `TensorRT-LLM`** (Tensor Cores + FlashInfer + FP8 KV) | `Qwen3.5-9B` FP8 / NVFP4 / INT4-AWQ (`--kv-cache-dtype fp8`) + `Qwen3-ASR-1.7B` CUDA |
| **Linux · AMD ROCm** | **`vLLM` (ROCm / HIP)** | `Qwen3.5-9B` AWQ/FP8 + `Qwen3-ASR-1.7B` ROCm |
| **Non-CUDA / Non-Apple fallback** | `OpenVINO` / `FastFlowLM` (NPU) / `llama-server` (Vulkan) | `Qwen3.5-9B` GGUF + `Qwen3-ASR-1.7B` Q8_0 GGUF (compatibility tier only) |

Do **not** run `llama-server` on NVIDIA CUDA or Apple Silicon hosts where
native CUDA Tensor-Core or MLX engines deliver substantially higher
throughput and lower memory overhead. Frontier APIs ride the same wire
protocol via `VRA_ENGINE_BASE_URL` + `VRA_ENGINE_API_KEY`.

## How it works

```
feeds → [ingest job] → entries ──► videos(pending) ──► [process job]
      scheduler (poll_minutes, jitter)                    │
                                    ┌─────────────────────┤
                                    ▼                     ▼
                             yt-dlp metadata+subs   yt-dlp download
                             (cached, idempotent)    (skipped if cached)
                                    │                     │
                                    ▼                     ▼
                        Qwen3-ASR (/v1/audio/      ffmpeg frame pass
                        transcriptions)            scene+uniform, 1 decode
                                    │                     │
                                    └───────────┬─────────┘
                                                ▼
                        VLM summarize (json_schema strict, map-reduce for
                        long transcripts, quality gate + 1 think-retry)
                                                ▼
                                 SQLite ◄── RSS 2.0 + media:thumbnail
```

- **Durable queue**: `jobs` table; retries with exponential backoff; stale
  running jobs requeued on boot; `VRA_CPU_WORKERS` concurrent process
  workers; inference concurrency is the engine's job (continuous batching).
- **Context math**: transcript tokens (CJK-aware) + image tokens (from
  JPEG SOF dimensions) + output cap + margin against `VRA_MODEL_CTX`;
  long transcripts map-reduce instead of being truncated silently.
- **Frames**: one ffmpeg decode emits scene-hit candidates (real
  per-frame scene scores via `metadata=print`) and a uniform grid; dHash
  (9×8 grayscale, hamming ≤ 6) removes near-duplicates; final set is
  timeline-spread and capped at `VRA_MAX_FRAMES`.
- **Accuracy is benchmark-backed, not aspirational** — `docs/v2/RESEARCH.md`:
  Qwen3-ASR-1.7B matches frontier ASR APIs on zh (WER 4.97 vs
  GPT-4o-Transcribe 15.30 on WenetSpeech); qwen3.5-9b beats GPT-5-Nano /
  Gemini-2.5-Flash-Lite on VideoMME by 9–12 pts — at 4.0 GB of weights.

## Configuration

All env vars (prefix `VRA_`, plus `BIND_ADDRESS`/`API_KEY`) are listed in
`docs/v2/SPEC.md` and rendered by the setup studio. Key ones:

| var | default | meaning |
|---|---|---|
| `VRA_ENGINE_BASE_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible server |
| `VRA_MODEL` | `qwen3.5-9b` | single served model, verified via /v1/models |
| `VRA_MODEL_CTX` | `32768` | server max_model_len (drives map-reduce) |
| `VRA_ASR_BASE_URL` | engine base | ASR server (typical: 8081) |
| `VRA_ASR_MODEL` | `Qwen3-ASR-1.7B` | Q8_0 GGUF default posture |
| `VRA_MAX_FRAMES` | `8` | frames per video sent to the VLM |
| `VRA_ASR` | `auto` | `off` disables ASR entirely |
| `VRA_POLL_MINUTES` | `15` | default feed poll interval |
| `VRA_CPU_WORKERS` | `2` | concurrent download/decode pipelines |
| `VRA_THINK` | `off` | reasoning_effort hint for the final pass |
| `API_KEY` | *(none)* | enables bearer auth on mutating endpoints |

## API

`GET /health` · `GET|POST|DELETE /feeds` · `POST /ingest` · `POST
/process` · `GET /jobs[/{id}]` · `GET /videos[/{id}]` · `GET /rss` ·
`GET /metrics` · `GET /setup/config|diagnostics` · `POST
/setup/bootstrap` · static frames at `/media/{video_id}/{idx}.jpg`.

RSS output includes `media:thumbnail` (first frame) and a `<ul>` of key
points in the description; validates in standard readers.

## Development

```bash
uv sync --extra dev
uv run pytest tests/v2 -q     # hermetic: no network, no live engine
uv run ruff check vra tests
```

Architecture and frozen contracts: `docs/v2/SPEC.md`. Per-stage evidence
(WER/VideoMME tables, quantization policy, engine matrix):
`docs/v2/RESEARCH.md`. Deliberately rejected alternatives with evidence:
`docs/v2/ABLATED.md`.

## Requirements

- Python 3.11+ (Windows / macOS / Linux), `ffmpeg`+`ffprobe` on PATH
  (Windows winget Gyan.FFmpeg layout auto-detected)
- An OpenAI-compatible engine serving `VRA_MODEL` — see `vra engine`
  for the exact per-platform commands; ASR server optional
  (`VRA_ASR=off` to skip)

### Source identity compatibility

New feed and manual/API submissions share a versioned `source:v2:` SHA-256
identity of the trimmed acquisition URL or path. Query parameters, their order,
encoding, fragments and path case are preserved; feed GUID is metadata, not a
substitute for the media source. This deliberately favors a possible duplicate
for differently spelled URLs over silently collapsing different videos.

Existing legacy IDs, video UUIDs, jobs and saved artifacts are not migrated,
merged or deleted. Old query-stripped records may already contain mismatched
source metadata and summaries, so they are not automatically reused. Re-ingesting
an old source can create a new record and duplicate RSS item; historical repair
requires explicit review/reprocessing. No database schema-version bump or reset
is part of this change. Explicit processing by an existing video UUID is retained.
