# llama.cpp for Qwen4-35B-A3B at 1M context on 24 GB

This branch is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) with the exact engine used for Michał Piszczek's Qwen4-35B-A3B 1M-context measurements. The changes are applied as a commit series, so the engine builds without extra patches. It is lab code, not a release. Most local changes are behind environment variables and are off by default.

Write-up and results: [Qwen4 35B-A3B at 1M context: 145 tok/s on a 24 GB GPU](https://piszczek.pl/blog/qwen4-35b-a3b-1m-context-24gb-gpu). Model file: [cdiamond/Qwen4-35B-A3B-1M-Operator-iMatrix-NVFP4-MTP-GGUF](https://huggingface.co/cdiamond/Qwen4-35B-A3B-1M-Operator-iMatrix-NVFP4-MTP-GGUF).

## Base and layout

- Base: `1579b02545274244eb159d204218d8dfab37baf0` (llama.cpp : bump version to 1.1.1, #33672).
- Branch: `qwen4-1m-24gb`.
- Commit `b1399240b` ("quantized query sum for the FA vec q8_1 correction") is the source tree of the measured runtime. Every file was compared with the lab source trees.
- The next commit adds the optional `QWEN4OP_SHORT_TAIL_CHECKPOINT` server patch. It was measured separately and is not part of the 1M runtime.

## Upstream pull requests

Commits keep the original author. Where the lab pinned an older PR head, that head is used, not the current one.

| PR | Author | Status (2026-12-11) | In this branch |
|---|---|---|---|
| [#33007](https://github.com/ggml-org/llama.cpp/pull/33007) QSA selection through K/V row lists | am17an | merged 2026-12-10 | head `6d340d1`, conflicts resolved for the base, test hunk not applied |
| [#31802](https://github.com/ggml-org/llama.cpp/pull/31802) fused quantized K/V dequant in MMA flash attention | diabluz | open, draft | squash of head `b2b0887`, ggml part only |
| [#33702](https://github.com/ggml-org/llama.cpp/pull/33702) MTP eh_proj as one matmul | am17an | merged | cherry-pick |
| [#33772](https://github.com/ggml-org/llama.cpp/pull/33772) qwen3-coder parser, empty string parameter | CeponisM | merged | first commit, parser only |
| [#33791](https://github.com/ggml-org/llama.cpp/pull/33791) faster im2col for small IC*KH*KW | anujj | merged | cherry-pick, tests not applied |
| [#33868](https://github.com/ggml-org/llama.cpp/pull/33868) GDN conv state and prologue fusion | am17an | merged | head `234dc76`, plus local opt-in switches |
| [#33511](https://github.com/ggml-org/llama.cpp/pull/33511) NVFP4 K/V cache for CUDA | mfgAkilae | closed, not merged | both commits of head `37a5a71` |
| [#34202](https://github.com/ggml-org/llama.cpp/pull/34202) shared compute buffers for draft and target | am17an | open | three commits of head `13353cc` |
| [#31750](https://github.com/ggml-org/llama.cpp/pull/31750) KV-only graphs for MTP catch-up | ravel7524 | open, draft | port to qwen4exp, Co-authored-by |
| [#34310](https://github.com/ggml-org/llama.cpp/pull/34310) pipelined quantized MoE MMQ | ynankani | open | port, opt-in with `QWEN4OP_PR34310=1`, Co-authored-by |
| [#33425](https://github.com/ggml-org/llama.cpp/pull/33425) FA vec q8_1 correction sum | fmeyer | open | port of the CUDA change, Co-authored-by |

## Local changes

Authored by Michał Piszczek, one commit per area:

- QSA: index type, packed host layout, compact pool inputs, ordinal pools, CUDA decode scan with a shared pool key, sparse row union, prefill indexer tiles, radix top-k.
- One GGUF container with target, MTP and DFlash2 views (`file.gguf`, `file.gguf::mtp`, `file.gguf::dflash`).
- MTP: shared target token embedding, vocabulary map, KV-only catch-up, draft context window.
- CUDA: optional 512-byte device stack limit at startup, HC up-mix and HC down fusions with PDL, low-bit MoE decode kernels, NVFP4 K/V in the fused QSA loader, BF16 router path.
- Server and speculative decoding: prompt-copy cursor for n-grams, text-only prompt view for the drafter.

## Build (CUDA)

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="120a-real;89-real" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

The measured binaries were built with CUDA 12.9.86, GCC 14.2.0 and these extra options:

```bash
-DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON \
-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;nvfp4-nvfp4"
```

The measured CUDA library was not a single clean build. It came from a full build of this tree without the #33425 change, after which only the Q4_0/Q4_0 vector flash-attention instance was recompiled with that change and relinked. A clean build applies the #33425 change to every vector instance. The Q4_0/Q4_0 path used in the profile below is the same source.

## Measured launch profile

One slot, MTP K1, Q4_0 K/V for target and draft, `-b 512 -ub 128`, shared compute buffers, `--fit off`. The model repository ships `run-qwen4-1m.sh`, which sets all of this; the block below is the same profile written out. `MODEL` is the path to `Qwen4-35B-A3B-1M-Operator-iMatrix-NVFP4-MTP.gguf`.

```bash
export LLAMA_SHARE_COMPUTE_BUFFERS=1
export CUBLAS_WORKSPACE_CONFIG=:16:8
export GGML_CUDA_MMQ_PREC=q8 GGML_CUDA_PDL=1
export QWEN4OP_CUDA_STACK512=1
export QWEN4OP_ROUTER_BF16_FILE="$MODEL"
export QWEN4OP_QSA_INDEX_TYPE=q4_0 QWEN4OP_QSA_DIRECT=1 QWEN4OP_QSA_PACKED_HOST=1
export QWEN4OP_QSA_COMPACT_DEVICE=1 QWEN4OP_QSA_ORDINAL_POOL=1 QWEN4OP_QSA_FUSED_POOL_MEAN=1
export QWEN4OP_QSA_SCAN_SHAPE=1 QWEN4OP_QSA_SCAN_SHARE_K=1 QWEN4OP_QSA_SCAN_HALF_WARP=1
export QWEN4OP_QSA_SCAN_QUARTER_WARPS=0 QWEN4OP_QSA_SCAN_EIGHTH_WARPS=8 QWEN4OP_QSA_SCAN_ALIGNED_U32=0
export QWEN4OP_QSA_SPARSE_UNION=1 QWEN4OP_QSA_CANONICAL_ROWS=1 QWEN4OP_QSA_CANONICAL_BOUNDED=1
export QWEN4OP_QSA_RADIX_SELECT4=1 QWEN4OP_QSA_PREFILL_TILE=control
export QWEN4OP_CUDA_TOP1_RADIX=1 QWEN4OP_MTP_GLOBAL_HNORM=0
export QWEN4OP_Q2_MOE_ROWS=4 QWEN4OP_Q2_MOE_SUBWARP=1 QWEN4OP_Q3_MOE_SUBWARP=1
export QWEN4OP_Q8_1_CTA=256 QWEN4OP_Q8_SHARED_PAIR=0 QWEN4OP_QKV_NARROW=1
export QWEN4OP_NVFP4_PREFILL_A4_LAYERS=0
export QWEN4OP_GDN_FUSE_CONV=1 QWEN4OP_GDN_FUSE_PROLOGUE=1
export QWEN4OP_HC_UP_DISPATCH=1 QWEN4OP_HC_UP_MIX=1 QWEN4OP_HC_UP_PDL_WEIGHT_STAGE=1 QWEN4OP_HC_DOWN_BF16_WIDTH=1
export QWEN4OP_SPEC_PROMPT_VIEW=1
export FABLE_MTP_CELLS=32768 FABLE_OWN_KV=1

./build/bin/llama-server \
  --model "$MODEL" \
  --spec-draft-model "$MODEL::mtp" \
  --ctx-size 1048576 -np 1 -sm none --device CUDA0 -ngl all --fit off \
  -fa on -ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0 \
  -b 512 -ub 128 -t 8 -tb 8 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0 --spec-draft-n-ubatch 128 \
  --spec-draft-device CUDA0 --spec-draft-ngl all \
  -ot '^token_embd\.weight$=CUDA0' -otd '^token_embd\.weight$=CUDA0' \
  --no-context-shift --backend-sampling --lazy-mode auto --cache-ram 0 \
  --reasoning off --reasoning-effort off
```

Notes on the measured runs:

- The Engram table (per-layer token embedding, Q5_0) stays in host RAM. In the measured runs an external process kept it resident and `QWEN4OP_PLE_RESIDENT_FILE` pointed at the model file; `pin-ngram.py` in the model repository does the same. Without such a process, leave it unset and the server reads the table into RAM while it loads.
- The lab also set logging variables (`FABLE_SHAPE_LOG`, `QWEN4OP_SPEC_PROMPT_TIMING`), an `LD_PRELOAD` placement guard that only checks where operations run, and `GGML_CUDA_QWEN4_HC_POST_FUSION=1`, which this tree does not read. None of these change the computation.
- With `-ub 128` the 1M run had 18.63 MiB of VRAM left at its minimum. Other drivers, other cards or extra allocations may not fit.
- `QWEN4OP_ROUTER_BF16_FILE` runs the BF16 routers through a vector kernel. The quality runs with MTP set it, the speed runs did not; in a paired check, turning it off moved decode by 0.4% cold and 2.0% on the next turn.
- Internal identifiers and the GGUF view names (`::mtp`, `::dflash`) were renamed after the measurements. On 13 December 2026 this branch with the release file, started by `run-qwen4-1m.sh`, gave the same 512 greedy tokens as the measured runtime on a 24,000-token prompt, cold and as a next turn.
- Build for `120a-real;89-real`. A build for `120a-real` alone stops on one fused kernel.

## Hardware

- Measured on one NVIDIA RTX PRO 4000 Blackwell SFF, 24 GB, power limit 106 W, Linux.
- Blackwell only. The build also contains sm_89 code, which was compiled but not validated on an Ada card.
