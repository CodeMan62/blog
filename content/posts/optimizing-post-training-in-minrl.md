---
title: "optimizing post-training in minrl"
date: 2026-12-08
excerpt: A worklog of trynig to make post-training fast in minrl.
---

# Super Fast RL: Getting a 1.5B Model to Train at ~3s/Step on Two GPUs

We've been pushing fully-async GRPO training on a 1.5B model — best-weight push, chunked fused outputs, the works. This post is the story of a 40-step profiling run and everything we did to take the training step from 20+ seconds down to ~3 seconds. Most of the wins had nothing to do with FLOPs and everything to do with communication and scheduling.

## Where the time actually went

A 40-step run with fully-async rollouts gave us this top-level breakdown:

| Phase | Share of step |
|---|---|
| Training | 95.7% |
| Waiting for rollouts | 2.5% |
| Weight sync | 1.6% |
| Other | 0.2% |

Training dominates, so that's where we dug. Inside training:

| Component | Share of training |
|---|---|
| Backward | 74% |
| Forward | 25% |
| LM head + loss | 0.4% |
| Optimizer + grad clip | 0.1% |

But one level deeper, the GPU told a different story:

| What the GPU was doing | Share |
|---|---|
| Waiting on GPU↔GPU transfer: gradient reduce-scatter | 51% |
| Waiting on GPU↔GPU transfer: parameter all-gather | 47% |
| Actual model math | ~5% |

Ninety-eight percent of the step was the GPUs talking to each other, not computing.

## Root cause: per-sequence FSDP collectives over PCIe

Each rank (GPU) trains 64 sequences one at a time. With FSDP, every one of those 64 passes gathers all 1.5B parameters **twice** (once for forward, once for backward) and sends almost 6 GB of gradients between the two GPUs. The killer detail: these GPUs have no peer-to-peer link — only PCIe at ~6–7 GB/s — so communication alone cost **~1 second per sequence**.

## Fix 1: fuse the gather and the reduce

Parameters were all-gathered and gradients reduced as separate collectives, each paying its own pass over the ~6–7 GB/s PCIe link — communication alone cost ~1 second per sequence. The first big fix was to gather parameters and reduce gradients in a single step instead of separate collectives:

https://github.com/CodeMan62/minrl/commit/7bae7287f5b27e357b506b4494db4ebd57c3df06

Training time dropped from 20+ seconds to **13s**. Good — but not done.

## Fix 2: globally balanced micro-batching across ranks

We then raised the micro-batch size to 8 and idle time came back. The reason is structural: in FSDP every rank runs the same number of micro-batches and meets at each collective, so a step finishes as fast as the slowest rank. Rollouts come back with different sequence lengths per rank, and each rank used to chunk only its own sequences — so ranks that drew longer sequences did more padded compute while the others sat idle at the next all-gather/reduce-scatter.

The fix is purely a scheduling change: all ranks pool their items (`all_gather_object`), do **one global length sort**, cut micro-batches, and deal them **longest-first**, so every rank gets near-equal padded tokens and the same chunk count. Because the loss normalizes by step-wide counts, the gradient is bit-identical — no math changed, only the schedule.

A secondary trick: each rank orders its micro-batches **ascending by length**, so the longest one (and its backward) runs last and overlaps the reduce-scatter that follows.

## Fix 3: overlap the collectives with the rollout wait

With micro-batch size 8, the healthy problem that surfaced was wait time: the GPU sat idle waiting for the next batch of rollouts for 40% of the step. Two things fixed it:

1. A function that **kicks off FSDP's parameter all-gather at the top of `train_step`**, so it overlaps waiting for rollouts instead of stalling the first forward of the step.
2. Rollout **prefetch/warmup**: `RolloutSource` / `FullyAsyncRolloutSource` / `ProcessSource` gained a `prefetch()`, which the training script calls before the loop (including a warmup call in `train_grpo.py`). The first batch is already in flight before training begins, so step 1 doesn't pay the rollout-engine cold start — that batch is served instantly with `wait_s = 0.0`.

Wait time went from **40% of the step down to 0.5%** (0.7s of the total).

## Fix 4: one NCCL call per bucket for weight sync

Weight sync was still slow: it issued one all-gather per parameter, so a sync meant a stream of tiny NCCL calls instead of a few large transfers. We replaced the per-parameter all-gather with **one NCCL send per bucket to rank 0**, casting each shard to the wire dtype before it goes out.

## Memory: the fused head and the chunked output layer

Speed wasn't the only constraint. With a large vocabulary, the output layer dominates memory: stored whole it made up the bulk of our peak usage, and holding its gradients in fp32 at the peak made things worse. Two optimizations kept the peak in check:

- **Chunked output layer**: storing the output layer in chunks dropped memory usage by ~80%.
  https://github.com/CodeMan62/minrl/commit/dd4a7560d7d00657aab0461cbd86c31be27acc74
- **Fused head**: cast the `[V, D]` fp32 `dw` gradient down to the weight dtype before saving it for backward, and multiply by the incoming grad in-place — avoiding ~0.9 GB of extra memory at the peak.

## Where we landed

**~3s of train/step:**

| Component | Time |
|---|---|
| Forward | 0.8s |
| Backward | ~2s |
| Prefetch all-gather wait | 0.2s |
| Optimizer + clip | 0.01s |

That's **57 TFLOPS** (6·N·D formula).

## Digging into the backward pass

Rather than chasing new terminology, we optimized what we had. The backward breakdown:

| Component | Time |
|---|---|
| GEMM | 1.02s |
| Elementwise / cast | 0.44s |
| NCCL reduce-scatter | 0.34s |

At this point GPU idle was 28% — the GPU was waiting while the host ran Python. One quick win: **bf16 gradient norms** brought the backward pass down to **1.5s**.

## What's next

The remaining target is GPU wait time. Two things on the list:

1. **Pre-pack all micro-batches before the loop** (less host-side Python in the hot path).
2. **CUDA-graph the forward + backward of the transformer body.**

## Takeaways

- Profile below the "forward/backward" level — the real cost was inter-GPU transfer, not math.
- Fuse collectives where you can (gather + reduce-scatter in one step).
- Balance work *globally* across ranks, not per-rank — length-sorted dealing made every rank finish together.
- Overlap everything you can with the rollout wait: prefetch the all-gather, warm up the rollout engine.
- Watch the host: 28% idle from Python overhead is an optimization target too, and CUDA graphs are the natural next step.
