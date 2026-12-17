# Step 4: perplexity of the full model with compressed older KV in the 8 full-attention layers

Evaluation: held-out WikiText-103 valid tokens (Inkling tokenizer). Compressors trained on train segments (2048).
Perplexity over next-token predictions; relative to the teacher (unmodified model).

| segment | teacher | drop older (window 1024) | compress 2:1 | compress 4:1 | compress 8:1 |
|---|---:|---:|---:|---:|---:|
| 2048 (32 segs, 65.5K tok) | 6.453 | 6.540 (+1.3%) | 6.476 (+0.4%) | 6.511 (+0.9%) | 6.538 (+1.3%) |
| 4096 (16 segs, 65.5K tok) | 6.101 | 6.324 (+3.7%) | 6.164 (+1.0%) | 6.246 (+2.4%) | 6.320 (+3.6%) |

Reading
- The 2:1 compressor keeps the model within +1.0% at 4096 tokens (the +5% criterion), and it recovers about 2/3 of the
  loss of simply dropping the older context.
- 8:1 is no better than dropping; 4:1 is in between.
- The gap grows with context length (beyond the exact window), as expected.

KV size (fp16), full-attention layers hold window 1024 + (T - 1024)/C summaries; SWA layers hold 1024:
| context | per full layer, 2:1 | whole model, 2:1 | whole model, 8:1 |
|---|---:|---:|---:|
| 4K  | 62% of full | -17% | -29% |
| 8K  | 56% of full | -27% | -47% |
| 20K | 52% of full | -38% | -66% |
At 20K, 8:1 would give about -66% of the KV, but it costs +3.6% perplexity at 4K. The article's 90% figure is not
reproduced by this approach at 2:1.

Single run, one set of 16 segments; no confidence interval. The 2048 and 4096 rows use different segment counts.

## Longer contexts (8K and 16K), same held-out tokens (about 65K per cell), compressors trained on 2048 segments

| context | teacher | drop older (window 1024) | compress 2:1 | compress 4:1 | compress 8:1 |
|---|---:|---:|---:|---:|---:|
| 4K  | 6.101 | 6.324 (+3.7%) | 6.164 (+1.0%) | 6.246 (+2.4%) | 6.320 (+3.6%) |
| 8K  | 5.825 | 6.213 (+6.7%) | 5.936 (+1.9%) | 6.090 (+4.6%) | 6.199 (+6.4%) |
| 16K | 5.686 | 6.190 (+8.9%) | 5.812 (+2.2%) | 6.022 (+5.9%) | 6.166 (+8.4%) |

Reading: the loss of dropping the older context grows with length (+3.7% -> +6.7% -> +8.9%). The 2:1 compressor
recovers most of it at every length and stays within +2.2% at 16K. 4:1 and 8:1 stay close to dropping.
Compressors were trained on 2048-token segments and applied unchanged at 4K-16K.
Implementation: query-tiled exact attention (tattn.py), checked against the earlier code (max diff 1e-5).
Single run per cell; no confidence intervals.

## Better compressor: attention pooling (S slots per chunk of 8 tokens)
Mode 'pool': slot = sum_i softmax_i(k_i . u_s / sqrt(d) + beta_si) k_i (values pooled with the same weights) + bias.
Trained 2 epochs on the same 2048-token segments; same held-out tokens, teacher 6.101 / 5.825 / 5.686.
Attention-output error beyond the window (held-out, mean over 8 layers): linear 8:1 0.236, linear 4:1 0.182,
linear 2:1 0.122, pool 8:1 (S=1) 0.140, pool 4:1 (S=2) 0.132.

| method | storage (fraction of full K/V, full layers) | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| linear 2:1 | 1/2 | 6.164 (+1.0%) | 5.936 (+1.9%) | 5.812 (+2.2%) |
| linear 4:1 | 1/4 | 6.246 (+2.4%) | 6.090 (+4.6%) | 6.022 (+5.9%) |
| pool 4:1 (2 slots / 8 tok) | 1/4 | 6.217 (+1.9%) | 6.043 (+3.7%) | 5.960 (+4.8%) |
| linear 8:1 | 1/8 | 6.320 (+3.6%) | 6.199 (+6.4%) | 6.166 (+8.4%) |
| pool 8:1 (1 slot / 8 tok) | 1/8 | 6.226 (+2.0%) | 6.056 (+4.0%) | 5.982 (+5.2%) |

Whole-model KV (8 full layers + 40 SWA layers of 1024), at 16K relative to the full cache:
pool 4:1 about -54%, pool 8:1 about -62%, linear 2:1 about -36%.
Operating point under the +5% budget: pool 4:1 (+4.8% at 16K, +1.9% at 4K), which gives about half the KV.

## Longer segments: 8K, 16K, 32K (same held-out tokens, ~65K per cell)
Teacher: 8K 5.825, 16K 5.686, 32K 5.559.

| method | storage | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| drop older (window 1024) | - | +6.7% | +8.9% | +12.1% |
| linear 2:1 (trained 2048) | 1/2 | +1.9% | +2.2% | **+2.8%** |
| pooling 8:1 (1 slot, trained 2048) | 1/8 | +4.0% | +5.2% | +6.8% |
| pooling 4:1 (2 slots, trained 2048) | 1/4 | +3.7% | +4.8% | +6.3% |
| pooling 4:1, fine-tuned on 8K segments | 1/4 | +3.7% | +4.7% | +6.2% |

Attention-output error on held-out 8K segments (beyond the window): drop 0.310, pooling 4:1 trained on 2048 0.196,
pooling 4:1 trained on 8K segments from scratch 0.228 (2 epochs), fine-tuned from the 2048 weights 0.192.

Reading: fine-tuning on 8K segments helps little (about 0.1 to 0.2 points). At 32K the 4:1 pooling is about +6%, so it
no longer meets the +5% budget beyond about 16K, while the 2:1 linear compressor stays within +2.8% up to 32K.
Whole-model KV at 32K: pooling 4:1 keeps about 37% (-63%), linear 2:1 about 58% (-42%).
Single run per cell; no confidence intervals.

## Training on 16K segments (pooling 4:1, 2 slots / 8 tokens)
Data: 40 segments of 16384 tokens of WikiText-103 train (655K tokens, 54 GB). Warm start from the 8K fine-tuned weights,
2 epochs, LR 3e-4, last 4 segments held out.

Attention-output error beyond the window on held-out 16K segments: drop 0.330, trained on 2048 0.211,
trained on 8K (fine-tuned) not measured here, trained on 16K 0.203.

| method (pooling 4:1) | 16K | 32K |
|---|---:|---:|
| trained on 2048 | +4.8% | +6.3% |
| fine-tuned on 8K | +4.7% | +6.2% |
| fine-tuned on 16K | **+4.7%** | **+6.0%** |

Reading: training on 16K segments gives only a small gain (about 0.1 to 0.3 points of perplexity). At 32K the 4:1
compressor remains about +6%, above the +5% budget. The limit seems to be the capacity of the 4:1 summaries, not the
segment length of the training data.

## Expressiveness of the summaries (pooling, 2 slots per 8 tokens = storage 1/4)
Trained 2 epochs on 2048-token segments (VAL = last 40 segments, same as before). Attention-output error beyond the
window, mean over the 8 full layers:
- V0 tied weights (previous design): 0.132
- V1 untied value weights: 0.136
- **V2 feature transform before scoring** (per KV head, k_i W_f before the score, pooled raw keys/values): **0.109**
- V3 untied + feature transform + per-slot MLP residual: 0.127

Held-out 16K segments (last 4), 2048-trained: drop 0.330; V0 0.211; V2 **0.174**.
Perplexity of V2 at 16K / 32K was not measured: the GPU is shared with a llama-server process (about 9.7 GB) that
leaves too little memory for the 16K evaluation (out of memory).

## Feature-transform (V2) compressor, 4:1 storage (2 slots per 8 tokens)
Attention-output error beyond the window (2048-trained, held-out 2048 segments): V0 0.132; V2 2 epochs 0.109;
V2 4 epochs 0.103. V2 at 8:1 (1 slot per 8 tokens), 2 epochs: 0.130 (V0 at 4:1 was 0.132; V0 at 8:1 was 0.140).

Perplexity (teacher 5.686 at 16K, 5.559 at 32K):
| variant | 16K |
|---|---:|
| pooling V0, trained 2048 | +4.8% |
| V2, trained 2048, 4 epochs | +2.5% (5.827) |
| V2, fine-tuned on 16K segments | +2.3% (5.818) |

Attention error at 16K (held-out, 4 segments): V2 2048-trained 0.174; V2 fine-tuned on 16K 0.157 (1 epoch) / 0.157 (2 epochs).

32K: not measured. The evaluation needs more GPU memory than is free while another process holds 9.8 GB
(a llama-server owned by the user); it runs out of memory on the hidden-state tensors of 32K tokens.

Memory changes (values unchanged, checked against the earlier logits: difference 0.0): experts are dequantized one
at a time, the token embedding and output head are dequantized on demand, and the mixing chunks are smaller.
At 8K the peak fell from about 10 GB to 7 GB.

## V2 at 8:1 storage (1 slot per 8 tokens), trained 4 epochs on 2048 segments
Attention error (held-out 2048 segments): 0.127 (V0 at 8:1 was 0.140; V2 at 4:1 was 0.103).
16K perplexity: 5.874 (+3.3%). Previous best at 8:1 (pooling V0) was +5.2%.
Whole-model KV at 16K: about -62% (full layers keep 1024 + (T - 1024)/8 entries).

## 32K (teacher 5.559), GPU free after llama-server was stopped
- V2 4:1 (fine-tuned on 16K): 5.728 (+3.0%); whole-model KV kept about 37% (-63%)
- V2 8:1 (4 epochs, 2048): 5.796 (+4.3%); whole-model KV kept about 27% (-73%)
- For comparison at 32K: drop older +12.1%, pooling 4:1 +6.3%.
