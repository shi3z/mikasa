# Compressed older KV for the full-attention layers: steps 2-3 (attention-output level)

Data: 488 segments x 2048 tokens of WikiText-103 train (1.0M tokens, 83 GB of recorded Q/K/V/Rc/sink for the
8 full-attention layers, il = 5, 11, ..., 47). Held out: last 40 segments. Error = relative L2 of the attention output
(before the gate) over query positions t >= 1032, averaged over held-out segments and the 8 layers.

| method | rel. error |
|---|---:|
| drop older tokens (exact window of 1024 only) | 0.237 |
| learned linear chunk compressor, 8:1 (3 epochs) | 0.236 |
| learned linear chunk compressor, 4:1 (2 epochs) | 0.182 |
| learned linear chunk compressor, 2:1 (2 epochs) | 0.122 |
| oracle: exact window + the top-4 / 16 / 64 old 8-token chunks by teacher mass | 0.068 / 0.032 / 0.005 |

Notes
- Inside the window the compressed attention equals the teacher (max error 3e-6).
- The 8:1 compressor did not improve on dropping the old tokens; it learns little beyond the initial mean.
- Attention to old context is sparse (a few chunks carry most of the mass), so retrieval-style selection works in the
  oracle, but it does not reduce KV allocation unless the rest is offloaded.
- Not yet measured: perplexity of the full model with the compressors in place (step 4).
