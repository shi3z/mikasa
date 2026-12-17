# Compressed older KV in the CUDA engine (decode), RTX 3090, Inkling 2 Mini

Implementation: engine/src/photon_dec.cuh + hooks in engine/src/inkling_model.cu (env MIKASA_PHOTON=1, weights in
MIKASA_PHOTON_DIR/photon_il{il}.bin exported from comp_v2_C8S1_e4.pt). Full-attention layers keep a ring of 1040 exact
rows plus one summary per 8-token chunk (feature transform before scoring, tied pooling, V2 8:1). The per-token decode
path is used for the prompt too (the chunked prefill is not implemented for this mode).

Correctness: last-token logits for 1104 tokens of held-out text. Argmax equal to the PyTorch reference (165000).
Differences: photon engine vs PyTorch photon reference max 0.64, mean 0.14; uncompressed engine vs PyTorch teacher max
0.92, mean 0.18 (fp16 KV cache rounding). The photon engine is within the same tolerance.

Decode speed (per token, from runs with gen=1 and gen=65 after a prompt of the given length; single runs):
| context | uncompressed | photon (8:1) | change |
|---|---:|---:|---:|
| 4K  | 12.11 ms (82.5 tok/s) | 12.75 ms (78.4 tok/s) | -5% |
| 16K | 14.06 ms (71.1 tok/s) | 11.93 ms (83.9 tok/s) | +18% |
| 32K | 19.24 ms (52.0 tok/s) | 14.16 ms (70.6 tok/s) | +36% |

KV allocation for the full-attention layers at the engine maximum (65536 positions): uncompressed 2.15 GB, photon 0.57 GB
(ring 0.03 GB + fp32 summaries 0.54 GB), -73%. Sliding layers (0.19 GB) unchanged.

Notes and limits
- The photon attention kernel is not optimised (one block per query head, scalar loads); the summaries are fp32.
  Both should improve the 4K case.
- Measured per-token times are differences of whole runs (noise of a few percent); one run per cell.
- The 32K prompt uses the per-token prefill (about 10 ms per token), so long prompts are slow in this mode.

## Prefill speed (photon mode, per token)
- nsys at 16K before: 11.3 ms per token of GPU time. The compressed attention took 20%; the weight GEMVs and MoE took about 50%.
- Attention rewritten: grid (heads, ASPLIT), warp per entry with coalesced loads, tiled online softmax, fp16 summaries.
  Logits: argmax unchanged; difference to the previous photon version mean 0.029 (fp16 summaries).
- 16K prefill: 11.62 -> 9.45 ms per token.
- The per-token path has a floor set by the weight reads (about 7 to 8 ms per token). A large further speed-up needs a
  chunked prefill for the photon mode (the normal engine has one), which is not implemented.
