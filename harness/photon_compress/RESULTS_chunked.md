# Chunked prefill (photon mode) and a bug in the chunked MoE path

## Bug found
The chunked prefill (all modes) computed zero MoE output: the expert pair lists were built with a 1024-thread launch of
k_build_lists, which the GPU rejects ("invalid configuration argument"), so the gate/up, down and expert sums were all
zero. Results that compared chunk sizes with each other (M = 1, 8, 128) were therefore consistent by construction and
not evidence of correctness; the earlier chunk-path speed figures used the same broken path. Fixed by a 256-thread
launch with a loop over the pairs.
After the fix, the normal chunked prefill matches the sequential path (300 tokens: max |diff| 0.19, mean 0.054,
same argmax).

## Chunked prefill in photon mode
- Full layers: ring of 1160 rows (1024 window + 8 + one chunk of 128), summaries of the 8-token groups that end in
  the chunk (k_photon_summ_chunk), per-token attention over window and summaries (k_attn_photon_chunk), merge with gate
  (k_attn_combine_pc). Other layers as in the normal chunked path.
- Checks: 1104 tokens, photon chunk vs per-token photon: max 0.45, mean 0.07, same argmax; vs PyTorch reference
  max 0.43, mean 0.09. 8K needle (depth 95%, inside window): correct; 8K needle (depth 50%, outside window): wrong, as
  in the per-token mode.
- Speed (prefill, per token): 1104 tokens 1.25 ms; 8K 1.3 ms; 32K 1.5 ms; 256K 2.95 ms on average
  (771 s for 262136 tokens). The per-token mode took 6866 s for the same 256K prompt (about 9x slower).

## Needle tests with the fixed chunk path
| context | depth | uncompressed (chunked) | photon (chunked) | photon (per token) |
|---|---|---|---|---|
| 8K   | 50% (outside window) | 7341 (correct) | 1234 (wrong) | 1234 (wrong) |
| 8K   | 95% (inside window)  | not run | 7341 (correct) | 7341 (correct) |
| 32K  | 95% (inside window)  | 7341 (correct) | 1234 (wrong) | 1234 (wrong) |
| 256K | 50% (outside window) | not possible (65536 positions) | incoherent text | - |
| 256K | 95% (inside window)  | not possible | incoherent text (space-filled) | - |

Reading: the chunked path agrees with the per-token path (both give the same answers at 8K and 32K). The photon
compression loses the passcode in the summaries already at 8K (outside window), and fails even inside the window at
32K, where about 32 000 summaries dilute the attention to the window. The 256K answers are not usable. The compressors
were trained on sequences up to 32K, so this is a limit of the compressed memory at long context, not only of the
prefill path. The uncompressed model answers all of these correctly at the lengths it can run.

## Uncompressed engine after the MoE fix (measured in normal mode)
Correctness: 4096 tokens, chunked vs sequential last-token logits: max 0.63, mean 0.14, same argmax (220).
Prefill, per token: 4K chunked 1.20 ms (sequential 9.28 ms, about 7.7x); 16K chunked 1.30 ms; 32K chunked 1.42 ms.
Decode (one token, after chunked prefill, from runs with 1 and 65 generated tokens): 4K 9.23 ms (108 tok/s);
16K 11.77 ms (85 tok/s); 32K 12.40 ms (80.6 tok/s). Single runs; a few percent of noise.
