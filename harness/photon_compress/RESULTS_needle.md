# Needle in a haystack with the compressed older KV (CUDA engine, photon mode, V2 8:1)

Prompt: validation text (Inkling tokens) with the sentence "The secret passcode is 7341. Remember this passcode." inserted
at a given depth, then "Question: What is the secret passcode mentioned earlier? Answer: The secret passcode is".
Greedy generation of 8 tokens; correct if the answer contains 7341.

| context | needle depth (position) | inside exact window? | uncompressed engine | photon engine |
|---|---|---|---|---|
| 8K   | 50% (4079)  | no  | 7341 (correct) | 1234 (wrong) |
| 8K   | 95% (7750)  | yes | not run        | 7341 (correct) |
| 256K | 50% (131051) | no | not possible (positions limited to 65536) | 1234 (wrong) |

Photon mode lifts the position limit to 262144 (full layers keep a 1040-row ring plus fp32 summaries of 8-token chunks,
2.1 GB at 256K). The 256K prefill ran per token: 262136 tokens in 6866 s (26.2 ms per token on average, rising with the
number of summaries). The attention kernel reads all summaries of older chunks for every token.

Reading: a needle that lies outside the exact window is lost by the learned 8:1 summaries (the 8K control fails the same
way), while a needle inside the window is retrieved. The 256K run is therefore not evidence about the model's long-range
retrieval beyond the window; it shows that the summary-based memory does not keep the passcode digits.
Not run: 256K with the needle inside the window (about 2 h of prefill), 256K without compression (not possible: positions).
