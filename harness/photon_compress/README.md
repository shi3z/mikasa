# Post-hoc compressed global KV for Inkling 2 Mini (step 1: PyTorch reference)

- `inkling_torch.py`: GPU PyTorch port of the Inkling 2 Mini graph (prefill of all tokens), following
  `/tmp/mikasa_repo/ref/full_ref.py` (NumPy CPU reference). Non-expert weights are dequantized once and kept on the
  GPU (float32); expert weights stay quantized in pinned host memory and are dequantized per application.
- `check_vs_numpy.py`: logits vs the NumPy reference on 8 tokens: max |d| 1.8e-5, relative 6e-7, argmax equal everywhere.
- `time_fwd.py`: 1024-token forward 7.4 s (first version 31 s), peak GPU memory 17.7 GB.

Model: ~26B parameters; the full-attention layers are application indices il % 6 == 5 (8 of 48); the others are SWA(1024).
