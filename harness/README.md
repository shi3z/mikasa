# Harness engine: compressed older KV for the full-attention layers (photon mode) and chunked prefill fix

Source copies from the harness working tree (not the Mikasa engine above; the two code lines differ).

- `engine/src/inkling_model.cu`, `engine/src/photon_dec.cuh`, `engine/src/kernels_common.cuh`: CUDA engine.
  Build: `nvcc -O3 -std=c++17 -arch=sm_86 -DMIKASA_Q8_DP4A -DMIKASA_Q8_GROUP -DMIKASA_EXP_MMA inkling_model.cu gguf.cpp`
  (gguf.cpp from the harness engine directory).
- `photon_compress/`: PyTorch reference, training and evaluation scripts, results (`RESULTS_*.md`), perplexity logs.
  Compressor weights are not included; they are produced by `train_compressor.py` (see the results files).
  The per-layer weights for the engine are written from the `comp_v2_C8S1_e4.pt` state dict
  (Wf, u, beta, bk, bv per layer, 134208 floats each, file `photon_il{il}.bin`).

Enable with `MIKASA_PHOTON=1 MIKASA_PHOTON_DIR=<dir with photon_il*.bin>`.
Chunked prefill fix: the expert pair-list builder is launched with 256 threads (the 1024-thread launch was rejected by the GPU,
which zeroed the whole MoE output of the chunked path).
