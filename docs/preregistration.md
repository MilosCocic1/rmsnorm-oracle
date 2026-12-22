# Preregistration: fused RMSNorm on a Tesla T4

This file fixes the hypotheses, the measurement protocol and the decision rules before any
of the measurements in H2 to H4 is taken. The run is done once and reported whatever the
result. Nothing here is changed after the measurement; a deviation is reported as a deviation.

## Change under test

Every RMSNorm in the model is computed either by `rms_norm_original` (the decomposed
Llama operation order: upcast to FP32, mean of squares, `rsqrt`, cast back, multiply by the
weight) or by `rms_norm_fused` (`torch.nn.functional.rms_norm`). Both live in
`src/rmsnorm_oracle/torch_impl.py`; the model is switched between them by `hf_patch`. Nothing
else in the model changes.

## Setup

- Device: Colab Tesla T4. Software: Python and driver as reported by the session,
  torch 2.14.1+cu130, transformers 5.27.1.
- Model: `HuggingFaceTB/SmolLM2-135M` at revision
  `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. The SHA-256 of the weights is recorded with the
  results.
- Dtypes: FP32 and FP16, loaded directly in that dtype; the norm weights keep the model dtype.
- Data: WikiText-2 (`Salesforce/wikitext`, config `wikitext-2-raw-v1`, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`), test split. The `text` fields of all rows are
  joined with `"\n\n"` and tokenised once with the model's tokenizer at the model revision
  above, without added special tokens, giving one token stream.
- Prompt: the first 256 tokens of that stream. It is fixed by the data, tokenizer and model
  revisions above; its token ids are also saved with the results.
- Perplexity windows: 40 non-overlapping windows of 512 tokens, spread evenly over the whole
  stream. With `W = floor(len(stream) / 512)` windows available, window `i` (i = 0, ..., 39)
  starts at token `floor(i * W / 40) * 512`.
- All code runs from one commit of this repository, recorded with the results.

## Hypotheses and decision rules

### H1: kernels per call

The fused norm launches 1 CUDA kernel per call instead of 6 (FP32) and 8 (FP16).

Status: **confirmed before this preregistration** by `tests/test_gpu_kernel_count.py`, log in
`results/t4/kernel_count_tests.txt`. It is not re-tested as a hypothesis; the same tests are run
again in the session as a validity check (see below).

### H2: decode inter-token latency, eager

- Metric: inter-token latency (ITL), the time between two consecutive generated tokens
  arriving on the host, in eager mode, batch 1. One request gives 31 gaps for 32 new tokens.
- Statistic: p50 over all gaps of all counted requests of a variant.
- Effect: `reduction = 1 - p50(fused) / p50(original)`.
- Decision, FP32: `reduction >= 15%` is a **success**; `10% <= reduction < 15%` is
  **unresolved**; `reduction < 10%` is a **failure**.
- FP16: the reduction is reported without a threshold.

### H3: decode step with torch.compile

- Both variants are compiled separately with `torch.compile` and run with a static KV cache,
  batch 1, in FP32 and FP16.
- Metric: p50 duration of one decode step.
- Effect: `change = 1 - p50(fused) / p50(original)`.
- Decision, two-sided: `|change| <= 5%` is **supported**; otherwise **rejected**, and the
  direction (fused shorter or longer) is reported.

### H4: model quality

Both variants are compared with a locked CPU FP32 reference of the same model, through
prefill and through decode (token by token with the KV cache).

| dtype | per-layer output, logits | perplexity |
|---|---|---|
| FP32 | relative error < 2e-05 | relative difference < 1e-05 |
| FP16 | relative error < 3e-02 | relative difference < 5e-03 |

- Per-layer output: the largest norm-wise relative error over all layer outputs, on the prompt.
- Logits: norm-wise relative error on the prompt, through prefill (one forward pass) and
  through decode (the prompt fed token by token through the KV cache).
- Perplexity: relative difference to the reference perplexity. Prefill: over the 40 windows.
  Decode: over the prompt fed token by token through the KV cache (255 predicted tokens).
- Decision: every check below its tolerance, for both variants and both dtypes: **holds**.
  Any check at or above its tolerance: **fails**.
- The reference does not exist yet. Before the measurement commit, a script in this
  repository computes it on the CPU in FP32 (layer outputs and logits on the prompt, the
  per-token losses for both perplexities), and the SHA-256 of each reference file is committed
  in `results/t4/model_reference.json`. The reference files themselves are not committed. The
  run verifies them against those committed hashes; a mismatch stops the run.

## Measurement protocol

0. **Reference first.** Compute the CPU FP32 reference and commit its SHA-256 values in
   `results/t4/model_reference.json` before the measurement commit (see H4).
1. **Validity checks first.** Record the GPU name, driver, Python, torch and transformers
   versions and the repository commit. Run `pytest -m gpu` (per-call kernel counts).
2. **Quality before speed.** Run H4 for both variants and both dtypes. The latency
   measurements in H2 and H3 start only after H4 has been evaluated.
3. **Workload.** The fixed 256-token prompt defined in Setup, greedy decoding, 32 new tokens,
   batch 1.
4. **Variants.** `original`, `fused`, and `control` (the original again, as a separate variant).
5. **Requests.** 30 requests per variant and dtype. The first request of each variant is a
   warm-up and is discarded, so 29 requests (899 gaps) are counted per variant.
6. **Alternation.** Variants run in alternating rounds within one process; each round runs
   every variant once and the order rotates from round to round, so no variant is always first.
7. **Clock and power.** GPU clock and power are sampled per variant in separate rounds that
   are not timed, so the sampling cannot slow the timed requests.
8. **H3.** Same alternation and the same three variants, with one compilation per variant;
   compilation time is recorded but is not part of the step time.
9. **One run.** The run is done once. There is no re-run to reach a threshold, and the result
   is reported whatever it is.

## Invalid run

The run is **invalid** if any of these holds:

- The control differs from the original by more than 3% in p50 ITL (H2) or p50 step time (H3).
- H4 fails for `original` or `fused` in either dtype.
- A `pytest -m gpu` test fails, so the fused path is not the one measured.
- The device is not a Tesla T4, or torch is not 2.14.1+cu130.
- The reference files do not match the SHA-256 values committed in
  `results/t4/model_reference.json`.

If the run is invalid, all raw numbers are still published in `results/t4/`, marked
**invalid** with the reason. No hypothesis is decided from an invalid run, and any new run
needs a new preregistration committed before it.

## Reported in any case

- p50 and p90 for ITL and step time, the reduction for each dtype, the median per-round
  ratio original / fused with its p10 and p90, and the control ratio.
- Clock and power per variant from the untimed rounds.
- Whether the generated tokens are identical between variants, per request.
- All quality metrics of H4 with their tolerances.

## Not covered

Batch sizes above 1, prompts other than the fixed 256 tokens, prefill latency, other GPUs and
other torch versions.

Committed before measurement: 213e90564e99f37dab65eed710518d19401a7c1e
