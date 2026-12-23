"""Write the H1 model prediction for ttsim phase 3b to results/ttsim/h1_model.txt.

Exploratory: the model was chosen after looking at results/ttsim/phase2.txt, so it is a lead,
not a result. It is committed before the phase 3b run so that the run is compared with a fixed
prediction (docs/ttsim_phase3b_plan.md).

H1: the running row sum of squares is truncated to BF16 after each of the 18 tiles
(docs/ttsim_phase3_source_notes.md, section 5). The inputs are those of
notebooks/ttsim_phase2.ipynb, rounded to BF16 as the kernel receives them.

    python scripts/predict_h1.py
"""

import argparse
import sys
from pathlib import Path

import torch

from rmsnorm_oracle import __version__
from rmsnorm_oracle.inputs import large, weight
from rmsnorm_oracle.metrics import gain, per_token_gain
from rmsnorm_oracle.reduce_model import predicted_token_gain
from rmsnorm_oracle.reference import rms_norm_reference

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "ttsim" / "h1_model.txt"
HIDDEN_SIZE = 576
EPS = 1e-5
NUM_TOKENS = 32


def phase2_inputs() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return the phase 2 inputs as name -> (x, weight), in FP32, as the notebook draws them."""
    out = {}
    for seed in range(5):
        torch.manual_seed(seed)
        x = torch.randn(NUM_TOKENS, HIDDEN_SIZE)
        out[f"seed{seed}"] = (x, 0.5 + torch.rand(HIDDEN_SIZE))
    x = torch.cat([large(torch.float32, s) for s in range(4)])
    out["large"] = (x, weight(torch.float32, 0))
    return out


def model_lines(name: str, x: torch.Tensor, w: torch.Tensor) -> list[str]:
    """Return the two MODEL lines for one input."""
    xb, wb = x.to(torch.bfloat16), w.to(torch.bfloat16)
    tokens = predicted_token_gain(xb, eps=EPS)
    expected = rms_norm_reference(xb, wb, EPS)
    # The output the model predicts, rounded to the BF16 output as the kernel writes it.
    predicted = (expected * tokens[:, None]).to(torch.bfloat16)
    kernel_gain = gain(predicted, expected)
    rounded = per_token_gain(predicted, expected)
    return [
        f"MODEL {name}: kernel gain - 1 {100 * (kernel_gain - 1):+.2f}% with BF16 output rounding"
        f" | token gain without rounding min {tokens.min():.5f}"
        f" median {tokens.quantile(0.5):.5f} max {tokens.max():.5f}"
        f" | with rounding min {rounded.min():.5f} max {rounded.max():.5f}",
        f"MODEL token gains {name}: " + " ".join(f"{g:.5f}" for g in tokens.tolist()),
    ]


def main() -> None:
    """Compute and write the prediction."""
    parser = argparse.ArgumentParser(description="Write the H1 model prediction.")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing file")
    args = parser.parse_args()
    if OUT_PATH.exists() and not args.overwrite:
        sys.exit(f"refusing to overwrite {OUT_PATH.relative_to(ROOT)}; pass --overwrite")

    lines = [
        "# Exploratory H1 model, chosen after looking at results/ttsim/phase2.txt; a lead, not a"
        " result.",
        "# H1: running row sum of squares truncated to BF16 after each of 18 tiles of 32 columns.",
        "# Token gains without rounding: sqrt((exact/N + eps) / (modelled/N + eps)).",
        f"MODEL versions: torch {torch.__version__} | rmsnorm-oracle {__version__}",
    ]
    for name, (x, w) in phase2_inputs().items():
        lines += model_lines(name, x, w)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="ascii")
    print("\n".join(lines))
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
