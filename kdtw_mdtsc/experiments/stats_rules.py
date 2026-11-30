"""Shared statistical reporting rules for paired dataset-level deltas."""

from __future__ import annotations

# Absolute ΔARI below this is a *display* tie when rounding to 3 decimals
# (half-unit in the last place of 0.xxx).
DISPLAY_TIE_EPS = 5e-4


def classify_delta(
    delta: float,
    *,
    tie_eps: float = DISPLAY_TIE_EPS,
) -> str:
    """Return 'win' / 'loss' / 'tie' for a dataset-level mean ΔARI."""
    if abs(delta) < tie_eps:
        return "tie"
    return "win" if delta > 0 else "loss"


def win_tie_loss_counts(
    deltas: dict[str, float],
    *,
    tie_eps: float = DISPLAY_TIE_EPS,
) -> dict:
    wins = ties = losses = 0
    labels = {}
    for name, d in deltas.items():
        lab = classify_delta(d, tie_eps=tie_eps)
        labels[name] = lab
        if lab == "win":
            wins += 1
        elif lab == "loss":
            losses += 1
        else:
            ties += 1
    return {
        "tie_eps": tie_eps,
        "tie_rule": (
            f"|ΔARI| < {tie_eps} counts as tie "
            "(matches 3-decimal display rounding)."
        ),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "per_dataset": labels,
        "raw_sign_wins": sum(1 for d in deltas.values() if d > 0),
        "raw_sign_losses": sum(1 for d in deltas.values() if d < 0),
        "raw_sign_zeros": sum(1 for d in deltas.values() if d == 0),
    }
