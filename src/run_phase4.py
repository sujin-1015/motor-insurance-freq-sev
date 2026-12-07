"""Reproduce all Phase 4 outputs (run from the project root; needs Phase 1-3 outputs).

    python -m src.run_phase4
"""
from __future__ import annotations

from src import bootstrap, explain, fairness, monotone, premium, premium_report


def main() -> None:
    premium.main()          # refit final models, expected loss, Tweedie check, reproducibility check
    premium_report.main()   # deciles, ranking power, independence check
    monotone.main()         # monotone-constrained vs unconstrained frequency XGBoost
    explain.main()          # SHAP and PDP
    fairness.main()         # age / density / region group checks
    bootstrap.main()        # 95% bootstrap intervals (B = 1000, seed 42)


if __name__ == "__main__":
    main()
