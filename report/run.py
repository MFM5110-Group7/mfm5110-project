"""Rebuild the report supplement offline from the repository's archived forecasts."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report import comparisons, evidence, sensitivity


def main():
    comparisons.OUT.mkdir(parents=True, exist_ok=True)
    returns, arma, garch = comparisons.inputs()
    comparisons.main(returns, garch)
    sensitivity.run(returns, arma, garch)
    evidence.main(returns, arma, garch)

    from report import plots

    plots.main()
    print(f"Saved report tables and figures to {comparisons.OUT}")


if __name__ == "__main__":
    main()
