"""Consistent display of small probabilities, missing values and index codes."""
import pandas as pd


def markdown(frame, cols=None):
    d = frame.copy() if cols is None else frame[cols].copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            probability = c in {"p_value", "p_MCS", "p_lag10", "p_lag20", "ARCHLM10_Fp"} or c.endswith(
                ("_p", "_p10", "_p20"))
            # 'p' is an AR order in tables 4, 6 and 7, a probability in MZ.
            probability |= c == "p" and "Wald" in d.columns
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else
                            ("<0.0001" if probability and x < .0001 else f"{x:.6g}"))
    return d.fillna("").to_markdown(index=False, disable_numparse=True)
