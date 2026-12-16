"""Download raw AKShare data, or verify and rebuild from the local snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (  # noqa: E402
    DATA_PROCESSED,
    DATA_RAW,
    INDICES,
    RET_SCALE,
    SAMPLE_END,
    SAMPLE_START,
)

COLUMN_MAP = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "振幅": "amplitude",
    "涨跌幅": "pct_chg",
    "涨跌额": "change",
    "换手率": "turnover",
}


def fetch_one(code: str, retries: int = 3) -> pd.DataFrame:
    import akshare as ak

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            df = ak.index_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=SAMPLE_START.replace("-", ""),
                end_date=SAMPLE_END.replace("-", ""),
            )
            if df is None or df.empty:
                raise RuntimeError(f"empty payload for {code}")
            return df
        except Exception as exc:  # network hiccup -> retry
            last_err = exc
            print(f"[warn] {code} attempt {attempt}/{retries} failed: {exc}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed to download {code}: {last_err}")


def clean_one(df: pd.DataFrame, code: str) -> tuple[pd.DataFrame, dict]:
    df = df.rename(columns=COLUMN_MAP).copy()
    required = list(COLUMN_MAP.values())
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{code}: missing columns {missing}")
    df = df[required].copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    if df.date.isna().any():
        raise ValueError(f"{code}: missing date")
    raw_rows, duplicates = len(df), int(df.date.duplicated().sum())
    df = df[df.date.between(SAMPLE_START, SAMPLE_END)].drop_duplicates()
    if df.empty or df.date.duplicated().any():
        raise ValueError(f"{code}: empty sample or conflicting records for the same date")
    df["close"] = pd.to_numeric(df.close, errors="raise")
    if not np.isfinite(df.close).all() or (df.close <= 0).any():
        raise ValueError(f"{code}: missing, non-finite or nonpositive close")
    for field in ["open", "high", "low"]:
        df[field] = pd.to_numeric(df[field], errors="raise")
    if (not np.isfinite(df[["open", "high", "low"]]).all().all() or (df.low <= 0).any()
            or (df.high < np.maximum(df.open, df.close)).any()
            or (df.low > np.minimum(df.open, df.close)).any()):
        raise ValueError(f"{code}: invalid OHLC range")
    df = df.sort_values("date").reset_index(drop=True)

    qc = {
        "code": code,
        "raw_rows": raw_rows,
        "raw_duplicate_dates": duplicates,
        "rows": int(len(df)),
        "start": str(df["date"].min().date()),
        "end": str(df["date"].max().date()),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "missing_close": int(df["close"].isna().sum()),
        "nonpositive_close": int((df["close"] <= 0).sum()),
        "zero_volume_days": int((df["volume"] == 0).sum()),
        "max_abs_pct_chg": float(df["pct_chg"].abs().max()),
    }
    return df, qc


def digest(payload):
    # Git may check out text files with CRLF on Windows.
    return hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()


def snapshot(cached):
    if cached:
        manifest = DATA_RAW / "manifest.json"
        if not manifest.exists():
            raise ValueError("Missing raw manifest. Restore it or run run_all.py --redownload")
        source = json.loads(manifest.read_text(encoding="utf-8"))
        start, end = source["sample_requested"]
        if SAMPLE_START < start or SAMPLE_END > end:
            raise ValueError("Requested dates exceed snapshot range. Run run_all.py --redownload")
        files = {c: (DATA_RAW / f"{c}.csv").read_bytes() for c in INDICES}
        for c, payload in files.items():
            if digest(payload) != source["sha256"].get(c):
                raise ValueError(f"{c}: raw checksum mismatch. Restore CSV or run run_all.py --redownload")
        return files, source

    import akshare as ak
    files = {c: fetch_one(c).to_csv(index=False).encode("utf-8-sig") for c in INDICES}
    now = datetime.now().astimezone()
    source = {
        "source": "AKShare index_zh_a_hist (Eastmoney daily index quotes)",
        "akshare_version": ak.__version__,
        "api_call": "ak.index_zh_a_hist(symbol=code, period='daily', "
                    f"start_date='{SAMPLE_START.replace('-', '')}', "
                    f"end_date='{SAMPLE_END.replace('-', '')}')",
        "source_endpoint": "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        "source_doc": "https://akshare.akfamily.xyz/data/index/index.html",
        "download_date": now.date().isoformat(),
        "download_timestamp": now.isoformat(timespec="seconds"),
        "sample_requested": [SAMPLE_START, SAMPLE_END],
        "format": "AKShare DataFrame before cleaning",
        "sha256": {c: digest(payload) for c, payload in files.items()},
    }
    return files, source


def process(cached):
    files, source = snapshot(cached)
    all_frames, qc_rows = {}, []
    for code, payload in files.items():
        clean, qc = clean_one(pd.read_csv(BytesIO(payload)), code)
        all_frames[code] = clean.set_index("date").close
        qc_rows.append(qc)
        print(f"[clean] {code} rows={qc['rows']} {qc['start']} -> {qc['end']}")

    prices = pd.DataFrame(all_frames).sort_index()
    if len(prices) < 2 or prices.isna().any().any():
        raise ValueError("Insufficient or mismatched trading dates across indices")
    returns = RET_SCALE * np.log(prices).diff().iloc[1:]
    if not cached:
        for code, payload in files.items():
            (DATA_RAW / f"{code}.csv").write_bytes(payload)
        (DATA_RAW / "manifest.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")

    prices.to_csv(DATA_PROCESSED / "prices_wide.csv", encoding="utf-8-sig")
    returns.to_csv(DATA_PROCESSED / "returns_wide.csv", encoding="utf-8-sig")
    metadata = {
        **source,
        "sample_processed": [SAMPLE_START, SAMPLE_END],
        "fields_raw_cn": list(COLUMN_MAP.keys()),
        "fields_used": ["date", "close", "open", "high", "low"],
        "adjustment": "none - fqt=0; index closing level (not a dividend-adjusted stock price)",
        "return_formula": f"r_t = {RET_SCALE:g} * (ln(P_t) - ln(P_{{t-1}}))",
        "alignment": "require identical trading dates across all indices",
        "n_union_dates": len(prices),
        "n_common_dates": len(prices),
        "n_returns": int(len(returns)),
        "quality_checks": qc_rows,
    }
    with open(DATA_PROCESSED / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    print(f"[done] prices {prices.shape}, returns {returns.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true")
    process(parser.parse_args().cached)
