"""Regression tests for data integrity and training-only estimation."""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import chi2

data = importlib.import_module("scripts.01_download")
arma = importlib.import_module("scripts.03_arma")
garch = importlib.import_module("scripts.04_garch")
report = importlib.import_module("scripts.06_stage_report")


class DataTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.read_csv(data.DATA_RAW / "000300.csv", nrows=3).rename(columns=data.COLUMN_MAP)

    def test_duplicates_before_cleaning(self):
        rows = pd.concat([self.frame, self.frame.iloc[[0]]])
        clean, qc = data.clean_one(rows, "000300")
        self.assertEqual((qc["raw_rows"], qc["raw_duplicate_dates"], qc["duplicate_dates"]), (4, 1, 0))
        self.assertEqual(len(clean), 3)
        rows.iloc[-1, rows.columns.get_loc("close")] += 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            data.clean_one(rows, "000300")

    def test_invalid_prices_and_dates(self):
        for v in [0, -1, np.inf, np.nan]:
            with self.subTest(v=v), self.assertRaisesRegex(ValueError, "close"):
                data.clean_one(self.frame.assign(close=v), "000300")
        with self.assertRaisesRegex(ValueError, "date"):
            data.clean_one(self.frame.assign(date=None), "000300")

    def test_cached_rebuild_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = self.frame.to_csv(index=False).encode()
            meta = dict(sample_requested=[data.SAMPLE_START, data.SAMPLE_END],
                        sha256={"000300": data.digest(payload)}, download_date="2026-01-01")
            (root / "manifest.json").write_text(json.dumps(meta))
            raw = root / "000300.csv"
            raw.write_bytes(payload)
            with patch.multiple(data, INDICES={"000300": {}}, DATA_RAW=root, DATA_PROCESSED=root):
                data.process(True)
                ret = pd.read_csv(root / "returns_wide.csv")
                np.testing.assert_allclose(ret["000300"], 100 * np.diff(np.log(self.frame.close)))
                self.assertEqual(json.loads((root / "metadata.json").read_text())["download_date"],
                                 meta["download_date"])
                with patch.object(data, "SAMPLE_END", "2030-01-01"), self.assertRaisesRegex(ValueError, "range"):
                    data.snapshot(True)
                raw.write_bytes(payload + b"extra")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    data.snapshot(True)

    def test_download_keeps_unfiltered_payload(self):
        duplicate = pd.concat([self.frame, self.frame.iloc[[0]]]).rename(
            columns={v: k for k, v in data.COLUMN_MAP.items()})
        api = SimpleNamespace(__version__="test", index_zh_a_hist=lambda **kw: duplicate)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"akshare": api}):
            root = Path(tmp)
            with patch.multiple(data, INDICES={"000300": {}}, DATA_RAW=root, DATA_PROCESSED=root):
                data.process(False)
                raw = pd.read_csv(root / "000300.csv")
                self.assertIn("日期", raw)
                self.assertEqual(len(raw), 4)
                self.assertEqual(len(pd.read_csv(root / "prices_wide.csv")), 3)
                first = (root / "returns_wide.csv").read_bytes()
                data.process(True)
                self.assertEqual((root / "returns_wide.csv").read_bytes(), first)

    def test_different_calendars(self):
        files = {c: frame.to_csv(index=False).encode()
                 for c, frame in [("a", self.frame), ("b", self.frame.iloc[[0, 2]])]}
        with patch.object(data, "snapshot", return_value=(files, {})), self.assertRaisesRegex(ValueError, "dates"):
            data.process(True)


class ModelTests(unittest.TestCase):
    def test_one_step_forecasts_use_only_previous_days(self):
        y = np.random.default_rng(512).normal(size=126)
        model = arma.ARIMA(y[:120], order=(1, 0, 1), trend="c")
        fit = model.filter([0.1, .45, -.2, .75], cov_type="robust")
        got = arma.rolling_forecast(y, 120, fit)
        expected = []
        current = fit
        for actual in y[120:]:
            expected.append(current.forecast(1)[0])
            current = current.append([actual], refit=False)
        np.testing.assert_allclose(got, expected, atol=1e-10)
        y[123:] += 10
        np.testing.assert_allclose(arma.rolling_forecast(y, 120, fit)[:4], got[:4])

    def test_selection_excludes_failed_fits_and_uses_best_start(self):
        def result(llf, ok=True):
            return SimpleNamespace(mle_retvals={"converged": ok}, params=np.array([llf]), llf=llf,
                                   aic=-2*llf, bic=-2*llf, arroots=np.array([]), maroots=np.array([]))

        fits = [result(100, False), result(2), result(1), result(3), result(4)]
        with patch.multiple(arma, ARMA_MAX_P=1, ARMA_MAX_Q=1), patch.object(arma, "fit_model", side_effect=fits):
            grid, info, chosen, params = arma.select_orders(np.arange(50))
        self.assertEqual(info["n_converged"], 3)
        self.assertEqual(chosen["aic"], (1, 1))
        self.assertEqual(grid.iloc[-1].selected_start, "zero")
        self.assertEqual(params[1, 1][0], 4)

    def test_failed_refit_stops_after_retry(self):
        y = np.random.default_rng(1).normal(size=120)
        fit = arma.fit_model(y[:100], (0, 0, 0))
        bad = SimpleNamespace(mle_retvals={"converged": False})
        with patch.object(arma, "fit_model", return_value=bad) as call, self.assertRaises(RuntimeError):
            arma.rolling_forecast(y, 100, fit)
        self.assertEqual(call.call_count, 2)

    def test_ljung_box_degrees_of_freedom(self):
        fit = SimpleNamespace(resid=np.random.default_rng(4).normal(size=250),
                              model=SimpleNamespace(order=(5, 0, 5)))
        row = arma.diagnostics(fit)
        self.assertTrue(np.isnan(row["LB_resid_p10"]))
        self.assertAlmostEqual(row["LB_resid_p20"], chi2.sf(row["LB_resid_Q20"], 10))
        self.assertAlmostEqual(row["LB_resid2_p20"], chi2.sf(row["LB_resid2_Q20"], 20))

    def test_garch_nonconvergence_is_not_a_forecast(self):
        with patch.object(garch, "arch_model") as model:
            model.return_value.fit.return_value = SimpleNamespace(convergence_flag=9, loglikelihood=-20.)
            with self.assertRaisesRegex(RuntimeError, "converged"):
                garch.rolling_garch(np.arange(11.), 10, "GARCH", "t")
            self.assertEqual(model.return_value.fit.call_count, 2)

    def test_training_cutoff(self):
        desc = importlib.import_module("scripts.02_descriptives")
        prices = pd.read_csv(data.DATA_PROCESSED / "prices_wide.csv", index_col="date")
        ret = pd.read_csv(data.DATA_PROCESSED / "returns_wide.csv", index_col="date")
        n = int(len(ret) * desc.TRAIN_FRAC)
        for name, expected in [
            ("table02_adf.csv", desc.adf_table(prices.iloc[:n+1], ret.iloc[:n])),
            ("table03_serial_dependence.csv", desc.serial_dependence(ret.iloc[:n]).reset_index()),
        ]:
            saved = report.read(name)
            train = saved[saved["sample"].eq("train")].reset_index(drop=True)
            for col in expected.select_dtypes("number"):
                np.testing.assert_allclose(train[col], expected[col], rtol=1e-8, atol=1e-14)

    def test_shock_direction(self):
        self.assertEqual(report.shock_direction("GJR-GARCH", .1), "负冲击")
        self.assertEqual(report.shock_direction("EGARCH", -.1), "负冲击")
        self.assertEqual(report.shock_direction("EGARCH", .1), "正冲击")
