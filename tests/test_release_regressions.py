import logging
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ExtractAI.algorithms.correlation import CorrelationAnalyzer
from ExtractAI.algorithms.pca import pca_timeseries_application, pca_feats_application
from ExtractAI.helper.helper import parse_filename
from ExtractAI.extractai import feature_extraction


class ReleaseRegressions(unittest.TestCase):
    def test_pca_keeps_fitted_components_when_threshold_is_unreachable(self):
        random = np.random.default_rng(42)
        names = ["a", "b", "c", "d"]
        solo = pd.DataFrame(np.full((100, 4), 100.0), columns=names)
        interf = pd.DataFrame(100 + random.normal(size=(100, 4)), columns=names)
        result, _ = pca_timeseries_application(
            {"solo": solo, "interf": interf}, names,
            {"pca_n_components": 2, "pca_threshold": 0.98},
            logger=logging.getLogger(__name__),
        )
        self.assertLess(result["pca_model"].explained_variance_ratio_.sum(), 0.98)
        self.assertEqual(len(result["explained_variance"]), 2)

    def test_correlation_uses_named_solo_and_negative_edges(self):
        analyzer = CorrelationAnalyzer({}, "test", [], logging=logging.getLogger(__name__))
        values = pd.DataFrame({"a": [20.0, 10.0], "b": [4.0, 8.0]}, index=["interf", "solo"])
        importance = analyzer.analyze_important_events([], values)
        self.assertAlmostEqual(importance.loc["a", "interference_impact"], 0.495)
        matrix = pd.DataFrame([[1, -0.9], [-0.9, 1]], index=["a", "b"], columns=["a", "b"])
        self.assertEqual(analyzer.get_similar_event_pairs(matrix, 0.8), [("a", "b", -0.9)])

    def test_feature_pca_reports_unreachable_variance_target(self):
        random = np.random.default_rng(42)
        data = pd.DataFrame(random.normal(size=(100, 4)), columns=["a", "b", "c", "d"])
        data["scenario"] = ["solo"] * 50 + ["interf"] * 50
        data["ev_name"] = ["event"] * 100
        data["ev_number"] = 0

        def rank(frame, *args, **kwargs):
            frame["contribution"] = 1.0
            return pd.DataFrame()

        logger = logging.getLogger("test.feature_pca")
        with patch("ExtractAI.algorithms.pca.pca_workload_impact_events", side_effect=rank) as mock_rank:
            with self.assertLogs(logger, level="WARNING") as logs:
                _, variance, _, _ = pca_feats_application(
                    data, [0, 1, 2, 3],
                    {"pca_n_components": 2, "pca_ev_extract": 2, "pca_threshold": 0.98},
                    logger=logger,
                )
        self.assertLess(variance.sum(), 0.98)
        self.assertEqual(len(mock_rank.call_args.kwargs["filt_columns"]), 2)
        self.assertIn("was not reached", logs.output[0])

    def test_workload_ranking_receives_event_loadings(self):
        random = np.random.default_rng(7)
        names = ["a", "b", "c"]
        solo = pd.DataFrame(np.full((30, 3), 100.0), columns=names)
        interf = pd.DataFrame(100 + random.normal(size=(30, 3)), columns=names)
        with patch("ExtractAI.algorithms.pca.pca_workload_impact_events") as rank:
            rank.return_value = pd.DataFrame()
            result, _ = pca_timeseries_application(
                {"solo": solo, "interf": interf}, names,
                {"pca_n_components": 2, "pca_threshold": 0.98, "workload_impact": True},
                logger=logging.getLogger(__name__),
            )
        received = rank.call_args.args[0].set_index("ev_name")
        for event in names:
            np.testing.assert_allclose(
                received.loc[event, result["component_names"]].to_numpy(dtype=float),
                result["loading_scores"].loc[event].to_numpy(),
            )

    def test_overlapping_output_is_rejected_without_removing_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "data"
            source.mkdir()
            marker = source / "input.csv"
            marker.write_text("event\n1\n")
            extractor = feature_extraction()
            extractor.wrk_dir = str(source)
            extractor.res_dir = str(source / "output")
            extractor.fe_config = {"clean_files": True}
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                extractor.fe_main()
            self.assertTrue(marker.exists())

    def test_cache_color_filename_without_size(self):
        self.assertEqual(parse_filename("interf_cc_2_6.csv")["cc_solo"], 6)


if __name__ == "__main__":
    unittest.main()
