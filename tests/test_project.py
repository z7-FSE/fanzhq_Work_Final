"""不依赖全量数据的核心逻辑测试。"""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.m1_data_processing import clean_trip_data, make_quality_report
from src.m3_modeling import build_demand_samples
from src.m4_qa_system import TaxiQASystem


def sample_trips() -> pd.DataFrame:
    pickup = pd.to_datetime([
        "2026-01-05 08:00", "2026-01-05 08:20", "2026-01-05 09:00",
        "2026-01-10 12:00", "2026-01-10 13:00", "2025-12-01 08:00",
    ])
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": pickup,
            "tpep_dropoff_datetime": pickup + pd.to_timedelta([10, 15, 20, 12, 16, 10], unit="m"),
            "passenger_count": [1, None, 2, 1, 1, 1],
            "trip_distance": [2, 3, 4, 2, 3, 2],
            "PULocationID": [1, 1, 2, 1, 2, 1],
            "DOLocationID": [2, 2, 1, 2, 1, 2],
            "payment_type": [1, 2, 1, 1, 2, 1],
            "fare_amount": [10, 14, 18, 11, 15, 10],
            "tip_amount": [2, 0, 3, 2, 0, 2],
            "total_amount": [13, 15, 22, 14, 16, 13],
        }
    )


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.cleaned = clean_trip_data(sample_trips())

    def test_cleaning_and_features(self):
        self.assertEqual(len(self.cleaned), 5)
        for column in ["hour", "weekday", "is_peak", "is_weekend", "avg_speed_mph", "fare_per_mile", "tip_rate"]:
            self.assertIn(column, self.cleaned.columns)
        self.assertFalse(self.cleaned["passenger_count"].isna().any())

    def test_quality_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.csv"
            report = make_quality_report(sample_trips(), path)
            self.assertTrue(path.exists())
            self.assertIn("缺失率(%)", report.columns)

    def test_demand_grid_contains_zero_periods(self):
        samples = build_demand_samples(self.cleaned, top_zone_count=2)
        self.assertEqual(len(samples), 6 * 24 * 2)
        self.assertTrue((samples["demand"] == 0).any())

    def test_rule_based_qa(self):
        lookup = pd.DataFrame({"LocationID": [1, 2], "Zone": ["Alpha", "Beta"]})
        with tempfile.TemporaryDirectory() as directory:
            system = TaxiQASystem(self.cleaned, lookup, None, directory)
            self.assertEqual(system.answer("几点订单最多？").intent, "时段查询")
            self.assertEqual(system.answer("前2热门区域").intent, "区域排名")
            self.assertEqual(system.answer("3英里车费多少").intent, "费用估算")


if __name__ == "__main__":
    unittest.main()

