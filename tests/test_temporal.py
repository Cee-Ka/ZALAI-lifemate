import unittest

from src.itn.temporal import normalize_temporal


class TemporalTests(unittest.TestCase):
    def test_relative_day_and_spoken_time(self):
        now = "2026-11-04T23:30:00+07:00"
        zone = "Asia/Ho_Chi_Minh"
        self.assertEqual(normalize_temporal("mai", "date", now, zone), "2026-11-05")
        self.assertEqual(normalize_temporal("ba giờ chiều mai", "date-time", now, zone), "2026-11-05T15:00:00+07:00")
        self.assertEqual(normalize_temporal("7 giờ 30 tối", "time", now, zone), "19:30")

    def test_uncertain_time_is_preserved(self):
        self.assertEqual(normalize_temporal("mai", "date-time", "2026-11-04T12:00:00+07:00", "Asia/Ho_Chi_Minh"), "mai")


if __name__ == "__main__":
    unittest.main()
