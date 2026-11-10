import unittest

from src.itn.temporal import normalize_temporal, generate_weekday_table


class TemporalTests(unittest.TestCase):
    def test_relative_day_and_spoken_time(self):
        now = "2026-11-04T23:30:00+07:00"
        zone = "Asia/Ho_Chi_Minh"
        self.assertEqual(normalize_temporal("mai", "date", now, zone), "2026-11-05")
        self.assertEqual(normalize_temporal("ba giờ chiều mai", "date-time", now, zone), "2026-11-05T15:00:00+07:00")
        self.assertEqual(normalize_temporal("7 giờ 30 tối", "time", now, zone), "19:30")

    def test_uncertain_time_is_preserved(self):
        self.assertEqual(normalize_temporal("mai", "date-time", "2026-11-04T12:00:00+07:00", "Asia/Ho_Chi_Minh"), "mai")

    def test_generate_weekday_table(self):
        # 2026-09-25 is a Friday
        table = generate_weekday_table("2026-09-25T09:00:00+07:00")
        self.assertEqual(table["tuần_sau"]["thứ_hai"], "2026-09-28")
        self.assertEqual(table["tuần_sau"]["thứ_ba"], "2026-09-29")
        self.assertEqual(table["ngày_mai"], "2026-09-26")
        self.assertEqual(table["ngày_kia"], "2026-09-27")



if __name__ == "__main__":
    unittest.main()
