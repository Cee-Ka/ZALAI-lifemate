"""Unit tests for Schema Guard and Timeout Guard."""

import unittest
from src.guard.schema_guard import SchemaGuard, TimeoutGuard


class TestSchemaGuard(unittest.TestCase):

    def setUp(self):
        fake_catalog = {
            "apps": [
                {
                    "id": "smart_home",
                    "tools": [
                        {
                            "name": "smart_home.climate_set",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "target_temp": {"type": "integer"},
                                    "power": {"type": "boolean"},
                                    "device_id": {"type": "string"},
                                },
                            },
                        }
                    ],
                }
            ]
        }
        self.guard = SchemaGuard(fake_catalog)

    def test_type_coercion(self):
        raw_args = {
            "target_temp": "26",
            "power": "true",
            "device_id": "ac_living",
        }
        sanitized = self.guard.sanitize_arguments("smart_home.climate_set", raw_args)
        self.assertEqual(sanitized["target_temp"], 26)
        self.assertEqual(sanitized["power"], True)
        self.assertEqual(sanitized["device_id"], "ac_living")

    def test_timeout_guard(self):
        guard = TimeoutGuard(max_seconds=0.1)
        self.assertFalse(guard.is_timed_out)
        # Check elapsed
        self.assertGreaterEqual(guard.elapsed, 0.0)

    def test_extract_evidence_ids_from_history(self):
        from src.agent.baseline import extract_evidence_ids, build_evidence_store
        sample_item = {
            "context": {
                "user_profile": {"name": "Linh"},
                "active_booking": {"id": "bk_999"},
            },
            "history": [
                {
                    "role": "user",
                    "text": "Chọn giúp chuyến fl_fabricated đi",
                },
                {
                    "role": "assistant",
                    "text": "Có chuyến bay fl_101 và fl_102 lúc 8h sáng.",
                    "tool_calls": [
                        {"name": "flights.search", "arguments": {"origin": "HAN", "destination": "DAD"}}
                    ],
                    "tool_results": [
                        {"ok": True, "flights": [{"id": "fl_101", "price": 1200000}, {"id": "fl_102", "price": 1500000}]}
                    ]
                },
                {
                    "role": "assistant",
                    "tool_calls": [{"name": "flights.book", "arguments": {"flight_id": "fl_failed"}}],
                    "tool_results": [{"ok": False, "error": "Seat unavailable", "flight_id": "fl_failed"}]
                }
            ]
        }
        store = build_evidence_store(sample_item)
        evidence = store.all_ids()
        self.assertIn("bk_999", evidence)
        self.assertIn("fl_101", evidence)
        self.assertIn("fl_102", evidence)
        # Fabricated from user text must NOT be present
        self.assertNotIn("fl_fabricated", evidence)
        # ID from failed call must NOT be present
        self.assertNotIn("fl_failed", evidence)
        # Cross-app xref validation
        self.assertTrue(store.is_grounded("fl_101", xref="flights.flights"))
        self.assertFalse(store.is_grounded("fl_101", xref="contacts.contacts"))


if __name__ == "__main__":
    unittest.main()
