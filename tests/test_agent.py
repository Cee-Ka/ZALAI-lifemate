"""Behavior checks for state-safe action execution."""

import time
import unittest

from src.agent.baseline import initial_messages, run_agent


CATALOG = {"apps": [{"tools": [
    {"name": "contacts.search", "kind": "read", "description": "find person", "parameters": {"properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "sms.send", "kind": "write", "description": "send message", "parameters": {"properties": {"contact_id": {"type": "string"}, "message": {"type": "string"}}, "required": ["contact_id", "message"]}},
    {"name": "sys.ask_missing_info", "kind": "meta", "description": "ask", "parameters": {"properties": {"tool_name": {"type": "string"}, "params": {"type": "array"}}, "required": ["tool_name", "params"]}},
]}]}
ITEM = {"context": {"current_time": "2026-11-04T12:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh", "installed_apps": {"contacts": {"tools": ["contacts.search"]}, "sms": {"tools": ["sms.send"]}}}, "history": []}


class FakeEnv:
    def __init__(self, search_result=None):
        self.calls = []
        self.search_result = search_result or {"contacts": [{"id": "c1"}]}

    def validate(self, name, args):
        return {"ok": name in {"contacts.search", "sms.send", "sys.ask_missing_info"}}

    def call(self, name, args):
        self.calls.append({"name": name, "arguments": args})
        return self.search_result if name == "contacts.search" else {"ok": True}

    def get_tool_calls(self):
        return self.calls.copy()

    def get_state_hash(self):
        return "hash"


class FakeModel:
    def __init__(self, *actions):
        self.actions = iter(actions)

    def next_action(self, messages, deadline):
        return next(self.actions)


class AgentTests(unittest.TestCase):
    def test_prompt_names_every_allowed_tool(self):
        import json
        catalog = {"apps": [{"tools": [
            {"name": f"app.tool{i}", "kind": "read", "description": f"tool number {i}",
             "parameters": {"properties": {}, "required": []}}
            for i in range(25)
        ]}]}
        item = {"context": {"installed_apps": {"app": {"tools": [f"app.tool{i}" for i in range(25)]}}}, "history": []}
        system = initial_messages(item, "request", catalog)[0]["content"]
        detailed = json.loads(system.split("\nTools: ", 1)[1].split("\nOther tools: ", 1)[0])
        other = json.loads(system.split("\nOther tools: ", 1)[1])
        names = {tool["name"] for tool in detailed} | {entry.split("(", 1)[0] for entry in other}
        self.assertEqual(names, {f"app.tool{i}" for i in range(25)})

    def test_grounded_write_after_read(self):
        env = FakeEnv()
        model = FakeModel(
            '{"action":"call_tool","name":"contacts.search","arguments":{"query":"Nam"}}',
            '{"action":"call_tool","name":"sms.send","arguments":{"contact_id":"c1","message":"Chào"}}',
            '{"action":"finish"}',
        )
        calls, state = run_agent(ITEM, "Nhắn Nam", CATALOG, env, model, time.monotonic() + 5)
        self.assertEqual([c["name"] for c in calls], ["contacts.search", "sms.send"])
        self.assertEqual(state, "hash")

    def test_ungrounded_write_becomes_ask(self):
        env = FakeEnv()
        model = FakeModel('{"action":"call_tool","name":"sms.send","arguments":{"contact_id":"made_up","message":"Chào"}}')
        calls, _ = run_agent(ITEM, "Nhắn Nam", CATALOG, env, model, time.monotonic() + 5)
        self.assertEqual(calls, [{"name": "sys.ask_missing_info", "arguments": {"tool_name": "sms.send", "params": ["contact_id"]}}])

    def test_out_of_scope_finishes_without_call(self):
        env = FakeEnv()
        calls, _ = run_agent(ITEM, "Chào", CATALOG, env, FakeModel('{"action":"finish"}'), time.monotonic() + 5)
        self.assertEqual(calls, [])

    def test_parse_action_with_braces_in_string(self):
        from src.agent.baseline import parse_action
        raw = '{"action":"call_tool","name":"sms.send","arguments":{"contact_id":"c1","message":"Mã bí mật là {1234} nhé!"}} extra trailing text'
        action = parse_action(raw)
        self.assertIsNotNone(action)
        self.assertEqual(action["name"], "sms.send")
        self.assertEqual(action["arguments"]["message"], "Mã bí mật là {1234} nhé!")

    def test_parse_action_with_array_bracket_repair(self):
        from src.agent.baseline import parse_action
        raw = '{"action": "call_tool", "name": "food_delivery.place_order", "arguments": {"restaurant_id": "rest_01", "items": [{"item_id": "rest_01_m2", "quantity": 1}}}}'
        action, is_repaired, rule = parse_action(raw, return_meta=True)
        self.assertIsNotNone(action)
        self.assertEqual(action["name"], "food_delivery.place_order")
        self.assertEqual(action["arguments"]["restaurant_id"], "rest_01")
        self.assertEqual(len(action["arguments"]["items"]), 1)
        self.assertTrue(is_repaired)
        self.assertEqual(rule, "unbalanced_array_bracket_repair")

    def test_parse_action_unrepaired_normal_json(self):
        from src.agent.baseline import parse_action
        raw = '{"action":"call_tool","name":"sms.send","arguments":{"contact_id":"c1","message":"Chào bạn"}}'
        action, is_repaired, rule = parse_action(raw, return_meta=True)
        self.assertIsNotNone(action)
        self.assertFalse(is_repaired)
        self.assertIsNone(rule)


if __name__ == "__main__":
    unittest.main()
