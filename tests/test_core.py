import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from lifemate.agent import HISTORY_TIME_GUIDANCE, execute, prompt_for, prompt_metadata, user_message
from lifemate.deterministic import correct_duration_minutes
from lifemate.history import outcome, structured_history
from lifemate.data import audio_path, catalog, installed_tools, items
from lifemate.toolenv import new_env
from lifemate.submission import validate_file
from lifemate.metrics import error_counts, exact_tool_f1
from lifemate.models import stored_parameters
from lifemate.llm import LocalChat

ROOT = Path(__file__).resolve().parents[1] / "data" / "train+public_test"
needs_data = unittest.skipUnless((ROOT / "train").is_dir(), "organizer kit not in data/train+public_test")


class ScriptedLLM:
    def __init__(self, calls):
        self.calls = list(calls)

    def complete(self, messages, tools, timeout=None):
        name, args = self.calls.pop(0) if self.calls else (None, None)
        calls = [] if name is None else [{"id": "test_call", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": calls}, "finish_reason": "tool_calls" if calls else "stop"}]}


class ResponsesLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.messages = []

    def complete(self, messages, tools, timeout=None):
        self.messages.append(json.loads(json.dumps(messages)))
        return next(self.responses)


def response(content="", call=None, reason=None):
    calls = [] if call is None else [{"id": "call_1", "type": "function", "function": {"name": call[0], "arguments": json.dumps(call[1])}}]
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": calls}, "finish_reason": reason or ("tool_calls" if calls else "stop")}]}


class MemoryEnv:
    def __init__(self):
        self.calls = []

    def validate(self, name, args):
        return {"ok": True, "error": None}

    def call(self, name, args):
        self.calls.append({"name": name, "arguments": args})
        return {"ok": True, "done": True}

    def get_tool_calls(self):
        return self.calls[:]

    def get_state_hash(self):
        return "0" * 64


class ValidatingMemoryEnv(MemoryEnv):
    def __init__(self):
        super().__init__()
        self.validated = []

    def validate(self, name, args):
        self.validated.append({"name": name, "arguments": dict(args)})
        return {"ok": True, "error": None}


class CoreTest(unittest.TestCase):
    def test_toolenv_outcomes(self):
        self.assertEqual(outcome({"ok": True, "done": False}, "write"), "unsuccessful")
        self.assertEqual(outcome({"ok": True, "events": []}, "read"), "observed")
        self.assertEqual(outcome({"ok": True, "waiting_for_user": True}, "meta"), "waiting_for_user")
        self.assertEqual(outcome({"ok": True, "id": "a"}, "write"), "completed")

    def test_structured_history_verification_and_order(self):
        history = [{"role": "user", "text": "xóa c_1"}, {"role": "assistant", "text": "done", "tool_calls": [{"name": "contacts.get", "arguments": {"contact_id": "c_1"}}], "tool_results": [{"ok": True, "contact": {"id": "c_1"}}]}, {"role": "user", "text": "xóa c_2"}, {"role": "assistant", "text": "done", "tool_calls": [{"name": "contacts.get", "arguments": {"contact_id": "c_2"}}], "tool_results": [{"ok": True, "done": False}]}]
        context, ids = structured_history(history, lambda _: "")
        self.assertEqual([x["turn"] for x in context["previous_requests"]], [1, 3])
        self.assertEqual(ids["contacts"], {"c_1"})
        self.assertEqual([x["verified"] for x in context["historical_actions"] if "tool" in x], [True, False])

    ALARM_DELETE = {"name": "alarm.delete", "kind": "write", "parameters": {"type": "object", "properties": {"alarm_id": {"type": "string", "x-ref": "alarm.alarms"}}, "required": ["alarm_id"]}}
    ALARM_LIST = {"name": "alarm.list", "kind": "read", "parameters": {"type": "object", "properties": {}}}
    ITEM = {"id": "x", "history": [], "context": {"current_time": "2026-11-09T10:00:00+07:00", "installed_apps": {"alarm": {}}}}
    DURATION_TOOL = {"name": "generic.schedule", "kind": "write", "parameters": {"type": "object", "properties": {"duration_minutes": {"type": "integer", "description": "Duration in minutes"}}}}

    def test_branch_a_corrects_wrong_duration_before_validation_and_records_call(self):
        env = ValidatingMemoryEnv()
        events = []
        llm = ResponsesLLM([response(call=("generic__schedule", {"duration_minutes": 40})), response()])
        row = execute(self.ITEM, "tạo cuộc họp có thời lượng từ 9h30 sáng đến 10h20 sáng", [self.DURATION_TOOL], env, llm, lambda _: "",
                      lambda kind, record: events.append((kind, record)), branch_a=True)
        self.assertEqual(env.validated, [{"name": "generic.schedule", "arguments": {"duration_minutes": 50}}])
        self.assertEqual(row["tool_calls"], env.get_tool_calls())
        self.assertEqual(env.calls[0]["arguments"], {"duration_minutes": 50})
        executed = [record for kind, record in events if kind == "tool_events" and record["executed"]]
        self.assertEqual(len(executed), len(env.calls))
        self.assertEqual(executed[0]["branch_a"], {"field": "duration_minutes", "proposed": 40, "corrected": 50})
        self.assertEqual(json.loads(executed[0]["proposed"]["function"]["arguments"]), {"duration_minutes": 40})
        history_call = next(message["tool_calls"][0] for message in llm.messages[1] if message.get("tool_calls"))
        self.assertEqual(json.loads(history_call["function"]["arguments"]), {"duration_minutes": 50})

    def test_branch_a_keeps_correct_duration(self):
        env = ValidatingMemoryEnv()
        events = []
        execute(self.ITEM, "tạo cuộc họp có thời lượng từ 9 giờ 30 sáng đến 10 giờ 20 sáng", [self.DURATION_TOOL], env,
                ResponsesLLM([response(call=("generic__schedule", {"duration_minutes": 50})), response()]),
                lambda _: "", lambda kind, record: events.append((kind, record)), branch_a=True)
        self.assertEqual(env.calls[0]["arguments"], {"duration_minutes": 50})
        event = next(record for kind, record in events if kind == "tool_events" and record["executed"])
        self.assertIsNone(event["branch_a"])

    def test_branch_a_leaves_ambiguous_intervals_unchanged(self):
        spec = self.DURATION_TOOL
        args = {"duration_minutes": 40}
        for transcript in ("9:30 đến 10:20 rồi 10:20 đến 11:00", "23:30 đến 00:10",
                           "thời lượng từ 9:30 đến 10:20",
                           "đặt báo thức và tạo cuộc họp có thời lượng từ 9:30 sáng đến 10:20 sáng",
                           "đặt lịch không phải từ 9:30 sáng đến 10:20 sáng",
                           "đặt lịch có thời lượng từ 9 giờ đến 10 giờ tối",
                           "đặt lịch có thời lượng từ 9 giờ đến 10 giờ"):
            with self.subTest(transcript=transcript):
                corrected, intervention = correct_duration_minutes(transcript, spec, args)
                self.assertEqual(corrected, args)
                self.assertIsNone(intervention)

    def test_branch_a_preserves_explicit_duration_and_breaks(self):
        cases = (
            ("tạo cuộc họp có thời lượng từ 9 giờ sáng đến 10 giờ sáng với thời lượng 30 phút", 30),
            ("tạo cuộc họp có thời lượng từ 9 giờ sáng đến 10 giờ sáng nghỉ giữa giờ", 30),
            ("đặt lịch từ 9 giờ sáng đến 10 giờ sáng mỗi 20p", 20),
        )
        for transcript, duration in cases:
            with self.subTest(transcript=transcript):
                env = ValidatingMemoryEnv()
                events = []
                execute(self.ITEM, transcript, [self.DURATION_TOOL], env,
                        ResponsesLLM([response(call=("generic__schedule", {"duration_minutes": duration})), response()]),
                        lambda _: "", lambda kind, record: events.append((kind, record)), branch_a=True)
                self.assertEqual(env.validated[0]["arguments"], {"duration_minutes": duration})
                self.assertEqual(env.calls[0]["arguments"], {"duration_minutes": duration})
                event = next(record for kind, record in events if kind == "tool_events" and record["executed"])
                self.assertIsNone(event["branch_a"])

    def test_branch_a_parses_spoken_and_explicit_next_day_times(self):
        args = {"duration_minutes": 40}
        spoken, _ = correct_duration_minutes("tạo cuộc họp có thời lượng từ chín giờ ba mươi sáng đến mười giờ hai mươi sáng",
                                             self.DURATION_TOOL, args)
        action_bound, _ = correct_duration_minutes("đặt lịch từ 9:30 sáng đến 10:20 sáng", self.DURATION_TOOL, args)
        overnight, _ = correct_duration_minutes("đặt lịch có thời lượng từ 9h tối đến 1h sáng hôm sau",
                                                 self.DURATION_TOOL, args)
        self.assertEqual(spoken["duration_minutes"], 50)
        self.assertEqual(action_bound["duration_minutes"], 50)
        self.assertEqual(overnight["duration_minutes"], 240)

    def test_branch_a_skips_multiple_proposals_and_later_write_actions(self):
        other_write = {"name": "generic.other", "kind": "write", "parameters": {"type": "object", "properties": {}}}
        multi_message = response(call=("generic__schedule", {"duration_minutes": 40}))["choices"][0]["message"]
        multi_message["tool_calls"].append({"id": "call_2", "type": "function", "function": {"name": "generic__other", "arguments": "{}"}})
        events = []
        env = ValidatingMemoryEnv()
        execute(self.ITEM, "đặt lịch có thời lượng từ 9:30 đến 10:20", [self.DURATION_TOOL, other_write], env,
                ResponsesLLM([{"choices": [{"message": multi_message, "finish_reason": "tool_calls"}]}, response()]),
                lambda _: "", lambda kind, record: events.append((kind, record)), branch_a=True)
        self.assertEqual(env.validated[0]["arguments"], {"duration_minutes": 40})
        self.assertIsNone(next(record for kind, record in events if kind == "tool_events" and record["executed"])["branch_a"])

        env = ValidatingMemoryEnv()
        execute(self.ITEM, "đặt hai việc, một việc có thời lượng từ 9:30 đến 10:20", [other_write, self.DURATION_TOOL], env,
                ResponsesLLM([response(call=("generic__other", {})), response(call=("generic__schedule", {"duration_minutes": 40})), response()]),
                lambda _: "", lambda *_: None, branch_a=True)
        self.assertEqual(env.validated[1]["arguments"], {"duration_minutes": 40})

    def test_branch_a_disabled_preserves_baseline_arguments(self):
        env = ValidatingMemoryEnv()
        execute(self.ITEM, "đặt thời lượng từ 9:30 đến 10:20", [self.DURATION_TOOL], env,
                ResponsesLLM([response(call=("generic__schedule", {"duration_minutes": 40})), response()]),
                lambda _: "", lambda *_: None)
        self.assertEqual(env.validated, [{"name": "generic.schedule", "arguments": {"duration_minutes": 40}}])

    def test_branch_a_needs_duration_semantics_from_schema(self):
        spec = {**self.DURATION_TOOL, "parameters": {"type": "object", "properties": {"delay_minutes": {"type": "integer", "description": "Delay in minutes"}}}}
        args = {"delay_minutes": 40}
        corrected, intervention = correct_duration_minutes("từ 9:30 đến 10:20", spec, args)
        self.assertEqual(corrected, args)
        self.assertIsNone(intervention)

        bare_minutes = {**self.DURATION_TOOL, "name": "generic.record", "description": "Record progress",
                        "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}}}}
        args = {"minutes": 20}
        corrected, intervention = correct_duration_minutes(
            "ghi tiến độ học từ 9:00 sáng đến 10:00 sáng", bare_minutes, args)
        self.assertEqual(corrected, args)
        self.assertIsNone(intervention)

        wrong_action = {**self.DURATION_TOOL, "name": "generic.remind"}
        args = {"duration_minutes": 40}
        corrected, intervention = correct_duration_minutes("tạo cuộc họp có thời lượng từ 9:30 sáng đến 10:20 sáng", wrong_action, args)
        self.assertEqual(corrected, args)
        self.assertIsNone(intervention)

        ambiguous_fields = {**self.DURATION_TOOL, "parameters": {"type": "object", "properties": {
            "duration_minutes": {"type": "integer", "description": "Duration in minutes"},
            "delay_minutes": {"type": "integer", "description": "Delay in minutes"}}}}
        args = {"duration_minutes": 40, "delay_minutes": 10}
        corrected, intervention = correct_duration_minutes("tạo cuộc họp có thời lượng từ 9:30 sáng đến 10:20 sáng", ambiguous_fields, args)
        self.assertEqual(corrected, args)
        self.assertIsNone(intervention)

        max_duration = {**self.DURATION_TOOL, "parameters": {"type": "object", "properties": {
            "max_duration_minutes": {"type": "integer", "description": "Maximum duration in minutes"}}}}
        args = {"max_duration_minutes": 120}
        corrected, intervention = correct_duration_minutes("đặt lịch từ 9:00 sáng đến 10:00 sáng", max_duration, args)
        self.assertEqual(corrected, args)
        self.assertIsNone(intervention)

    def test_history_prompt_flag_off_preserves_baseline_prompt_and_behavior(self):
        def run(**kwargs):
            env = ValidatingMemoryEnv()
            llm = ResponsesLLM([response()])
            row = execute(self.ITEM, "xem báo thức", [self.ALARM_LIST], env, llm, lambda _: "",
                          lambda *_: None, **kwargs)
            return row, env.validated, env.calls, llm.messages

        baseline = run()
        disabled = run(history_prompt=False)
        self.assertEqual(baseline, disabled)
        self.assertEqual(baseline[3][0][0]["content"], prompt_for("E1P"))
        self.assertEqual(prompt_for("E1P", False), prompt_for("E1P"))

    def test_history_prompt_flag_on_only_appends_guidance_and_hash_tracks_config(self):
        env = ValidatingMemoryEnv()
        llm = ResponsesLLM([response()])
        execute(self.ITEM, "xem báo thức", [self.ALARM_LIST], env, llm, lambda _: "",
                lambda *_: None, history_prompt=True)
        sent_prompt = llm.messages[0][0]["content"]
        baseline_prompt = prompt_for("E1P")
        self.assertEqual(sent_prompt, baseline_prompt + HISTORY_TIME_GUIDANCE)
        self.assertEqual(prompt_metadata("E1P", False), {
            "history_prompt": False,
            "prompt_sha256": hashlib.sha256(baseline_prompt.encode()).hexdigest(),
        })
        self.assertEqual(prompt_metadata("E1P", True), {
            "history_prompt": True,
            "prompt_sha256": hashlib.sha256(sent_prompt.encode()).hexdigest(),
        })

    def test_branch_b_trace_records_schemas_proposal_execution_and_inactive_stop(self):
        env = ValidatingMemoryEnv()
        events = []
        llm = ResponsesLLM([response(call=("alarm__list", {})), response()])
        execute(self.ITEM, "xem báo thức", [self.ALARM_LIST], env, llm, lambda _: "",
                lambda kind, record: events.append((kind, record)))

        context = next(record for kind, record in events if kind == "agent_context")
        self.assertEqual(set(context), {"sample_id", "orchestration", "tool_schemas"})
        self.assertEqual(context["tool_schemas"][0]["function"]["name"], "alarm__list")
        turns = [record for kind, record in events if kind == "llm_turns"]
        self.assertTrue(turns[0]["output"]["tool_calls"])
        call = next(record for kind, record in events if kind == "tool_events")
        self.assertTrue(call["proposed"])
        self.assertTrue(call["executed"])
        self.assertEqual(env.validated, [{"name": "alarm.list", "arguments": {}}])
        stop = next(record for kind, record in events if kind == "continuation_checks")
        self.assertEqual(stop["proposal"], "stop")
        self.assertEqual(stop["baseline_status"], "completed_read")
        self.assertFalse(stop["pilot_active"])
        self.assertFalse(stop["considered"])
        self.assertFalse(stop["intervened"])
        self.assertEqual(stop["reason"], "pilot_inactive_no_reliable_trigger")
        self.assertEqual(len(llm.messages), 2)

    def test_branch_b_passive_trace_does_not_change_agent_behavior(self):
        class CapturingLLM(ResponsesLLM):
            def __init__(self, outputs):
                super().__init__(outputs)
                self.tools = []

            def complete(self, messages, tools, timeout=None):
                self.tools.append(json.loads(json.dumps(tools)))
                return super().complete(messages, tools, timeout)

        class CapturingEnv(ValidatingMemoryEnv):
            def __init__(self):
                super().__init__()
                self.results = []

            def call(self, name, args):
                result = super().call(name, args)
                self.results.append(result)
                return result

        def run(logger):
            env = CapturingEnv()
            llm = CapturingLLM([response(call=("alarm__list", {})), response()])
            result = execute(self.ITEM, "xem báo thức", [self.ALARM_LIST], env, llm, lambda _: "", logger)
            return result, llm.messages, llm.tools, env.calls, env.results, env.validated

        baseline_terms = []
        baseline = run(lambda kind, record: baseline_terms.append(record) if kind == "terminations" else None)
        events = []
        traced = run(lambda kind, record: events.append((kind, record)))
        self.assertEqual(traced, baseline)
        self.assertEqual([row["status"] for row in baseline_terms], [row["status"] for kind, row in events if kind == "terminations"])
        self.assertEqual([kind for kind, _ in events].count("agent_context"), 1)
        self.assertEqual([kind for kind, _ in events].count("continuation_checks"), 1)

    def test_branch_b_passive_trace_does_not_add_calls_for_terminal_cases(self):
        class EmptyReadEnv(ValidatingMemoryEnv):
            def call(self, name, args):
                super().call(name, args)
                return {"ok": True, "alarms": []}

        ask_missing = {"name": "sys.ask_missing_info", "kind": "meta", "parameters": {"type": "object", "properties": {}}}
        write = {"name": "generic.write", "kind": "write", "parameters": {"type": "object", "properties": {}}}
        cases = (
            ("no_action", [], ValidatingMemoryEnv(), [response()], "no_action", 0),
            ("read_only", [self.ALARM_LIST], ValidatingMemoryEnv(), [response(call=("alarm__list", {})), response()], "completed_read", 1),
            ("empty_read", [self.ALARM_LIST], EmptyReadEnv(), [response(call=("alarm__list", {})), response()], "completed_read", 1),
            ("missing_information", [ask_missing], ValidatingMemoryEnv(), [response(call=("sys__ask_missing_info", {})), response()], "missing_information", 1),
            ("completed_write", [write], ValidatingMemoryEnv(), [response(call=("generic__write", {})), response()], "completed_write", 1),
            ("unsupported", [], ValidatingMemoryEnv(), [response(content="UNSUPPORTED_REQUEST")], "unsupported", 0),
        )
        for name, specs, env, outputs, status, call_count in cases:
            with self.subTest(name=name):
                events = []
                llm = ResponsesLLM(outputs)
                execute(self.ITEM, "yêu cầu", specs, env, llm, lambda _: "",
                        lambda kind, record: events.append((kind, record)))
                stop = next(record for kind, record in events if kind == "continuation_checks")
                self.assertEqual(stop["baseline_status"], status)
                self.assertFalse(stop["intervened"])
                self.assertEqual(stop["reason"], "pilot_inactive_no_reliable_trigger")
                self.assertEqual(len(llm.messages), len(outputs))
                self.assertEqual(len(env.validated), call_count)
                self.assertEqual(len(env.calls), call_count)

    def test_call_error_is_recorded_after_toolenv_invocation(self):
        class RaisingEnv(ValidatingMemoryEnv):
            def call(self, name, args):
                super().call(name, args)
                raise RuntimeError("tool execution failed")
        env = RaisingEnv()
        events = []
        with self.assertRaisesRegex(RuntimeError, "tool execution failed"):
            execute(self.ITEM, "xem báo thức", [self.ALARM_LIST], env,
                    ResponsesLLM([response(call=("alarm__list", {}))]), lambda _: "",
                    lambda kind, record: events.append((kind, record)))
        executed = [record for kind, record in events if kind == "tool_events" and record["executed"]]
        self.assertEqual(len(executed), len(env.calls))
        self.assertEqual(executed[0]["outcome"], "call_error")

    def test_fabricated_reference_id_is_not_executed(self):
        env = MemoryEnv(); events = []
        model = ResponsesLLM([response(call=("alarm__delete", {"alarm_id": "alm_01"})), response()])
        row = execute(self.ITEM, "xóa báo thức", [self.ALARM_DELETE], env, model, lambda _: "", lambda kind, x: events.append((kind, x)))
        self.assertEqual(row["tool_calls"], [])
        self.assertIn("must come from an observed alarm.alarms ID", model.messages[1][-1]["content"])
        self.assertEqual([x["status"] for kind, x in events if kind == "terminations"], ["no_action"])

    def test_reference_id_from_a_read_is_executed(self):
        class AlarmEnv(MemoryEnv):
            def call(self, name, args):
                super().call(name, args)
                return {"ok": True, "alarms": [{"id": "alm_01"}]} if name == "alarm.list" else {"ok": True, "done": True}
        env = AlarmEnv(); events = []
        model = ResponsesLLM([response(call=("alarm__list", {})), response(call=("alarm__delete", {"alarm_id": "alm_01"})), response()])
        execute(self.ITEM, "xóa báo thức", [self.ALARM_LIST, self.ALARM_DELETE], env, model, lambda _: "", lambda kind, x: events.append((kind, x)))
        self.assertEqual([c["name"] for c in env.calls], ["alarm.list", "alarm.delete"])
        self.assertEqual([x["status"] for kind, x in events if kind == "terminations"], ["completed_write"])

    def test_identical_call_runs_once(self):
        env = MemoryEnv(); events = []
        model = ResponsesLLM([response(call=("alarm__list", {})), response(call=("alarm__list", {})), response()])
        execute(self.ITEM, "xem báo thức", [self.ALARM_LIST], env, model, lambda _: "", lambda kind, x: events.append((kind, x)), dedup_calls=True)
        self.assertEqual(len(env.calls), 1)
        self.assertIn("previous_result", model.messages[2][-1]["content"])

    def test_retry_cap_blocks_a_search_that_keeps_coming_back_empty(self):
        class EmptyEnv(MemoryEnv):
            def call(self, name, args):
                super().call(name, args)
                return {"ok": True, "contacts": []}
        search = {"name": "contacts.search", "kind": "read", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
        item = {"id": "x", "history": [], "context": {"current_time": "2026-11-09T10:00:00+07:00", "installed_apps": {"contacts": {}}}}
        model = ResponsesLLM([response(call=("contacts__search", {"query": q})) for q in ("anh Dũng", "Dũng", "D")] + [response()])
        env = EmptyEnv()
        execute(item, "gọi anh Dũng", [search], env, model, lambda _: "", lambda *_: None, retry_cap=2)
        self.assertEqual([c["arguments"]["query"] for c in env.calls], ["anh Dũng", "Dũng"])
        self.assertIn("đã trả về rỗng 2 lần", model.messages[3][-1]["content"])

    def test_e1p_request_carries_weekdays_and_app_names(self):
        item = {"id": "x", "context": {"current_time": "2026-11-09T10:00:00+07:00", "installed_apps": {"ewallet": {}}}}
        specs = [{"name": "ewallet.get_balance", "_app": {"id": "ewallet", "name": "Ví điện tử", "description": "ví"}}]
        e1 = json.loads(user_message(item, "bên ví còn bao nhiêu", "E1", specs)["content"])["context"]
        e1p = json.loads(user_message(item, "bên ví còn bao nhiêu", "E1P", specs)["content"])["context"]
        self.assertNotIn("date_reference", e1)
        self.assertNotIn("apps", e1)
        self.assertIn("date_reference", e1p)
        self.assertEqual(e1p["apps"], {"ewallet": "Ví điện tử: ví"})
        self.assertNotEqual(prompt_for("E1"), prompt_for("E1P"))

    def test_unspoken_profile_city_is_not_passed_to_weather(self):
        weather = {"name": "weather.get_current", "kind": "read", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}
        item = {"id": "x", "history": [], "context": {"current_time": "2026-11-09T10:00:00+07:00", "installed_apps": {"weather": {}}, "user_profile": {"city": "Hà Nội"}}}
        for transcript, expected in [("thời tiết thế nào", {}), ("thời tiết hà nội thế nào", {"location": "Hà Nội"})]:
            env = MemoryEnv()
            execute(item, transcript, [weather], env, ResponsesLLM([response(call=("weather__get_current", {"location": "Hà Nội"})), response()]), lambda _: "", lambda *_: None)
            self.assertEqual(env.calls[0]["arguments"], expected)

    def test_malformed_call_is_never_executed(self):
        malformed = {"id": "bad_1", "type": "other", "function": {"name": "alarm__list", "arguments": "{}"}}
        model = ResponsesLLM([{"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [malformed]}, "finish_reason": "tool_calls"}]}, response()])
        env = MemoryEnv()
        execute(self.ITEM, "x", [self.ALARM_LIST], env, model, lambda _: "", lambda *_: None)
        self.assertEqual(env.calls, [])

    def test_unknown_orchestration_is_rejected(self):
        with self.assertRaises(ValueError):
            execute(self.ITEM, "x", [], MemoryEnv(), ResponsesLLM([]), lambda _: "", lambda *_: None, orchestration="E3")

    @needs_data
    def test_loader_and_path_guard(self):
        sample = next(items(ROOT, "train"))
        self.assertTrue(audio_path(ROOT, "train", sample["audio"]).is_file())
        with self.assertRaises(ValueError):
            audio_path(ROOT, "train", "../train_environment/train_0001/state.json")

    @needs_data
    def test_toolenv_order_and_hash(self):
        sample = next(items(ROOT, "train"))
        for mode in ("E1", "E1D", "E1P"):
            with self.subTest(mode=mode):
                env = new_env(ROOT, "train", sample["id"])
                events = []
                llm = ScriptedLLM([("weather__get_forecast", {"date": "2026-11-29"})])
                row = execute(sample, "Nếu mai mưa thì dời chạy bộ", installed_tools(sample, catalog(ROOT, "train")), env, llm, lambda _: "", lambda kind, obj: events.append((kind, obj)), orchestration=mode)
                self.assertEqual(row["tool_calls"], env.get_tool_calls())
                self.assertEqual(row["state_hash"], env.get_state_hash())
                self.assertEqual(len(row["tool_calls"]), 1)
                self.assertEqual(row["tool_calls"][0]["name"], "weather.get_forecast")
                self.assertTrue(any(kind == "tool_events" and obj["executed"] for kind, obj in events))

    @needs_data
    def test_rejected_proposal_not_recorded(self):
        sample = next(items(ROOT, "train"))
        env = new_env(ROOT, "train", sample["id"])
        row = execute(sample, "x", installed_tools(sample, catalog(ROOT, "train")), env, ScriptedLLM([("calendar.update_event", {})]), lambda _: "", lambda *_: None, orchestration="E1")
        self.assertEqual(row["tool_calls"], [])

    @needs_data
    def test_unobserved_reference_id_is_not_executed(self):
        sample = next(items(ROOT, "train"))
        env = new_env(ROOT, "train", sample["id"])
        events = []
        row = execute(sample, "dời lịch", installed_tools(sample, catalog(ROOT, "train")), env, ScriptedLLM([("calendar__update_event", {"event_id": "evt_12345", "start": "2026-11-29T09:00:00+07:00"})]), lambda _: "", lambda kind, record: events.append((kind, record)), orchestration="E1")
        self.assertEqual(row["tool_calls"], [])
        self.assertTrue(any(kind == "tool_events" and not record["executed"] for kind, record in events))

    @needs_data
    def test_submission_replays_exact_hash(self):
        sample = next(items(ROOT, "train"))
        env = new_env(ROOT, "train", sample["id"])
        env.call("weather.get_forecast", {"date": "2026-11-29"})
        row = {"id": sample["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "submission.jsonl"
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(validate_file(ROOT, "train", path, allow_partial=True)["replay_hash_matches"], 1)
            row["state_hash"] = "0" * 64
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                validate_file(ROOT, "train", path, allow_partial=True)

    def test_asr_error_counts(self):
        self.assertEqual(error_counts("Nhắn cho Dũng", "nhắn Dũng"), {"word_errors": 1, "reference_words": 3, "character_errors": 3, "reference_characters": 11})
        call = {"name": "weather.get_forecast", "arguments": {"date": "2026-11-29"}}
        self.assertEqual(exact_tool_f1([call], [call, call]), 2 / 3)

    def test_stored_parameter_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            header = json.dumps({"x": {"shape": [2, 3], "dtype": "F16", "data_offsets": [0, 12]}}).encode()
            path.write_bytes(len(header).to_bytes(8, "little") + header + bytes(12))
            self.assertEqual(stored_parameters(Path(temp)), (6, path.stat().st_size))

    def test_llm_requires_loopback(self):
        with self.assertRaises(ValueError):
            LocalChat("https://api.example.com/v1/chat/completions", "model")
        LocalChat("http://127.0.0.1:8000/v1/chat/completions", "local-model")


if __name__ == "__main__":
    unittest.main()

