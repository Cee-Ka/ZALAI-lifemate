"""Step-level ensemble of several LoRA agents on ONE ToolEnv (the kit allows exactly one ToolEnv per sample and counts every call).

At every turn each member sees the same trajectory (assistant calls + tool results so far) under its own orchestration (system
prompt and request message: E1, E1D or E1P), all members are asked in parallel, and the proposals are voted: a proposal is the
ordered list of (tool name, canonical arguments), or STOP when the member emits no call. When LIFEMATE_ENSEMBLE_VOTE_MODE=schema,
top-level string arguments explicitly marked x-match=fuzzy in the tool schema are grouped by key presence while all critical
arguments, key presence/absence, unknown schemas, malformed proposals, missing required args, and sys.ask_missing_info stay exact.
The proposal with most votes wins; ties go to the earliest member in the list. The agent loop (lifemate.agent.execute) then
executes only the winning proposal, so one trajectory is run, exactly as with a single model.

EnsembleChat has the LocalChat interface (complete(messages, tools, timeout)); bind() must be called once per sample with the
item, transcript and installed specs so each member's head messages can be rebuilt.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, wait

from .agent import prompt_for, user_message
from .llm import LocalChat

VOTE_MODES = ("exact", "schema")


def vote_mode_from_env() -> str:
    mode = os.environ.get("LIFEMATE_ENSEMBLE_VOTE_MODE", "").strip() or "exact"
    if mode not in VOTE_MODES:
        raise ValueError(f"unsupported LIFEMATE_ENSEMBLE_VOTE_MODE: {mode!r}; expected one of {VOTE_MODES}")
    return mode


def adaptive4_from_env() -> bool:
    raw = os.environ.get("LIFEMATE_ENSEMBLE_ADAPTIVE4", "").strip()
    if not raw or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(f"unsupported LIFEMATE_ENSEMBLE_ADAPTIVE4: {raw!r}; expected '0' or '1'")


def require_vote_mode_dependencies(mode: str) -> None:
    """Fail fast before model loading when schema vote mode is requested without jsonschema."""
    if mode != "schema":
        return
    try:
        import jsonschema  # noqa: F401
        import referencing.exceptions  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "LIFEMATE_ENSEMBLE_VOTE_MODE='schema' requires jsonschema==4.26.0; "
            "install runtime dependencies (e.g. `uv pip install --python .venv/bin/python jsonschema==4.26.0`)."
        ) from exc


def _proposal_key(response: dict) -> str:
    message = response["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return "STOP"
    out = []
    for call in calls:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = fn.get("arguments")
        out.append([fn.get("name"), args])
    return json.dumps(out, ensure_ascii=False, sort_keys=True)


def _schema_map(tools: list[dict] | None) -> dict[str, dict]:
    schemas: dict[str, dict] = {}
    for entry in tools or []:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function") if entry.get("type") == "function" else entry
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name and isinstance(params, dict):
            schemas[name] = params
    return schemas


def _lookup_schema(name: str, schemas: dict[str, dict]) -> dict | None:
    if name in schemas:
        return schemas[name]
    if "." in name:
        return schemas.get(name.replace(".", "__"))
    if "__" in name:
        return schemas.get(name.replace("__", "."))
    return None


def _is_empty_value(value: object) -> bool:
    return value is None or (isinstance(value, (str, list, dict)) and len(value) == 0)


def _exact_fallback(response: dict) -> tuple[str | None, str | None]:
    try:
        return _proposal_key(response), None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        return None, f"MalformedResponse: {type(exc).__name__}: {exc}"


def _is_maskable_fuzzy_prop(prop_schema: object) -> bool:
    if not isinstance(prop_schema, dict):
        return False
    if prop_schema.get("x-match") != "fuzzy" or prop_schema.get("type") != "string":
        return False
    if any(k in prop_schema for k in ("enum", "const", "allOf", "anyOf", "oneOf", "$ref", "x-ref")):
        return False
    return True


def _check_refs_resolvable(node: object, resolver: object, *, is_root: bool = True) -> None:
    if isinstance(node, dict):
        if not is_root and "$id" in node:
            return
        ref = node.get("$ref")
        if isinstance(ref, str):
            resolver.lookup(ref)
        for v in node.values():
            _check_refs_resolvable(v, resolver, is_root=False)
    elif isinstance(node, list):
        for item in node:
            _check_refs_resolvable(item, resolver, is_root=False)


def _validate_schema_args(params: dict, args: dict) -> bool:
    from jsonschema import Draft202012Validator, exceptions, validators
    from referencing import Registry
    import referencing.exceptions

    if not isinstance(params, dict) or not isinstance(params.get("properties"), dict):
        return False
    props = params["properties"]
    # Conservatively retain exact keys whenever unknown extra fields appear, even if additionalProperties is allowed.
    if any(k not in props for k in args):
        return False

    required = params.get("required") or []
    if not isinstance(required, list) or any(_is_empty_value(args.get(req)) for req in required):
        return False

    if "x-one-of" in params:
        one_of_groups = params.get("x-one-of")
        if not isinstance(one_of_groups, list):
            return False
        if one_of_groups and not any(
            isinstance(group, list) and all(not _is_empty_value(args.get(k)) for k in group)
            for group in one_of_groups
        ):
            return False

    if "$schema" in params:
        schema_uri = params.get("$schema")
        if not isinstance(schema_uri, str):
            return False
        validator_cls = validators.validator_for(params, default=None)
        if validator_cls is None:
            return False
    else:
        validator_cls = Draft202012Validator

    try:
        validator_cls.check_schema(params)
        validator = validator_cls(params, registry=Registry())
        _check_refs_resolvable(params, validator._resolver)
        validator.validate(args)
    except (exceptions.ValidationError, exceptions.SchemaError, referencing.exceptions.Unresolvable, TypeError, ValueError):
        return False
    return True


def _schema_proposal_key(response: dict, schemas: dict[str, dict]) -> tuple[str | None, str | None]:
    require_vote_mode_dependencies("schema")
    if not isinstance(response, dict):
        return None, "MalformedResponse: response is not a dict"
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, "MalformedResponse: missing choices[0]"
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None, "MalformedResponse: missing message dict"
    raw_calls = message.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        return None, "MalformedResponse: tool_calls is not a list"
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        return None, "MalformedResponse: content is not a string"
    calls = raw_calls or []
    if not calls:
        return "STOP", None

    out = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            return None, "MalformedCall: call or function is not a dict"
        if "type" in call and call["type"] != "function":
            return None, f"MalformedCall: unsupported call type {call['type']!r}"
        if "id" in call and (not isinstance(call["id"], str) or not call["id"]):
            return None, "MalformedCall: invalid call id"
        fn = call["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            return _exact_fallback(response)
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except (TypeError, ValueError):
                return _exact_fallback(response)
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return _exact_fallback(response)
        if not isinstance(args, dict):
            return _exact_fallback(response)

        if name in {"sys.ask_missing_info", "sys__ask_missing_info"}:
            out.append([name, args])
            continue

        params = _lookup_schema(name, schemas)
        if not isinstance(params, dict) or not isinstance(params.get("properties"), dict):
            out.append([name, args])
            continue

        if not _validate_schema_args(params, args):
            return _exact_fallback(response)

        props = params["properties"]
        non_fuzzy = {}
        masked_keys = []
        for k, v in args.items():
            if _is_maskable_fuzzy_prop(props.get(k)) and isinstance(v, str) and v != "":
                masked_keys.append(k)
            else:
                non_fuzzy[k] = v
        if masked_keys:
            masked_keys.sort()
            out.append([name, non_fuzzy, masked_keys])
        else:
            out.append([name, non_fuzzy])
    return json.dumps(out, ensure_ascii=False, sort_keys=True), None


def _score_member_response(
    response: dict | None,
    name: str,
    mode: str,
    schemas: dict[str, dict],
) -> tuple[str | None, str | None, str | None]:
    if response is None:
        return None, None, None
    if mode == "exact":
        key, err = _exact_fallback(response)
        return key, key, (f"{name}: {err}" if err else None)
    key, err = _schema_proposal_key(response, schemas)
    ex_key, _ = _exact_fallback(response)
    return key, ex_key, (f"{name}: {err}" if err else None)


class EnsembleChat:
    def __init__(self, url: str, members: list[tuple[str, str]], timeout: float = 25,
                 vote_mode: str | None = None, adaptive4: bool | None = None) -> None:
        """members: [(served model name, orchestration), ...]; the first is the tie-breaker."""
        if not members:
            raise ValueError("empty ensemble")
        if vote_mode is not None and vote_mode not in VOTE_MODES:
            raise ValueError(f"unsupported vote_mode: {vote_mode!r}; expected one of {VOTE_MODES}")
        self._explicit_vote_mode = vote_mode
        self._explicit_adaptive4 = adaptive4
        mode = self.vote_mode   # validate LIFEMATE_ENSEMBLE_VOTE_MODE on startup when vote_mode is None
        require_vote_mode_dependencies(mode)
        if self.adaptive4 and len(members) != 4:
            raise ValueError(f"LIFEMATE_ENSEMBLE_ADAPTIVE4=1 requires exactly 4 members; got {len(members)}")
        self.members = [(LocalChat(url, name, timeout), name, orch) for name, orch in members]
        self.pool = ThreadPoolExecutor(max_workers=len(members))
        self.heads: dict[str, tuple[dict, dict]] = {}
        self.last_votes: list[dict] = []

    @property
    def vote_mode(self) -> str:
        return self._explicit_vote_mode or vote_mode_from_env()

    @property
    def adaptive4(self) -> bool:
        return self._explicit_adaptive4 if self._explicit_adaptive4 is not None else adaptive4_from_env()

    def bind(self, item: dict, transcript: str, specs: list[dict]) -> None:
        self.heads = {orch: ({"role": "system", "content": prompt_for(orch)}, user_message(item, transcript, orch, specs))
                      for _, _, orch in self.members}

    def _view(self, messages: list[dict], orch: str) -> list[dict]:
        """The agent's messages with the system prompt and the request message of this member's orchestration."""
        system, user = self.heads[orch]
        out = list(messages)
        out[0] = system
        idx = next(i for i, m in enumerate(out) if m.get("role") == "user")
        out[idx] = user
        return out

    def _complete_adaptive4(self, messages: list[dict], tools: list[dict], timeout: float | None, mode: str) -> dict:
        if len(self.members) != 4:
            raise ValueError(f"LIFEMATE_ENSEMBLE_ADAPTIVE4=1 requires exactly 4 members; got {len(self.members)}")
        if timeout is not None and timeout <= 0:
            raise TimeoutError(f"ensemble adaptive4 timeout exhausted before querying members ({timeout}s)")

        start_t = time.monotonic()
        deadline = (start_t + timeout) if timeout is not None else None
        schemas = _schema_map(tools) if mode != "exact" else {}

        responses: list[dict | None] = [None, None, None, None]
        keys: list[str | None] = [None, None, None, None]
        exact_keys: list[str | None] = [None, None, None, None]
        errors: list[str] = []
        queried_indices: list[int] = []
        timed_out_flags: list[bool] = []
        non_timeout_error_flags: list[bool] = []

        def query_pair(indices: tuple[int, int]) -> None:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for idx in indices:
                        _, name, _ = self.members[idx]
                        errors.append(f"{name}: TimeoutError: whole-call timeout budget exhausted before query")
                        timed_out_flags.append(True)
                    return
                call_timeout: float | None = remaining
            else:
                call_timeout = None

            futures: dict[int, Future] = {}
            for idx in indices:
                chat, _, orch = self.members[idx]
                queried_indices.append(idx)
                futures[idx] = self.pool.submit(chat.complete, self._view(messages, orch), tools, call_timeout)

            if deadline is not None:
                wait_budget = max(0.0, deadline - time.monotonic())
                done, not_done = wait(futures.values(), timeout=wait_budget)
            else:
                done, not_done = set(futures.values()), set()

            for f in not_done:
                f.cancel()

            for idx in indices:
                _, name, _ = self.members[idx]
                f = futures[idx]
                if f in not_done:
                    errors.append(f"{name}: TimeoutError: exceeded whole-call timeout ({timeout}s)")
                    timed_out_flags.append(True)
                    continue
                try:
                    resp = f.result() if deadline is None else f.result(timeout=0)
                    responses[idx] = resp
                except TimeoutError as exc:
                    errors.append(f"{name}: {type(exc).__name__}: {exc}")
                    timed_out_flags.append(True)
                    continue
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}: {exc}")
                    non_timeout_error_flags.append(True)
                    continue

                key, ex_key, key_err = _score_member_response(responses[idx], name, mode, schemas)
                keys[idx] = key
                exact_keys[idx] = ex_key
                if key_err:
                    errors.append(key_err)
                    non_timeout_error_flags.append(True)

        query_pair((0, 1))
        early_exit = keys[0] is not None and keys[1] is not None and keys[0] == keys[1]
        if not early_exit:
            query_pair((2, 3))

        counts = Counter(k for k in keys if k is not None)
        if not counts:
            if timed_out_flags and not non_timeout_error_flags:
                raise TimeoutError("every ensemble member failed: " + "; ".join(errors))
            if deadline is not None and time.monotonic() >= deadline and timed_out_flags:
                raise TimeoutError("every ensemble member failed: " + "; ".join(errors))
            raise RuntimeError("every ensemble member failed: " + "; ".join(errors))

        best = max(counts.values())
        winner = next(k for k in keys if k is not None and counts[k] == best)
        winner_idx = keys.index(winner)
        chosen = responses[winner_idx]
        elapsed = time.monotonic() - start_t
        vote_record = {
            "vote_mode": mode,
            "adaptive4": True,
            "members": [name for _, name, _ in self.members],
            "queried_members": [self.members[i][1] for i in queried_indices],
            "queried_indices": queried_indices,
            "early_exit": early_exit,
            "keys": keys,
            "winner": winner_idx,
            "winner_member": self.members[winner_idx][1],
            "agreement": f"{best}/{len(self.members)}",
            "errors": errors,
            "elapsed_seconds": round(elapsed, 6),
        }
        if mode != "exact":
            vote_record["exact_keys"] = exact_keys
        self.last_votes.append(vote_record)
        return chosen

    def complete(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> dict:
        mode = self.vote_mode
        require_vote_mode_dependencies(mode)
        if self.adaptive4:
            return self._complete_adaptive4(messages, tools, timeout, mode)
        futures = [self.pool.submit(chat.complete, self._view(messages, orch), tools, timeout) for chat, _, orch in self.members]
        responses, errors = [], []
        for f, (_, name, _) in zip(futures, self.members):
            try:
                responses.append(f.result())
            except Exception as exc:   # a failed member just loses its vote
                responses.append(None)
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        if mode == "exact":
            keys = [(_proposal_key(r) if r is not None else None) for r in responses]
            exact_keys = keys
        else:
            schemas = _schema_map(tools)
            keys = []
            exact_keys = []
            for r, (_, name, _) in zip(responses, self.members):
                if r is None:
                    keys.append(None)
                    exact_keys.append(None)
                    continue
                key, err = _schema_proposal_key(r, schemas)
                keys.append(key)
                ex_key, _ = _exact_fallback(r)
                exact_keys.append(ex_key)
                if err:
                    errors.append(f"{name}: {err}")
        counts = Counter(k for k in keys if k is not None)
        if not counts:
            raise RuntimeError("every ensemble member failed: " + "; ".join(errors))
        best = max(counts.values())
        winner = next(k for k in keys if k is not None and counts[k] == best)
        winner_idx = keys.index(winner)
        chosen = responses[winner_idx]
        vote_record = {
            "vote_mode": mode,
            "members": [name for _, name, _ in self.members],
            "keys": keys,
            "winner": winner_idx,
            "winner_member": self.members[winner_idx][1],
            "agreement": f"{best}/{len(self.members)}",
            "errors": errors,
        }
        if mode != "exact":
            vote_record["exact_keys"] = exact_keys
        self.last_votes.append(vote_record)
        return chosen
