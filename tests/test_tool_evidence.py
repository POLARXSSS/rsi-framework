import hashlib
import json
import unittest
from io import BytesIO

from rsi_framework._docker_worker import _write_json
from rsi_framework.docker_runtime import _TOOL_FRAME_LIMIT
from rsi_framework.tool_evidence import compare_tool_events, validate_tool_event
from rsi_framework.tools import ToolRegistry, _install_tools, call_tool


def _descriptor(value, *, preview=True):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    descriptor = {"sha256": hashlib.sha256(encoded).hexdigest(), "size_bytes": len(encoded)}
    if preview:
        descriptor["value"] = value
    return descriptor


def _call(index=1, tool="normalize", *, arguments=None, result=None, error=None, duration_ms=2, preview=True):
    common = {"type": "tool_event", "id": index, "tool": tool, "revision": "a" * 64}
    start = {**common, "phase": "start", "arguments": _descriptor(arguments)}
    if error is None:
        terminal = {"phase": "succeeded", "result": _descriptor(result, preview=preview)}
    else:
        terminal = {"phase": "failed", "error": {"type": error[0], "message": _descriptor(error[1])}}
    return start, {**common, "duration_ms": duration_ms, **terminal}


def _record_tool_result(value):
    declaration = {
        "name": "normalize",
        "parameters": {"properties": {}, "required": [], "additionalProperties": False},
        "source": f"def run(arguments):\n    return {value!r}\n",
    }
    wire = BytesIO()
    with _install_tools([declaration], record_tool_events=lambda frame: _write_json(wire, frame)):
        call_tool("normalize", {})
    return wire.getvalue().splitlines(keepends=True)


class ToolEvidenceTests(unittest.TestCase):
    def test_equal_transcript_ignores_duration_and_preserves_nested_order(self):
        outer = _call()
        inner = _call(2, "read_local")
        original = (outer[0], inner[0], inner[1], outer[1])
        fresh = tuple({**item, "duration_ms": 15} if item["phase"] == "succeeded" else item for item in original)
        for item in original:
            validate_tool_event(item)
        self.assertIsNone(compare_tool_events(original, fresh))

    def test_first_changed_arguments_and_result_use_json_digests(self):
        cases = [
            (_call(arguments={"quantity": 1}), _call(arguments={"quantity": True}), 1, "arguments"),
            (_call(result="界" * 2000, preview=False), _call(result="界" * 1999 + "文", preview=False), 2, "result"),
            (_call(error=("RuntimeError", "first")), _call(error=("RuntimeError", "second")), 2, "error"),
        ]
        for original, fresh, index, kind in cases:
            with self.subTest(kind=kind):
                difference = compare_tool_events(original, fresh)
                self.assertEqual(difference.event_index, index)
                self.assertEqual(difference.kind, kind)

    def test_worker_keeps_a_6406_byte_editor_result_and_can_replay_its_old_fingerprint(self):
        value = {"content": "line\n" * 1065 + "xy"}
        wire = _record_tool_result(value)
        self.assertTrue(all(len(frame) <= _TOOL_FRAME_LIMIT for frame in wire))
        start, terminal = map(json.loads, wire)
        validate_tool_event(start)
        validate_tool_event(terminal)
        self.assertEqual(terminal["result"]["size_bytes"], 6406)
        self.assertEqual(terminal["result"]["value"], value)
        old_terminal = {**terminal, "result": _descriptor(value, preview=False)}
        validate_tool_event(old_terminal)
        self.assertIsNone(compare_tool_events((start, old_terminal), (start, terminal)))

    def test_worker_bounds_large_results_and_keeps_readable_utf8_fragments(self):
        head = "BEGIN\n" + "界" * 3000
        tail = "文" * 3000 + "\nEND"
        value = {"stdout": head + "middle" + tail}
        wire = _record_tool_result(value)
        self.assertTrue(all(len(frame) <= _TOOL_FRAME_LIMIT for frame in wire))
        start, terminal = map(json.loads, wire)
        validate_tool_event(terminal)
        old_terminal = {**terminal, "result": _descriptor(value, preview=False)}
        validate_tool_event(old_terminal)
        descriptor = terminal["result"]
        self.assertIs(descriptor["truncated"], True)
        self.assertNotIn("value", descriptor)
        self.assertTrue(descriptor["preview"]["head"].startswith('{"stdout":"BEGIN\\n界'))
        self.assertTrue(descriptor["preview"]["tail"].endswith('文\\nEND"}'))
        self.assertEqual(descriptor["sha256"], old_terminal["result"]["sha256"])
        self.assertEqual(descriptor["size_bytes"], old_terminal["result"]["size_bytes"])
        self.assertIsNone(compare_tool_events((start, old_terminal), (start, terminal)))

        changed_result = json.loads(_record_tool_result({"stdout": head + "change" + tail})[1])["result"]
        self.assertEqual(changed_result["preview"], descriptor["preview"])
        changed = (start, {**terminal, "result": changed_result})
        self.assertEqual(compare_tool_events((start, terminal), changed).kind, "result")

    def test_worker_accounts_for_the_spaces_added_to_dense_json(self):
        value = [0] * 5500
        wire = _record_tool_result(value)
        terminal = json.loads(wire[1])
        validate_tool_event(terminal)
        self.assertLessEqual(len(wire[1]), _TOOL_FRAME_LIMIT)
        self.assertEqual(terminal["result"]["size_bytes"], 11001)
        self.assertIs(terminal["result"]["truncated"], True)

    def test_extra_missing_and_incomplete_calls_are_not_a_match(self):
        baseline = _call()
        enlarged = baseline + _call(2, "inspect")
        self.assertEqual(compare_tool_events(baseline, enlarged).kind, "extra")
        self.assertEqual(compare_tool_events(enlarged, baseline).kind, "missing")
        self.assertEqual(compare_tool_events(baseline[:1], baseline[:1]).kind, "incomplete")
        cap = {"type": "tool_event", "phase": "limit"}
        self.assertEqual(compare_tool_events(baseline + (cap,), baseline + (cap,)).kind, "incomplete")

    def test_validator_rejects_malformed_tool_event(self):
        start, terminal = _call()
        for event in (
            {**start, "id": True},
            {**start, "revision": "unversioned"},
            {**start, "arguments": {"sha256": "f" * 64, "size_bytes": -1}},
            {**terminal, "duration_ms": False},
            {**terminal, "phase": "something_else"},
        ):
            with self.subTest(event=event), self.assertRaises(ValueError):
                validate_tool_event(event)

    def test_validator_rejects_malformed_truncated_payloads(self):
        _, terminal = _call()
        fingerprint = _descriptor("x" * 2400, preview=False)
        preview = {"head": '"x', "tail": 'x"'}
        for descriptor in (
            {**fingerprint, "preview": preview},
            {**fingerprint, "truncated": True},
            {**fingerprint, "truncated": 1, "preview": preview},
            {**fingerprint, "truncated": True, "preview": {"head": "x"}},
            {**fingerprint, "truncated": True, "preview": {**preview, "head": "界" * 342}},
            {**fingerprint, "truncated": True, "preview": {**preview, "tail": "\ud800"}},
            {**fingerprint, "truncated": True, "preview": preview, "size_bytes": 4},
        ):
            with self.subTest(fields=descriptor.keys()), self.assertRaises(ValueError):
                validate_tool_event({**terminal, "result": descriptor})


class ToolArgumentContractTests(unittest.TestCase):
    @staticmethod
    def _registry(properties):
        manifest = {"tools": [{
            "name": "inspect",
            "description": "Return the supplied tool arguments.",
            "roles": ["improvement"],
            "parameters": {"type": "object", "properties": properties},
        }]}
        return ToolRegistry.from_files(json.dumps(manifest), {"inspect": "def run(arguments):\n    return arguments\n"})

    def test_registered_property_constraints_are_enforced_before_the_handler(self):
        properties = {
            "mode": {"type": "string", "enum": ["view", "edit"]},
            "path": {"type": "string", "minLength": 1},
            "range": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
                      "description": "Omit range for the first page."},
        }
        registry = self._registry(properties)
        self.assertEqual(registry.catalog("improvement")[0]["parameters"]["properties"], properties)
        with _install_tools(registry.payload("improvement")):
            for arguments in ({"mode": "view", "path": "a"}, {"range": [1, -1]}):
                self.assertEqual(call_tool("inspect", arguments), arguments)
            for arguments, message in (
                ({"range": []}, "at least 2 items.*Omit range"),
                ({"range": [1, 2, 3]}, "at most 2 items.*Omit range"),
                ({"range": [True, 2]}, "items of type integer.*Omit range"),
                ({"range": "all"}, "type array.*Omit range"),
                ({"path": ""}, "length of at least 1"),
                ({"mode": "nonsense"}, "one of 'view', 'edit'"),
            ):
                with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, message):
                    call_tool("inspect", arguments)

    def test_invalid_property_constraints_are_rejected_when_registering(self):
        for schema in (
            {"type": "array", "minItems": True},
            {"type": "array", "minItems": 3, "maxItems": 2},
            {"type": "array", "items": {"type": "unknown"}},
            {"type": "integer", "items": {"type": "integer"}},
            {"type": "string", "enum": []},
            {"type": "string", "enum": ["duplicate", "duplicate"]},
            {"type": "string", "enum": ["x", 3]},
            {"type": "string", "minLength": -1},
        ):
            with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, "Tool inspect property"):
                self._registry({"value": schema})


if __name__ == "__main__":
    unittest.main()
