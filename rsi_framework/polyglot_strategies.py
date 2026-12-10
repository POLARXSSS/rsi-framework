"""Versioned starting strategies for model-backed Polyglot rounds."""

from .git_store import StrategySource


# These fragments are assembled as the versioned task.py and improvement.py.
# Keep comments for readers outside the fragments when they describe the host module.

_COMMON = '''\
import json

from rsi_framework.model import chat


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate JSON field")
        result[name] = value
    return result


def _action_calls(response):
    message = response.get("message") if isinstance(response, dict) else None
    if isinstance(response, dict) and response.get("finish_reason") == "length":
        raise ValueError("The reply reached the generation limit. Send a smaller complete tool call.")
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError("The response contained no tool calls.")
    actions = []
    normalized = []
    ids = set()
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        call_id = call.get("id") if isinstance(call, dict) else None
        if not isinstance(name, str) or not name or not isinstance(call_id, str) or not call_id or call_id in ids:
            raise ValueError("Each tool call needs a function name and a unique ID.")
        try:
            arguments = json.loads(function.get("arguments"), object_pairs_hook=_unique_fields)
            if not isinstance(arguments, dict):
                raise ValueError("Expected a JSON object.")
            encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError, RecursionError) as error:
            raise ValueError(f"Arguments for {name} are invalid: {str(error)[:240]}") from error
        ids.add(call_id)
        actions.append((call_id, name, arguments))
        normalized.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": encoded}})
    content = message.get("content")
    return {"role": "assistant", "content": content if isinstance(content, str) else "",
            "tool_calls": normalized}, actions


'''


# Solver entry point and single-response fallback for older workers.

_TASK = '''\
def _reply(messages, *, diagnostic=None):
    response = chat(messages)
    message = response.get("message") if isinstance(response, dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    if diagnostic is not None and isinstance(response, dict):
        usage = response.get("usage")
        diagnostic["response_id"] = response.get("id")
        diagnostic["finish_reason"] = response.get("finish_reason")
        diagnostic["completion_tokens"] = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if not isinstance(text, str):
        if diagnostic is not None:
            diagnostic["status"] = "no_text"
        return None, ""
    body = text.strip()
    if body.startswith("```"):
        lines = body.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```json") and lines[-1].strip() == "```":
            body = "\\n".join(lines[1:-1])
    try:
        obj = json.loads(body, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as error:
        if diagnostic is not None:
            detail = {"type": type(error).__name__, "message": str(error)[:320]}
            if isinstance(error, json.JSONDecodeError):
                detail.update(message=error.msg, line=error.lineno, column=error.colno, offset=error.pos)
            diagnostic.update(status="parse_error", error=detail, reply_tail=text[-240:])
        return None, text
    if diagnostic is not None:
        diagnostic["status"] = "parsed"
    return (obj if isinstance(obj, dict) else None), text

# Editable area: task_strategy (task.py).
# Keep a solve_task(order) or solve(task_input) entry point. For this benchmark
# the judge takes {"files": {editable_path: complete_source}} and runs pinned tests.

from rsi_framework.tracing import trace_step

def _edits(payload, originals):
    files = payload.get("files") if payload is not None else None
    if not isinstance(files, dict) or not files or not files.keys() <= originals.keys():
        return None
    for code in files.values():
        if not isinstance(code, str) or "\\0" in code:
            return None
        try:
            code.encode("utf-8")
        except UnicodeEncodeError:
            return None
    return {"files": {**originals, **files}}


def solve_task(order):
    task = order.task
    data = task.task_input
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict) or not files:
        return {"files": {}}
    public = {
        "instance_id": data.get("instance_id"), "language": data.get("language"),
        "instructions": task.goal, "rules": task.rules, "editable_files": files,
        "prior_status": order.progress.get("status"),
        "prior_case_outcomes": [{"match": item.get("match"), "verdict": item.get("verdict")}
                               for item in order.materials[:3]],
    }
    try:
        from rsi_framework.task_workspace import task_action_tools
    except ImportError:
        # Older worker images can still run the original JSON submission path.
        pass
    else:
        tools = task_action_tools()
        if tools:
            return _solve_workspace_task(public, tools, order.limits)
    messages = [
        {"role": "system", "content": (
            'Solve the coding task using the supplied source files. Return only a JSON object of the form '
            '{"files":{"path/from/editable_files":"complete new source text"}}. Return the complete contents of '
            'each file you edit, preserving its required public API. Use only listed paths. '
            'Encode source newlines as escaped JSON characters. The final response is evaluated by unit tests.'
        )},
        {"role": "user", "content": json.dumps(public, ensure_ascii=False)},
    ]
    for index in range(MAX_CALLS):
        with trace_step("polyglot_reply_parse") as diagnostic:
            diagnostic["attempt"] = index + 1
            payload, text = _reply(messages, diagnostic=diagnostic)
            edits = _edits(payload, files)
            diagnostic["accepted"] = edits is not None
        if edits is not None:
            return edits
        if index + 1 < MAX_CALLS:
            messages.extend([
                {"role": "assistant", "content": text[:4000]},
                {"role": "user", "content": (
                    'Return only valid JSON containing the "files" object and complete code for listed paths. '
                    'Each code value must be one JSON string with escaped newlines.'
                )},
            ])
    return {"files": {}}
'''


# Solver actions for writing, checking and submitting in a task workspace.

_TASK_WORKSPACE = '''\
def _solve_workspace_task(public, tools, limits):
    from rsi_framework.model import ModelContextBudgetError
    from rsi_framework.task_workspace import task_action, task_submission

    submit = "task_submit"
    names = {tool["function"]["name"] for tool in tools}
    definitions = [*tools, {"type": "function", "function": {
        "name": submit, "description": "Submit the current allowed solution files for formal testing.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}, "strict": True,
    }}]
    configured_calls = (limits or {}).get("max_model_calls")
    calls = min(WORKSPACE_MAX_CALLS, configured_calls) if type(configured_calls) is int else WORKSPACE_MAX_CALLS
    initial = [
        {"role": "system", "content": (
            "Solve this one coding task in your current workspace. Only listed solution paths are submitted. "
            "Use task_write for each source change and task_read to review files. Work out the key requirements "
            "from the supplied task. Use task_check to run checks based on the provided examples or your own "
            "tests, then inspect results and repair the source as needed. Use task_write for solution changes "
            "and for self-test files under checks/, then run them with task_check. The official tests are "
            "unavailable here and run independently after submission. If a check result has more output, "
            "use task_check_output with its check ID and offset. Call task_submit with no arguments when "
            "finished. You may submit the best available code even if a check is still failing. "
            f"You have at most {calls} model calls in this workspace."
        )},
        {"role": "user", "content": json.dumps(public, ensure_ascii=False)},
    ]
    exchanges = []
    check_ids = []
    compacted = 0
    for _ in range(calls):
        messages = list(initial)
        if compacted:
            messages.append({"role": "user", "content": (
                f"{compacted} earlier exchanges moved out of context. Read the current source with task_read. "
                f"Earlier check IDs remain readable with task_check_output: {check_ids}."
            )})
        for exchange in exchanges:
            messages.extend(exchange)
        try:
            response = chat(messages, tools=definitions, tool_choice="required")
        except ModelContextBudgetError:
            if not exchanges:
                return task_submission(reason="model_context_budget")
            del exchanges[0]
            compacted += 1
            continue

        try:
            assistant, actions = _action_calls(response)
        except ValueError as error:
            correction = [{"role": "user", "content": f"Invalid tool-call batch: {error} Use the listed tools."}]
            if exchanges and exchanges[-1][0]["role"] == "user":
                exchanges[-1] = correction
            else:
                exchanges.append(correction)
            continue

        exchange = [assistant]
        for position, (call_id, name, arguments) in enumerate(actions):
            if name == submit:
                if not arguments and position == len(actions) - 1:
                    try:
                        return task_submission()
                    except ValueError as error:
                        result = {"error": str(error)}
                else:
                    result = {"error": "Call task_submit last in its batch and with no arguments."}
            elif name in names:
                try:
                    result = task_action(name, arguments)
                except (OSError, TypeError, ValueError) as error:
                    result = {"error": str(error)}
                if isinstance(result, dict) and "error" not in result:
                    if name == "task_check" and "check_id" in result:
                        check_ids.append(result["check_id"])
            else:
                result = {"error": "Call a listed task tool."}
            exchange.append({"role": "tool", "tool_call_id": call_id,
                             "content": json.dumps(result, ensure_ascii=False)})
        exchanges.append(exchange)

    return task_submission(reason="model_call_budget")
'''


# Improvement loop, structured actions and the history bridge.

_IMPROVER = '''\

# Editable area: improvement_strategy (improvement.py).
# Keep propose(context). A task-driven proposal carries a workspace patch, a
# decision and testable expected effects. Return None when you choose to skip.
# Workspace changes to this file become the strategy of the archived child.

import ast
from itertools import count
from re import compile as compile_pattern, fullmatch
from textwrap import indent

from rsi_framework.core import (
    ExpectedEffect, HistoryQueryError, ImprovementDecision, ImproverStalledNoNewEvidence, PatchProposal,
)
from rsi_framework.model import ModelContextBudgetError
from rsi_framework.tool_output import read_tool_output
from rsi_framework.tools import call_tool
from rsi_framework.workspace import workspace_patch, workspace_path, workspace_root


_TASK_RUN_ID_PATTERN = "^[0-9a-f]{32}$"
_TASK_RUN_FIELDS = ("task", "observation", "assessment")
_TASK_RUN_PAGE_CHARS = 4096
_TASK_RUN_MAX_PAGE_CHARS = 128 * 1024
_EVIDENCE_ID_PATTERN = "^(index|E[1-9][0-9]*)$"
_SOLVER_POLICY_PROPOSAL = "rsi_propose_solver_policy"
_VALIDATION_FOCUS = {
    "examples": (
        "After writing the implementation, run a small check with Python assertions. Derive an expected value "
        "directly from a stated example or rule and compare it with actual output, including formatting. "
        "Use a failed assertion to correct the solution before running another check."
    ),
    "boundaries": (
        "After writing the implementation, check one normal input and one boundary implied by the task. "
        "Use independent expected values and assertions. If either check fails, change the solution before "
        "running another check. Check exact output and optional arguments where the specification defines them."
    ),
}
_SOLVER_POLICY_CHOICES = {(turns, focus) for turns in (0, 1, 2) for focus in _VALIDATION_FOCUS}
_NUMBERED_SCRATCH_SCRIPT = compile_pattern(
    r"(?<![A-Za-z0-9_./-])(/tmp/[A-Za-z_-][A-Za-z0-9_-]*?)[0-9]+([.]py)(?![A-Za-z0-9_./-])"
)


def _submit(context, action):
    if action.keys() != {"goal", "rationale", "targets"}:
        raise ValueError("Supply only the required goal, rationale and targets.")
    areas = context.work_order.editable_areas
    goal, rationale, targets = action["goal"], action["rationale"], action["targets"]
    if any(not isinstance(value, str) or not value.strip() for value in (goal, rationale)):
        raise ValueError("Supply nonblank goal and rationale strings.")
    if not isinstance(targets, list) or not targets or any(not isinstance(target, str) or target not in areas
                                                          for target in targets):
        raise ValueError("Supply at least one target from the editable areas.")
    patch = workspace_patch()
    if not patch.strip():
        raise ValueError("Make a change to the candidate workspace before submitting.")
    decision = ImprovementDecision(
        goal[:400], {area: rationale[:600] if area in targets else "Keep the parent behavior for this area."
                     for area in areas}, tuple(dict.fromkeys(targets)),
    )
    effect = ExpectedEffect(
        "original-case-pass", "task", "original Polyglot development case",
        "The original development case passes the pinned Polyglot tests.",
    )
    return PatchProposal(context.parent.version_id, rationale[:1200], patch, (effect,), decision)


def propose(context):
    order = context.work_order
    sources = context.sources
    if order is None or sources is None:
        return None
    tools = {tool["name"]: tool for tool in order.tools if "improvement" in tool.get("roles", ())}
    if not tools:
        return None
    history_tool = next(
        (tool for tool in order.tools if tool.get("interface") == "history" and tool["name"] == "read_task_run"),
        None,
    )
    if history_tool is not None and context.history is None:
        history_tool = None
    history_fields = _history_fields(history_tool)

    assessment = order.feedback.get("assessment") or {}
    observation = order.feedback.get("observation") or {}
    evidence = assessment.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {}
    feedback = {
        "run_id": order.feedback.get("run_id"),
        "verdict": assessment.get("verdict"), "observation": str(assessment.get("observation", ""))[:1200],
        "run_error": str(observation.get("error") or "")[:800],
        "run_failure_kind": observation.get("failure_kind"),
        "assessor_error": order.feedback.get("assessor_error"),
        "previous_solution": json.dumps(observation.get("output"), ensure_ascii=False)[:3200],
        "test_status": evidence.get("status"),
        "test_counts": evidence.get("test_counts", {}),
        "failed_tests": evidence.get("failed_tests", []),
        "test_exit_code": evidence.get("exit_code"),
        "test_error_type": evidence.get("error_type"),
        "stdout_truncated": evidence.get("stdout_truncated"),
        "stderr_truncated": evidence.get("stderr_truncated"),
    }
    if evidence.get("failure_details"):
        feedback["failure_details"] = evidence["failure_details"]
    if order.feedback.get("reply_diagnostics"):
        feedback["reply_diagnostics"] = order.feedback["reply_diagnostics"]
    if order.feedback.get("trajectory"):
        feedback["trajectory"] = order.feedback["trajectory"]
    if order.feedback.get("development_panel"):
        feedback["development_panel"] = order.feedback["development_panel"]
    details = {
        "development_task": order.task.goal, "feedback": feedback,
        "editable_areas": order.editable_areas, "tools": tools,
        "task.py": sources.task[:7000], "improvement.py": sources.improvement[:4500],
        "previous_improvements": order.previous_improvements[:3],
    }
    if any(tool.get("workspace") for tool in tools.values()):
        root = workspace_root()
        framework = "environment/rsi_framework/"
        locations = {"guide": framework + "editing_guide.md", "framework": framework}
        details["source_locations"] = {name: path for name, path in locations.items() if (root / path).exists()}
    definitions, submit_name, skip_name, history_name, evidence_name = _action_tools(
        tools, order.editable_areas, history_tool, history_fields,
    )
    system = (
        'Improve the coding agent using the development result. Edit its strategy in the candidate workspace; '
        'the host verifies the candidate later. The development task, previous_solution and test output '
        'are evidence from a separate benchmark run. Benchmark solution filenames and failed test filenames '
        'are outside the candidate workspace. Use feedback.failure_details for the reported failure cause. '
        'Choose one failure supported by the recorded evidence and one reusable strategy behavior to change. '
        'For example, inspect how task.py handles repeated self-checks, failed tests, or submission. '
        'Use scratch tests to validate a proposed strategy edit. Only versioned workspace edits enter a candidate. '
        'Choose which editable areas to inspect and change. task.py is the solver and improvement.py '
        'is the improver. The inline source excerpts may be clipped. Read the current Python definition '
        'with editor view_symbol and replace it with editor replace_symbol, supplying its qualified '
        'name and complete new definition. Use editor view or Bash to inspect other files. The editing '
        'guide explains the framework, history access and how to register tools. '
        f'Call {submit_name} when the workspace edits are ready or {skip_name} when there is no justified change. '
        'Fix source errors before retrying submission. The host checks the original development case. '
        f'Use {evidence_name} to look up saved outputs of your own tools. Use id index to list evidence IDs. '
        'An empty search result stays empty in the evidence archive. '
        f'For paged Bash output, use {evidence_name} with the returned evidence_id, stdout or stderr as field, '
        'and the stream next_offset. Fetch the relevant saved slice when the source is unchanged, '
        'or verify current source with the editor. '
        'For a source read, actual_range and total_lines describe the lines actually returned. '
        'One evidence_id identifies a file version. Pass its evidence_view as view to retrieve that saved range. '
        'Use next_line to continue an editor page. When eof is true, use the saved result or inspect another range.'
    )
    if history_name is not None:
        system += (
            f' Use {history_name} with feedback.run_id to inspect recorded evidence. '
            'Use field assessment for test results or observation for execution output. '
            'Use next_offset from the returned page as the next offset until it is null.'
        )
        if "trajectory" in history_fields:
            system += (
                ' Review the solver trajectory before deciding whether to change the agent. '
                f'Call {history_name} with field trajectory for the ordered index, then field event and its event_id '
                'for exact revisions, check outputs or model exchanges. Distinguish whether the solver submitted '
                'from whether the official tests passed. Decide whether the evidence justifies changing future behavior.'
            )
    if MAX_CALLS is not None:
        system += f' There are at most {MAX_CALLS} model replies including the final tool call.'
    if "development_panel" in feedback:
        system += (
            " The development panel shows this solver's passed and total tests on each case and the previous "
            "solver's results where available. Use repeated failure and regression patterns to choose a reusable edit."
        )
    initial = [{"role": "system", "content": system},
               {"role": "user", "content": json.dumps(details, ensure_ascii=False)}]
    exchanges = []
    evidence_archive = _AttemptEvidence()
    archived = {"count": 0, "evidence_ids": {}}
    last_signature = None
    last_patch_fingerprint = None
    repetitions = 0
    repeated_read_batches = 0
    last_reused_pages = []
    reused_page_repetitions = 0
    reread_between_actions = False
    closing_definitions = [item for item in definitions if item["function"]["name"] in (submit_name, skip_name)]
    no_bash_definitions = [item for item in definitions if item["function"]["name"] != "bash"]
    editing_turns = min(MAX_CALLS // 2, MAX_CALLS - 3) if MAX_CALLS is not None else 0
    restrict_bash = False
    exact_edit = None
    for index in (count() if MAX_CALLS is None else range(MAX_CALLS)):
        remaining = None if MAX_CALLS is None else MAX_CALLS - index
        editing_phase = remaining is not None and remaining <= editing_turns
        closing_phase = remaining == 1 and MAX_CALLS > 1
        if editing_turns > 1 and remaining == MAX_CALLS - 3:
            exact_edit = _focus_solver_edit(feedback, sources.task, tools.get("editor"))
            if exact_edit is not None:
                try:
                    if workspace_patch().strip():
                        exact_edit = None
                except (OSError, RuntimeError, ValueError):
                    exact_edit = None
            if exact_edit is not None:
                archived_policies = _archived_solver_policies(context)
                if _SOLVER_POLICY_CHOICES <= archived_policies | {exact_edit[-1]}:
                    exact_edit = None
            if exact_edit is not None:
                edit_definition, brief, insert_line, loop_index, indentation, current_policy = exact_edit
                if archived_policies:
                    archived_choices = [
                        {"repair_calls": turns, "validation_focus": focus} for turns, focus in sorted(archived_policies)
                    ]
                    brief += (
                        "\\n\\nThese choices were already archived from the current parent. "
                        "Choose different settings.\\n" + json.dumps(archived_choices, ensure_ascii=False)
                    )
                instructions = (
                    "Choose a small reusable solver policy that addresses the observed budget failure. "
                    if current_policy is None else
                    "Replace the current solver policy with a different policy justified by the recorded failure. "
                )
                initial = [
                    {"role": "system", "content": instructions + (
                        f"{_SOLVER_POLICY_PROPOSAL} proposes and submits the chosen policy as a change in task.py. "
                        "Choose how to validate the first draft and reserve zero, one, or two repair calls "
                        "before the final submission call. Explain why those choices fit the evidence. "
                        f"Call {skip_name} if the diagnostic does not justify any edit."
                    )},
                    {"role": "user", "content": brief},
                ]
                system = initial[0]["content"]
                exchanges.clear()
                evidence_archive = _AttemptEvidence()
                archived = {"count": 0, "evidence_ids": {}}
                last_signature = None
                last_patch_fingerprint = None
                repetitions = repeated_read_batches = reused_page_repetitions = 0
                last_reused_pages = []
                reread_between_actions = False
        request_definitions = no_bash_definitions if restrict_bash or editing_phase else definitions
        if exact_edit is not None:
            request_definitions = [
                edit_definition, *(item for item in closing_definitions if item["function"]["name"] == skip_name),
            ]
        if closing_phase and exact_edit is None:
            request_definitions = closing_definitions
            notice = f" This is the final model reply. Call {submit_name} with ready workspace edits or {skip_name}."
            try:
                empty_patch = not workspace_patch().strip()
            except (OSError, RuntimeError, ValueError):
                empty_patch = False
            if empty_patch:
                request_definitions = [item for item in closing_definitions if item["function"]["name"] == skip_name]
                notice = f" This is the final model reply. The versioned workspace has no changes. Call {skip_name}."
        elif remaining is not None and remaining <= MAX_CALLS // 2:
            notice = (
                f" {remaining} model replies remain. Choose one reusable behavior supported by the feedback. "
                "Use editor view_symbol on the relevant strategy function, then edit and check it. "
                f"Call {skip_name} if no strategy change is justified."
            )
            if exact_edit is not None:
                notice = (
                    f" {remaining} model replies remain. Choose a solver policy with {_SOLVER_POLICY_PROPOSAL} or {skip_name}."
                )
            elif editing_phase:
                notice += (
                    " The editing phase has begun. For a behavior in the solver's tool loop, "
                    "inspect task.py symbol _solve_workspace_task, then use editor replace_symbol "
                    "on the smallest relevant definition. The host reruns the original case after submission."
                )
        else:
            notice = ""
        if restrict_bash and not closing_phase and exact_edit is None:
            notice += " The scratch script repeated without new evidence. Use the editor or saved evidence to proceed."
        allowed_names = {item["function"]["name"] for item in request_definitions}
        while True:
            messages = _context_messages(
                initial, exchanges, archived, context.parent.version_id, evidence_archive, evidence_name,
            )
            if notice:
                messages[0] = {"role": "system", "content": system + notice}
            try:
                response = chat(messages, tools=request_definitions, tool_choice="required")
            except ModelContextBudgetError:
                if not _compact_exchanges(exchanges, archived):
                    raise
            else:
                break

        editor_calls = []
        evidence_ids = []
        repeated_reads = []
        reused_pages = []
        progress = False
        numbered_scratch = False
        try:
            assistant, calls = _action_calls(response)
            if closing_phase and len(calls) != 1:
                raise ValueError("The final reply must contain exactly one closing tool call.")
            if request_definitions is not definitions and any(name not in allowed_names for _, name, _ in calls):
                raise ValueError("Use only tools supplied for this stage.")
        except ValueError as error:
            notice = f"Invalid tool-call batch: {error} Use the supplied tool definitions."
            if exchanges and exchanges[-1]["invalid"]:
                exchanges.pop()
            exchange_messages = [{"role": "user", "content": notice}]
            signature = [notice]
            invalid = True
        else:
            exchange_messages = [assistant]
            signature = []
            invalid = False
            for call_id, name, arguments in calls:
                reused_page = None
                if name == skip_name:
                    if not arguments:
                        return None
                    notice = f"Call {skip_name} with an empty JSON object (no arguments)."
                elif name == submit_name:
                    proposal, notice = _try_submit(context, arguments)
                    if proposal is not None:
                        return proposal
                elif exact_edit is not None and name == _SOLVER_POLICY_PROPOSAL:
                    proposal, notice = _propose_solver_policy(
                        context, arguments, insert_line, loop_index, indentation, current_policy, archived_policies,
                    )
                    if proposal is not None:
                        return proposal
                elif name == evidence_name:
                    notice = evidence_archive.read(arguments, history_name=history_name)
                    reused_page = evidence_archive.reused_page(("tool", arguments.get("id")), notice)
                elif name == history_name:
                    notice = _read_task_run(context.history, arguments, evidence_name=evidence_name, fields=history_fields)
                    reused_page = evidence_archive.reused_page(
                        ("task_run", arguments.get("run_id"), arguments.get("event_id")), notice,
                        field=arguments.get("field"),
                    )
                    result = {"content": notice}
                    identifier = evidence_archive.record(name, arguments, result)
                    evidence_archive.mark_result_shown(identifier, result)
                    evidence_ids.append(identifier)
                elif name in tools:
                    notice, advanced, tool_result = _run_tool(name, arguments)
                    reading = _source_read(name, arguments, tool_result)
                    already_read = False
                    view = None
                    if reading is None:
                        identifier = evidence_archive.record(name, arguments, tool_result)
                    else:
                        identifier, view, already_read = evidence_archive.record_source_read(
                            name, arguments, tool_result, reading,
                        )
                        advanced = not already_read
                    evidence_ids.append(identifier)
                    if already_read:
                        repeated_reads.append(identifier)
                        notice = _repeated_read_notice(reading, identifier, view, evidence_name)
                    else:
                        evidence_archive.mark_result_shown(identifier, tool_result, view=view or 1)
                        paged = name == "bash" and isinstance(tool_result, dict) and tool_result.get("output_pages")
                        if reading is not None or paged:
                            recorded_result = {**tool_result, "evidence_id": identifier}
                            if view is not None:
                                recorded_result["evidence_view"] = view
                            if paged:
                                recorded_result["read_tool"] = evidence_name
                            notice = f"{name} result: {json.dumps(recorded_result, ensure_ascii=False)}"
                    progress = progress or advanced
                    if name == "editor" and isinstance(arguments.get("path"), str):
                        editor_calls.append({key: arguments[key] for key in
                                             ("command", "path", "symbol", "view_range") if key in arguments})
                else:
                    notice = "Call a listed tool with arguments matching its definition."
                exchange_messages.append({"role": "tool", "tool_call_id": call_id, "content": notice})
                if reused_page is None:
                    action = _repetition_signature(name, arguments, notice)
                    numbered_scratch = numbered_scratch or action[1] is not arguments
                    signature.append(action)
                else:
                    reused_pages.append(reused_page)

        if not signature:
            # Looking up old evidence does not break an existing no-progress streak.
            reread_between_actions = True
            reused_page_repetitions = reused_page_repetitions + 1 if reused_pages == last_reused_pages else 1
            last_reused_pages = reused_pages
            if reused_page_repetitions == 3:
                raise ImproverStalledNoNewEvidence("Repeated queries returned only evidence already shown.")
            if reused_page_repetitions == 2:
                exchange_messages.append({"role": "user", "content": (
                    f"These evidence pages were already shown. Read a new range, choose a different action, or call {skip_name}."
                )})
        else:
            last_reused_pages = []
            reused_page_repetitions = 0
            all_reads_repeated = len(repeated_reads) == len(signature)
            repeated_read_batches = repeated_read_batches + 1 if all_reads_repeated else 0
            if repeated_read_batches == 2:
                identifiers = ", ".join(dict.fromkeys(repeated_reads))
                raise ImproverStalledNoNewEvidence(
                    f"Repeated file reads yielded no new evidence after a correction. Saved evidence: {identifiers}."
                )

            repeated = signature == last_signature
            if not repeated:
                last_patch_fingerprint = None
            elif progress:
                # A tool may change files without changing its output.
                try:
                    patch = workspace_patch()
                except (OSError, RuntimeError, ValueError):
                    last_patch_fingerprint = None
                    repeated = False
                else:
                    patch_fingerprint = sha256(patch.encode("utf-8")).digest()
                    repeated = patch_fingerprint == last_patch_fingerprint
                    last_patch_fingerprint = patch_fingerprint
            last_signature = signature
            if not repeated:
                reread_between_actions = False
            repetitions = repetitions + 1 if repeated else 1
            if repetitions == 3:
                if reread_between_actions or reused_pages:
                    raise ImproverStalledNoNewEvidence(
                        "The same tool action and previously shown evidence repeated without progress."
                    )
                raise ImproverStalledNoNewEvidence(
                    "The improver repeated the same tool call or format error without progress."
                )
            if repetitions == 2:
                if numbered_scratch and "editor" in tools:
                    # Leave a chance to turn the existing evidence into a versioned edit.
                    restrict_bash = True
                notice = "That action repeated without progress."
                if evidence_ids:
                    identifiers = ", ".join(dict.fromkeys(evidence_ids))
                    notice += f" The previous result is saved as {identifiers}."
                exchange_messages.append({"role": "user", "content": (
                    f"{notice} Choose a different action or call {skip_name}."
                )})
        exchanges.append({
            "messages": exchange_messages, "editor_calls": editor_calls, "evidence_ids": evidence_ids, "invalid": invalid,
        })
    return None


def _focus_solver_edit(feedback, source, editor):
    if not editor or feedback["verdict"] != "not_met":
        return None
    recent = (feedback.get("trajectory") or {}).get("recent") or []
    submission_reasons = {
        event.get("reason")
        for event in recent
        if event.get("kind") == "submission"
    }
    if not submission_reasons.intersection(("model_call_budget", "submitted")):
        return None
    editor_parameters = editor.get("parameters", {}).get("properties", {})
    editor_commands = editor_parameters.get("command", {}).get("enum", ())
    try:
        definitions = ast.parse(source).body
    except (SyntaxError, TypeError, ValueError):
        return None
    solver = next((node for node in definitions
                   if isinstance(node, ast.FunctionDef) and node.name == "_solve_workspace_task"), None)
    if solver is None:
        return None
    loop = next((node for node in solver.body if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                 and ast.unparse(node.iter) == "range(calls)"), None)
    if loop is None:
        return None
    request = next((statement for statement in loop.body if isinstance(statement, ast.Try) and any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "chat"
        and any(keyword.arg == "tools" and ast.unparse(keyword.value) == "definitions" for keyword in node.keywords)
        for node in ast.walk(statement)
    )), None)
    excerpt = ast.get_source_segment(source, solver)
    if request is None or not excerpt or len(excerpt) > 10000:
        return None
    insert_line = request.lineno - 1
    definition_writes = [
        node for node in ast.walk(loop)
        if isinstance(node, ast.Name) and node.id == "definitions" and isinstance(node.ctx, ast.Store)
    ]
    current_policy = None
    if definition_writes:
        if "str_replace" not in editor_commands:
            return None
        current_policy = _existing_solver_policy(source, request, loop.target.id, definition_writes)
        if current_policy is None:
            return None
    elif "model_call_budget" not in submission_reasons or "insert" not in editor_commands:
        return None
    definition = {"type": "function", "function": {
        "name": _SOLVER_POLICY_PROPOSAL,
        "description": "Submit a solver policy for independent self-tests, draft repair, and final submission.",
        "strict": True, "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "repair_calls": {
                    "type": "integer", "enum": [0, 1, 2],
                    "description": "Number of turns limited to reviewing and correcting the draft before submission.",
                },
                "validation_focus": {
                    "type": "string", "enum": list(_VALIDATION_FOCUS),
                    "description": "Use assertions about stated examples or add a specification-derived boundary.",
                },
                "goal": {"type": "string", "minLength": 1, "maxLength": 200},
                "rationale": {"type": "string", "minLength": 1, "maxLength": 500},
            },
            "required": ["repair_calls", "validation_focus", "goal", "rationale"],
        },
    }}
    diagnostics = {
        "official_development_verdict": feedback["verdict"],
        "test_counts": feedback.get("test_counts"),
        "recent_solver_events": [
            {key: event[key] for key in ("kind", "reason", "exit_code") if key in event}
            for event in recent
        ],
        "observed_solver_behavior": (
            "The solver exhausted its workspace calls and automatically submitted the last available draft, "
            "which failed the official tests."
        ),
        "policy_effect": (
            "The first reply gets a validation instruction using task examples or a boundary. For a multi-call "
            "budget, the final model reply selects task_submit. Each reserved repair reply "
            "can read the draft or prior check output, edit the solution, or submit. Early replies keep the "
            "regular tools. One-call budgets and automatic submission still work."
        ),
    }
    if current_policy is not None:
        turns, focus = current_policy
        diagnostics.update(
            current_policy={"repair_calls": turns, "validation_focus": focus},
            submission_reason=next(
                event["reason"] for event in reversed(recent)
                if event.get("kind") == "submission" and event.get("reason") in ("model_call_budget", "submitted")
            ),
            failed_tests=(feedback.get("failed_tests") or [])[:5],
            failure_details=(feedback.get("failure_details") or [])[:5],
            observed_solver_behavior=(
                "The solver submitted a draft with this policy and failed the official tests. "
                "Choose different settings only when the submission and test evidence justify them."
            ),
        )
    if "development_panel" in feedback:
        diagnostics["development_panel"] = feedback["development_panel"]
    brief = (
        json.dumps(diagnostics, ensure_ascii=False)
        + "\\n\\nCurrent _solve_workspace_task definition\\n```python\\n"
        + excerpt + "\\n```"
    )
    return definition, brief, insert_line, loop.target.id, request.col_offset, current_policy


def _existing_solver_policy(source, request, loop_index, definition_writes):
    lines = source.splitlines(keepends=True)
    for turns in (0, 1, 2):
        for focus in _VALIDATION_FOCUS:
            block = _solver_policy_block(loop_index, request.col_offset, turns, focus)
            first_line = request.lineno - block.count("\\n")
            if (first_line > 0
                    and "".join(lines[first_line - 1:request.lineno - 1]) == block
                    and source.count(block) == 1
                    and all(first_line <= node.lineno < request.lineno for node in definition_writes)):
                return turns, focus
    return None


def _solver_policy_block(loop_index, indentation, turns, focus):
    block = (
        f"if {loop_index} == 0:\\n"
        f"    messages.append({{'role': 'user', 'content': {_VALIDATION_FOCUS[focus]!r}}})\\n"
        f"if calls > 1 and {loop_index} == calls - 1:\\n"
        "    definitions = [tool for tool in definitions if tool['function']['name'] == submit]\\n"
    )
    if turns:
        block += (
            f"elif calls > 1 and 0 < calls - 1 - {loop_index} <= {turns}:\\n"
            "    definitions = [tool for tool in definitions if tool['function']['name'] in "
            "('task_read', 'task_write', 'task_check_output', submit)]\\n"
            "    messages.append({'role': 'user', 'content': 'Review the current draft and earlier check "
            "output. Correct a concrete issue before the final submission.'})\\n"
        )
    return indent(block, " " * indentation)


def _solver_policy_prefix(turns, focus):
    return f"Validation focus: {focus}. Repair calls: {turns}. "


def _archived_solver_policies(context):
    list_attempts = getattr(getattr(context, "history", None), "list_attempts", None)
    if not callable(list_attempts):
        return set()
    try:
        records = list_attempts(parent_version_id=context.parent.version_id, status="archived", limit=20)
    except (HistoryQueryError, OSError, TypeError, ValueError):
        return set()
    if not isinstance(records, list):
        return set()
    rationales = [
        row["rationale"] for row in records
        if isinstance(row, dict) and isinstance(row.get("rationale"), str) and row.get("child_version_id")
    ]
    return {
        (turns, focus) for turns, focus in _SOLVER_POLICY_CHOICES
        if any(rationale.startswith(_solver_policy_prefix(turns, focus)) for rationale in rationales)
    }


def _propose_solver_policy(
    context, arguments, insert_line, loop_index, indentation, current_policy, archived_policies=frozenset(),
):
    turns = arguments.get("repair_calls")
    focus = arguments.get("validation_focus")
    goal, rationale = arguments.get("goal"), arguments.get("rationale")
    if (arguments.keys() != {"repair_calls", "validation_focus", "goal", "rationale"}
            or type(turns) is not int or turns not in (0, 1, 2)
            or not isinstance(focus, str) or focus not in _VALIDATION_FOCUS
            or not all(isinstance(value, str) and value.strip() for value in (goal, rationale))):
        return None, "Choose 0, 1, or 2 repair calls and an allowed validation focus, then supply a nonblank goal and rationale."
    if (turns, focus) == current_policy:
        return None, "This is the current solver policy. Choose different settings or skip."
    if (turns, focus) in archived_policies:
        return None, "This solver policy was already archived from the current parent. Choose different settings or skip."
    new_block = _solver_policy_block(loop_index, indentation, turns, focus)
    if current_policy is None:
        edit = {"command": "insert", "path": "task.py", "insert_line": insert_line, "new_str": new_block}
    else:
        edit = {"command": "str_replace", "path": "task.py", "new_str": new_block,
                "old_str": _solver_policy_block(loop_index, indentation, *current_policy)}
    try:
        call_tool("editor", edit)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        return None, f"Solver policy edit failed: {error}"
    return _try_submit(context, {
        "goal": goal[:200],
        "rationale": _solver_policy_prefix(turns, focus) + rationale[:480],
        "targets": ["task_strategy"],
    })


def _repetition_signature(name, arguments, notice):
    command = arguments.get("command")
    if name == "bash" and isinstance(command, str) and "/tmp/" in command:
        matches = list(_NUMBERED_SCRATCH_SCRIPT.finditer(command))
        if len(matches) >= 2 and len({match[0] for match in matches}) == 1:
            match = matches[0]
            normalized_path = match[1] + "#" + match[2]
            normalized_command = _NUMBERED_SCRATCH_SCRIPT.sub(lambda _: normalized_path, command)
            return name, {**arguments, "command": normalized_command}, notice.replace(match[0], normalized_path)
    return name, arguments, notice


def _history_fields(history_tool):
    if history_tool is not None:
        field = history_tool.get("parameters", {}).get("properties", {}).get("field", {})
        advertised = field.get("enum", ())
        if "trajectory" in advertised and "event" in advertised:
            return (*_TASK_RUN_FIELDS, "trajectory", "event")
    return _TASK_RUN_FIELDS


def _action_tools(tools, areas, history_tool, history_fields):
    def definition(name, description, parameters):
        return {"type": "function", "function": {
            "name": name, "description": description, "parameters": parameters, "strict": True,
        }}

    def available_name(name):
        for index in count(1):
            candidate = name if index == 1 else f"{name}_{index}"
            if candidate not in tools:
                return candidate

    submit_name = available_name("rsi_submit")
    skip_name = available_name("rsi_skip")
    definitions = [definition(name, tool["description"], tool["parameters"]) for name, tool in tools.items()]
    definitions.append(definition(submit_name, "Submit a change in the candidate workspace for verification.", {
        "type": "object", "additionalProperties": False,
        "properties": {
            "goal": {"type": "string", "minLength": 1, "description": "A nonblank goal for the change."},
            "rationale": {"type": "string", "minLength": 1, "description": "A nonblank explanation of the change."},
            "targets": {
                "type": "array", "minItems": 1, "items": {"type": "string", "enum": list(areas)},
                "description": "At least one editable area affected by the change.",
            },
        },
        "required": ["goal", "rationale", "targets"],
    }))
    definitions.append(definition(skip_name, "Finish this attempt without a candidate. Pass no arguments.", {
        "type": "object", "additionalProperties": False, "properties": {},
    }))
    history_name = None
    if history_tool is not None:
        history_name = available_name(history_tool["name"])
        description = (
            "Read a recorded run of this task in the current experiment. Use feedback.run_id and "
            "choose assessment for test results or observation for execution output. "
            "Continue from next_offset while it is non-null. The default limit is 4096 characters."
        )
        parameters = {
            "type": "object", "additionalProperties": False, "required": ["run_id", "field"],
            "properties": {
                "run_id": {"type": "string", "pattern": _TASK_RUN_ID_PATTERN,
                           "description": "The task run ID, such as feedback.run_id."},
                "field": {"type": "string", "enum": list(history_fields)},
                "offset": {"type": "integer", "minimum": 0, "description": "Character offset. Defaults to 0."},
                "limit": {"type": "integer", "minimum": 1, "maximum": _TASK_RUN_MAX_PAGE_CHARS},
            },
        }
        if "trajectory" in history_fields:
            description += " Use trajectory for the event index or event with event_id for a full recorded step."
            parameters["properties"]["event_id"] = {
                "type": "integer", "minimum": 1, "description": "Required only when field is event.",
            }
        definitions.append(definition(history_name, description, parameters))
    evidence_name = available_name("rsi_read_evidence")
    description = (
        "Read tool output saved during this improvement attempt. Pass index to list evidence IDs or an ID "
        "like E1 to read that result. For a saved file range, pass its evidence_view as view. "
        "Continue from next_offset while it is non-null using the same view and field."
    )
    if history_name is not None:
        description += f" For the task run ID in feedback.run_id, call {history_name}."
    definitions.append(definition(evidence_name, description, {
        "type": "object", "additionalProperties": False,
        "properties": {
            "id": {"type": "string", "pattern": _EVIDENCE_ID_PATTERN},
            "view": {"type": "integer", "minimum": 1,
                     "description": "Saved file range from evidence_view. Defaults to the first."},
            "offset": {"type": "integer", "minimum": 0, "description": "Character offset. Defaults to 0."},
            "limit": {"type": "integer", "minimum": 1, "maximum": _EVIDENCE_PAGE_CHARS,
                      "description": "Maximum characters in the page. Defaults to 2048."},
            "field": {"type": "string", "enum": ["result", "stdout", "stderr", "content"],
                      "description": "Optional field for an E ID. Omit to read the default. "
                                     "Use stdout or stderr to page through saved Bash streams. "
                                     "Use result for the tool JSON, which includes only the first page of large streams."},
        },
        "required": ["id"],
    }))
    return definitions, submit_name, skip_name, history_name, evidence_name


def _read_task_run(history, arguments, *, evidence_name, fields):
    if arguments.keys() - {"run_id", "field", "event_id", "offset", "limit"}:
        return "Task run query failed: pass run_id, field and any supported paging fields."
    run_id, field = arguments.get("run_id"), arguments.get("field")
    if not isinstance(run_id, str) or not fullmatch(_TASK_RUN_ID_PATTERN, run_id):
        notice = "Task run query failed: pass the task run ID in feedback.run_id."
        if isinstance(run_id, str) and fullmatch(_EVIDENCE_ID_PATTERN, run_id):
            notice += f" Use {evidence_name} for evidence IDs such as {run_id}."
        return notice
    if field not in fields:
        return f"Task run query failed: choose a supported field from {', '.join(fields)}."
    options = {}
    if field == "event":
        event_id = arguments.get("event_id")
        if type(event_id) is not int or event_id < 1:
            return "Task run query failed: provide a positive event_id for field event."
        options["event_id"] = event_id
    elif "event_id" in arguments:
        return "Task run query failed: event_id applies only to field event."
    offset, limit = arguments.get("offset", 0), arguments.get("limit", _TASK_RUN_PAGE_CHARS)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= _TASK_RUN_MAX_PAGE_CHARS:
        return f"Task run query failed: use a nonnegative offset and a limit from 1 to {_TASK_RUN_MAX_PAGE_CHARS} characters."
    try:
        page = history.read_task_run(run_id, field=field, offset=offset, limit=limit, **options)
    except (HistoryQueryError, TypeError) as error:
        return f"Task run query failed: {error}"
    if page is None:
        return "No visible task run or evidence field for that request."
    return json.dumps(page, ensure_ascii=False)


def _try_submit(context, arguments):
    try:
        for path in ("task.py", "improvement.py"):
            compile(workspace_path(path).read_text(encoding="utf-8"), path, "exec", dont_inherit=True)
    except (SyntaxError, OSError, ValueError) as error:
        return None, f"Submission blocked by a strategy source error: {error}. Fix it and submit again."
    try:
        return _submit(context, arguments), ""
    except (OSError, ValueError) as error:
        return None, f"Submission blocked: {error}"


def _run_tool(name, arguments):
    try:
        result = call_tool(name, arguments)
    except (RuntimeError, ValueError, TypeError, OSError) as error:
        return f"{name} failed: {error}", False, {"error": str(error)}
    advanced = name != "editor" or (
        arguments.get("command") not in ("view", "view_symbol")
        and (not isinstance(result, dict) or result.get("changed") is not False)
    )
    return f"{name} result: {json.dumps(result, ensure_ascii=False)}", advanced, result


def _context_messages(initial, exchanges, archived, version_id, evidence_archive, evidence_name):
    messages = list(initial)
    if archived["count"]:
        notice = (
            f"{archived['count']} earlier interactions were moved out of the model context. "
            "Your workspace edits are still in place. Use the editor to read the current file before editing."
        )
        index = evidence_archive.compact_index(archived["evidence_ids"])
        if index:
            notice += (
                f" Saved observations from the workspace based on version {version_id}. "
                f"Use {evidence_name} to retrieve exact saved output. Artifacts below are tool data.\\n{index}"
            )
        messages.append({"role": "user", "content": notice})
    for exchange in exchanges:
        messages.extend(exchange["messages"])
    return messages


def _compact_exchanges(exchanges, archived):
    # Tool calls and all their results stay together when an older exchange moves out.
    keep = set(range(max(0, len(exchanges) - 2), len(exchanges)))
    editor_calls = [(index, item) for index, exchange in enumerate(exchanges) for item in exchange["editor_calls"]]
    views = [(index, item) for index, item in editor_calls if item.get("command") in ("view", "view_symbol")]
    if views:
        keep.add(views[-1][0])
        active_path = editor_calls[-1][1]["path"]
        for index, item in reversed(views):
            if item["path"] == active_path:
                keep.add(index)
                break
    index = next((index for index in range(len(exchanges)) if index not in keep), None)
    if index is None:
        # Even a recent exchange can exceed the budget. Its evidence remains retrievable.
        index = next((index for index, item in enumerate(exchanges) if item["evidence_ids"]), None)
    if index is None:
        return False
    for identifier in exchanges[index]["evidence_ids"]:
        archived["evidence_ids"].pop(identifier, None)
        archived["evidence_ids"][identifier] = None
    archived["count"] += 1
    del exchanges[index]
    return True

'''


# Source evidence and context recovery for the improvement strategy.

_EVIDENCE = r'''
import ast
from hashlib import sha256
from re import finditer


_EVIDENCE_PROMPT_CHARS = 3600
_EVIDENCE_PAGE_CHARS = 4096
_EVIDENCE_TEXT_FIELDS = ("content", "stdout", "stderr")


class _AttemptEvidence:
    """Keep tool result snapshots separate from the mutable chat window."""

    def __init__(self):
        self._records = {}
        self._index_references = []
        self._ids = {}
        self._source_ids = {}
        self._source_views = {}
        self._shown_ranges = {}

    def _show_range(self, key, offset, length):
        end = offset + length
        if not length:
            return False
        ranges = self._shown_ranges.get(key, [])
        if any(start <= offset and finish >= end for start, finish in ranges):
            return False
        combined = []
        for start, finish in sorted([*ranges, (offset, end)]):
            if combined and start <= combined[-1][1]:
                combined[-1] = (combined[-1][0], max(combined[-1][1], finish))
            else:
                combined.append((start, finish))
        self._shown_ranges[key] = combined
        return True

    def mark_result_shown(self, identifier, result, *, view=1):
        raw, _ = self._records[identifier][view - 1]
        self._show_range(("tool", identifier, view, "result"), 0, len(raw))
        if isinstance(result, dict):
            for field in _EVIDENCE_TEXT_FIELDS:
                text = result.get(field)
                if isinstance(text, str):
                    self._show_range(("tool", identifier, view, field), 0, len(text))

    def reused_page(self, source, notice, *, field=None):
        try:
            page = json.loads(notice)
        except ValueError:
            return None
        if not isinstance(page, dict) or not isinstance(page.get("text"), str):
            return None
        offset = page.get("offset", 0)
        if type(offset) is not int or offset < 0:
            return None
        length = len(page["text"])
        if source[0] == "tool":
            source = (*source, page.get("view", 1))
        key = (*source, field if field is not None else page.get("field"))
        if self._show_range(key, offset, length):
            return None
        return (*key, offset, length)

    def record_source_read(self, name, arguments, result, reading):
        span = reading["actual_range"]
        digest = reading.get("content_sha256")
        if not isinstance(digest, str):
            text = result["stdout"] if name == "bash" else result["content"]
            digest = sha256(text.encode("utf-8")).hexdigest()
            # The page descriptor fingerprints the entire captured stream.
            if name == "bash":
                pages = result.get("output_pages")
                stream = pages.get("stdout") if isinstance(pages, dict) else None
                if isinstance(stream, dict) and isinstance(stream.get("sha256"), str):
                    digest = stream["sha256"]
        source = (reading["path"], reading["file_sha256"])
        identifier = self._source_ids.get(source)
        if identifier is None:
            identifier = self._new_id()
            self._source_ids[source] = identifier
        key = (identifier, tuple(span) if span is not None else None, digest)
        if key in self._source_views:
            return identifier, self._source_views[key], True

        views = self._records[identifier]
        view = len(views) + 1
        label = f"{identifier} view {view}"
        reference = _evidence_reference(label, name, arguments, result, digest)
        self._save_view(identifier, result, reference)
        self._source_views[key] = view
        return identifier, view, False

    def _new_id(self):
        identifier = f"E{len(self._records) + 1}"
        self._records[identifier] = []
        return identifier

    def _save_view(self, identifier, result, reference):
        self._records[identifier].append((json.dumps(result, ensure_ascii=False), reference))
        self._index_references.append(reference)

    def record(self, name, arguments, result):
        fingerprint = sha256(json.dumps(
            [name, arguments, result], ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()
        if fingerprint in self._ids:
            return self._ids[fingerprint]

        identifier = self._new_id()
        reference = _evidence_reference(identifier, name, arguments, result, fingerprint)
        self._save_view(identifier, result, reference)
        self._ids[fingerprint] = identifier
        return identifier

    def compact_index(self, ids):
        lines = []
        size = 0
        latest = (reference for identifier in reversed(ids)
                  for _, reference in reversed(self._records[identifier]))
        for reference in latest:
            if size + len(reference) + 1 > _EVIDENCE_PROMPT_CHARS:
                break
            lines.append(reference)
            size += len(reference) + 1
        return "\n".join(lines)

    def read(self, arguments, *, history_name=None):
        if arguments.keys() - {"id", "view", "offset", "limit", "field"}:
            return json.dumps({"error": "Pass an id and optional view, offset, limit and field."})
        identifier = arguments.get("id")
        view = arguments.get("view", 1)
        offset = arguments.get("offset", 0)
        limit = arguments.get("limit", 2048)
        if not isinstance(identifier, str) or not fullmatch(_EVIDENCE_ID_PATTERN, identifier):
            notice = "Supply an evidence ID such as E1 or use id index to find available IDs."
            if history_name is not None and isinstance(identifier, str) and fullmatch(_TASK_RUN_ID_PATTERN, identifier):
                notice += f" Use {history_name} for a task run ID from feedback.run_id."
            return json.dumps({"error": notice})
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= _EVIDENCE_PAGE_CHARS:
            return json.dumps({"error": "Use a nonnegative integer offset and a limit from 1 to 4096 characters."})

        selected_view = {}
        if identifier == "index":
            if "view" in arguments:
                return json.dumps({"error": "Omit view when reading the evidence index."})
            text = "\n".join(self._index_references)
            field = "index"
            reference = None
        elif identifier in self._records:
            views = self._records[identifier]
            if type(view) is not int or not 1 <= view <= len(views):
                return json.dumps({"error": "That view is unavailable.", "view_count": len(views)})
            raw, reference = views[view - 1]
            if "view" in arguments or len(views) > 1:
                selected_view["view"] = view
            result = json.loads(raw)
            fields = {"result": raw}
            if isinstance(result, dict):
                fields.update({key: result[key] for key in _EVIDENCE_TEXT_FIELDS
                               if isinstance(result.get(key), str)})
            field = arguments.get("field", next(
                (key for key in _EVIDENCE_TEXT_FIELDS if fields.get(key)), "result",
            ))
            if not isinstance(field, str) or field not in fields:
                return json.dumps({"error": "That field is unavailable.", "fields": list(fields)})
            streams = result.get("output_pages") if isinstance(result, dict) else None
            stream = streams.get(field) if isinstance(streams, dict) else None
            if isinstance(stream, dict) and isinstance(stream.get("sha256"), str):
                page = read_tool_output(stream["sha256"], offset, limit)
                if page is None:
                    return json.dumps({"error": "The saved output is no longer available in this attempt."})
                if offset > page["total_chars"]:
                    return json.dumps({"error": "Offset is past the end of the evidence.",
                                       "total_chars": page["total_chars"]})
                return json.dumps({"id": identifier, "field": field, "offset": offset,
                                   **selected_view, **page, "reference": reference}, ensure_ascii=False)
            text = fields[field]
        else:
            return json.dumps({"error": "Unknown evidence id. Read index to find available evidence."})
        if offset > len(text):
            return json.dumps({"error": "Offset is past the end of the evidence.", "total_chars": len(text)})

        end = min(len(text), offset + limit)
        return json.dumps({
            "id": identifier, "field": field, "offset": offset, "total_chars": len(text), **selected_view,
            "next_offset": end if end < len(text) else None, "text": text[offset:end],
            **({"reference": reference} if reference is not None else {}),
        }, ensure_ascii=False)


def _source_read(name, arguments, result):
    if not isinstance(result, dict):
        return None
    if name == "editor" and arguments.get("command") in ("view", "view_symbol"):
        reading, text = result, result.get("content")
    elif name == "bash":
        reading, text = result.get("file_read"), result.get("stdout")
    else:
        return None
    if (not isinstance(reading, dict) or not isinstance(text, str)
            or not isinstance(reading.get("path"), str) or not isinstance(reading.get("file_sha256"), str)
            or type(reading.get("total_lines")) is not int or type(reading.get("eof")) is not bool
            or "actual_range" not in reading):
        return None
    span = reading["actual_range"]
    if span is not None and (not isinstance(span, list) or len(span) != 2
                             or any(type(line) is not int for line in span)):
        return None
    return reading


def _repeated_read_notice(reading, identifier, view, evidence_name):
    location = {key: reading[key] for key in ("path", "actual_range", "total_lines", "eof")}
    if reading.get("next_line") is not None:
        location["next_line"] = reading["next_line"]
    return json.dumps({
        **location, "evidence_id": identifier, "evidence_view": view, "new_lines": 0,
        "message": f"This source slice is unchanged and already saved. Use {evidence_name} with "
                   f"id {identifier} and view {view}, inspect a different range, or edit using the existing result.",
    }, ensure_ascii=False)


def _evidence_reference(identifier, name, arguments, result, fingerprint):
    reference = f"{identifier} {name} [{fingerprint[:12]}]"
    data = result if isinstance(result, dict) else {}
    if name == "editor":
        location = {key: arguments[key] for key in ("command", "path", "symbol", "view_range")
                    if key in arguments}
        location.update({key: data[key] for key in ("path", "symbol", "start_line", "end_line", "next_line",
                                                    "actual_range", "total_lines", "eof") if key in data})
        reference += " " + json.dumps(location, ensure_ascii=False)[:320]
        if isinstance(data.get("file_sha256"), str):
            reference += " file_sha256=" + data["file_sha256"][:16]
    elif name == "bash":
        reference += " command=" + json.dumps(arguments.get("command"), ensure_ascii=False)[:220]
        reference += f" exit_code={data.get('exit_code')}"
        reading = _source_read(name, arguments, data)
        if reading is not None:
            location = {key: reading[key] for key in ("path", "actual_range", "total_lines", "eof")}
            reference += " " + json.dumps(location, ensure_ascii=False)[:210]
        if data.get("output_pages"):
            reference += " (saved streams available by page)"

    if any(data.get(key) is True for key in ("truncated", "stdout_truncated", "stderr_truncated")):
        reference += " (tool output clipped)"
    fields = [(key, data[key]) for key in (*_EVIDENCE_TEXT_FIELDS, "error")
              if isinstance(data.get(key), str) and data[key]]
    if fields:
        key, text = fields[0]
        source_text = text
        streams = data.get("output_pages")
        stream = streams.get(key) if isinstance(streams, dict) else None
        if name == "bash" and key == "stdout" and isinstance(stream, dict):
            size = stream.get("total_chars")
            digest = stream.get("sha256")
            if type(size) is int and 0 < size <= 65536 and isinstance(digest, str):
                original = read_tool_output(digest, 0, size)
                if original is not None:
                    source_text = original["text"]
        symbols = _source_definitions(source_text) if key in ("content", "stdout") else ""
        if symbols:
            reference += f" {key} definitions (character offsets): " + symbols
        else:
            reference += f" {key} excerpt: " + json.dumps(text[:135], ensure_ascii=False)
    return reference[:700]


def _source_definitions(text):
    if len(text) > 65536:
        return ""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return ""
    offsets = [0, *(match.end() for match in finditer(r"\r\n?|\n", text))]
    definitions = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            definitions.append(f"{node.name[:40]}@{offsets[node.lineno - 1]}")
            if len(definitions) == 10:
                break
    return ", ".join(definitions)
'''


def polyglot_strategies(*, solve_calls: int = 2, improve_calls: int | None = 4,
                        workspace_solve_calls: int = 12) -> tuple[StrategySource, StrategySource]:
    """Create the initial solver and improver source revisions."""
    if type(solve_calls) is not int or not 1 <= solve_calls <= 64:
        raise ValueError("solve_calls must be an integer from 1 to 64.")
    if type(workspace_solve_calls) is not int or not 1 <= workspace_solve_calls <= 64:
        raise ValueError("workspace_solve_calls must be an integer from 1 to 64.")
    if improve_calls is not None and (type(improve_calls) is not int or not 1 <= improve_calls <= 64):
        raise ValueError("improve_calls must be None or an integer from 1 to 64.")
    return (
        StrategySource(
            "polyglot-solver", f"MAX_CALLS = {solve_calls}\nWORKSPACE_MAX_CALLS = {workspace_solve_calls}\n\n"
            + _COMMON + _TASK + _TASK_WORKSPACE,
        ),
        StrategySource("polyglot-improver", f"MAX_CALLS = {improve_calls}\n\n" + _COMMON + _IMPROVER + _EVIDENCE),
    )
