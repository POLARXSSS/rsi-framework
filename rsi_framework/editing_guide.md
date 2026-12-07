# Candidate workspace editing guide

Read the files relevant to the change you choose. You may edit any of these areas and combine changes in one proposal.

| Area | Files in the candidate workspace |
| --- | --- |
| `task_strategy` | `task.py` handles task input and produces the solution. |
| `host` | `environment/rsi_framework/` contains the versioned framework source. |
| `memory` | `improvement.py` chooses how to use history. The host history service is in `environment/rsi_framework/history_service.py`. |
| `tools` | `tools.json` declares tools. `tools/<name>.py` contains each implementation. |
| `improvement_strategy` | `improvement.py` decides what to change, how to use tools and when to submit. |

## Strategies

In `task.py`, `solve_task(order)` receives the task work order. Polyglot expects an object with a `files` map from editable paths to complete source text. Preserve the task's public interface.

The Polyglot task workspace contains the public starter files. The solver can use `task_read`, `task_write`, and `task_check` to revise a draft and run local checks during one task run. It can save its own test files under `checks/`. `task_check_output` reads additional output pages. Only the listed solution files are submitted. The external evaluator runs the official tests after submission.

In `improvement.py`, `propose(context)` receives the improvement work order. A task-driven proposal includes an improvement decision and a testable expected effect. The starter's model calls the submit tool with a goal, rationale, and targets. `workspace_patch()` then exports the candidate's actual changes. When a child runs, its archived strategy sources are used.

## Editing Python symbols

Use the editor's `view_symbol` with a candidate-relative `path` and a `symbol` such as `solve_task` or `Agent.propose`. To replace it, call `replace_symbol` with the same fields and the complete new declaration in `new_str`. You can still use the editor's text commands and Bash for other edits. A solution file mentioned in benchmark feedback belongs to the earlier evaluation. To change future answers, edit the strategy or another part of the candidate environment.

For text files, call `view` with just `command` and `path` to read the first page. If it returns `next_line=252`, call `view` with `view_range: [252, -1]` to continue through the end of the file. Ranges use inclusive line numbers starting at 1. For a paged symbol, use its returned `end_line` as the second number to stay within that definition.

## Host environment

Edit files under `environment/` to propose a host change. Git archives these files with the candidate. The caller starts the candidate host separately with `launch_environment` from `environment/rsi_framework/environment.py`.

## Memory

In `propose(context)`, `context.history` provides same-experiment queries when available. Use `list_attempts` and `read_attempt_evidence(attempt_id, field="model")` or `field="tools"` for proposal and tool evidence. Use `list_experiences`, `get_experience`, and `read_experience_evidence` for assessed effects. The signatures are in `environment/rsi_framework/core.py`.

For a completed solve, `read_task_run(run_id, field="trajectory")` lists the chronological event IDs. `read_task_run(run_id, field="event", event_id=...)` reads a particular event. Follow the page's `next_offset` to recover the full text. Check outputs are saved with stream names and byte offsets. Each output event includes readable `text` and exact `text_base64` for byte-for-byte recovery. Use `field="assessment"` for the independent evaluation. A wrong final answer still leaves a complete solution attempt for review.

An attempt can leave useful diagnostics even when it produces no child. Success and failure experiences are derived from evidence recorded when a candidate's declared effects are assessed.

## Tool registration

Add a tool declaration to the `tools` array in `tools.json` and create the matching `tools/<name>.py`. Existing entries show the expected format. Each declaration has a unique lowercase name starting with a letter, a description, roles (`task`, `improvement`, or both), and an object `parameters` schema with named, typed fields. The registry validates required fields, string `enum` and `minLength`, and array `items`, `minItems` and `maxItems` when present. Use a property description and validate in `run` when an argument applies only to one operation. A tool can set `"workspace": true` when its sole role is `improvement`. The Python source defines a top-level synchronous `run(arguments)` that takes one argument object and returns a JSON value.

Submit the declaration and implementation together. The child gets its own registered tools when it runs. Its Python strategy can call them through `call_tool(name, arguments)`. The starter improver sends tools registered for its role as model API function definitions. Call them by their registered names. The registry and schema validation are in `environment/rsi_framework/tools.py`.
