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

In `improvement.py`, `propose(context)` receives the improvement work order. A task-driven proposal includes an improvement decision and a testable expected effect. The starter's model submits a goal, rationale, and targets. `workspace_patch()` then exports the candidate's actual changes. When a child runs, its archived strategy sources are used.

## Host environment

Edit files under `environment/` to propose a host change. Git archives these files with the candidate. The caller starts the candidate host separately with `launch_environment` from `environment/rsi_framework/environment.py`.

## Memory

In `propose(context)`, `context.history` provides same-experiment queries when available. Use `list_attempts` and `read_attempt_evidence(attempt_id, field="model")` or `field="tools"` for proposal and tool evidence. Use `list_experiences`, `get_experience`, and `read_experience_evidence` for assessed effects. The signatures are in `environment/rsi_framework/core.py`.

An attempt can leave useful diagnostics even when it produces no child. Success and failure experiences are derived from evidence recorded when a candidate's declared effects are assessed.

## Tool registration

Add a tool declaration to the `tools` array in `tools.json` and create the matching `tools/<name>.py`. Existing entries show the expected format. Each declaration has a unique lowercase name starting with a letter, a description, roles (`task`, `improvement`, or both), and a flat object `parameters` schema. A tool can set `"workspace": true` when its sole role is `improvement`. The Python source defines a top-level synchronous `run(arguments)` that takes one argument object and returns a JSON value.

Submit the declaration and implementation together. The child gets its own registered tools when it runs. Its Python strategy can call them through `call_tool(name, arguments)`. The starter improver presents the tools registered for its role to the model and accepts a JSON action of the form `{"action": "call_tool", "tool": "name", "arguments": {}}`. The registry and schema validation are in `environment/rsi_framework/tools.py`.
