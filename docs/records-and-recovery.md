# 运行记录、经验与续跑

[项目首页](../README.md) · [版本与提案](versions-and-search.md) · [Worker 与工具](workers-and-tools.md)

## SQLite 运行记录

对指定父版本执行一次改进尝试时，可以用 `attempt_improvement` 自动保存运行记录。示例接续 [Docker 示例中的 `runtime`](workers-and-tools.md#docker-执行)和[补丁示例中的 `patch_parent`](versions-and-search.md#git-补丁提案)。

```python
from rsi_framework.attempt_log import AttemptLog, AttemptStatus

log = AttemptLog("data/attempts.sqlite3")
run = runtime.attempt_improvement(ImprovementContext(patch_parent.version), log)
print(run.attempt_id, run.status.value, run.duration_ms, run.child_version_id)

rejected = log.list_attempts(
    parent_version_id=patch_parent.version.version_id,
    status=AttemptStatus.PATCH_REJECTED,
)
```

每条记录保存尝试 ID、父版本、起止时间、耗时、完整提案及错误信息。成功归档时还记录子版本 ID 和 Git 提交。终态包括 `no_proposal`、`execution_failed`、`patch_rejected`、`archive_failed` 和 `archived`。记录的是一次显式指定父版本的操作，可供之后选定的迭代算法查询。

若宿主进程在写入 Git 后、登记结果前中止，可调用 `runtime.reconcile_archive(log, attempt_id)` 恢复已有的归档结果。补记时耗时为空。尚未归档的中断记录保留 `running` 状态，供后续排查。

## 单题作答轨迹

新版 Polyglot 解答器在独立题目工作区内草拟代码、运行自测、修订并提交。宿主以同一个 `run_id` 保存代码修订、测试命令、完整输出、模型交互、最终提交和正式判定。答案未通过时，仍能正常保存已完成的作答。

改进器用 `read_task_run(run_id, field="trajectory")` 获取事件索引，再用 `field="event"` 和 `event_id` 查阅某步原始记录。长事件使用 `next_offset` 翻页。测试输出同时保存可读文本与字节数据。改进器结合这些证据，自行决定提交候选或跳过。

## 从已完成阶段继续执行

任务工作单、提案归档、父子对照及候选回归验证会在执行前记录恢复计划。计划固定相关 Git 提交、实际 worker 镜像、运行限制、输入及只读历史快照。候选回归验证同时登记要执行的用例和各自的基线。快照文件保存在 SQLite 数据库旁边的 `<数据库文件名>.recovery/`，与数据库一起保存。

用 `RecoveryStore(log).list_pending()` 查看待完成计划，用 `RecoveryStore(log).stages(plan_id)` 查看每个阶段及其物理执行 ID。调用 `runtime.resume_run(log, plan_id, assess=assess, assessor_id="orders-v1")` 手动恢复。需要效果评估的候选工作单同时传入 `assess_effects`。纯归档可以省略评估器。

续跑复用已经落盘的任务结果、提案和判定。等待执行的阶段使用原来的输入和历史视图，原 worker 没有提交结果时会保留中断记录并分配新的物理执行 ID。评估器抛错后可用原观测补判。已记录的评估器错误及其后续判定均可追溯。

计划按同一宿主上的进程锁防止重复接管。需要补跑容器时，框架检查原始镜像、宿主源码及运行限制。由 `launch_environment` 启动的宿主也会将其 Git 提交登记到计划。重放入口用于核对旧结果，手动恢复入口负责补完计划。

手动续跑适用于创建了恢复计划的运行。升级前的记录仍可按原来的归档补记、回放和重评接口处理。

## 改进策略按需查询历史

使用新版 worker 镜像和 `runtime.attempt_improvement(..., log, experiment_id="dev-run")` 时，容器里的改进策略可以调用 `context.history.list_attempts(...)` 按父版本和状态查询摘要，再用 `context.history.get_attempt(attempt_id)` 查看具体记录及提案。省略父版本筛选时，可以查同一实验里其他父版本的记录。宿主在容器启动前固定本轮的只读快照，只开放其中同一实验已经结束的尝试。未指定实验的旧记录和新记录属于默认实验。宿主的管理接口可以跨实验查询。

下面的示例接续前面的 `store`、`task`、`runtime` 和 `log`。第一次运行留下历史，第二次运行在同一个容器里查询列表和详情。

```python
history_reader = StrategySource("history-reader", '''
def propose(context):
    if context.history is None:
        return None
    previous = context.history.list_attempts(
        parent_version_id=context.parent.version_id,
        status="no_proposal",
        limit=3,
    )
    if previous:
        record = context.history.get_attempt(previous[0]["attempt_id"])
        print(record["status"], record["duration_ms"])
    return None
''')
history_parent = store.create_root(task, history_reader)
runtime.attempt_improvement(ImprovementContext(history_parent.version), log)
latest = runtime.attempt_improvement(ImprovementContext(history_parent.version), log)
for exchange in log.history_exchanges(latest.attempt_id):
    print(exchange.sequence, exchange.request["method"], exchange.response)
```

宿主通过容器的标准输入和输出传递查询及回答，数据库由宿主读取。每次改进尝试最多接受 8 次普通历史查询，单次列表最多 20 条，单次普通历史响应最多 128 KiB。单题轨迹索引和事件分页有单独的作用域与分页约束。宿主保存历史查询与响应，即使尝试最后失败也可通过 `log.history_exchanges(attempt_id)` 查看。单独调用 `runtime.propose(...)` 时，新版 worker 的 `context.history` 为 `None`。旧版 worker 仍可处理原有的单次 JSON 调用。

需要查看大补丁时，先调用 `get_attempt(attempt_id)`。完整详情超出响应上限时，返回值会标记 `detail_truncated=True`，同时保留版本、状态、时间和提案摘要。有补丁的记录还会给出 `patch_preview`，包含 `text`、`offset`、`next_offset` 和 `total_chars`。补丁预览放在独立字段。只有完整详情才会在 `proposal.patch` 中给出整份补丁。

可以用 `context.history.read_attempt_text(attempt_id, field="patch", offset=preview["next_offset"])` 继续读取。每段都返回同样的偏移字段。把各段 `text` 顺序拼接即可还原原文，`next_offset=None` 表示到达结尾。也可以从 `offset=0` 开始分段读取 `rationale` 或 `error_message`。偏移以 Python Unicode 字符为单位，宿主根据最终 JSON 的 UTF-8 字节大小限制每段。每次取一段计为一次查询。

近期未归档的提案若留有模型回复、工具事件或宿主错误，改进工作单的 `previous_improvements` 和查询 `get_attempt` 会给出诊断摘要。需要细查时，用 `context.history.read_attempt_evidence(attempt_id, field="model")` 或 `field="tools"` 分页读取最近一次已完成提案执行的模型回复或工具事件。把各页的 `text` 拼接后可按 JSON 数组读取。两种查询均限定在本轮冻结的同实验历史中，旧记录会返回当时实际留存的内容。

## 根据真实执行生成经验

改进策略可以在 `PatchProposal` 或 `Proposal` 的 `expected_effects` 中声明预期。每条 `ExpectedEffect` 指明效果 ID、范围、目标和可核对的达成标准。范围可以用 `task` 表示目标任务，用 `local` 表示局部步骤，也可以自定义。预期随改进尝试保存，同一 Git 子版本可以对应不同尝试声明的不同预期。

下面的示例接续前面的 `store`、`task`、`patch_improver`、`runtime` 和 `log`。它给前面的补丁策略加上一个预期，再实际执行父代和子代，让宿主提供的 `assess` 根据真实输出给出判定。

```python
from rsi_framework.effect_evidence import EffectAssessment, EffectVerdict

effect_improver = StrategySource("effect-improver", patch_improver.source.replace(
    'return PatchProposal(context.parent.version_id, "Wrap the result.", patch)',
    '''
    from rsi_framework.core import ExpectedEffect
    effect = ExpectedEffect("wrapped-result", "task", "Result shape", "Return an object with a result field.")
    return PatchProposal(context.parent.version_id, "Wrap the result.", patch, (effect,))
'''.strip(),
))
effect_parent = store.create_root(task, effect_improver)
attempt = runtime.attempt_improvement(ImprovementContext(effect_parent.version), log)
assert log.effect_assessments(attempt.attempt_id) == ()


def assess(effects, child, parent):
    if child.error is not None:
        verdict = EffectVerdict.INCONCLUSIVE
        observation = "The child failed to execute."
    else:
        met = isinstance(child.output, dict) and "result" in child.output
        verdict = EffectVerdict.MET if met else EffectVerdict.NOT_MET
        observation = "The result field was present." if met else "The result field was missing."
    return [EffectAssessment(effects[0].effect_id, verdict, observation, {
        "child_output": child.output,
        "child_error": child.error,
        "parent_output": parent.output,
    })]


verified = runtime.evaluate_improvement(
    log, attempt.attempt_id, {"message": "RSI"}, assess, compare_parent=True,
)
assert verified[0].experience_kind == "success"
```

`met` 产生成功经验，`not_met` 产生失败经验，`inconclusive` 只保留验证记录。评估方可以只报告这次确实观察到的预期，其余预期继续等待证据。内置入口先保存父子版本的原始任务输出、耗时或执行错误，再把独立副本交给评估器。评估器抛错或返回无效报告时，执行记录会标为 `assessor_failed`，保存错误类型和消息，原始观测仍可查看。这种状态没有对应的效果判定或经验，原异常也会返回给调用方。

用 `log.evaluation_runs(attempt_id)` 查看执行 ID、状态和评估器错误，再用 `log.execution_observations(attempt_id, execution_id)` 读取这一轮的原始观测。`observed` 表示观测已保存，评估结果仍待登记。`completed` 表示判定已落盘。

通过外部任务执行器验证时，宿主可用 `log.record_effect_execution(...)` 提交执行 ID、准确的子版本 ID、判定和证据。同一执行 ID 的相同报告可以重试，冲突报告会被拒绝。不同执行的相反结果分别保留。宿主可用 `log.effect_assessments(attempt_id)` 查看全部验证证据，用 `log.list_experiences(...)` 查看已有明确结论的经验。容器里的改进策略可用 `context.history.list_experiences(scope="local", kind="failure")` 查询失败经验的摘要。

## 同一实验内的经验详情

给同一实验的改进尝试传入相同的 `experiment_id`，例如 `dev-run`。改进策略可以从 `context.history.list_experiences()` 看到该实验不同父版本的成功和失败摘要。按父版本过滤可以进一步缩小结果。已归档候选的父子对照会沿用该尝试的实验，且双方共享同一份可读快照。

改进策略自行选择筛选条件和要读的材料。比如用 `list_experiences(scope="local", kind="failure", limit=3)` 从最新的三条局部失败经验开始，再用同样的筛选条件和 `offset=3` 取下一页。偏移量按筛选后的记录计算，页内按判定记录时间从新到旧排列。返回条数少于本页 `limit` 时已到末尾。每翻一页计一次历史查询。

摘要提供 `attempt_id`、`execution_id` 和 `effect_id`。把三者交给 `context.history.get_experience(...)`，即可查看该预期的目标和标准、判定和观察、原始执行 ID、可查的 worker 运行条件及证据预览。同一份观测的再次判定会有不同的判定执行 ID，并指向同一个原始执行 ID。

`context.history.read_experience_evidence(..., offset=0, limit=4096)` 返回该条判定所引用的证据 JSON 片段。若 `next_offset` 有值，可继续取下一段并拼接 `text`。列表、详情、补丁和证据分页使用同一个实验范围检查。运行结束后新增的经验会进入下一次快照，回放仍返回第一次执行时记录的回复。

## 重新判定与执行回放

`attempt_improvement` 和内置的 `evaluate_improvement` 在启动容器前记录实际 Git 提交、Docker 镜像 ID、运行限制和送给 worker 的完整 JSON 请求，包含任务输入或改进上下文。容器结束后登记返回结果或错误。对照执行时，父子使用同一个镜像 ID，传入同一份冻结的任务输入。

下例接续前面的 `attempt`、`verified`、`log`、`runtime` 和 `assess`。

```python
execution_id = verified[0].execution_id
proposal_call = next(call for call in log.worker_calls(attempt.attempt_id) if call.phase == "proposal")
proposal_replay = runtime.replay_worker_call(log, proposal_call.call_id)
task_replays = runtime.replay_evaluation(log, attempt.attempt_id, execution_id)
print(proposal_replay)
for result in task_replays:
    print(result)

updated = runtime.reassess_evaluation(
    log, attempt.attempt_id, execution_id, assess, assessor_id="example-assessor-v2",
)
assert updated[0].source_execution_id == execution_id
```

回放会重新启动容器。改进策略的历史请求逐条与旧记录核对，复用当时的回复或宿主的拒绝记录。调用顺序、条件或次数发生变化会报告差异。比较包含输出或错误，耗时单独看。回放结果直接返回给调用方，原 Git 归档和 SQLite 记录保持原样。

重新判定直接读取原始观测，产生关联原执行 ID 的新判定，原结果和原错误都可追溯。做统计时可按 `source_execution_id` 识别同一份观测的多次判定。

新记录支持执行回放。老记录有原始父子观测时可以重新判定。重新执行需要能取得对应的 Git 提交和原 worker 镜像。当前可回放的工具交互是宿主提供的历史查询。未记录的随机性、时钟和宿主负载仍可能导致结果变化。

## 改进策略对照与步骤追踪

`runtime.evaluate_improvement_strategy(log, attempt_id, development_feedback, assess)` 验证已归档改进中的预期。框架用同一镜像、运行限制、开发反馈和一份只读历史快照，分别执行真正的父子 `propose()`。两代各自使用版本标识和源码，可以提出不同查询。宿主保存各自的查询、回复和补丁校验结果。Git 在临时索引中检查统一 diff 是否能应用，版本归档里不会生成孙代。

评估器收到的父子观测中，`operation` 为 `propose`，`output` 保存原始提案，`history_queries` 统计已记录的请求，`patch_status` 区分 `applied`、`rejected`、`not_applicable` 和校验出错的 `error`。如果 worker 在提交提案前出错，观测保留 `error` 及已采集的事件，`patch_status` 为空。目标任务继续用 `evaluate_improvement(..., trace=True)` 执行 `solve()` 并采集步骤。

策略可以用 `from rsi_framework.tracing import trace_step` 声明步骤。例如在 `propose(context)` 内，先用 `with trace_step("筛选历史", {"limit": 3}) as output:` 包住步骤，再把可序列化的中间产物写入 `output`，如 `output["matched"] = len(records)`。容器发送步骤开始、完成或异常以及局部耗时。每次最多采集 32 个步骤，每帧最多 8 KiB，过大的数据字段会被省略并标记原因。结果和历史请求仍受原 stdout 结果限额。

宿主给事件附加来源。查询、容器和补丁校验的边界是 `host`，策略显式报告的输入、中间产物和耗时是 `strategy`。验证局部预期时，评估器可以用宿主事件或独立可复核的产物作为证据。只拿到无法核实的自报数据时，可以报告证据不足。原始追踪先写入 SQLite，再交给评估器副本。

用 `log.worker_calls(attempt_id, execution_id=execution_id)` 找到父子 worker 调用，再用 `log.worker_trace(call_id)` 和 `log.worker_history_exchanges(call_id)` 查看事件与各自的查询记录。带追踪的回放会核对策略事件和查询顺序，并重新执行适用的补丁校验，分别给出 `trace_matches` 和 `patch_matches`。耗时可单独比较。
