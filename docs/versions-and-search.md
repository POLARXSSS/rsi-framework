# 版本、提案与搜索

[项目首页](../README.md) · [Worker 初始化示例](workers-and-tools.md#docker-执行) · [运行记录](records-and-recovery.md)

## 策略和版本

- 任务策略的 `solve` 接收任务输入并给出结果。输入和返回值使用可表示为 JSON 的数据。
- 改进策略的 `propose` 接收父版本和开发反馈，生成一份提案，或者返回 `None` 表示本轮没有提案。
- `AgentVersion` 记录父版本及两种策略的具体修订。`Proposal` 可以替换任一策略或同时替换两种，省略的策略继承自父代。
- `StrategyRuntime` 从内存注册表运行策略，由父代的改进策略提出变更。子版本里的改进策略可以在后续轮次生成新的提案。

## 任务与改进工作单

构建带有工作单协议的 worker 镜像后，可以用 `runtime.run_task(version, task, log, assess=assess, assessor_id="orders-v1", experiment_id="dev")` 开启记录任务进展的流程。`task` 是从 `rsi_framework.core` 导入的 `TaskRequest`，包含 `task_id`、`goal`、`task_input`、可选的 `rules` 和 `output_format`。`assess(task, observation)` 由宿主提供，返回 `rsi_framework.effect_evidence.TaskAssessment`。可以附上预期结果和证据。任务输出和错误先保存，评估器出错时也保留原始观测。

任务策略用完 worker 作答时限时，框架保存原始错误及结构化超时原因，并直接判定该题为 `not_met`。模型服务、容器基础设施和评估器故障仍保留错误记录，分数保持未知。

任务策略可以定义 `solve_task(order)`，从 `order.task` 读目标和输入，从 `order.progress` 读同一案例的状态及最近验证通过的记录，从 `order.materials` 读同任务资料引用。宿主按同一实验与任务 ID 列出资料，用目标、规则、输出格式和输入区分同一案例。已通过的旧版本会提示复验。用 `order.history.get_task_run(run_id)` 读详情，或用 `order.history.read_task_run(run_id, field="observation")` 分页读取 `task`、`observation` 或 `assessment` 的原始 JSON。工作单同时列出工具和本轮资源限制。旧的 `solve(task_input)` 策略也可由 `run_task` 执行。

调用 `runtime.improve_task(log, run.run_id)`，改进策略从 `context.work_order` 收到该次真实执行的反馈、同任务历史进展、近期提案和已经通过的案例。目标由策略自己选择。若提交候选，提案必须附上 `ImprovementDecision`、理由和可验证的预期效果。决定包含希望改善的 `goal`、各范围的简短判断 `considered`、选定的 `targets`，以及可选的 `regression_run_ids`。工作单列出任务策略、宿主、记忆、工具和改进策略五个范围。策略可以选择一处或多处，也可以在需要更多证据时返回 `None`。宿主在归档前校验决定与复查引用，已归档决定可在改进记录里查看。

候选归档后可用 `runtime.verify_task_candidate(log, attempt_id, assess, assessor_id="orders-v1")` 复查原案例和同一任务规则下曾通过的案例。每次复查记录关联候选和已通过的基线。曾通过的案例重新执行时用完作答时限，或得到 `not_met` 判定，对应记录的 `regression` 为真。需要评估改进策略声明的预期效果时，可额外提供 `assess_effects`。这一入口执行候选的任务 worker。宿主源码的启用仍用下文的候选宿主启动入口。

对比改进策略本身时，可用 `runtime.evaluate_improvement_strategy(log, attempt_id, (), assess_effects)`。任务驱动的候选会让父代和子代的改进角色都收到这次原始任务反馈，并从同一份历史快照读取资料。

任务工作单及查询回复会随运行保存，可用 `runtime.replay_task_run(log, run.run_id)` 回放。改进工作单随对应的提案 worker 请求保存，可用现有的 `replay_worker_call` 回放。

## Git 归档

`GitVersionStore` 使用一个独立的裸 Git 仓库。每个版本有一个 Git 提交，包含 `task.py`、`improvement.py` 和 `version.json`，也可以包含版本化的工具清单、工具源码和宿主环境。Git 提交的父节点对应实际父代，同一父代可派生多个分支。框架版本 ID 与 Git 提交 ID 各自保留。读取时会校验版本、父提交和源码摘要。

从项目目录运行下面的 Python 示例。首次使用时调用 `initialize`，之后用 `GitVersionStore("agent-archive.git")` 重新打开。

```python
from rsi_framework.core import Proposal
from rsi_framework.git_store import GitVersionStore, StrategySource

store = GitVersionStore.initialize("agent-archive.git")
task = StrategySource("task", "def solve(task_input):\n    return task_input\n")
improver = StrategySource("improver", "def propose(context):\n    return None\n")
root = store.create_root(task, improver)

edited = StrategySource(
    "improver",
    "def propose(context):\n    # Placeholder for a new strategy\n    return None\n",
)
proposal = Proposal(
    root.version.version_id,
    "Save a new revision of the improvement strategy.",
    improvement_strategy=edited.reference,
)
child = store.create_child(proposal, improvement_source=edited)
restored = store.load(child.version.version_id)
assert restored.improvement_source == edited
print(root.commit, child.commit)
```

用 Git 查看谱系和改动。其中 `PARENT_COMMIT`、`CHILD_COMMIT` 是示例打印的两个 Git 提交 ID。

```powershell
git --git-dir=agent-archive.git log --all --graph --oneline
git --git-dir=agent-archive.git diff PARENT_COMMIT CHILD_COMMIT
```

重复保存同一个父代和同一组策略修订时，会返回首次归档的提交及其提案理由。归档读取返回源码文本和版本元数据。

## 多分支版本搜索

`rsi_framework.search.VersionTreeSearch` 在宿主上为一次搜索选择改进的父版本。开始两步给根版本提案机会。常规步骤从固定根沿现有子树用 UCT 逐层选择，最终扩展一个叶节点。默认每四步预留一次横向扩展，从有子版本、还有名额且最久未直接尝试的旧版本另开分支。节点的横向扩展名额随经过它的次数逐步增加，初始上限为两个子版本。预留步骤遇到没有合适的旧版本时走常规选择。用 `SearchPolicy` 调整根尝试次数、横向间隔和 UCT 的探索系数。

下面接续 Git 归档示例，用刚才归档的 `child` 演示录入一次结果。新搜索只认本账本录入的谱系，允许同一个 Git 归档另开独立搜索。

```python
from rsi_framework.search import VersionTreeSearch

search = VersionTreeSearch.create(store, "search.sqlite", root.version.version_id)
step = search.next_step()
assert step.parent_version_id == root.version.version_id
search.finish_step(step.step_id, child_version_id=child.version.version_id, reward=0.65)

print(search.stats(child.version.version_id))
print(search.best_version())
```

每次由调用方按 `step.parent_version_id` 归档候选，再传入归档版本 ID 和可选的 `[0, 1]` 回报。实际使用时，同一个搜索的回报需要来自共同评估口径。没有提案时调用 `finish_step(step.step_id)`。子版本已归档、评估仍待完成时，只传子版本 ID，后续用 `record_reward(step.step_id, reward)` 补记一次。没有回报的结果保持未知。UCT 的探索项使用访问数，空提案和同父重复版本也计入经过路径的访问数。`stats().reward` 是版本自身的分数，`stats().mean_reward` 来自该版本及其后代已录入的有效回报。完全未知的分支用 `0.5` 参与调度。

中断后用 `VersionTreeSearch(store, "search.sqlite")` 重新打开。`next_step()` 会返回同一个待完成步骤，`history()` 列出已完成步骤及其选择路径。由同一个调用方协调提案和评估，搜索账本保存步骤与回报。用预设 Git 补丁和模拟回报验证调度可运行 `python -B -m unittest discover -s tests -p test_search.py -v`。

### 自动执行并续跑一轮

`SearchRoundRunner` 串起选父、父版执行、改进与 Git 归档、候选复验、固定题组评分和回传。传入已有搜索、运行时、执行账本、开发工作单与评分题组即可。评分采用最终答案正确率，每道评分题用独立的历史范围。评分题组、执行账本和判定器标识绑定本次搜索。

```python
from rsi_framework.search_round import SearchRoundRunner

runner = SearchRoundRunner(
    search, runtime, log,
    experiment_id="dev", scoring_cases=score_cases,
    assess=assess, assessor_id="final-answer-v1", assess_effects=assess_effects,
)
round_result = runner.run_next(development_task)
print(round_result.search_result.reward)
```

程序重启后，用原 Git 归档、搜索账本、执行账本和同一评分配置重建 runner，然后调用 `runner.resume_pending()`。该方法继续原步骤，若所有轮次均已结算则返回 `None`。调用 `run_next(...)` 也优先继续待完成轮次，并沿用那一轮保存的开发工作单。每份搜索账本由同一台宿主上的一把进程锁保护，调用方通过 runner 协调该账本的阶段执行。

每轮选父时会同时保存后续阶段的计划 ID。已有计划沿用首次冻结的输入和证据。已经生成但尚未回传的回报保存在搜索账本的轮次记录中。恢复时提交同一步骤的同一回报，只计入一次。评估器抛出异常时，运行时保留已保存的原始观测供下一次恢复评估；评分中有无法判定的题时，子版本以未知回报入树。无提案、提案失败和重复子版本会结算尝试。需要使用与原标识相符的评估回调才能继续。

可用 `RSI_TEST_WORKER_IMAGE=rsi-framework-worker:local python3 -B -m unittest discover -s tests -p test_search_round.py -v` 验证实际中断和续跑。

## Git 补丁提案

这里使用一个预写改进策略演示补丁提交。它读取父代的 `task.py`，用 Python 标准库生成 unified diff，再把补丁和父版本 ID 一起返回。示例接续上文的 `store`、`task` 和 [Docker 示例中的 `runtime`](workers-and-tools.md#docker-执行)。

```python
from rsi_framework.core import PatchProposal

patch_improver = StrategySource("patch-improver", '''
from difflib import unified_diff
from rsi_framework.core import PatchProposal

def propose(context):
    before = context.sources.task
    after = before.replace("    return task_input\\n", "    return {'result': task_input}\\n")
    if before == after:
        return None
    patch = "".join(unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="a/task.py", tofile="b/task.py",
    ))
    return PatchProposal(context.parent.version_id, "Wrap the result.", patch)
''')
patch_parent = store.create_root(task, patch_improver)
proposal = runtime.propose(ImprovementContext(patch_parent.version))
assert isinstance(proposal, PatchProposal)
patched = store.create_child(proposal)
assert runtime.solve(patched.version, {"message": "RSI"}) == {
    "result": {"message": "RSI"},
}
```

宿主以指定的父版本为基线，在独立临时 Git 仓库的索引中应用补丁。策略文件 `task.py` 和 `improvement.py` 保持为同路径的普通 UTF-8 文本文件。注册工具和宿主环境的变更可同时加入补丁。应用成功后沿用 Git 归档的父子谱系。旧的策略引用提案仍可通过同一入口保存。

## 版本化宿主环境

调用 `create_root(..., environment=files)` 时，可传入由相对路径和文件字节组成的环境快照。也可以用 `read_environment(directory)` 从调用方指定的目录读取一份初始快照。快照内可包含宿主程序、配置、提示词、依赖声明等普通文件。改进策略通过补丁更新归档中的 `environment/` 树。文本和二进制文件都可以归档，生成二进制补丁时使用 `git diff --binary --no-renames`。环境文件的内容和可执行模式都会进入版本标识。

有环境快照的父代在执行有记录的改进时，策略可通过 `context.environment.list_files()` 分页查看文件名，通过 `context.environment.read_file(path)` 分页读取文件字节。接口返回 Base64 内容和下页偏移，宿主保存实际请求与回复，供执行回放使用。路径相对于快照根目录，生成补丁时给它加上 `environment/` 前缀。

候选宿主由调用方显式启动。用 `from rsi_framework.environment import launch_environment` 导入入口，传入已归档版本、新目录和启动命令，例如 `launch_environment(candidate, "run-candidate", [sys.executable, "-m", "candidate_host"])`。候选代码在新目录和独立进程中生效，原运行进程继续使用自己的版本。入口返回 `subprocess.Popen` 对象，供调用方管理进程。
