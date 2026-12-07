# RSI Framework

框架使用 Python 标准库和本机 Git。当前用 Python 3.14 和 Git for Windows 2.46 验证。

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

## Docker 执行

在项目目录构建 worker 镜像。

```sh
docker build -t rsi-framework-worker:local .
```

5090 服务器可使用 AWS Public ECR 的 Python 基础镜像。

```sh
docker build --build-arg PYTHON_IMAGE=public.ecr.aws/docker/library/python:3.12-slim \
  -t rsi-framework-worker:local .
```

继续使用上面的归档示例，可以在两个临时容器里调用任务策略和改进策略。

```python
from rsi_framework.core import ImprovementContext
from rsi_framework.docker_runtime import DockerStrategyRuntime

runtime = DockerStrategyRuntime(store)
assert runtime.solve(child.version, {"message": "RSI"}) == {"message": "RSI"}
assert runtime.propose(ImprovementContext(child.version)) is None
```

每次调用使用一个新容器。任务文件需定义 `solve(task_input)`。改进文件需定义 `propose(context)`，并返回 `PatchProposal`、`Proposal` 或 `None`。Docker 执行层把实际父代的两份源码填入 `context.sources.task` 和 `context.sources.improvement`，供改进策略生成补丁。候选可使用同一文件内的代码、Python 标准库和 `rsi_framework.core`。

默认容器关闭网络，使用只读根文件系统和非 root 用户，限制为 1 个 CPU、256 MiB 内存和 64 个进程。宿主使用 15 秒运行超时，默认限制 stdout、stderr 各 128 KiB，并在运行结束后删除容器。策略日志写入 stderr，任务结果和提案通过 JSON 返回。评测任务和采用版本的规则属于后续步骤。

## vLLM 与 Polyglot 小批实验

用支持模型桥的新版 worker。vLLM 在宿主的数字回环地址提供 OpenAI 兼容接口，宿主创建 `VLLMClient` 并传给 `DockerStrategyRuntime(..., model=client)`。策略通过 `rsi_framework.model.chat()` 请求推理，worker 保持断网。任务与改进入口分别用 `run_task()`、`improve_task()`。客户端固定模型和采样配置，模型调用有单独的计数上限。发送前先保存请求消息和启动时间，再补记回复、结束原因、token 用量、响应 ID 与用时。若进程在回复前退出，账本保留待完成的请求。回放使用已经保存的回复。

Polyglot 解题策略记录每次作答的 JSON 解析结果。原始回复保存在模型调用账本，执行观测中的 `polyglot_reply_parse` 事件保存作答序号、回复 ID、结束原因、解析错误及位置。即使重试通过，前一次诊断仍会进入对应开发题的改进反馈 `reply_diagnostics`。诊断随任务轨迹回放，供改进角色决定后续如何调整策略。

`PolyglotDataset` 固定 Aider Polyglot 版本 `7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f` 与官方 ZIP 的摘要。可加载六门语言的 225 道题。当前 pilot 判题器支持 Python，使用服务器缓存的 DGM 评测镜像运行官方原始测试。策略拿到题面及允许编辑的起始源码，通过一次最终文件提交接受评估。开发题、搜索评分题和留出题应放在不同组，同一题目的不同语言版本也不能跨组。

Polyglot 初始根版本随 Git 归档 `environment/rsi_framework/` 下的框架源码。改进角色收到源码位置，可以用 Editor 分段查看或用 Bash 按需阅读。`environment/rsi_framework/editing_guide.md` 说明五个可编辑范围、历史查询、工具注册和宿主启动方式。初始工具仍为 Editor 和 Bash，改进策略会将当前版本为改进角色注册的工具放入模型清单。模型可用 `{"action":"call_tool","tool":"名称","arguments":{}}` 调用其中任何一个。宿主源码的变更归档后由调用方单独启动候选宿主。

5090 上 vLLM 通过 Slurm 分配 GPU。先用已启动的本机服务地址和 `/v1/models` 中返回的 served model ID。以下是小批实验的调用方式，请替换示例端口和新建的输出路径。

小批实验默认每个 worker 有 600 秒执行时限，每次模型回复最多生成 16,384 token，对齐 Meta HyperAgents 的 Polyglot 作答预算。本入口的解题和改进 worker 共用此配置。单次 vLLM HTTP 超时也设为 600 秒，以容纳较长的非流式回复。可通过 `--worker-timeout`、`--max-tokens` 和 `--model-timeout` 分别覆盖这些设置。输入和输出共用 vLLM 启动时配置的上下文窗口。 [HyperAgents 作答入口](https://github.com/facebookresearch/HyperAgents/blob/59a68f672dfb92c74aeb7e61535d776fb36e172d/domains/polyglot/harness.py#L109-L122) · [模型输出配置](https://github.com/facebookresearch/HyperAgents/blob/59a68f672dfb92c74aeb7e61535d776fb36e172d/agent/llm.py#L11-L40)

```sh
python3 -B -m rsi_framework.polyglot_pilot \
  --archive /data/miaojiangbei/dgm-local-polyglot/upstream/polyglot-benchmark.zip \
  --directory /data/miaojiangbei/rsi-experiments/polyglot-pilot/run \
  --endpoint http://127.0.0.1:48447/v1 --model Qwen3.5-9B \
  --model-revision 460979c3d11864dd16408d860ac930a360a2fac2 \
  --development python__dominoes --score python__proverb python__transpose \
  --holdout python__wordy
```

`manifest.json` 保存模型、数据、镜像、用例划分和预算。`evidence.json` 汇总父版评分、改进尝试、候选复验和评分，以及一次原样提交起始源码的失败对照。可以用每条记录的运行 ID 和提交在执行账本、搜索账本与 Git 仓库定位原始证据。评估记录保存解答与测试文件摘要、判题镜像、命令、退出状态、时长、有界输出及可解析的通过和失败数量、失败测试名。长输出会标记截断。留出题只写入清单，留给最终测量。

## Polyglot 单轨 20 轮实验

[实验清单](experiments/polyglot-write-test-repair20.json) 记录了 seed 29、开发题顺序、评分与留出划分、模型版本、镜像摘要和检查点。本次 Slurm 排程包含搜索及搜索成功后的检查点冻结。清单记录的是提交时的配置和一次队列状态快照。

新版 Polyglot 解答器在每道题的独立工作区里写代码、运行自测、修订并提交。正式评测在最终提交后独立运行，即使答案未通过，这次作答也可以正常结束。改进器按 `run_id` 用 `read_task_run(field="trajectory")` 查阅事件索引，再用 `field="event"` 和 `event_id` 分页查看代码修订、自测输出和模型交互，随后自行决定是否提交候选。

改进器在候选工作区读取源码时，同一路径与文件内容 SHA-256 共用一个 `evidence_id`。不同读取片段通过 `view` 区分。读到相同的文件末尾时，复用已保存的片段并记录零新增行。

## Git 补丁提案

这里使用一个预写改进策略演示补丁提交。它读取父代的 `task.py`，用 Python 标准库生成 unified diff，再把补丁和父版本 ID 一起返回。示例接续前面的 `store`、`task` 和 `runtime`。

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

## 版本工具清单与注册

未传工具清单时，初始版本沿用空清单。宿主通过 `runtime.tool_catalog(version, "task")` 或 `runtime.tool_catalog(version, "improvement")` 获得该角色的工具名、用途和输入参数，适合直接用于以后给模型提供的工具清单。对应的容器执行中，策略可从 `rsi_framework.tools` 导入 `list_tools()` 和 `call_tool(name, arguments)`。

改进策略可以在同一份 `PatchProposal` 中添加或修改 `tools.json` 及其对应的 `tools/<name>.py`。如要移除某个工具，同时从清单和源码中移除。清单形如 `{"tools": [...]}`，每项声明 `name`、`description`、`roles` 和 `parameters`。工具名以小写英文字母开头，之后可用小写英文字母、数字和下划线。 `roles` 可包含 `task` 和 `improvement`。 `parameters` 使用对象参数描述，支持字段类型、`required` 和 `additionalProperties`。源码提供 `def run(arguments):`，接收参数对象，返回可表示为 JSON 的值。

改进策略可用 `context.sources.tool_manifest` 和 `context.sources.tools` 读取当前版本的清单文本及工具源码，供构造补丁。首次注册时使用新增文件的 diff。宿主在登记候选版本前检查名称、角色、参数描述、源码和入口。登记成功后，新工具随子版本生效，由容器执行。已有父代沿用自己的工具清单。执行记录会冻结本轮收到的工具声明和源码，回放时使用原版本和镜像。

### 根版本的 editor 和 Bash

用 `create_root(task, improver, tools=starter_tools())` 创建带两个基础工具的根版本，`starter_tools` 由 `rsi_framework.starter_tools` 提供。两项工具均预装给改进角色，声明与源码归档在根版本的 `tools.json` 和 `tools/` 中。改进角色可随提案编辑这两个工具，也可注册新的工具。需要共用候选工作区的工具，在清单中声明 `"workspace": true` 和 `"roles": ["improvement"]`。

- `editor` 支持 `view`、`view_symbol`、`replace_symbol`、`create`、`str_replace`、`insert`、`undo_edit`。路径相对于候选工作区，`.` 表示根目录。Python 符号操作使用 `path` 和 `symbol`，例如 `task.py` 中的 `solve_task` 或类中的 `Agent.propose`。替换符号时把同名的新定义放入 `new_str`。文本替换要求旧片段唯一匹配。
- `bash` 接受 `command`，从同一个工作区根目录启动非交互的 Bash，返回退出码、标准输出、标准错误与超时状态。调用之间共享文件，每次启动独立的 shell，单次命令上限为 8 秒，每路输出最多保留 32 KiB。框架的整轮执行时限也同时生效。

Polyglot 初始改进器通过 `chat(messages, tools=definitions, tool_choice="required")` 发起结构化工具调用。每个结果按工具调用 ID 回传。用 `rsi_submit` 提交当前工作区的改动和预期目标，或用 `rsi_skip` 结束本次尝试。

工作区从选中父版的策略、工具和宿主快照复制，在每次改进容器中创建。用 `rsi_framework.workspace.workspace_patch()` 读取 `task.py`、`improvement.py`、`tools.json`、`tools/` 与 `environment/` 相对父版的改动，再按现有方式返回 `PatchProposal`。这里只导出补丁，父版本与正式 Git 归档仍由宿主按原规则处理。工作区使用 32 MiB 临时文件系统，初始快照与请求合计须符合 1 MiB 的现有 worker 请求上限。回放会以同一父版快照重新创建工作区。

```python
from rsi_framework.core import PatchProposal
from rsi_framework.tools import call_tool
from rsi_framework.workspace import workspace_patch

def propose(context):
    call_tool("editor", {
        "command": "str_replace", "path": "task.py",
        "old_str": "return value + 1", "new_str": "return value + 2",
    })
    checked = call_tool("bash", {"command": "python -c 'import task; assert task.solve(3) == 5'"})
    if checked["exit_code"] == 0:
        return PatchProposal(context.parent.version_id, "Update the task rule", workspace_patch())
    return None
```

本例用于通用改进尝试。从任务工作单发起的提案还需照常附上改进决定和预期效果。构建新版 worker 后，可运行 `RSI_TEST_WORKER_IMAGE=rsi-framework-worker:local python3 -B -m unittest discover -s tests -p test_starter_tools.py -v` 验证两个工具和归档回放。

## 工具调用记录与逐次比对

支持工具记录的 worker 会在任务工作单、改进尝试和父子对照中记录每次 `call_tool()` 的开始与结束。事件包含调用序号、工具名、工具实现和声明的版本摘要、参数、结果或异常。结束事件另有耗时。工具证据由容器上报，宿主接收后立即落盘，因此即使工具或策略抛错，已接收的事件也能查看。

用 `log.tool_events(call_id)` 查看改进或对照 worker 的事件，用 `log.tool_events(run_id, task_run=True)` 查看任务工作单的事件。参数和返回值记录 SHA-256 及字节数。按 worker 传输格式编码后在 12 KiB 以内的值完整保存。更大的值用 `truncated: true` 标记，保存紧凑 JSON 的首尾片段，每段最多 1024 字节。每轮最多完整记录 32 次调用，达到上限后会登记标记，工具仍按原逻辑继续运行。

`replay_worker_call(...)`、`replay_evaluation(...)` 和 `replay_task_run(...)` 会用原镜像和版本重新执行工具，再按事件顺序核对。 `tool_matches` 表示工具记录是否一致，`tool_difference` 给出第一个差异的事件序号、类型和两边的证据。即使最终任务输出相同，中间工具结果不同也会使整体 `matches` 为 `False`。耗时仅供观察。记录达上限或调用未结束时，比较会报告证据不完整。旧 worker 的执行仍可回放，`tool_matches` 为 `None`。

## 版本化宿主环境

调用 `create_root(..., environment=files)` 时，可传入由相对路径和文件字节组成的环境快照。也可以用 `read_environment(directory)` 从调用方指定的目录读取一份初始快照。快照内可包含宿主程序、配置、提示词、依赖声明等普通文件。改进策略通过补丁更新归档中的 `environment/` 树。文本和二进制文件都可以归档，生成二进制补丁时使用 `git diff --binary --no-renames`。环境文件的内容和可执行模式都会进入版本标识。

有环境快照的父代在执行有记录的改进时，策略可通过 `context.environment.list_files()` 分页查看文件名，通过 `context.environment.read_file(path)` 分页读取文件字节。接口返回 Base64 内容和下页偏移，宿主保存实际请求与回复，供执行回放使用。路径相对于快照根目录，生成补丁时给它加上 `environment/` 前缀。

候选宿主由调用方显式启动。用 `from rsi_framework.environment import launch_environment` 导入入口，传入已归档版本、新目录和启动命令，例如 `launch_environment(candidate, "run-candidate", [sys.executable, "-m", "candidate_host"])`。候选代码在新目录和独立进程中生效，原运行进程继续使用自己的版本。入口返回 `subprocess.Popen` 对象，供调用方管理进程。

## SQLite 运行记录

对指定父版本执行一次改进尝试时，可以用 `attempt_improvement` 自动保存运行记录。示例接续前面的 `runtime` 和 `patch_parent`。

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

宿主通过容器的标准输入和输出传递查询及回答，数据库由宿主读取。每次改进尝试最多接受 8 次查询，单次列表最多 20 条，单次响应最多 128 KiB。宿主将每次接收的查询和准备返回的内容按顺序写入 `history_queries`，即使尝试最后失败也可通过 `log.history_exchanges(attempt_id)` 查看。单独调用 `runtime.propose(...)` 时，新版 worker 的 `context.history` 为 `None`。旧版 worker 仍可处理原有的单次 JSON 调用。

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
