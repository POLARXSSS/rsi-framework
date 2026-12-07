# Worker、模型与工具

[项目首页](../README.md) · [版本与提案](versions-and-search.md) · [正式实验复跑](reproduce-polyglot.md)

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

接着使用 [Git 归档示例中的 `store` 和 `child`](versions-and-search.md#git-归档)，在两个临时容器里调用任务策略和改进策略。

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

Polyglot 初始根版本随 Git 归档 `environment/rsi_framework/` 下的框架源码。改进角色收到源码位置，可以用 Editor 分段查看或用 Bash 按需阅读。[编辑指南](../rsi_framework/editing_guide.md)说明五个可编辑范围、历史查询、工具注册和宿主启动方式。改进策略会把当前版本为改进角色注册的工具放入模型清单，并通过结构化工具调用执行。宿主源码的变更归档后由调用方单独启动候选宿主。

5090 上 vLLM 通过 Slurm 分配 GPU。先用已启动的本机服务地址和 `/v1/models` 中返回的 served model ID。以下是小批实验的调用方式，请替换示例端口和新建的输出路径。

小批实验默认每个 worker 有 600 秒执行时限，每次模型回复最多生成 16,384 token，对齐 Meta HyperAgents 的 Polyglot 作答预算。本入口的解题和改进 worker 共用此配置。单次 vLLM HTTP 超时也设为 600 秒，以容纳较长的非流式回复。可通过 `--worker-timeout`、`--max-tokens` 和 `--model-timeout` 分别覆盖这些设置。输入和输出共用 vLLM 启动时配置的上下文窗口。 [HyperAgents 作答入口](https://github.com/facebookresearch/HyperAgents/blob/59a68f672dfb92c74aeb7e61535d776fb36e172d/domains/polyglot/harness.py#L109-L122) · [模型输出配置](https://github.com/facebookresearch/HyperAgents/blob/59a68f672dfb92c74aeb7e61535d776fb36e172d/agent/llm.py#L11-L40)

```sh
python3 -B -m rsi_framework.polyglot_pilot \
  --archive .repro/polyglot-benchmark.zip \
  --directory runs/polyglot-pilot \
  --endpoint http://127.0.0.1:48447/v1 --model Qwen3.5-9B \
  --model-revision 460979c3d11864dd16408d860ac930a360a2fac2 \
  --development python__dominoes --score python__proverb python__transpose \
  --holdout python__wordy
```

`manifest.json` 保存模型、数据、镜像、用例划分和预算。`evidence.json` 汇总父版评分、改进尝试、候选复验和评分，以及一次原样提交起始源码的失败对照。可以用每条记录的运行 ID 和提交在执行账本、搜索账本与 Git 仓库定位原始证据。评估记录保存解答与测试文件摘要、判题镜像、命令、退出状态、时长、有界输出及可解析的通过和失败数量、失败测试名。长输出会标记截断。留出题只写入清单，留给最终测量。

## 版本工具清单与注册

未传工具清单时，初始版本沿用空清单。宿主通过 `runtime.tool_catalog(version, "task")` 或 `runtime.tool_catalog(version, "improvement")` 获得该角色的工具名、用途和输入参数，适合直接用于以后给模型提供的工具清单。对应的容器执行中，策略可从 `rsi_framework.tools` 导入 `list_tools()` 和 `call_tool(name, arguments)`。

改进策略可以在同一份 `PatchProposal` 中添加或修改 `tools.json` 及其对应的 `tools/<name>.py`。如要移除某个工具，同时从清单和源码中移除。清单形如 `{"tools": [...]}`，每项声明 `name`、`description`、`roles` 和 `parameters`。工具名以小写英文字母开头，之后可用小写英文字母、数字和下划线。 `roles` 可包含 `task` 和 `improvement`。 `parameters` 使用对象参数描述，支持字段类型、`required` 和 `additionalProperties`。源码提供 `def run(arguments):`，接收参数对象，返回可表示为 JSON 的值。

改进策略可用 `context.sources.tool_manifest` 和 `context.sources.tools` 读取当前版本的清单文本及工具源码，供构造补丁。首次注册时使用新增文件的 diff。宿主在登记候选版本前检查名称、角色、参数描述、源码和入口。登记成功后，新工具随子版本生效，由容器执行。已有父代沿用自己的工具清单。执行记录会冻结本轮收到的工具声明和源码，回放时使用原版本和镜像。

### 根版本的 editor 和 Bash

用 `create_root(task, improver, tools=starter_tools())` 创建带两个基础工具的根版本，`starter_tools` 由 `rsi_framework.starter_tools` 提供。两项工具均预装给改进角色，声明与源码归档在根版本的 `tools.json` 和 `tools/` 中。改进角色可随提案编辑这两个工具，也可注册新的工具。需要共用候选工作区的工具，在清单中声明 `"workspace": true` 和 `"roles": ["improvement"]`。

- `editor` 支持 `view`、`view_symbol`、`replace_symbol`、`create`、`str_replace`、`insert`、`undo_edit`。路径相对于候选工作区，`.` 表示根目录。Python 符号操作使用 `path` 和 `symbol`，例如 `task.py` 中的 `solve_task` 或类中的 `Agent.propose`。替换符号时把同名的新定义放入 `new_str`。文本替换要求旧片段唯一匹配。
- `bash` 接受 `command`，从同一个工作区根目录启动非交互的 Bash，返回退出码、标准输出、标准错误与超时状态。调用之间共享文件，每次启动独立的 shell，单次命令上限为 8 秒。长输出先返回预览，当前改进尝试可通过 `rsi_read_evidence` 分页读取容器内保存的输出。启用整轮执行时限时，该时限也同时生效。

Polyglot 初始改进器通过 `chat(messages, tools=definitions, tool_choice="required")` 发起结构化工具调用。每个结果按工具调用 ID 回传。用 `rsi_submit` 提交当前工作区的改动和预期目标，或用 `rsi_skip` 结束本次尝试。

源码读取的 `evidence_id` 对应文件路径和内容 SHA-256。一个证据 ID 可以有多个 `view`，分别表示已读取的不同片段。再次读到相同版本的相同片段时，工具反馈复用原视图并记录零新增行。新版解答器的写、测、修轨迹通过任务运行记录的 `event_id` 定位，见[运行记录](records-and-recovery.md#单题作答轨迹)。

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
