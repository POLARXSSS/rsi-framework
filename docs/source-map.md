# 源码地图

[项目首页](../README.md) · [单轨实验复跑](reproduce-polyglot.md)

## 从入口定位模块

| 关心的问题 | 从哪里开始 |
| --- | --- |
| 实验如何配置、开始搜索与冻结 | [`formal_polyglot.py`](../formal_polyglot.py)调用 [`polyglot_formal_search.py`](../rsi_framework/polyglot_formal_search.py)。留出评估和独立候选宿主探测在 [`polyglot_formal_evaluation.py`](../rsi_framework/polyglot_formal_evaluation.py)及 [`polyglot_formal_host.py`](../rsi_framework/polyglot_formal_host.py) |
| 每轮怎么选父代、执行与回传分数 | [`search.py`](../rsi_framework/search.py)维护搜索树和父代选择。[`search_round.py`](../rsi_framework/search_round.py)串联一轮开发、候选验证和评分 |
| 智能体版本保存什么 | [`core.py`](../rsi_framework/core.py)定义版本、任务和提案。[`git_store.py`](../rsi_framework/git_store.py)归档父子提交。[`environment.py`](../rsi_framework/environment.py)管理候选宿主快照 |
| 解答器与改进器的初始源码在哪里 | [`polyglot_strategies.py`](../rsi_framework/polyglot_strategies.py)生成 `task.py` 和 `improvement.py`，包括任务工具调用、改进动作和源码证据引用 |
| 宿主怎样运行容器 | [`docker_runtime.py`](../rsi_framework/docker_runtime.py)负责宿主侧调度、镜像和协议。[`_docker_worker.py`](../rsi_framework/_docker_worker.py)是容器内入口 |
| 模型服务和工具怎样接入 | [`vllm_client.py`](../rsi_framework/vllm_client.py)连接本机 vLLM。[`model.py`](../rsi_framework/model.py)提供策略侧模型接口。[`tools.py`](../rsi_framework/tools.py)验证工具并分发调用 |
| 解答、改进和正式判题如何隔离 | [`task_workspace.py`](../rsi_framework/task_workspace.py)管理单题草稿与自测。[`workspace.py`](../rsi_framework/workspace.py)管理候选改进工作区。[`polyglot.py`](../rsi_framework/polyglot.py)独立运行正式判题 |
| 日志、证据和历史怎样查 | [`attempt_log.py`](../rsi_framework/attempt_log.py)持久化执行记录与轨迹。[`work_orders.py`](../rsi_framework/work_orders.py)组装工作单。[`history_service.py`](../rsi_framework/history_service.py)提供受范围约束的分页读取 |
| 中断后怎样续跑或回放 | [`recovery.py`](../rsi_framework/recovery.py)保存阶段计划。[`recovery_tasks.py`](../rsi_framework/recovery_tasks.py)及 [`recovery_effects.py`](../rsi_framework/recovery_effects.py)续跑任务和效果评估。[`replay.py`](../rsi_framework/replay.py)表示回放结果 |

## 读一轮的顺序

1. 从 `formal_polyglot.search()` 进入 `run_search()`。搜索器选父版本，轮次执行器创建同一轮次的开发、改进与评分记录。
2. `DockerStrategyRuntime.run_task()` 启动解答器。正式判题结束后，`improve_task()` 用开发反馈和作答事件调用父代改进器。
3. 有效候选归档后重跑开发验证，再由候选完成在线评分。搜索账本保存回报，供后续选父代。

框架包里的 `*.py` 与 `editing_guide.md` 是初始宿主快照的一部分，模块路径也是已有补丁和运行记录识别源码的依据。新增复跑说明、依赖锁与准备工具分别放在 `docs/`、`experiments/` 和 `scripts/`。

## 按故障查测试

- 单题写、测、修、判错和轨迹回放见 [`test_polyglot_task_trajectory.py`](../tests/test_polyglot_task_trajectory.py)及 [`test_task_trajectory_history.py`](../tests/test_task_trajectory_history.py)。
- 源码版本证据和重复读取见 [`test_polyglot_source_access.py`](../tests/test_polyglot_source_access.py)及 [`test_starter_tools.py`](../tests/test_starter_tools.py)。
- 搜索轮次、冻结与留出评估见 [`test_search_round.py`](../tests/test_search_round.py)、[`test_polyglot_formal_search.py`](../tests/test_polyglot_formal_search.py)及 [`test_polyglot_formal_evaluation.py`](../tests/test_polyglot_formal_evaluation.py)。
