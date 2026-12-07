# RSI Framework

一个用 Git 保存智能体版本、用 Docker 执行解答与改进策略的递归自改进实验框架。改进器依据开发题反馈提出候选，搜索器根据独立评分集的成绩探索分支，实验按检查点冻结版本。

## 快速验证

宿主使用 Python 3.12 和 Git。框架测试使用 Python 标准库。运行容器集成测试时需要 Linux Docker。

```sh
python3 -B -m unittest discover -s tests -q
docker build -t rsi-framework-worker:local .
RSI_TEST_WORKER_IMAGE=rsi-framework-worker:local python3 -B -m unittest discover -s tests -v
```

## 实验与文档

- [复跑 Polyglot 单轨 20 轮实验](docs/reproduce-polyglot.md)提供数据与模型校验、判题镜像准备、vLLM 环境和 seed 29 启动步骤。对应的[实验清单](experiments/polyglot-write-test-repair20.json)保留题序、预算、检查点与队列快照。
- [源码地图](docs/source-map.md)从任务入口、版本搜索、Worker 和运行账本定位到具体模块。
- [版本、提案与搜索](docs/versions-and-search.md)包含策略接口、Git 归档、补丁和多分支搜索示例。
- [Worker、模型与工具](docs/workers-and-tools.md)包含 Docker 执行、模型桥、工具注册和证据读取。
- [运行记录、经验与续跑](docs/records-and-recovery.md)包含 SQLite 账本、效果验证、历史查询和回放。

## 主要目录

| 路径 | 内容 |
| --- | --- |
| [`rsi_framework/`](rsi_framework/) | 框架与 Polyglot 适配代码，包含随父版本归档的[编辑指南](rsi_framework/editing_guide.md) |
| [`formal_polyglot.py`](formal_polyglot.py) | 正式实验的配置、搜索、冻结、留出评估与汇总入口 |
| [`formal_polyglot_slurm.sh`](formal_polyglot_slurm.sh) | 5090 上的 Slurm 实验入口 |
| [`experiments/`](experiments/) | 冻结清单与独立保存的复跑环境文件 |
| [`scripts/`](scripts/) | 本地实验配置准备工具 |
| [`tests/`](tests/) | 框架单元测试和 Docker 集成测试 |
