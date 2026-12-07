# 复跑 Polyglot 单轨 20 轮实验

[项目首页](../README.md) · [冻结清单](../experiments/polyglot-write-test-repair20.json) · [源码地图](source-map.md)

本次排程使用 seed 29、单张 RTX 5090 和 Qwen3.5-9B。按公开清单的题序最多搜索 20 轮，并在第 0、5、10、15、20 轮记录检查点，搜索结束后冻结。在线评分集的用途是给候选回传分数。清单中的留出题供独立的留出评估使用。

## 1. 准备工作目录和数据

需要 Linux x86-64、Docker、Git、Python 3.12 和可运行本次 vLLM 配置的 NVIDIA GPU。下面的命令在仓库根目录的 Bash 中执行。实验使用 GitHub 提交 `7fe9216ec06e2110a7931f2d29c1da90f77ae6a1` 的运行代码。把它解包到单独目录，可继续使用主分支的复跑工具。

```sh
root=$(pwd -P)
assets="$root/experiments/polyglot-write-test-repair20"
scratch="$root/.repro"
engine="$scratch/source-7fe9216e"
run="$root/runs/polyglot-29"
archive="$scratch/polyglot-benchmark.zip"
mkdir -p "$engine"
git archive 7fe9216ec06e2110a7931f2d29c1da90f77ae6a1 | tar -x -C "$engine"

curl -fL --retry 3 -o "$archive" \
  https://github.com/Aider-AI/polyglot-benchmark/archive/7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f.zip
printf '%s  %s\n' 98c528e991135c82ff309d297e140dd3f648b9e466785f58d251cf2ef8496203 "$archive" | sha256sum -c -
```

## 2. 准备 Worker 和判题镜像

### 用原始镜像对照复跑

冻结清单里的 ID 是 Docker 镜像内容 ID。若有权访问保存了这批镜像的 Docker 主机，可从对应主机导出，转交给复跑方。镜像归档适合存放到单独的制品存储。

```sh
# 在保存了原始镜像的主机上，从仓库根目录执行
mapfile -t images < <(python3 -B - <<'PY'
import json
from pathlib import Path

parameters = json.loads(Path("experiments/polyglot-write-test-repair20.json").read_bytes())["parameters"]
print(parameters["worker_image"])
print(*sorted(set(parameters["assessor_images"].values())), sep="\n")
PY
)
docker image save --output polyglot-seed29-images.tar "${images[@]}"
sha256sum polyglot-seed29-images.tar > polyglot-seed29-images.tar.sha256

# 在复跑主机导入收到的归档
sha256sum -c polyglot-seed29-images.tar.sha256
docker image load --input polyglot-seed29-images.tar
```

### 用公开依赖重建镜像

Worker 从实验提交的 Dockerfile 构建。Python 判题镜像根据原镜像提取的 Conda 包与 pip 版本重建，其中包括 Python 3.11.18 和 pytest 9.2.0。现有判题器会把清单指定的原版题目测试和提交文件独立挂载进容器。因此同一个重建的 Python 环境可用于清单中的全部 Python 题。复跑工具会记录实际使用的镜像 ID 和它们与冻结 ID 的匹配情况。

```sh
docker build --platform linux/amd64 \
  --build-arg PYTHON_IMAGE=public.ecr.aws/docker/library/python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 \
  -t rsi-framework-worker:repro "$engine"

judge_context="$scratch/judge-build"
mkdir -p "$judge_context"
cp "$assets/judge/"{Dockerfile,conda-linux-64.lock,requirements.txt} "$judge_context/"
curl -fL --retry 3 -o "$judge_context/miniconda.sh" \
  https://repo.anaconda.com/miniconda/Miniconda3-py311_23.11.0-2-Linux-x86_64.sh
docker build --platform linux/amd64 -t rsi-polyglot-judge:repro "$judge_context"
```

重建镜像用于运行同一批官方测试。对照原始结果时，请保留这次的 `reproduction.json`、镜像 ID 以及判题状态，便于识别环境差异。

## 3. 校验模型并启动 vLLM

实际模型来自 ModelScope 的 `Qwen/Qwen3.5-9B`，修订为 `460979c3d11864dd16408d860ac930a360a2fac2`。下面的下载命令按校验清单获取该修订的 17 个文件。模型较大，下载时可保留已校验的文件供后续复跑使用。

```sh
model_dir="$scratch/Qwen3.5-9B"
model_revision=460979c3d11864dd16408d860ac930a360a2fac2
mkdir -p "$model_dir"
while read -r checksum file; do
  if ! (cd "$model_dir" && printf '%s  %s\n' "$checksum" "$file" | sha256sum -c --status -); then
    curl -fL --retry 3 --get \
      --data-urlencode "Revision=$model_revision" --data-urlencode "FilePath=$file" \
      -o "$model_dir/$file.part" https://modelscope.cn/api/v1/models/Qwen/Qwen3.5-9B/repo || break
    (cd "$model_dir" && printf '%s  %s.part\n' "$checksum" "$file" | sha256sum -c -) || break
    mv "$model_dir/$file.part" "$model_dir/$file"
  fi
done < "$assets/model-files.sha256"
(cd "$model_dir" && sha256sum -c "$assets/model-files.sha256")
```

5090 实际使用 Python 3.12.3、vLLM 0.34.0 与 PyTorch `2.14.0+cu130`。使用 [uv](https://docs.astral.sh/uv/) 按锁文件准备环境。需要兼容 CUDA 13.0 的 NVIDIA 驱动，以及供本机内核编译使用的 Python 开发头文件。使用 Slurm 时，在已分配 GPU 的同一个节点运行 vLLM 和搜索进程。

```sh
uv venv --python 3.12 "$scratch/vllm"
uv pip install --python "$scratch/vllm/bin/python" --torch-backend=cu130 \
  --require-hashes --requirement "$assets/vllm-linux-x86_64-cu130.lock"
```

在 GPU 主机的一个终端中启动服务，保持此终端运行。`scratch` 设为上述同一个 `.repro` 目录的绝对路径。

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$scratch/vllm/bin/vllm" serve "$scratch/Qwen3.5-9B" \
  --host 127.0.0.1 --port 18000 --served-model-name Qwen3.5-9B \
  --language-model-only --dtype bfloat16 --max-model-len 262144 \
  --max-num-seqs 2 --max-num-batched-tokens 4096 --kv-cache-memory-bytes 10737418240 \
  --enforce-eager --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

在搜索终端运行 `curl -fsS --noproxy '*' http://127.0.0.1:18000/v1/models`，确认服务列出 `Qwen3.5-9B`，且 `max_model_len` 为 `262144`。

## 4. 只运行 seed 29 的搜索与冻结

在仓库根目录的终端执行。初始化工具沿用冻结题序、采样参数、时间预算和检查点，并写入本机 ZIP 路径、模型端点及实际镜像 ID。这里示例使用重建镜像。如果已导入原始镜像，省略 `--worker-image` 和 `--judge-image` 即可使用记录的 ID。

```sh
python3 -B -m scripts.prepare_polyglot_reproduction \
  --directory "$run" --archive "$archive" --endpoint http://127.0.0.1:18000/v1 \
  --worker-image rsi-framework-worker:repro --judge-image rsi-polyglot-judge:repro

python3 -B "$engine/formal_polyglot.py" search --directory "$run" --lineage 29 &&
  python3 -B "$engine/formal_polyglot.py" freeze --directory "$run"
```

这组命令对应原作业的搜索和冻结两个阶段。Slurm 上可以在同一次单卡分配中执行两条命令，或将冻结作业依赖设为搜索作业的 `afterok`。原搜索作业申请了单卡、8 CPU、46 GiB 内存及 26 小时 Slurm 时限。搜索器内的预算为 24 小时。

## 5. 验证和对照

- 用仓库的快速测试验证 Worker 单题写、测、修以及历史回放。
- 保存 `experiment.json`、`reproduction.json`、`lineage-29/rounds.json`、`lineage-29/checkpoints.json` 和 `frozen_checkpoints.json`。逐轮详情在同一轨迹的 SQLite 账本和 `versions.git` 中。
- 在线分数按评分题整题通过计算。报告实际完成轮数、生成的子代、根版本和各检查点成绩，以及无法评分的轮次。`seed 29` 固定的是开发题顺序。模型输出还受 vLLM 版本、硬件和推理配置影响。 [vLLM 可重复性说明](https://docs.vllm.ai/en/latest/usage/reproducibility/)

冻结清单中 `observed` 保存的是原作业状态快照。复跑应另存本机运行记录和结果。
