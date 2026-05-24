# LLMs

本仓库用于启动本地 vLLM 服务，并通过异步的 OpenAI-compatible Python 客户端进行调用。

## 项目概览

当前包含以下文件：

- `start_vllm.sh`：本地 vLLM 服务启动脚本，主要通过环境变量配置。
- `vllm_api.py`：`VLLM_API` 类，基于 `openai.AsyncOpenAI` 的轻量异步封装。
- `test/test_vllm.py`：交互式多轮对话测试脚本。

客户端默认连接 vLLM 暴露的 OpenAI-compatible API，例如 `http://127.0.0.1:8331/v1`。

## 环境要求

当前流程假设已经存在名为 `vllm` 的 Conda 环境，默认 Conda 路径为：

```bash
/u01/yuzhaoxin/miniconda3
```

该环境需要包含 `vllm`、`openai` 以及相关运行依赖。仓库目前没有提供 `requirements.txt` 或 `pyproject.toml`。

## 启动 vLLM 服务

使用默认配置启动：

```bash
bash start_vllm.sh
```

也可以通过环境变量覆盖配置：

```bash
MODEL_PATH=/u01/yuzhaoxin/plms/Qwen3-32B \
SERVED_MODEL_NAME=Qwen3-32B \
PORT=8331 \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
TENSOR_PARALLEL_SIZE=8 \
bash start_vllm.sh
```

启动脚本会检查 `CUDA_VISIBLE_DEVICES` 中的 GPU 数量是否与 `TENSOR_PARALLEL_SIZE` 一致。

## 交互式测试

服务启动后运行：

```bash
python test/test_vllm.py Qwen3-32B 8331
```

对话中的可用命令：

- `/exit` 或 `/quit`：退出会话。
- `/clear`：清空当前上下文。

## Python 调用示例

```python
import asyncio

from LLMs.vllm_api import VLLM_API


async def main() -> None:
    api = VLLM_API(
        base_url="http://127.0.0.1:8331/v1",
        model="Qwen3-32B",
        max_tokens=512,
        temperature=0.7,
    )

    result = await api.chat([
        {"role": "user", "content": "用一段话介绍 vLLM。"}
    ])
    print(result["content"])


asyncio.run(main())
```

## 并发模型

`VLLM_API.chat()` 每次调用只发送一个请求。它内部不做批处理、请求队列或并发数限制。由于它是异步协程，调用方可以用 `asyncio.gather()` 并发调用：

```python
results = await asyncio.gather(
    api.chat(messages_a, request_id="a"),
    api.chat(messages_b, request_id="b"),
)
```

服务端的 GPU 并行由 vLLM 启动参数控制，例如 `CUDA_VISIBLE_DEVICES` 和 `TENSOR_PARALLEL_SIZE`。

## 返回结果

`chat()` 返回一个可序列化的字典，主要字段包括：

- `content`：模型回复文本。
- `finish_reason`：模型停止原因。
- `usage`：服务端返回的 token 用量。
- `latency_s`：本次请求耗时，单位为秒。
- `error`：错误信息；成功时为 `None`。

## 说明

- 默认 API key 为 `EMPTY`，适用于常见的本地 vLLM 用法。
- 可以通过 `enable_thinking` 控制 thinking 相关行为，该参数会传入 `chat_template_kwargs`。
- 不要把真实 API key、私有模型路径或机器相关配置提交到代码中。
