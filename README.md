# Benchmark comparing OpenAI and LangChain interface

> **NOTE:** uv package manager is needed in order to execute the code. Install it here: [**link**](https://github.com/astral-sh/uv)

## How to execute

Install packages and dependencies

```python
uv sync
```

Run benchmark

```python
uv run python benchmark.py
```

> **NOTE:** Prior to execution, copy the `.env.template` to an `.env` file. Change the `XXXX` to the actual values.

Benchmark is saved as `azure_vs_langchain_latency_report.md`. Visualize it using markdown.