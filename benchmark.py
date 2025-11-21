import os
import statistics
import time
import json
from typing import Dict, List, Protocol, Tuple

from pydantic import BaseModel, Field, ConfigDict
from openai import AzureOpenAI
from langchain_openai import AzureChatOpenAI


# ---- Structured Output Models ---- #


class MovieAppearance(BaseModel):
    """Model representing a single movie appearance by Leonardo DiCaprio."""

    model_config = ConfigDict(extra="forbid")

    movie: str = Field(..., description="Movie title")
    characterType: str = Field(..., description="protagonist or secondary")


class MovieAppearanceList(BaseModel):
    """Wrapper model representing a list of appearances."""

    model_config = ConfigDict(extra="forbid")

    items: List[MovieAppearance]


# ---- Protocols ---- #


class PromptCaller(Protocol):
    """Protocol for objects that call a model with a prompt."""

    def __call__(self, prompt: str) -> MovieAppearanceList:
        """Call the model with the given prompt and return parsed structured output."""
        ...


# ---- Callers ---- #


class AzureDirectCaller:
    """Direct Azure OpenAI caller using the official Python SDK."""

    def __init__(self, model: str) -> None:
        """Initialize the caller.

        Args:
            model: Azure deployment name for the model.
        """
        self._client = AzureOpenAI(
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"]
        )
        self._model = model

        # Build JSON schema for the response_format
        schema = MovieAppearanceList.model_json_schema()
        self._json_schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "MovieAppearanceList",
                "schema": schema,
                "strict": True,
            },
        }

    def __call__(self, prompt: str) -> MovieAppearanceList:
        """Call Azure OpenAI directly with a structured-output chat completion."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. "
                        "Return ONLY valid JSON following the schema."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            response_format=self._json_schema,
        )

        content = response.choices[0].message.content
        return MovieAppearanceList.model_validate_json(content)


class LangChainAzureCaller:
    """Azure OpenAI caller using LangChain's AzureChatOpenAI integration."""

    def __init__(self, deployment_name: str) -> None:
        """Initialize caller using LangChain's structured outputs."""
        base_llm = AzureChatOpenAI(
            azure_deployment=deployment_name,
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
            temperature=0.0,
        )

        # Activate structured outputs
        self._structured_llm = base_llm.with_structured_output(
            MovieAppearanceList,
        )

    def __call__(self, prompt: str) -> MovieAppearanceList:
        """Call Azure OpenAI via LangChain structured-output mode."""
        return self._structured_llm.invoke(prompt)


# ---- Helpers ---- #


def measure_latencies(
    caller: PromptCaller, prompt: str, n_runs: int
) -> List[float]:
    """Measure multiple latency samples for a given caller."""
    latencies: List[float] = []

    _ = caller(prompt)  # warm-up

    for _ in range(n_runs):
        start = time.perf_counter()
        _ = caller(prompt)
        end = time.perf_counter()
        latencies.append(end - start)

    return latencies


def summarize_latencies(latencies: List[float]) -> Dict[str, float]:
    """Summarize latency samples."""
    return {
        "mean": statistics.mean(latencies),
        "stdev": statistics.pstdev(latencies) if len(latencies) > 1 else 0.0,
        "min": min(latencies),
        "max": max(latencies),
    }


# ---- Benchmarking ---- #


def run_benchmark(
    prompt: str, n_runs: int = 10
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Run structured-output latency benchmark."""
    deployment_name = os.environ["AZURE_OPENAI_DEPLOYMENT"]

    direct_caller = AzureDirectCaller(model=deployment_name)
    langchain_caller = LangChainAzureCaller(deployment_name=deployment_name)

    direct_latencies = measure_latencies(direct_caller, prompt, n_runs)
    langchain_latencies = measure_latencies(langchain_caller, prompt, n_runs)

    return summarize_latencies(direct_latencies), summarize_latencies(langchain_latencies)


def generate_markdown_report(
    direct_stats: Dict[str, float],
    langchain_stats: Dict[str, float],
    prompt: str,
    n_runs: int,
) -> str:
    """Generate markdown comparative report."""
    def fmt_ms(s: float) -> str:
        return f"{s * 1000:.1f}"

    diff = langchain_stats["mean"] - direct_stats["mean"]
    word = "slower" if diff > 0 else "faster"
    
    schema_json: str = json.dumps(
        MovieAppearanceList.model_json_schema(),
        indent=2,
        sort_keys=True,
    )

    md = [
        "# Azure OpenAI vs LangChain Latency Benchmark (Structured Outputs)",
        "",
        "## Configuration",
        f"- Runs per client: `{n_runs}`",
        "- Output mode: **Structured JSON validated via Pydantic**",
        "",
        "### Prompt",
        "```text",
        prompt,
        "```",
        "",
        "## Results",
        "",
        "| Client | Mean (ms) | Std (ms) | Min (ms) | Max (ms) |",
        "|--------|----------:|---------:|---------:|---------:|",
        f"| Azure SDK Direct | {fmt_ms(direct_stats['mean'])} | {fmt_ms(direct_stats['stdev'])} | {fmt_ms(direct_stats['min'])} | {fmt_ms(direct_stats['max'])} |",
        f"| LangChain | {fmt_ms(langchain_stats['mean'])} | {fmt_ms(langchain_stats['stdev'])} | {fmt_ms(langchain_stats['min'])} | {fmt_ms(langchain_stats['max'])} |",
        "",
        f"➡️ **LangChain is {abs(diff)*1000:.1f} ms {word} on average.**",
        "",
        "## Schema Used",
        "",
        "```json",
        schema_json,
        "```",
    ]

    return "\n".join(md)


# ---- Main ---- #


if __name__ == "__main__":
    PROMPT: str = (
        """
        List all the films where Leonardo DiCaprio makes an appearance.
        Return ONLY valid JSON following this schema:
        
        ```json
        {
          "items": [
            {
              "movie": "Movie title",
              "characterType": "protagonist" | "secondary"
            }
          ]
        }
        ```
        
        Do not include explanations.
        """
    )

    runs = 5

    direct_stats, lc_stats = run_benchmark(PROMPT, runs)

    report = generate_markdown_report(
        direct_stats=direct_stats,
        langchain_stats=lc_stats,
        prompt=PROMPT,
        n_runs=runs,
    )

    with open("azure_vs_langchain_latency_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    print("Markdown report saved to azure_vs_langchain_latency_report.md")
