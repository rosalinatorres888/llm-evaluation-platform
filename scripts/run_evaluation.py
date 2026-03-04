"""
Multi-Model Prompt Engineering Platform - Evaluation Runner
============================================================
Runs a full evaluation of configured LLMs across multiple prompt categories,
then prints a performance summary and saves reports to data/reports/.

Usage:
    python scripts/run_evaluation.py

Required environment variables (set in .env):
    OPENAI_API_KEY      – enables GPT-4 and GPT-3.5-turbo
    ANTHROPIC_API_KEY   – enables Claude 3 Sonnet
    GOOGLE_API_KEY      – enables Gemini Pro
    REPLICATE_API_KEY   – enables Llama-2 70B via Replicate

Author: Rosalina Torres
"""

import asyncio
import logging
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
from dotenv import load_dotenv

# All core types and utilities live in a single module
from src.core.engine import (
    MultiModelEvaluationEngine,
    ModelConfig,
    ModelProvider,
    PromptTemplate,
    EvaluationCategory,
    save_results_to_file,
)
from src.analytics.analyzer import PerformanceAnalyzer, CostAnalyzer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("logs/evaluation.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment & output directories
# ---------------------------------------------------------------------------

def setup_environment() -> None:
    load_dotenv()
    for d in [
        "data/raw", "data/processed", "data/reports",
        "prompts/templates", "prompts/categories",
        "logs", "cache",
    ]:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info("Output directories ready")

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

def get_model_configs() -> list[ModelConfig]:
    """Return a ModelConfig for every provider whose API key is present."""
    import os

    configs = []

    if os.getenv("OPENAI_API_KEY"):
        configs += [
            ModelConfig(ModelProvider.OPENAI, "gpt-4",         temperature=0.7, max_tokens=1000),
            ModelConfig(ModelProvider.OPENAI, "gpt-3.5-turbo", temperature=0.7, max_tokens=1000),
        ]
        logger.info("OpenAI models configured (gpt-4, gpt-3.5-turbo)")

    if os.getenv("ANTHROPIC_API_KEY"):
        configs.append(
            ModelConfig(ModelProvider.ANTHROPIC, "claude-3-sonnet-20240229", temperature=0.7, max_tokens=1000)
        )
        logger.info("Anthropic model configured (claude-3-sonnet-20240229)")

    if os.getenv("GOOGLE_API_KEY"):
        configs.append(
            ModelConfig(ModelProvider.GOOGLE, "gemini-pro", temperature=0.7, max_tokens=1000)
        )
        logger.info("Google model configured (gemini-pro)")

    if os.getenv("REPLICATE_API_KEY"):
        configs.append(
            ModelConfig(
                ModelProvider.META, "llama-2-70b", temperature=0.7, max_tokens=1000,
                custom_params={"version": "02e509c789964a7ea8736978a43525956ef40397be9033abf9fd2badfe68c9e3"},
            )
        )
        logger.info("Meta/Llama model configured (llama-2-70b)")

    return configs

# ---------------------------------------------------------------------------
# Prompt suite
# ---------------------------------------------------------------------------

def build_prompt_suite() -> list[PromptTemplate]:
    """Return the standard cross-category evaluation prompt suite."""
    return [
        # --- Reasoning ---
        PromptTemplate(
            id="reasoning_logic_001",
            content=(
                "Solve this logic puzzle step by step:\n\n"
                "Three friends – Alice, Bob, and Charlie – each have a different pet "
                "(cat, dog, bird) and live in different coloured houses (red, blue, green).\n\n"
                "Clues:\n"
                "1. Alice doesn't live in the red house\n"
                "2. The person with the cat lives in the blue house\n"
                "3. Bob doesn't have a bird\n"
                "4. The person in the green house has a dog\n"
                "5. Charlie doesn't live in the blue house\n\n"
                "Who has which pet and lives in which house?"
            ),
            category=EvaluationCategory.REASONING,
            evaluation_criteria=["accuracy", "coherence", "completeness"],
            difficulty=3,
        ),
        PromptTemplate(
            id="reasoning_math_001",
            content=(
                "A train leaves Station A heading towards Station B at 60 mph. "
                "Another train leaves Station B heading towards Station A at 80 mph. "
                "The stations are 280 miles apart. How long until the trains meet? "
                "Show your work step by step."
            ),
            category=EvaluationCategory.REASONING,
            evaluation_criteria=["accuracy", "clarity", "methodology"],
            difficulty=2,
        ),
        # --- Creative ---
        PromptTemplate(
            id="creative_story_001",
            content=(
                "Write a 200-word story that includes:\n"
                "- A mysterious package\n"
                "- A talking animal\n"
                "- A revelation about the past\n"
                "- The story must end with a question"
            ),
            category=EvaluationCategory.CREATIVE,
            evaluation_criteria=["creativity", "coherence", "completeness"],
            difficulty=4,
        ),
        PromptTemplate(
            id="creative_poetry_001",
            content=(
                "Create a haiku about artificial intelligence that captures "
                "both its potential and limitations."
            ),
            category=EvaluationCategory.CREATIVE,
            evaluation_criteria=["creativity", "relevance", "format_adherence"],
            difficulty=3,
        ),
        # --- Code generation ---
        PromptTemplate(
            id="code_001",
            content=(
                "Write a Python function that finds the k most frequent elements "
                "in a list. The function should be efficient and handle edge cases. "
                "Include a docstring and type hints."
            ),
            category=EvaluationCategory.CODE_GENERATION,
            evaluation_criteria=["accuracy", "efficiency", "completeness", "best_practices"],
            difficulty=3,
        ),
        # --- Technical explanation ---
        PromptTemplate(
            id="technical_explain_001",
            content=(
                "Explain the concept of gradient descent in machine learning "
                "to someone with basic programming knowledge but no ML background. "
                "Use an analogy to make it clearer."
            ),
            category=EvaluationCategory.TECHNICAL,
            evaluation_criteria=["clarity", "accuracy", "accessibility"],
            difficulty=3,
        ),
        # --- Research ---
        PromptTemplate(
            id="research_001",
            content=(
                "Analyse the potential impacts of quantum computing on current encryption "
                "methods. Consider both near-term (5–10 years) and long-term (20+ years) "
                "implications."
            ),
            category=EvaluationCategory.RESEARCH,
            evaluation_criteria=["depth", "accuracy", "balance", "foresight"],
            difficulty=4,
        ),
        # --- Business ---
        PromptTemplate(
            id="business_strategy_001",
            content=(
                "A SaaS startup has $1 M in funding and must choose between:\n"
                "A) Investing heavily in product development\n"
                "B) Focusing on sales and marketing\n"
                "C) A balanced approach\n\n"
                "Provide a recommendation with reasoning, considering typical SaaS "
                "metrics and growth patterns."
            ),
            category=EvaluationCategory.BUSINESS,
            evaluation_criteria=["practicality", "reasoning", "completeness"],
            difficulty=4,
        ),
        # --- Summarisation ---
        PromptTemplate(
            id="summarisation_001",
            content=(
                "Summarise this article in 3 sentences:\n\n"
                "'Artificial Intelligence has made remarkable progress in recent years, "
                "with large language models demonstrating capabilities that were once "
                "thought to be decades away. However, these advances come with significant "
                "challenges, including concerns about bias, misinformation, and the "
                "environmental impact of training large models. Researchers are now "
                "focusing on making AI more efficient, interpretable, and aligned with "
                "human values, while also exploring new architectures that could overcome "
                "current limitations. The next decade will likely see AI becoming more "
                "integrated into daily life, requiring careful consideration of ethical "
                "and societal implications.'"
            ),
            category=EvaluationCategory.SUMMARIZATION,
            evaluation_criteria=["conciseness", "accuracy", "completeness"],
            difficulty=2,
        ),
    ]

# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def print_analysis(results, engine) -> None:
    """Print a formatted analysis of evaluation results to stdout."""
    print("\n" + "=" * 60)
    print("ANALYSIS & VISUALISATION")
    print("=" * 60)

    df = engine.generate_report(results, "dataframe")

    # --- Performance rankings ---
    analyzer = PerformanceAnalyzer(df)
    rankings = analyzer.get_model_rankings()
    print("\nModel Rankings (1 = best):")
    print(rankings.to_string(index=False))

    # --- Statistical comparison ---
    try:
        stats = analyzer.statistical_comparison("quality_score")
        f_stat = stats["anova"]["f_statistic"]
        p_val  = stats["anova"]["p_value"]
        sig    = "significant" if p_val < 0.05 else "not significant"
        print(f"\nANOVA on quality scores: F={f_stat:.4f}, p={p_val:.4f} ({sig})")
    except Exception as exc:
        logger.warning("Statistical comparison failed: %s", exc)

    # --- Cost analysis ---
    cost_analyzer = CostAnalyzer()
    try:
        costs = cost_analyzer.cost_quality_analysis(df)
        print("\nCost / quality analysis:")
        print(costs[["model", "total_cost", "quality_score", "quality_per_dollar"]].to_string(index=False))
    except Exception as exc:
        logger.warning("Cost analysis failed: %s", exc)

    # --- Bias summary ---
    bias_data: dict[str, list[float]] = {}
    for result in results:
        for model, biases in result.bias_analysis.items():
            bias_data.setdefault(model, []).append(biases.get("overall", 0.0))
    if bias_data:
        print("\nMean bias score per model:")
        for model, scores in bias_data.items():
            print(f"  {model}: {np.mean(scores):.3f}")

    # --- Category performance ---
    cat_perf = df.groupby("category").agg(
        quality_mean=("quality_score", "mean"),
        response_time_mean=("response_time", "mean"),
        error_rate=("error", lambda x: x.notna().mean()),
    ).round(3)
    print("\nPerformance by category:")
    print(cat_perf.to_string())


def save_reports(results, df) -> None:
    """Persist all report artefacts to data/reports/."""
    print("\n" + "=" * 60)
    print("SAVING REPORTS")
    print("=" * 60)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path("data/reports")

    json_path = base / f"evaluation_results_{ts}.json"
    save_results_to_file(results, str(json_path))
    print(f"  JSON results  → {json_path}")

    md_path = base / f"evaluation_summary_{ts}.md"
    _write_markdown_summary(df, results, md_path)
    print(f"  Markdown summary → {md_path}")


def _write_markdown_summary(df, results, path: Path) -> None:
    lines = [
        "# Multi-Model Evaluation Executive Summary\n",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n",
        "## Overview\n\n",
        f"- **Total evaluations:** {len(results)}\n",
        f"- **Models tested:** {df['model'].nunique()}\n",
        f"- **Categories covered:** {df['category'].nunique()}\n",
        f"- **Success rate:** {1 - df['error'].notna().mean():.1%}\n\n",
        "## Top performers (by mean quality score)\n\n",
    ]
    top = df.groupby("model")["quality_score"].mean().sort_values(ascending=False)
    for rank, (model, score) in enumerate(top.head(3).items(), 1):
        lines.append(f"{rank}. **{model}**: {score:.3f}\n")

    lines += ["\n## Best model per category\n\n"]
    best = (
        df.loc[df.groupby("category")["quality_score"].idxmax()][["category", "model", "quality_score"]]
        .set_index("category")
    )
    for cat, row in best.iterrows():
        lines.append(f"- **{cat}**: {row['model']} ({row['quality_score']:.3f})\n")

    path.write_text("".join(lines))

# ---------------------------------------------------------------------------
# Main async entry-point
# ---------------------------------------------------------------------------

async def run() -> None:
    setup_environment()

    configs = get_model_configs()
    if not configs:
        logger.error("No API keys found. Set at least one key in .env and re-run.")
        return

    print(f"\n{'=' * 60}")
    print("MULTI-MODEL LLM EVALUATION PLATFORM")
    print(f"{'=' * 60}")
    print(f"Models configured: {', '.join(c.model_name for c in configs)}")

    engine = MultiModelEvaluationEngine(configs)
    prompts = build_prompt_suite()
    print(f"Prompts to evaluate: {len(prompts)} across {len({p.category for p in prompts})} categories\n")

    # Run all prompts concurrently (respects _MAX_CACHE_SIZE and per-model semaphore)
    logger.info("Starting evaluation …")
    results = await engine.batch_evaluate_async(prompts, max_concurrency=5)
    logger.info("Evaluation complete – %d/%d prompts succeeded", len(results), len(prompts))

    if not results:
        logger.error("No results produced.")
        return

    # Inline summary per prompt
    for r in results:
        ok = sum(1 for resp in r.responses if not resp.error)
        print(f"  [{r.prompt_id}]  {ok}/{len(r.responses)} OK  "
              f"best={r.best_response}  consensus={r.consensus_score:.2f}")

    df = engine.generate_report(results, "dataframe")

    print_analysis(results, engine)
    save_reports(results, df)

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    asyncio.run(run())
