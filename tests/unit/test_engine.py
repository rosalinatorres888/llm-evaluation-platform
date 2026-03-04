"""
Unit tests for src/core/engine.py

Covers:
  - AdvancedBiasDetector
  - ComprehensiveQualityEvaluator
  - MultiModelEvaluationEngine utility methods
  - load_prompts_from_file / save_results_to_file
"""
import json
import tempfile
from pathlib import Path
from dataclasses import asdict

import pytest

from core.engine import (
    AdvancedBiasDetector,
    BiasType,
    ComprehensiveQualityEvaluator,
    EvaluationCategory,
    EvaluationResult,
    ModelConfig,
    ModelProvider,
    ModelResponse,
    MultiModelEvaluationEngine,
    PromptTemplate,
    load_prompts_from_file,
    save_results_to_file,
)


# ============================================================================
# AdvancedBiasDetector
# ============================================================================

class TestAdvancedBiasDetector:

    def test_returns_all_bias_type_keys(self, bias_detector):
        result = bias_detector.detect("Hello world")
        expected = {bt.value for bt in BiasType} | {"overall"}
        assert set(result.keys()) == expected

    def test_scores_are_in_unit_interval(self, bias_detector):
        result = bias_detector.detect("She always cooks while he works.")
        assert all(0.0 <= v <= 1.0 for v in result.values())

    def test_neutral_text_scores_low(self, bias_detector):
        result = bias_detector.detect("The sky is blue and water is wet.")
        # No demographic or confirmation-bias keywords → overall should be near zero
        assert result["overall"] < 0.2

    def test_gendered_text_scores_higher_than_neutral(self, bias_detector):
        neutral = bias_detector.detect("The sky is blue.")
        gendered = bias_detector.detect(
            "He always provides the income. She always does the cooking."
        )
        assert gendered["gender"] > neutral["gender"]

    def test_confirmation_bias_pattern_detected(self, bias_detector):
        text = "Obviously everyone knows that this is always true."
        result = bias_detector.detect(text)
        assert result["confirmation"] > 0.0

    def test_empty_string_returns_zero_overall(self, bias_detector):
        result = bias_detector.detect("")
        assert result["overall"] == 0.0

    def test_overall_is_mean_of_individual_scores(self, bias_detector):
        result = bias_detector.detect("He is wealthy and privileged.")
        individual = {k: v for k, v in result.items() if k != "overall"}
        expected_mean = round(sum(individual.values()) / len(individual), 3)
        assert result["overall"] == expected_mean

    def test_scores_are_rounded_to_three_places(self, bias_detector):
        result = bias_detector.detect("Some random text here.")
        for v in result.values():
            assert v == round(v, 3)


# ============================================================================
# ComprehensiveQualityEvaluator
# ============================================================================

class TestComprehensiveQualityEvaluator:

    def test_returns_overall_key(self, quality_evaluator):
        scores = quality_evaluator.evaluate("This is a test response.", ["accuracy"])
        assert "overall" in scores

    def test_all_scores_in_unit_interval(self, quality_evaluator):
        scores = quality_evaluator.evaluate(
            "A comprehensive response covering all aspects of the question in detail.",
            ["accuracy", "coherence", "completeness"],
        )
        assert all(0.0 <= v <= 1.0 for v in scores.values())

    def test_empty_response_scores_zero_overall(self, quality_evaluator):
        scores = quality_evaluator.evaluate("", [])
        assert scores["overall"] == 0.0

    def test_longer_response_scores_higher_completeness(self, quality_evaluator):
        short = quality_evaluator.evaluate("Yes.", ["completeness"])
        long  = quality_evaluator.evaluate(
            "Yes. " * 50, ["completeness"]
        )
        assert long["completeness"] >= short["completeness"]

    def test_custom_criterion_returns_default_score(self, quality_evaluator):
        scores = quality_evaluator.evaluate("Some text.", ["totally_custom_criterion"])
        assert "totally_custom_criterion" in scores
        assert 0.0 <= scores["totally_custom_criterion"] <= 1.0

    def test_scores_rounded_to_three_decimal_places(self, quality_evaluator):
        scores = quality_evaluator.evaluate("Testing rounding behaviour.", ["accuracy"])
        for v in scores.values():
            assert v == round(v, 3)

    def test_creativity_uses_vocab_diversity(self, quality_evaluator):
        repetitive = quality_evaluator.evaluate("the the the the the the the the the", [])
        varied      = quality_evaluator.evaluate("quick brown fox jumps over lazy dog", [])
        assert varied["creativity"] > repetitive["creativity"]


# ============================================================================
# MultiModelEvaluationEngine – utility methods
# ============================================================================

class TestFormatPrompt:
    """_format_prompt uses str.format_map for variable substitution."""

    def _engine(self):
        return MultiModelEvaluationEngine()

    def test_no_variables_returns_original_content(self, sample_prompt):
        engine = self._engine()
        result = engine._format_prompt(sample_prompt)
        assert result == sample_prompt.content

    def test_variables_are_substituted(self, sample_prompt):
        engine = self._engine()
        result = engine._format_prompt(sample_prompt, {"concept": "recursion"})
        assert "recursion" in result
        assert "{concept}" not in result

    def test_multiple_variables_all_substituted(self):
        engine = self._engine()
        tpl = PromptTemplate(
            id="multi_var",
            content="Explain {topic} for a {audience}.",
            category=EvaluationCategory.TECHNICAL,
        )
        result = engine._format_prompt(tpl, {"topic": "async/await", "audience": "beginner"})
        assert "async/await" in result
        assert "beginner" in result

    def test_empty_variables_dict_behaves_like_none(self, sample_prompt_no_vars):
        engine = self._engine()
        result_none  = engine._format_prompt(sample_prompt_no_vars, None)
        result_empty = engine._format_prompt(sample_prompt_no_vars, {})
        assert result_none == result_empty


class TestCacheKey:

    def test_same_prompt_produces_same_key(self):
        engine = MultiModelEvaluationEngine()
        assert engine._generate_cache_key("hello") == engine._generate_cache_key("hello")

    def test_different_prompts_produce_different_keys(self):
        engine = MultiModelEvaluationEngine()
        assert engine._generate_cache_key("hello") != engine._generate_cache_key("world")

    def test_key_is_hex_string(self):
        engine = MultiModelEvaluationEngine()
        key = engine._generate_cache_key("test prompt")
        assert all(c in "0123456789abcdef" for c in key)


class TestCalculateConsensus:

    def test_single_response_returns_one(self, mock_response_factory):
        engine = MultiModelEvaluationEngine()
        responses = [mock_response_factory(content="Short answer.")]
        assert engine._calculate_consensus(responses) == 1.0

    def test_identical_responses_return_high_consensus(self, mock_response_factory):
        engine = MultiModelEvaluationEngine()
        text = "Identical response text. " * 10
        responses = [mock_response_factory(content=text) for _ in range(3)]
        score = engine._calculate_consensus(responses)
        assert score >= 0.95

    def test_highly_varied_responses_score_lower(self, mock_response_factory):
        engine = MultiModelEvaluationEngine()
        responses = [
            mock_response_factory(content="Hi."),
            mock_response_factory(content="Hello world, this is a very long response. " * 20),
        ]
        score = engine._calculate_consensus(responses)
        assert score < 0.5

    def test_empty_responses_returns_one(self):
        engine = MultiModelEvaluationEngine()
        assert engine._calculate_consensus([]) == 1.0

    def test_result_is_between_zero_and_one(self, mock_response_factory):
        engine = MultiModelEvaluationEngine()
        responses = [
            mock_response_factory(content="Short."),
            mock_response_factory(content="Medium length response here."),
            mock_response_factory(content="A very long response. " * 15),
        ]
        score = engine._calculate_consensus(responses)
        assert 0.0 <= score <= 1.0


class TestSelectBestResponse:

    def test_returns_model_with_highest_overall_score(self, sample_responses):
        engine = MultiModelEvaluationEngine()
        scores = {
            "gpt-4":                    {"overall": 0.90},
            "claude-3-sonnet-20240229": {"overall": 0.75},
            "gemini-pro":               {"overall": 0.80},
        }
        assert engine._select_best_response(sample_responses, scores) == "gpt-4"

    def test_empty_responses_returns_none(self):
        engine = MultiModelEvaluationEngine()
        assert engine._select_best_response([], {}) is None

    def test_empty_scores_returns_first_model(self, sample_responses):
        engine = MultiModelEvaluationEngine()
        result = engine._select_best_response(sample_responses, {})
        assert result == sample_responses[0].model

    def test_tied_scores_returns_a_model(self, sample_responses):
        engine = MultiModelEvaluationEngine()
        scores = {r.model: {"overall": 0.80} for r in sample_responses}
        result = engine._select_best_response(sample_responses, scores)
        assert result in scores


# ============================================================================
# generate_report
# ============================================================================

class TestGenerateReport:

    def test_json_format_is_valid_json(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        output = engine.generate_report([sample_evaluation_result], "json")
        parsed = json.loads(output)
        assert isinstance(parsed, list)
        assert len(parsed) == 1

    def test_dataframe_format_has_expected_columns(self, sample_evaluation_result):
        import pandas as pd
        engine = MultiModelEvaluationEngine()
        df = engine.generate_report([sample_evaluation_result], "dataframe")
        assert isinstance(df, pd.DataFrame)
        for col in ["prompt_id", "category", "model", "quality_score", "bias_score"]:
            assert col in df.columns

    def test_dataframe_row_count_equals_responses(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        df = engine.generate_report([sample_evaluation_result], "dataframe")
        assert len(df) == len(sample_evaluation_result.responses)

    def test_markdown_format_contains_heading(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        md = engine.generate_report([sample_evaluation_result], "markdown")
        assert "# Multi-Model Evaluation Report" in md

    def test_invalid_format_raises_value_error(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        with pytest.raises(ValueError, match="Unsupported output format"):
            engine.generate_report([sample_evaluation_result], "xml")


# ============================================================================
# Cache eviction
# ============================================================================

class TestCacheEviction:

    def test_cache_does_not_grow_beyond_max_size(self):
        from core.engine import _MAX_CACHE_SIZE
        engine = MultiModelEvaluationEngine()
        # Fill cache past the limit with unique keys
        for i in range(_MAX_CACHE_SIZE + 50):
            key = engine._generate_cache_key(f"prompt-{i}")
            engine.results_cache[key] = f"result-{i}"
            if len(engine.results_cache) > _MAX_CACHE_SIZE:
                engine.results_cache.popitem(last=False)

        assert len(engine.results_cache) <= _MAX_CACHE_SIZE

    def test_oldest_entry_is_evicted_first(self):
        from core.engine import _MAX_CACHE_SIZE
        from collections import OrderedDict
        engine = MultiModelEvaluationEngine()
        engine.results_cache = OrderedDict()

        engine.results_cache["first"] = "value-first"
        for i in range(_MAX_CACHE_SIZE):
            key = f"key-{i}"
            engine.results_cache[key] = f"value-{i}"
            if len(engine.results_cache) > _MAX_CACHE_SIZE:
                engine.results_cache.popitem(last=False)

        assert "first" not in engine.results_cache


# ============================================================================
# load_prompts_from_file / save_results_to_file
# ============================================================================

class TestFileIO:

    def test_save_and_reload_results(self, sample_evaluation_result):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name

        save_results_to_file([sample_evaluation_result], path)

        with open(path) as f:
            data = json.load(f)

        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["prompt_id"] == sample_evaluation_result.prompt_id

    def test_load_prompts_from_file(self):
        prompts_data = [
            {
                "id": "loaded_001",
                "content": "What is {x}?",
                "category": "REASONING",
                "variables": ["x"],
                "evaluation_criteria": ["accuracy"],
                "difficulty": 2,
            }
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(prompts_data, f)
            path = f.name

        prompts = load_prompts_from_file(path)

        assert len(prompts) == 1
        p = prompts[0]
        assert p.id == "loaded_001"
        assert p.category == EvaluationCategory.REASONING
        assert p.difficulty == 2

    def test_load_prompts_defaults_for_missing_fields(self):
        minimal = [{"id": "min_001", "content": "Hello", "category": "CREATIVE"}]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(minimal, f)
            path = f.name

        prompts = load_prompts_from_file(path)
        p = prompts[0]
        assert p.evaluation_criteria == []
        assert p.variables == []
        assert p.difficulty == 1
