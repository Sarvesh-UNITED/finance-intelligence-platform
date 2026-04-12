"""Unit tests for utils/helpers.py, ai/embeddings.py, and ai/llm.py pure logic.

Tests are grouped by the function under test and use only pytest builtins.
No mocking libraries are used — all tests exercise real logic against
controlled inputs or temporary filesystem artefacts.
"""

import datetime
import os

import pandas as pd
import pytest
import yaml

from ai.embeddings import prepare_macro_documents
from ai.llm import build_rag_prompt
from utils.helpers import ensure_directory, load_config, validate_date_format


# =============================================================================
# TestValidateDateFormat
# =============================================================================


class TestValidateDateFormat:
    """Tests for utils.helpers.validate_date_format."""

    def test_valid_date_returns_true(self):
        """A correctly formatted, real calendar date should return True."""
        assert validate_date_format("2024-01-01") is True

    def test_wrong_format_returns_false(self):
        """A date in DD-MM-YYYY format does not match YYYY-MM-DD, returns False."""
        assert validate_date_format("01-01-2024") is False

    def test_impossible_date_returns_false(self):
        """February 30 does not exist in any year, so the function returns False."""
        assert validate_date_format("2024-02-30") is False

    def test_empty_string_returns_false(self):
        """An empty string has no date structure and should return False."""
        assert validate_date_format("") is False

    def test_random_string_returns_false(self):
        """A completely non-date string should return False."""
        assert validate_date_format("not-a-date") is False


# =============================================================================
# TestEnsureDirectory
# =============================================================================


class TestEnsureDirectory:
    """Tests for utils.helpers.ensure_directory."""

    def test_creates_directory_when_absent(self, tmp_path):
        """ensure_directory should create the target directory if it does not exist."""
        new_dir = str(tmp_path / "new_subdir")
        assert not os.path.exists(new_dir)

        ensure_directory(new_dir)

        assert os.path.isdir(new_dir)

    def test_does_not_raise_when_directory_exists(self, tmp_path):
        """Calling ensure_directory on an existing directory should not raise."""
        existing_dir = str(tmp_path / "existing_subdir")
        os.makedirs(existing_dir)

        try:
            ensure_directory(existing_dir)
        except Exception as exc:  # pragma: no cover
            pytest.fail(
                f"ensure_directory raised unexpectedly on existing directory: {exc}"
            )


# =============================================================================
# TestLoadConfig
# =============================================================================


class TestLoadConfig:
    """Tests for utils.helpers.load_config."""

    def test_raises_file_not_found_for_missing_file(self, tmp_path):
        """load_config should raise FileNotFoundError when the path does not exist."""
        missing_path = str(tmp_path / "nonexistent.yaml")

        with pytest.raises(FileNotFoundError):
            load_config(missing_path)

    def test_returns_dict_for_valid_yaml(self, tmp_path):
        """load_config should parse a valid YAML file and return a dictionary."""
        config_data = {
            "project": {"name": "Test Project", "version": "0.1.0"},
            "data": {"start_date": "2020-01-01"},
        }
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(yaml.dump(config_data), encoding="utf-8")

        result = load_config(str(config_file))

        assert isinstance(result, dict)
        assert result["project"]["name"] == "Test Project"
        assert result["data"]["start_date"] == "2020-01-01"


# =============================================================================
# TestPrepareMarcoDocuments
# =============================================================================


class TestPrepareMarcoDocuments:
    """Tests for ai.embeddings.prepare_macro_documents."""

    def _make_single_row_df(self) -> pd.DataFrame:
        """Return a one-row macro indicators DataFrame with known values."""
        return pd.DataFrame([{
            "date": datetime.date(2023, 6, 1),
            "indicator_code": "UNRATE",
            "indicator_name": "Unemployment Rate",
            "value": 3.6,
            "frequency": "monthly",
            "unit": "percent",
        }])

    def test_document_id_format(self):
        """The document id must follow the pattern '{indicator_code}_{date}'."""
        df = self._make_single_row_df()
        docs = prepare_macro_documents(df)

        assert len(docs) == 1
        assert docs[0]["id"] == "UNRATE_2023-06-01"

    def test_document_has_required_keys(self):
        """Each document dict must contain 'id', 'text', and 'metadata' keys."""
        df = self._make_single_row_df()
        docs = prepare_macro_documents(df)

        assert "id" in docs[0]
        assert "text" in docs[0]
        assert "metadata" in docs[0]

    def test_document_text_contains_indicator_info(self):
        """The document text should reference the indicator name, value, and unit."""
        df = self._make_single_row_df()
        docs = prepare_macro_documents(df)
        text = docs[0]["text"]

        assert "Unemployment Rate" in text
        assert "3.6" in text
        assert "percent" in text


# =============================================================================
# TestBuildRagPrompt
# =============================================================================


class TestBuildRagPrompt:
    """Tests for ai.llm.build_rag_prompt."""

    def test_raises_value_error_on_empty_question(self):
        """build_rag_prompt should raise ValueError when question is an empty string."""
        with pytest.raises(ValueError, match="question"):
            build_rag_prompt("", ["Some context chunk."])

    def test_raises_value_error_on_empty_context(self):
        """build_rag_prompt should raise ValueError when context_chunks is empty."""
        with pytest.raises(ValueError, match="context_chunks"):
            build_rag_prompt("What is the CPI?", [])

    def test_returns_string_containing_question(self):
        """The returned prompt must be a string that contains the original question."""
        question = "What was the unemployment rate in June 2023?"
        chunks = ["On 2023-06-01, UNRATE was 3.6 percent. This is a monthly indicator."]

        prompt = build_rag_prompt(question, chunks)

        assert isinstance(prompt, str)
        assert question in prompt

    def test_prompt_contains_context_chunk(self):
        """The returned prompt must embed the supplied context chunk."""
        chunk = "On 2023-06-01, UNRATE was 3.6 percent. This is a monthly indicator."
        prompt = build_rag_prompt("What was unemployment?", [chunk])

        assert chunk in prompt

    def test_prompt_contains_system_instruction(self):
        """The prompt must include the financial analyst system instruction."""
        prompt = build_rag_prompt(
            "What is GDP?",
            ["On 2023-01-01, GDP was 26500.0 billions_usd."],
        )

        assert "financial analyst assistant" in prompt
