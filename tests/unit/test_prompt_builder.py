
import json

import pytest

from rag.prompts import PromptBuilder


@pytest.fixture
def builder():
    return PromptBuilder()


def test_build_prompt(builder):
    result = builder.build(
        question="What is AI?",
        context="AI is artificial intelligence."
    )

    assert "AI is artificial intelligence." in result["user"]
    assert "What is AI?" in result["user"]
    assert result["system"] == builder.SYSTEM_PROMPT


def test_build_prompt_empty_question(builder):
    with pytest.raises(ValueError):
        builder.build("", "Some context")


def test_build_prompt_empty_context(builder):
    with pytest.raises(ValueError):
        builder.build("Some question", "")


def test_build_exam_prompt(builder):
    result = builder.build_exam(
        context="Python is a programming language.",
        num_questions=3
    )

    assert "exactly 3" in result["user"]
    assert result["system"] == builder.EXAM_SYSTEM_PROMPT


def test_build_exam_empty_context(builder):
    with pytest.raises(ValueError):
        builder.build_exam("")


def test_build_exam_invalid_question_count(builder):
    with pytest.raises(ValueError):
        builder.build_exam("Some context", num_questions=0)


def valid_exam_response():
    return {
        "questions": [
            {
                "question": "What is Python?",
                "options": [
                    "Programming language",
                    "Database",
                    "Operating system",
                    "Browser"
                ],
                "correct_answer": "Programming language",
                "explanation": "Python is a programming language.",
                "source_page": 1
            }
        ]
    }


def test_parse_valid_exam_response():
    response = json.dumps(valid_exam_response())

    result = PromptBuilder.parse_exam_response(response)

    assert len(result["questions"]) == 1
    assert result["questions"][0]["correct_answer"] == "Programming language"


def test_parse_json_inside_markdown_block():
    response = "```json\n" + json.dumps(valid_exam_response()) + "\n```"

    result = PromptBuilder.parse_exam_response(response)

    assert "questions" in result


def test_parse_empty_response():
    with pytest.raises(ValueError):
        PromptBuilder.parse_exam_response("")


def test_parse_invalid_json():
    with pytest.raises(ValueError):
        PromptBuilder.parse_exam_response("{invalid json}")


def test_parse_missing_questions():
    response = json.dumps({"data": []})

    with pytest.raises(ValueError):
        PromptBuilder.parse_exam_response(response)


def test_parse_question_missing_field():
    data = valid_exam_response()
    del data["questions"][0]["explanation"]

    with pytest.raises(ValueError):
        PromptBuilder.parse_exam_response(json.dumps(data))


def test_parse_question_with_wrong_option_count():
    data = valid_exam_response()
    data["questions"][0]["options"] = ["A", "B", "C"]

    with pytest.raises(ValueError):
        PromptBuilder.parse_exam_response(json.dumps(data))


def test_parse_wrong_correct_answer():
    data = valid_exam_response()
    data["questions"][0]["correct_answer"] = "Not an option"

    with pytest.raises(ValueError):
        PromptBuilder.parse_exam_response(json.dumps(data))
