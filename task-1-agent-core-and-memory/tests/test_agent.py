
import pytest

from src.database import (
    initialize_database,
    get_sales_for_month,
)
from src.tools import (
    TOOL_REGISTRY,
    TOOL_SCHEMAS,
    calculate,
    query_sales,
    search_kb,
    draft_email,
    execute_tool,
)
from src.memory import add_short_term_message


@pytest.fixture(scope="module", autouse=True)
def setup_database():
    initialize_database()


def test_exactly_four_tools_registered():
    assert set(TOOL_REGISTRY) == {
        "query_sales",
        "search_kb",
        "calculate",
        "draft_email",
    }

    assert len(TOOL_SCHEMAS) == 4


def test_march_sales():
    result = query_sales("March")

    assert result["month"] == "March"
    assert result["revenue"] == 482000.0


def test_sales_query_uses_parameter():
    result = get_sales_for_month("March")

    assert result is not None
    assert float(result["revenue"]) == 482000.0


def test_calculator():
    result = calculate("482000 * 12 / 100")

    assert result["result"] == 57840


def test_calculator_rejects_unsafe_code():
    with pytest.raises(ValueError):
        calculate("__import__('os').system('whoami')")


def test_calculator_rejects_unsupported_syntax():
    with pytest.raises(ValueError):
        calculate("10 // 2")


def test_knowledge_base_search():
    result = search_kb("sales reporting policy")

    assert len(result) > 0
    assert "Sales reporting policy" in result[0]["title"]


def test_email_is_only_drafted():
    result = draft_email(
        "manager@example.com",
        "Monthly Sales Update",
        "March revenue was 482000.",
    )

    assert result["status"] == "draft_created"
    assert "No email was sent" in result["message"]


def test_invalid_tool_is_rejected():
    with pytest.raises(ValueError):
        execute_tool("delete_database", {})


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        execute_tool("query_sales", {"month": "March", "extra": "value"})


def test_short_term_memory_window():
    messages = []

    for number in range(12):
        messages = add_short_term_message(
            messages,
            "user",
            f"Message {number}",
        )

    assert len(messages) == 8
    assert messages[0]["content"] == "Message 4"
    assert messages[-1]["content"] == "Message 11"


def test_tool_schemas_have_required_fields():
    for name, schema in TOOL_SCHEMAS.items():
        assert schema["type"] == "object"
        assert "required" in schema
        assert "properties" in schema
        assert schema["additionalProperties"] is False
