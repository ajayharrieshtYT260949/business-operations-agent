
import pytest
from fastapi.testclient import TestClient

from src import app as app_module
from src import database
from src.database import RunLimitExceeded


client = TestClient(app_module.app)


def test_sixth_run_returns_http_429(monkeypatch):
    """The API must reject a run when the user reaches the hourly limit."""

    def reject_run(*args, **kwargs):
        raise RunLimitExceeded(
            "Maximum of 5 runs per user per hour reached."
        )

    monkeypatch.setattr(
        app_module,
        "start_controlled_run",
        reject_run,
    )

    response = client.post(
        "/runs",
        json={
            "user_id": "hourly-limit-test",
            "goal": "Calculate 100 + 200.",
        },
    )

    assert response.status_code == 429
    assert "Maximum of 5 runs per user per hour" in response.json()["detail"]


class FakeCursor:
    def __init__(self, tokens_used):
        self.tokens_used = tokens_used
        self.executed_queries = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, query, params=None):
        self.executed_queries.append((query, params))

    def fetchone(self):
        return {"tokens_used": self.tokens_used}


class FakeConnection:
    def __init__(self, tokens_used):
        self.fake_cursor = FakeCursor(tokens_used)
        self.committed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def cursor(self):
        return self.fake_cursor

    def commit(self):
        self.committed = True


@pytest.mark.parametrize(
    "existing_tokens,new_tokens,max_tokens,expected_total,expected_exceeded",
    [
        (900, 200, 1200, 1100, False),
        (1100, 200, 1200, 1300, True),
    ],
)
def test_token_budget_enforcement(
    monkeypatch,
    existing_tokens,
    new_tokens,
    max_tokens,
    expected_total,
    expected_exceeded,
):
    """Token usage must be recorded and budget overruns detected."""

    fake_connection = FakeConnection(existing_tokens)

    monkeypatch.setattr(
        database,
        "get_connection",
        lambda: fake_connection,
    )

    result = database.add_run_tokens(
        run_id="test-run",
        tokens=new_tokens,
        max_tokens=max_tokens,
    )

    assert result["tokens_used"] == expected_total
    assert result["budget_exceeded"] is expected_exceeded
    assert result["max_tokens"] == max_tokens
    assert fake_connection.committed is True

    update_query, update_params = (
        fake_connection.fake_cursor.executed_queries[-1]
    )

    assert "token_budget_exceeded" in update_query

    if expected_exceeded:
        assert update_params[1] is True
    else:
        assert update_params[1] is False
