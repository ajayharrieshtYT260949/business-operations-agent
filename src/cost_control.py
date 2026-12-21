
import os

from dotenv import load_dotenv

from src.database import (
    RunLimitExceeded,
    TokenBudgetExceeded,
    add_run_tokens,
    create_run,
)

load_dotenv()

MAX_RUNS_PER_HOUR = int(os.getenv("MAX_RUNS_PER_HOUR", "5"))
MAX_TOKENS_PER_RUN = int(os.getenv("MAX_TOKENS_PER_RUN", "1200"))


def start_controlled_run(run_id: str, user_id: str, goal: str):
    return create_run(
        run_id=run_id,
        user_id=user_id,
        goal=goal,
        max_runs=MAX_RUNS_PER_HOUR,
    )


def record_token_usage(run_id: str, tokens: int):
    return add_run_tokens(
        run_id=run_id,
        tokens=tokens,
        max_tokens=MAX_TOKENS_PER_RUN,
    )
