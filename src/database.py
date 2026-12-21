
import os

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:YOUR_PASSWORD@localhost:5432/business_operations_agent",
)


def get_connection():
    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
    )


def initialize_database():
    """Create tables required by Tasks 1, 2, and 3."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sales (
                    id SERIAL PRIMARY KEY,
                    month VARCHAR(20) UNIQUE NOT NULL,
                    revenue NUMERIC(12, 2) NOT NULL
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS memory_facts (
                    id SERIAL PRIMARY KEY,
                    run_id VARCHAR(100) NOT NULL,
                    fact TEXT NOT NULL,
                    embedding JSONB NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id VARCHAR(100) PRIMARY KEY,
                    user_id VARCHAR(150) NOT NULL,
                    goal TEXT NOT NULL,
                    status VARCHAR(40) NOT NULL DEFAULT 'running',
                    tokens_used INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("""
                            ALTER TABLE agent_runs
                            ADD COLUMN IF NOT EXISTS execution_state JSONB;
             """)

            cur.execute("""
                            ALTER TABLE agent_runs
                            ADD COLUMN IF NOT EXISTS state_version INTEGER NOT NULL DEFAULT 1;
             """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_agent_runs_user_created
                ON agent_runs (user_id, created_at);
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS pending_actions (
                    id BIGSERIAL PRIMARY KEY,
                    run_id VARCHAR(100) NOT NULL
                        REFERENCES agent_runs(run_id),
                    user_id VARCHAR(150) NOT NULL,
                    action_type VARCHAR(30) NOT NULL,
                    action_input JSONB NOT NULL,
                    status VARCHAR(30) NOT NULL DEFAULT 'pending',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    reviewed_at TIMESTAMPTZ,
                    reviewed_by VARCHAR(150)
                );
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_pending_actions_status
                ON pending_actions (status, created_at);
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS agent_steps (
                    id BIGSERIAL PRIMARY KEY,
                    run_id VARCHAR(100) NOT NULL
                        REFERENCES agent_runs(run_id),
                    timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    step INTEGER NOT NULL,
                    thought TEXT,
                    action VARCHAR(100),
                    action_input JSONB,
                    observation TEXT,
                    tokens INTEGER NOT NULL DEFAULT 0,
                    status VARCHAR(40) NOT NULL
                );
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_agent_steps_run
                ON agent_steps (run_id, step);
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS action_executions (
                    id BIGSERIAL PRIMARY KEY,
                    pending_action_id BIGINT NOT NULL UNIQUE
                        REFERENCES pending_actions(id),
                    run_id VARCHAR(100) NOT NULL,
                    action_type VARCHAR(30) NOT NULL,
                    action_input JSONB NOT NULL,
                    execution_result JSONB NOT NULL,
                    executed_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cur.execute("""
                INSERT INTO sales (month, revenue)
                VALUES (%s, %s)
                ON CONFLICT (month) DO NOTHING;
            """, ("March", 482000))

        conn.commit()


def get_sales_for_month(month: str):
    """Read sales using a parameterised query."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT month, revenue
                FROM sales
                WHERE LOWER(month) = LOWER(%s);
            """, (month,))
            return cur.fetchone()


class RunLimitExceeded(Exception):
    """Raised when a user exceeds the hourly run limit."""


class TokenBudgetExceeded(Exception):
    """Raised when a run exceeds its token budget."""


def create_run(run_id: str, user_id: str, goal: str, max_runs: int = 5):
    """Create a run while enforcing the per-user hourly limit."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            # Serialize run creation for this user.
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s));",
                (user_id,),
            )

            cur.execute("""
                SELECT COUNT(*) AS run_count
                FROM agent_runs
                WHERE user_id = %s
                  AND created_at >= NOW() - INTERVAL '1 hour';
            """, (user_id,))

            count = cur.fetchone()["run_count"]

            if count >= max_runs:
                raise RunLimitExceeded(
                    f"Maximum of {max_runs} runs per user per hour reached."
                )

            cur.execute("""
                INSERT INTO agent_runs (run_id, user_id, goal, status)
                VALUES (%s, %s, %s, 'running');
            """, (run_id, user_id, goal))

        conn.commit()
def save_execution_state(run_id: str, state: dict):
    """Persist the agent's execution state for later resumption."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE agent_runs
                SET execution_state = %s,
                    updated_at = NOW()
                WHERE run_id = %s;
            """, (Jsonb(state), run_id))

            if cur.rowcount == 0:
                raise ValueError("Run not found.")

        conn.commit()


def get_execution_state(run_id: str):
    """Retrieve the saved execution state of a run."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT execution_state, state_version
                FROM agent_runs
                WHERE run_id = %s;
            """, (run_id,))

            row = cur.fetchone()

            if row is None:
                raise ValueError("Run not found.")

            return row

def update_run_status(run_id: str, status: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE agent_runs
                SET status = %s, updated_at = NOW()
                WHERE run_id = %s;
            """, (status, run_id))
        conn.commit()



def add_run_tokens(run_id: str, tokens: int, max_tokens: int):
    """Record actual token usage and report whether the budget was exceeded."""

    if tokens < 0:
        raise ValueError("Token usage cannot be negative.")

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT tokens_used, status
                FROM agent_runs
                WHERE run_id = %s
                FOR UPDATE;
            """, (run_id,))

            row = cur.fetchone()

            if row is None:
                raise ValueError("Run not found.")

            new_total = row["tokens_used"] + tokens
            exceeded = new_total > max_tokens

            cur.execute("""
                UPDATE agent_runs
                SET tokens_used = %s,
                    status = CASE
                        WHEN %s THEN 'token_budget_exceeded'
                        ELSE status
                    END,
                    updated_at = NOW()
                WHERE run_id = %s;
            """, (new_total, exceeded, run_id))

        conn.commit()

    return {
        "tokens_used": new_total,
        "budget_exceeded": exceeded,
        "max_tokens": max_tokens,
    }



def get_run(run_id: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT run_id, user_id, goal, status,
                       tokens_used, created_at, updated_at
                FROM agent_runs
                WHERE run_id = %s;
            """, (run_id,))
            return cur.fetchone()


def get_run_steps(run_id: str):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT timestamp, step, thought, action,
                       action_input, observation, tokens, status
                FROM agent_steps
                WHERE run_id = %s
                ORDER BY step, id;
            """, (run_id,))
            return cur.fetchall()


def get_usage_summary():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*) AS total_runs,
                    COALESCE(SUM(tokens_used), 0) AS total_tokens,
                    COUNT(*) FILTER (WHERE status = 'completed')
                        AS completed_runs,
                    COUNT(*) FILTER (WHERE status = 'rejected')
                        AS rejected_runs,
                    COUNT(*) FILTER (WHERE status = 'awaiting_approval')
                        AS awaiting_approval_runs
                FROM agent_runs;
            """)
            return cur.fetchone()


def json_value(value):
    """Convert Python data into a PostgreSQL JSONB value."""
    return Jsonb(value)
