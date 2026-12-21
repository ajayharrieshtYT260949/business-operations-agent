
import json

from src.database import get_connection, json_value
from src.guardrails import _mask_pii


ALLOWED_PROTECTED_ACTIONS = {"SEND_DELETE"}


def classify_action(action: str, arguments: dict | None = None) -> str:
    """Return the permission category for an action."""

    if action in {"query_sales", "search_kb", "calculate"}:
        return "READ"

    if action == "draft_email":
        if arguments and arguments.get("send") is True:
            return "SEND_DELETE"
        return "WRITE"

    if action in ALLOWED_PROTECTED_ACTIONS:
        return "SEND_DELETE"

    raise ValueError(f"Unknown action: {action}")


def request_approval(
    run_id: str,
    user_id: str,
    action_type: str,
    action_input: dict,
):
    """Persist a protected action without executing it."""

    if action_type not in ALLOWED_PROTECTED_ACTIONS:
        raise ValueError("This action does not require protected approval.")

    if not isinstance(action_input, dict):
        raise ValueError("Action input must be an object.")

    # Mask sensitive information before storing the pending action.
    masked_input = json.loads(
        _mask_pii(json.dumps(action_input, default=str))
    )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT run_id, user_id, status
                FROM agent_runs
                WHERE run_id = %s
                FOR UPDATE;
            """, (run_id,))

            run = cur.fetchone()

            if run is None:
                raise ValueError("Run not found.")

            if run["user_id"] != user_id:
                raise PermissionError("Run does not belong to this user.")

            if run["status"] != "running":
                raise ValueError("Run is not accepting new actions.")

            cur.execute("""
                INSERT INTO pending_actions (
                    run_id, user_id, action_type, action_input, status
                )
                VALUES (%s, %s, %s, %s, 'pending')
                RETURNING id;
            """, (
                run_id,
                user_id,
                action_type,
                json_value(masked_input),
            ))

            action_id = cur.fetchone()["id"]

            cur.execute("""
                UPDATE agent_runs
                SET status = 'awaiting_approval',
                    updated_at = NOW()
                WHERE run_id = %s;
            """, (run_id,))

        conn.commit()

    return {
        "id": action_id,
        "run_id": run_id,
        "status": "pending",
        "message": "Action is waiting for human approval.",
    }


def list_pending_actions():
    """Return all actions awaiting human review."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, run_id, user_id, action_type,
                       action_input, status, created_at
                FROM pending_actions
                WHERE status = 'pending'
                ORDER BY created_at;
            """)
            return cur.fetchall()


def approve_action(action_id: int, reviewer: str = "reviewer"):
    """
    Approve and record one simulated protected action.

    The agent run remains awaiting_approval. The API must resume
    the agent before the run can become completed.
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, run_id, user_id, action_type,
                       action_input, status
                FROM pending_actions
                WHERE id = %s
                FOR UPDATE;
            """, (action_id,))

            action = cur.fetchone()

            if action is None:
                raise ValueError("Pending action not found.")

            if action["status"] != "pending":
                raise ValueError("Action has already been reviewed.")

            if action["action_type"] not in ALLOWED_PROTECTED_ACTIONS:
                raise ValueError("Unsupported protected action.")

            result = {
                "executed": True,
                "simulation": True,
                "action_type": action["action_type"],
                "message": (
                    "Human approval received. "
                    "The protected operation was simulated. "
                    "No external operation was performed."
                ),
            }

            cur.execute("""
                INSERT INTO action_executions (
                    pending_action_id, run_id, action_type,
                    action_input, execution_result
                )
                VALUES (%s, %s, %s, %s, %s);
            """, (
                action_id,
                action["run_id"],
                action["action_type"],
                json_value(action["action_input"]),
                json_value(result),
            ))

            cur.execute("""
                UPDATE pending_actions
                SET status = 'executed',
                    reviewed_at = NOW(),
                    reviewed_by = %s
                WHERE id = %s;
            """, (reviewer, action_id))

        conn.commit()

    return {
        "id": action_id,
        "run_id": action["run_id"],
        "user_id": action["user_id"],
        "action_type": action["action_type"],
        "action_input": action["action_input"],
        "status": "executed",
        "result": result,
    }



def reject_action(action_id: int, reviewer: str = "reviewer"):
    """Reject a pending action without executing it and audit the rejection."""

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, run_id, status
                FROM pending_actions
                WHERE id = %s
                FOR UPDATE;
            """, (action_id,))

            action = cur.fetchone()

            if action is None:
                raise ValueError("Pending action not found.")

            if action["status"] != "pending":
                raise ValueError("Action has already been reviewed.")

            cur.execute("""
                UPDATE pending_actions
                SET status = 'rejected',
                    reviewed_at = NOW(),
                    reviewed_by = %s
                WHERE id = %s;
            """, (reviewer, action_id))

            cur.execute("""
                UPDATE agent_runs
                SET status = 'rejected',
                    updated_at = NOW()
                WHERE run_id = %s;
            """, (action["run_id"],))

            # Record the human rejection in the audit trail.
            cur.execute("""
                INSERT INTO agent_steps (
                    run_id,
                    step,
                    thought,
                    action,
                    action_input,
                    observation,
                    tokens,
                    status
                )
                SELECT
                    %s,
                    COALESCE(MAX(step), 0) + 1,
                    %s,
                    %s,
                    %s,
                    %s,
                    0,
                    %s
                FROM agent_steps
                WHERE run_id = %s;
            """, (
                action["run_id"],
                "Human reviewer rejected the protected action.",
                "SEND_DELETE_REJECTED",
                json_value({"pending_action_id": action_id}),
                "Human approval was rejected. "
                "The protected operation was not executed.",
                "rejected",
                action["run_id"],
            ))

        conn.commit()

    return {
        "id": action_id,
        "run_id": action["run_id"],
        "status": "rejected",
        "executed": False,
        "message": "The protected action was rejected and was not executed.",
    }

