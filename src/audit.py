
import json

from src.database import get_connection, json_value
from src.guardrails import _mask_pii


def _safe_value(value):
    """Mask PII in nested strings before storing audit data."""

    if isinstance(value, str):
        return _mask_pii(value)

    if isinstance(value, dict):
        return {
            _mask_pii(str(key)): _safe_value(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [_safe_value(item) for item in value]

    return value


def log_step(
    run_id: str,
    step: int,
    thought: str,
    action: str,
    action_input: dict,
    observation: str,
    tokens: int = 0,
    status: str = "completed",
):
    """Persist one PII-masked agent step."""

    safe_thought = _mask_pii(str(thought))
    safe_action = _mask_pii(str(action))
    safe_input = _safe_value(action_input)
    safe_observation = _mask_pii(str(observation))

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO agent_steps (
                    run_id, step, thought, action,
                    action_input, observation, tokens, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """, (
                run_id,
                step,
                safe_thought,
                safe_action,
                json_value(safe_input),
                safe_observation,
                max(0, int(tokens)),
                status,
            ))

        conn.commit()
