
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.agent import run_agent
from src.approvals import (
    approve_action,
    list_pending_actions,
    reject_action,
    request_approval,
)
from src.cost_control import start_controlled_run
from src.database import (
    initialize_database,
    get_run,
    get_run_steps,
    get_usage_summary,
    update_run_status,
    RunLimitExceeded,
)
from src.guardrails import _mask_pii


app = FastAPI(
    title="Business Operations Agent - Task 4",
    description="Agent execution, human approval, audit logging, and cost controls.",
    version="1.0.0",
)


@app.on_event("startup")
def startup():
    initialize_database()


class RunRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=150)
    goal: str = Field(min_length=1, max_length=3000)


class ProtectedActionRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=150)
    action_type: str
    action_input: dict


class ReviewRequest(BaseModel):
    reviewer: str = Field(
        default="reviewer",
        min_length=1,
        max_length=150,
    )


# --------------------------------------------------
# Health check
# --------------------------------------------------

@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "Business Operations Agent",
        "task": 4,
    }


# --------------------------------------------------
# Task 4 demo interface
# --------------------------------------------------

@app.get("/demo", include_in_schema=False)
def demo_page():
    demo_file = (
        Path(__file__).resolve().parent.parent
        / "task-4-demo-and-presentation"
        / "templates"
        / "index.html"
    )

    return FileResponse(demo_file)


# --------------------------------------------------
# Create and execute an agent run
# --------------------------------------------------

@app.post("/runs", status_code=201)
def create_new_run(request: RunRequest):
    run_id = str(uuid4())

    try:
        start_controlled_run(
            run_id=run_id,
            user_id=request.user_id,
            goal=_mask_pii(request.goal.strip()),
        )

        result = run_agent(
            goal=request.goal.strip(),
            run_id=run_id,
            persist=True,
            user_id=request.user_id,
        )

    except RunLimitExceeded as error:
        raise HTTPException(
            status_code=429,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {str(error)}",
        )

    return {
        "run_id": run_id,
        "user_id": request.user_id,
        "status": result["status"],
        "result": result,
    }


# --------------------------------------------------
# Manually create a protected action
# --------------------------------------------------

@app.post("/runs/{run_id}/actions", status_code=202)
def create_protected_action(
    run_id: str,
    request: ProtectedActionRequest,
):
    try:
        return request_approval(
            run_id=run_id,
            user_id=request.user_id,
            action_type=request.action_type,
            action_input=request.action_input,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except PermissionError as error:
        raise HTTPException(
            status_code=403,
            detail=str(error),
        )


# --------------------------------------------------
# List pending human approvals
# --------------------------------------------------

@app.get("/pending-actions")
def get_pending_actions():
    return list_pending_actions()


# --------------------------------------------------
# Approve an action and resume the paused agent
# --------------------------------------------------

@app.post("/pending-actions/{action_id}/approve")
def approve_pending_action(
    action_id: int,
    request: ReviewRequest = ReviewRequest(),
):
    try:
        approval = approve_action(
            action_id=action_id,
            reviewer=request.reviewer,
        )

        update_run_status(
            approval["run_id"],
            "running",
        )

        result = run_agent(
            goal="",
            run_id=approval["run_id"],
            persist=True,
            user_id=approval["user_id"],
            resume=True,
            approved_action=approval,
        )

        return {
            "status": "approved_and_resumed",
            "approval": approval,
            "agent_status": result["status"],
            "result": result,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except PermissionError as error:
        raise HTTPException(
            status_code=403,
            detail=str(error),
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Approval or agent resumption failed: {str(error)}",
        )


# --------------------------------------------------
# Reject an action
# --------------------------------------------------

@app.post("/pending-actions/{action_id}/reject")
def reject_pending_action(
    action_id: int,
    request: ReviewRequest,
):
    try:
        result = reject_action(
            action_id=action_id,
            reviewer=request.reviewer,
        )

        return {
            **result,
            "agent_message": (
                "The protected operation was rejected. "
                "The email was not sent."
            ),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )


# --------------------------------------------------
# Inspect an agent run and its audit trail
# --------------------------------------------------

@app.get("/runs/{run_id}")
def inspect_run(run_id: str):
    run = get_run(run_id)

    if run is None:
        raise HTTPException(
            status_code=404,
            detail="Run not found.",
        )

    return {
        "run": run,
        "steps": get_run_steps(run_id),
    }


# --------------------------------------------------
# Usage and cost statistics
# --------------------------------------------------

@app.get("/usage")
def usage():
    return get_usage_summary()
