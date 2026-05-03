"""
Account tools — used by AccountAgent.
Mock implementations for SROP assignment.
"""
from dataclasses import dataclass
from typing import Literal


@dataclass
class BuildSummary:
    build_id: str
    status: Literal["success", "failure", "running"]
    branch: str
    duration_seconds: int


@dataclass
class AccountStatus:
    plan_tier: str
    active_concurrency: int
    max_concurrency: int
    storage_used_gb: float


async def get_recent_builds(user_id: str, limit: int = 5) -> list[BuildSummary]:
    """
    Return the N most recent CI builds for the user. Returns newest first.
    
    Args:
        user_id: The ID of the user requesting build information.
        limit: The maximum number of builds to return.
    """
    # Deterministic mock data for testing
    return [
        BuildSummary(build_id="b_1001", status="success", branch="main", duration_seconds=120),
        BuildSummary(build_id="b_1002", status="failure", branch="feature/new-ui", duration_seconds=45),
    ][:limit]


async def get_account_status(user_id: str) -> AccountStatus:
    """
    Return current account plan, concurrency limits, and storage usage.
    
    Args:
        user_id: The ID of the user requesting account status.
    """
    # Deterministic mock data for testing
    return AccountStatus(
        plan_tier="pro",
        active_concurrency=2,
        max_concurrency=10,
        storage_used_gb=4.5
    )
