"""
SROP entrypoint — called by the message route.

This is the core of the assignment. It ties together:
  - Loading session state from DB
  - Running the ADK orchestrator with that state as context
  - Extracting routing decision and tool calls from ADK events
  - Recording the trace
  - Persisting updated session state to DB

The route calls: result = await pipeline.run(session_id, user_message, db)
It receives: PipelineResult(content, routed_to, trace_id)

Design questions you need to answer:
  1. How do you inject SessionState into the ADK agent so it knows the user's context?
     (system prompt injection vs ADK session state vs re-hydrating from message history)
  2. How do you determine WHICH sub-agent handled the turn from ADK's event stream?
  3. How do you capture tool calls (name, args, result) for the trace?
  4. What is your timeout strategy? (see settings.llm_timeout_seconds)
  5. If the DB write for state fails after the LLM responds, what do you do?

See docs/google-adk-guide.md for ADK event stream patterns.
"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import UTC, datetime

from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import root_agent
from app.api.errors import SessionNotFoundError, UpstreamTimeoutError
from app.db.models import AgentTrace, Message, Session
from app.settings import settings
from app.srop.state import SessionState


@dataclass
class PipelineResult:
    content: str
    routed_to: str
    trace_id: str


async def _collect_events(response, tool_calls, chunk_ids) -> tuple[str, str]:
    routed_to = "smalltalk"
    reply = ""
    async for event in response:
        # Extract tool calls safely (works for both real ADK events and FakeEvent mock)
        if hasattr(event, "get_function_calls"):
            for fc in event.get_function_calls():
                tool_calls.append({"tool_name": fc.name, "args": dict(fc.args) if fc.args else {}})
        elif hasattr(event, "type") and event.type == "tool_call":
            tool_calls.append(
                {"tool_name": getattr(event, "tool_name", ""), "args": getattr(event, "tool_args", {})}
            )

        if hasattr(event, "type") and event.type == "tool_result":
            if getattr(event, "tool_name", "") == "search_docs":
                res = getattr(event, "tool_result", [])
                if isinstance(res, list):
                    for item in res:
                        if hasattr(item, "chunk_id"):
                            chunk_ids.append(item.chunk_id)
                        elif isinstance(item, dict) and "chunk_id" in item:
                            chunk_ids.append(item["chunk_id"])

        # When ADK indicates this is the final turn response
        if hasattr(event, "is_final_response") and event.is_final_response():
            routed_to = getattr(event, "author", "smalltalk") or "smalltalk"
            if routed_to == "srop_root":
                if any(tc.get("tool_name") == "knowledge_agent" for tc in tool_calls):
                    routed_to = "knowledge"
                elif any(tc.get("tool_name") == "account_agent" for tc in tool_calls):
                    routed_to = "account"
                else:
                    routed_to = "smalltalk"
            if (
                hasattr(event, "content")
                and hasattr(event.content, "parts")
                and event.content.parts
            ):
                reply += event.content.parts[0].text
    return routed_to, reply


async def _run_agent(message: str) -> tuple[str, list[dict], list[str], str]:
    """Run root_agent for one turn. Returns (routed_to, tool_calls, chunk_ids, reply)."""
    runner = InMemoryRunner(agent=root_agent)
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="pipeline"
    )

    tool_calls: list[dict] = []
    chunk_ids: list[str] = []

    try:
        response = runner.run_async(
            user_id="pipeline",
            session_id=session.id,
            new_message=Content(role="user", parts=[Part.from_text(text=message)]),
        )
        routed_to, reply = await asyncio.wait_for(
            _collect_events(response, tool_calls, chunk_ids),
            timeout=settings.llm_timeout_seconds,
        )
    except TimeoutError:
        raise UpstreamTimeoutError(f"LLM timed out after {settings.llm_timeout_seconds}s")

    return routed_to, tool_calls, chunk_ids, reply


async def run(session_id: str, user_message: str, db: AsyncSession) -> PipelineResult:
    start_ms = time.monotonic()
    trace_id = str(uuid.uuid4())

    # 1. Fetch the session from the DB
    session_row = await db.get(Session, session_id)
    if session_row is None:
        raise SessionNotFoundError(f"Session {session_id} not found")

    from sqlalchemy.future import select

    # 2. Extract state (deserializes JSON to Pydantic model)
    state = SessionState.from_db_dict(session_row.state)

    # 3. Fetch message history
    history_stmt = select(Message).where(Message.session_id == session_id).order_by(Message.created_at)
    history_res = await db.execute(history_stmt)
    history_rows = history_res.scalars().all()
    
    history_text = ""
    if history_rows:
        history_text = (
            "CRITICAL INSTRUCTION: Treat the following conversation history as your own direct memory. "
            "Do NOT apologize for lacking memory, and do NOT mention that you are reading from a transcript. "
            "Just answer the user directly.\n\n"
            "Here is your conversation history with the user so far:\n"
        )
        for row in history_rows:
            role_name = "User" if row.role == "user" else "You"
            history_text += f"{role_name}: {row.content}\n"
        history_text += "\n"

    # 4. Build context-injected message
    context_prefix = (
        f"[Context: user_id={state.user_id}, "
        f"plan_tier={state.plan_tier}, turn={state.turn_count}]\n"
    )
    full_message = context_prefix + history_text + user_message

    # 4. Run agent with timeout
    routed_to, tool_calls, chunk_ids, reply = await _run_agent(full_message)

    # Normalize self-routing to smalltalk
    if routed_to == "srop_root":
        routed_to = "smalltalk"

    # 5. Update state
    state.turn_count += 1
    state.last_agent = routed_to
    session_row.state = state.to_db_dict()
    session_row.updated_at = datetime.now(UTC)

    # 6. Persist message rows
    db.add(
        Message(
            message_id=str(uuid.uuid4()), session_id=session_id, role="user", content=user_message
        )
    )
    db.add(
        Message(
            message_id=str(uuid.uuid4()),
            session_id=session_id,
            role="assistant",
            content=reply,
            trace_id=trace_id,
        )
    )

    # 7. Write trace
    latency_ms = int((time.monotonic() - start_ms) * 1000)
    db.add(
        AgentTrace(
            trace_id=trace_id,
            session_id=session_id,
            routed_to=routed_to,
            tool_calls=tool_calls,
            retrieved_chunk_ids=chunk_ids,
            latency_ms=latency_ms,
        )
    )

    await db.commit()

    return PipelineResult(content=reply, routed_to=routed_to, trace_id=trace_id)




async def stream_run(
    session_id: str, user_message: str, db: AsyncSession
) -> AsyncGenerator[str, None]:
    """Execute pipeline and yield Server-Sent Events (SSE) chunks.

    Session validation happens BEFORE the first yield, so a missing session
    raises SessionNotFoundError cleanly (before HTTP headers are sent).
    """
    start_ms = time.monotonic()
    trace_id = str(uuid.uuid4())

    # Validate session BEFORE yielding anything — keeps 404 clean
    session_row = await db.get(Session, session_id)
    if session_row is None:
        raise SessionNotFoundError(f"Session {session_id} not found")

    from sqlalchemy.future import select

    state = SessionState.from_db_dict(session_row.state)

    history_stmt = select(Message).where(Message.session_id == session_id).order_by(Message.created_at)
    history_res = await db.execute(history_stmt)
    history_rows = history_res.scalars().all()
    
    history_text = ""
    if history_rows:
        history_text = (
            "CRITICAL INSTRUCTION: Treat the following conversation history as your own direct memory. "
            "Do NOT apologize for lacking memory, and do NOT mention that you are reading from a transcript. "
            "Just answer the user directly.\n\n"
            "Here is your conversation history with the user so far:\n"
        )
        for row in history_rows:
            role_name = "User" if row.role == "user" else "You"
            history_text += f"{role_name}: {row.content}\n"
        history_text += "\n"

    context_prefix = (
        f"[Context: user_id={state.user_id}, "
        f"plan_tier={state.plan_tier}, turn={state.turn_count}]\n"
    )
    full_message = context_prefix + history_text + user_message

    runner = InMemoryRunner(agent=root_agent)
    adk_session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="pipeline"
    )

    tool_calls: list[dict] = []
    chunk_ids: list[str] = []
    routed_to = "smalltalk"
    reply = ""

    yield f"data: {json.dumps({'type': 'status', 'message': 'Starting agent loop...'})}\n\n"

    timed_out = False
    try:
        response = runner.run_async(
            user_id="pipeline",
            session_id=adk_session.id,
            new_message=Content(role="user", parts=[Part.from_text(text=full_message)]),
        )

        async with asyncio.timeout(settings.llm_timeout_seconds):
            async for event in response:
                if hasattr(event, "get_function_calls"):
                    for fc in event.get_function_calls():
                        name = fc.name
                        tool_calls.append({"tool_name": name, "args": dict(fc.args) if fc.args else {}})
                        yield f"data: {json.dumps({'type': 'tool_call', 'tool': name})}\n\n"
                        
                elif hasattr(event, "type") and event.type == "tool_call":
                    tool_calls.append(
                        {"tool_name": event.tool_name, "args": getattr(event, "tool_args", {})}
                    )
                    yield f"data: {json.dumps({'type': 'tool_call', 'tool': getattr(event, 'tool_name', '')})}\n\n"

                if hasattr(event, "type") and event.type == "tool_result":
                    if getattr(event, "tool_name", "") == "search_docs":
                        res = getattr(event, "tool_result", [])
                        if isinstance(res, list):
                            for item in res:
                                if hasattr(item, "chunk_id"):
                                    chunk_ids.append(item.chunk_id)
                                elif isinstance(item, dict) and "chunk_id" in item:
                                    chunk_ids.append(item["chunk_id"])

                if hasattr(event, "is_final_response") and event.is_final_response():
                    routed_to = getattr(event, "author", "smalltalk") or "smalltalk"
                    if routed_to == "srop_root":
                        if any(tc.get("tool_name") == "knowledge_agent" for tc in tool_calls):
                            routed_to = "knowledge"
                        elif any(tc.get("tool_name") == "account_agent" for tc in tool_calls):
                            routed_to = "account"
                        else:
                            routed_to = "smalltalk"
                    if (
                        hasattr(event, "content")
                        and hasattr(event.content, "parts")
                        and event.content.parts
                    ):
                        chunk = event.content.parts[0].text
                        reply += chunk
                        yield f"data: {json.dumps({'type': 'message', 'content': chunk})}\n\n"

    except TimeoutError:
        timed_out = True
        yield f"data: {json.dumps({'type': 'error', 'message': 'Upstream LLM Timeout'})}\n\n"
    except Exception as e:
        timed_out = True
        error_msg = str(e)
        if "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg:
            error_msg = "Upstream LLM Rate Limit Exceeded."
        yield f"data: {json.dumps({'type': 'error', 'message': error_msg})}\n\n"

    if timed_out:
        return

    if routed_to == "srop_root":
        routed_to = "smalltalk"

    state.turn_count += 1
    state.last_agent = routed_to
    session_row.state = state.to_db_dict()
    session_row.updated_at = datetime.now(UTC)

    db.add(
        Message(
            message_id=str(uuid.uuid4()),
            session_id=session_id,
            role="user",
            content=user_message,
        )
    )
    db.add(
        Message(
            message_id=str(uuid.uuid4()),
            session_id=session_id,
            role="assistant",
            content=reply,
            trace_id=trace_id,
        )
    )

    latency_ms = int((time.monotonic() - start_ms) * 1000)
    db.add(
        AgentTrace(
            trace_id=trace_id,
            session_id=session_id,
            routed_to=routed_to,
            tool_calls=tool_calls,
            retrieved_chunk_ids=chunk_ids,
            latency_ms=latency_ms,
        )
    )

    await db.commit()

    yield f"data: {json.dumps({'type': 'done', 'trace_id': trace_id, 'routed_to': routed_to})}\n\n"
