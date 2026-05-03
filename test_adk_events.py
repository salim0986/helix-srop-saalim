import asyncio
import os
from google.adk.runners import InMemoryRunner
from app.agents.orchestrator import root_agent
from google.genai.types import Content, Part

async def main():
    runner = InMemoryRunner(root_agent, auto_create_session=True)
    response = runner.run_async(
        session_id="test",
        user_id="test",
        new_message=Content(role="user", parts=[Part.from_text(text="How do I rotate a deploy key?")]),
    )
    async for e in response:
        print(f"EVENT: type={type(e).__name__}, attrs={dir(e)}")
        if hasattr(e, "type"):
            print(f"  e.type={e.type}")
        if hasattr(e, "tool_name"):
            print(f"  e.tool_name={e.tool_name}")
        if hasattr(e, "content"):
            print(f"  e.content parts={[type(p).__name__ for p in e.content.parts] if getattr(e.content, 'parts', None) else None}")

asyncio.run(main())
