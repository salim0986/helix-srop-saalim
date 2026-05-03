import asyncio
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
import os

agent = LlmAgent(name="account", model="gemini-2.0-flash", instruction="Tell me my plan.")
runner = InMemoryRunner(agent=agent)
session_svc = InMemorySessionService()

async def main():
    session = await session_svc.create_session(app_name="test", user_id="u1")
    response = runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=Content(role="user", parts=[Part.from_text("What plan am I on?")]),
    )
    async for event in response:
        if hasattr(event, "is_final_response") and event.is_final_response():
            if hasattr(event, "content") and event.content.parts:
                print(f"CHUNK: {repr(event.content.parts[0].text)}")

asyncio.run(main())
