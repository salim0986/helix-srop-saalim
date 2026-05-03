import asyncio
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part
from app.settings import settings

agent = LlmAgent(name="test", model="gemini-2.0-flash", instruction="Write a 3 sentence story about a dog.")
runner = InMemoryRunner(agent=agent)

async def main():
    session = await runner.session_service.create_session(app_name=runner.app_name, user_id="u1")
    response = runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=Content(role="user", parts=[Part.from_text(text="go")]),
    )
    count = 0
    async for event in response:
        count += 1
        print(f"EVENT {count}: type={getattr(event, 'type', 'None')}")
        if hasattr(event, "content") and event.content and event.content.parts:
            print(f"  TEXT chunk length: {len(event.content.parts[0].text)}")

asyncio.run(main())
