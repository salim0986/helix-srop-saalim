import asyncio
from google.adk.runners import InMemoryRunner
from google.genai.types import Content, Part
from app.agents.orchestrator import root_agent

runner = InMemoryRunner(agent=root_agent)

async def main():
    session = await runner.session_service.create_session(app_name=runner.app_name, user_id="u1")
    msg = "[Context: user_id=examiner_007, plan_tier=enterprise]\nWhat plan am I on?"
    response = runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=Content(role="user", parts=[Part.from_text(text=msg)]),
    )
    async for event in response:
        print(f"EVENT TYPE: {getattr(event, 'type', 'None')}")
        if hasattr(event, "get_function_calls") and event.get_function_calls():
            for fc in event.get_function_calls():
                print(f"TOOL CALL: {fc.name}({fc.args})")
        if hasattr(event, "content") and event.content and event.content.parts:
            print(f"TEXT: {repr(event.content.parts[0].text)}")
        if hasattr(event, "is_final_response") and event.is_final_response():
            print(f"IS_FINAL. AUTHOR: {getattr(event, 'author', 'None')}")
        print("---")

asyncio.run(main())
