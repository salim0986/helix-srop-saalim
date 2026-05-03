"""
Account Agent.
"""

from google.adk.agents import LlmAgent

from app.agents.tools.account_tools import get_account_status, get_recent_builds
from app.settings import settings

ACCOUNT_INSTRUCTION = """
You are the Helix account agent.
Answer account, build, and usage questions using the available tools.
Always reference the specific data returned — don't generalize.
You will receive a query that contains a context block like [Context: user_id=...]. 
Extract the user_id from this context to call your tools. DO NOT ask the user for their user_id if it is provided in the context.
"""

account_agent = LlmAgent(
    name="account_agent",
    model=settings.adk_model,
    instruction=ACCOUNT_INSTRUCTION,
    tools=[get_recent_builds, get_account_status],
)
