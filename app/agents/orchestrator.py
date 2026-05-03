"""
SROP Root Orchestrator — Google ADK agent.

Routes every user turn to KnowledgeAgent or AccountAgent via ADK's AgentTool.
This means the LLM decides which tool to call — you do not parse its output.

Intent → sub-agent:
  knowledge:  "how do I X", "what is X", docs questions
  account:    "show my builds", "my account status", usage questions
  smalltalk:  greetings, thanks — root agent handles inline (no tool call)

See docs/google-adk-guide.md for AgentTool pattern and event extraction.
"""

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from app.agents.account import account_agent
from app.agents.knowledge import knowledge_agent
from app.settings import settings

ROOT_INSTRUCTION = """
You are the Helix Support Concierge — a routing agent.
Call the correct specialist tool based on the user's intent.

Intent → tool:
- HOW to do something, WHAT something is, docs/feature questions → knowledge_agent
- Their account, builds, status, usage → account_agent
- Greetings or off-topic → respond directly, no tool call

Always route the user to the correct specialist tool based on their intent.
User context will be in the system message (e.g. [Context: user_id=...]).
When calling a sub-agent tool, you MUST pass the entire [Context: ...] block verbatim inside the `query` argument along with the user's question, so the sub-agent knows the user_id.

When a sub-agent returns a result, you must synthesize and relay that information back to the user in a helpful, conversational manner. You are the concierge representing Helix Support.
"""

knowledge_tool = AgentTool(agent=knowledge_agent)
account_tool = AgentTool(agent=account_agent)

root_agent = LlmAgent(
    name="srop_root",
    model=settings.adk_model,
    instruction=ROOT_INSTRUCTION,
    tools=[knowledge_tool, account_tool],
)
