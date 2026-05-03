"""
Knowledge Agent.
"""

from google.adk.agents import LlmAgent

from app.agents.tools.search_docs import search_docs
from app.settings import settings

KNOWLEDGE_INSTRUCTION = """
You are the Helix product knowledge agent.
Answer questions using ONLY the search_docs tool.
Always cite chunk IDs in format [chunk_abc123].
If search returns no results, say so — do not guess.
"""

knowledge_agent = LlmAgent(
    name="knowledge_agent",
    model=settings.adk_model,
    instruction=KNOWLEDGE_INSTRUCTION,
    tools=[search_docs],
)
