"""
M7 — ADK Agents Setup tests.

Verifies that the agents are created, properly named, and bind the correct tools.
"""

from app.agents.account import account_agent
from app.agents.knowledge import knowledge_agent
from app.agents.orchestrator import root_agent


def test_knowledge_agent_configuration():
    assert knowledge_agent.name == "knowledge_agent"
    assert len(knowledge_agent.tools) == 1
    # Check that search_docs is the tool
    assert knowledge_agent.tools[0].__name__ == "search_docs"


def test_account_agent_configuration():
    assert account_agent.name == "account_agent"
    assert len(account_agent.tools) == 2
    tool_names = [t.__name__ for t in account_agent.tools]
    assert "get_recent_builds" in tool_names
    assert "get_account_status" in tool_names


def test_root_agent_configuration():
    assert root_agent.name == "srop_root"
    assert len(root_agent.tools) == 2
    # AgentTool tools
    tool_names = [t.name for t in root_agent.tools]
    assert "knowledge_agent" in tool_names
    assert "account_agent" in tool_names
