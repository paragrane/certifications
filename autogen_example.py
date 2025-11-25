"""
AutoGen Multi-Agent System Example
==================================

This example demonstrates a research assistant system with multiple agents
that collaborate to research a topic and generate a report.

Agents:
- User Proxy: Simulates user input and validates final output
- Researcher: Gathers information and conducts research
- Writer: Creates written content based on research
- Critic: Reviews the work and provides feedback
"""

from autogen import AssistantAgent, UserProxyAgent


def create_autogen_agents(model="gpt-4"):
    """Create a team of AutoGen agents for collaborative research."""

    # Configuration for agents
    config_list = [
        {
            "model": model,
            "api_key": "your-api-key",  # Set via environment variable
        }
    ]

    llm_config = {
        "config_list": config_list,
        "temperature": 0.7,
    }

    # User Proxy Agent: Acts as the human in the conversation
    user_proxy = UserProxyAgent(
        name="UserProxy",
        human_input_mode="TERMINATE",  # Terminates when user says 'exit'
        system_message="""You are a helpful assistant. Your role is to coordinate
        research tasks and validate the final output. When all tasks are complete,
        respond with 'FINISH' to end the conversation.""",
        max_consecutive_auto_reply=10,
    )

    # Researcher Agent: Conducts research and gathers information
    researcher = AssistantAgent(
        name="Researcher",
        llm_config=llm_config,
        system_message="""You are a research expert. Your role is to:
        1. Analyze the research question
        2. Gather relevant information
        3. Identify key facts and data points
        4. Provide citations where possible

        Be thorough and cite your sources.""",
    )

    # Writer Agent: Creates polished written content
    writer = AssistantAgent(
        name="Writer",
        llm_config=llm_config,
        system_message="""You are a professional writer. Your role is to:
        1. Take research findings
        2. Organize information logically
        3. Write clear, engaging content
        4. Follow proper formatting and structure
        5. Ensure consistency and flow

        Create well-structured documents with proper sections.""",
    )

    # Critic Agent: Reviews work and provides constructive feedback
    critic = AssistantAgent(
        name="Critic",
        llm_config=llm_config,
        system_message="""You are a critical reviewer. Your role is to:
        1. Review written content for clarity and accuracy
        2. Check for factual errors or inconsistencies
        3. Provide constructive feedback
        4. Suggest improvements
        5. Validate that all research questions are addressed

        Be objective and helpful in your feedback.""",
    )

    return user_proxy, researcher, writer, critic


def setup_group_chat(agents):
    """Configure group chat with agent interactions."""
    from autogen import GroupChat, GroupChatManager

    user_proxy, researcher, writer, critic = agents

    # Create group chat
    group_chat = GroupChat(
        agents=[user_proxy, researcher, writer, critic],
        messages=[],
        max_round=10,
        speaker_selection_method="auto",  # Automatically select next speaker
    )

    # Create group chat manager
    manager = GroupChatManager(groupchat=group_chat)

    return manager


def run_research_task(topic: str):
    """Execute a multi-agent research and writing task."""

    print(f"Starting AutoGen Research Task: {topic}\n")
    print("=" * 60)

    # Create agents
    agents = create_autogen_agents()
    user_proxy, researcher, writer, critic = agents

    # Setup group chat
    manager = setup_group_chat(agents)

    # Initial message to start the conversation
    research_prompt = f"""
    Please research the following topic and create a comprehensive report:

    Topic: {topic}

    Steps:
    1. Researcher: Gather information and key facts
    2. Writer: Create a structured report based on the research
    3. Critic: Review the report and provide feedback
    4. Make any necessary revisions

    Once complete, present the final report.
    """

    # Start the conversation
    user_proxy.initiate_chat(
        manager,
        message=research_prompt,
        summary_method="reflection_with_llm",
    )

    print("=" * 60)
    print("AutoGen Task Completed")


if __name__ == "__main__":
    # Example usage
    topic = "The Future of Artificial Intelligence in Healthcare"
    run_research_task(topic)
