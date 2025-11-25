"""
LangGraph Multi-Agent System Example
====================================

This example demonstrates the same research assistant system converted to LangGraph.

Key Differences from AutoGen:
- Uses a state graph instead of implicit message passing
- Each agent is a node in the graph
- Explicit routing between agents using conditions
- State is managed explicitly
- More control over conversation flow

Agents (as nodes):
- researcher_node: Gathers information and conducts research
- writer_node: Creates written content based on research
- critic_node: Reviews the work and provides feedback
- reviewer_node: Validates if work is complete or needs revision
"""

from typing import Any, TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command


# Define the state structure
class ResearchState(TypedDict):
    """State managed throughout the graph execution."""
    topic: str
    research_notes: str
    draft_report: str
    feedback: str
    final_report: str
    revision_count: int
    messages: list[BaseMessage]
    current_agent: str


def create_llm(model: str = "gpt-4") -> ChatOpenAI:
    """Initialize the language model."""
    return ChatOpenAI(
        model=model,
        temperature=0.7,
    )


def researcher_node(state: ResearchState) -> Command[ResearchState]:
    """Research node: Gathers information about the topic."""
    llm = create_llm()

    system_prompt = """You are a research expert. Your role is to:
    1. Analyze the research question
    2. Gather relevant information
    3. Identify key facts and data points
    4. Provide citations where possible
    Be thorough and cite your sources."""

    messages = state["messages"] + [
        HumanMessage(
            content=f"""Research the following topic thoroughly:

Topic: {state['topic']}

Provide detailed research notes with key findings."""
        )
    ]

    response = llm.invoke(messages, system_message=system_prompt)
    research_notes = response.content

    return Command(
        update={
            "research_notes": research_notes,
            "messages": messages + [AIMessage(content=research_notes)],
            "current_agent": "researcher",
        },
        goto="writer",
    )


def writer_node(state: ResearchState) -> Command[ResearchState]:
    """Writer node: Creates polished written content."""
    llm = create_llm()

    system_prompt = """You are a professional writer. Your role is to:
    1. Take research findings
    2. Organize information logically
    3. Write clear, engaging content
    4. Follow proper formatting and structure
    5. Ensure consistency and flow
    Create well-structured documents with proper sections."""

    messages = state["messages"] + [
        HumanMessage(
            content=f"""Based on the following research notes, write a comprehensive report:

Research Notes:
{state['research_notes']}

Create a well-structured report with sections, clear headings, and professional formatting."""
        )
    ]

    response = llm.invoke(messages, system_message=system_prompt)
    draft_report = response.content

    return Command(
        update={
            "draft_report": draft_report,
            "messages": messages + [AIMessage(content=draft_report)],
            "current_agent": "writer",
        },
        goto="critic",
    )


def critic_node(state: ResearchState) -> Command[ResearchState]:
    """Critic node: Reviews work and provides constructive feedback."""
    llm = create_llm()

    system_prompt = """You are a critical reviewer. Your role is to:
    1. Review written content for clarity and accuracy
    2. Check for factual errors or inconsistencies
    3. Provide constructive feedback
    4. Suggest improvements
    5. Validate that all research questions are addressed
    Be objective and helpful in your feedback."""

    messages = state["messages"] + [
        HumanMessage(
            content=f"""Review the following report and provide constructive feedback:

Report:
{state['draft_report']}

Provide specific feedback on:
1. Clarity and readability
2. Completeness of content
3. Accuracy of information
4. Structural organization
5. Any necessary revisions"""
        )
    ]

    response = llm.invoke(messages, system_message=system_prompt)
    feedback = response.content

    return Command(
        update={
            "feedback": feedback,
            "messages": messages + [AIMessage(content=feedback)],
            "current_agent": "critic",
        },
        goto="reviewer",
    )


def reviewer_node(state: ResearchState) -> Command[ResearchState]:
    """Reviewer node: Decides if work is complete or needs revision."""
    llm = create_llm()

    # Simple logic: if feedback mentions "revisions needed", go back to writer
    # Otherwise, finalize the report
    feedback_lower = state["feedback"].lower()

    if ("revision" in feedback_lower or "improve" in feedback_lower) and state[
        "revision_count"
    ] < 2:
        # Request revision
        revision_prompt = f"""Based on the feedback, revise the report:

Original Report:
{state['draft_report']}

Feedback:
{state['feedback']}

Provide an improved version addressing the feedback."""

        messages = state["messages"] + [HumanMessage(content=revision_prompt)]

        return Command(
            update={
                "revision_count": state["revision_count"] + 1,
                "messages": messages,
                "current_agent": "reviewer",
            },
            goto="writer",
        )
    else:
        # Work is acceptable, finalize
        final_report = f"""
FINAL RESEARCH REPORT
{'='*60}

Topic: {state['topic']}

{state['draft_report']}

---
Review Notes:
{state['feedback']}
"""

        return Command(
            update={
                "final_report": final_report,
                "current_agent": "reviewer",
            },
            goto=END,
        )


def build_research_graph() -> StateGraph:
    """Build the LangGraph state graph for multi-agent research."""

    # Create the graph
    graph = StateGraph(ResearchState)

    # Add nodes
    graph.add_node("researcher", researcher_node)
    graph.add_node("writer", writer_node)
    graph.add_node("critic", critic_node)
    graph.add_node("reviewer", reviewer_node)

    # Add edges
    graph.add_edge(START, "researcher")

    # The edges with routing are handled in the node functions via Command
    # This is the key difference from simple graphs - nodes control their own routing

    # Compile the graph
    compiled_graph = graph.compile()
    return compiled_graph


def run_research_task_langgraph(topic: str) -> str:
    """Execute the multi-agent research task using LangGraph."""

    print(f"Starting LangGraph Research Task: {topic}\n")
    print("=" * 60)

    # Build and compile the graph
    graph = build_research_graph()

    # Initial state
    initial_state: ResearchState = {
        "topic": topic,
        "research_notes": "",
        "draft_report": "",
        "feedback": "",
        "final_report": "",
        "revision_count": 0,
        "messages": [],
        "current_agent": "start",
    }

    # Execute the graph
    final_state = None
    for output in graph.stream(initial_state):
        # Process output from each node
        node_name = list(output.keys())[0]
        state_update = output[node_name]

        if state_update is not None:
            print(f"Agent: {state_update.get('current_agent', 'unknown').upper()}")
            print("-" * 60)

            if state_update.get("research_notes"):
                print("Research notes generated.")
            if state_update.get("draft_report"):
                print("Draft report created.")
            if state_update.get("feedback"):
                print("Feedback provided.")
            if state_update.get("final_report"):
                print("Final report generated.")

            final_state = state_update

    print("=" * 60)
    print("LangGraph Task Completed\n")

    if final_state and final_state.get("final_report"):
        return final_state["final_report"]
    return "Task completed but no final report generated."


if __name__ == "__main__":
    # Example usage
    topic = "The Future of Artificial Intelligence in Healthcare"
    final_report = run_research_task_langgraph(topic)
    print(final_report)
