"""
AutoGen vs LangGraph - Side-by-Side Pattern Comparison
=====================================================

This file shows common patterns in AutoGen and their LangGraph equivalents.
"""

# ==============================================================================
# PATTERN 1: Basic Agent Creation
# ==============================================================================

# --- AUTOGEN ---
"""
from autogen import AssistantAgent, UserProxyAgent

# Create a simple assistant agent
assistant = AssistantAgent(
    name="Assistant",
    llm_config={"config_list": [{"model": "gpt-4", "api_key": "..."}]},
    system_message="You are a helpful assistant."
)

# Create user proxy
user = UserProxyAgent(
    name="User",
    human_input_mode="TERMINATE",
    system_message="You are the user."
)

# Start conversation
user.initiate_chat(assistant, message="Hello!")
"""

# --- LANGGRAPH ---
"""
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class SimpleState(TypedDict):
    messages: list[BaseMessage]
    user_input: str
    assistant_response: str

def assistant_node(state: SimpleState):
    llm = ChatOpenAI(model="gpt-4")
    messages = state["messages"] + [HumanMessage(content=state["user_input"])]

    response = llm.invoke(messages, system_message="You are a helpful assistant.")
    state["messages"].append(AIMessage(content=response.content))
    state["assistant_response"] = response.content

    return state

graph = StateGraph(SimpleState)
graph.add_node("assistant", assistant_node)
graph.add_edge(START, "assistant")
graph.add_edge("assistant", END)
"""


# ==============================================================================
# PATTERN 2: Multi-Agent Group Chat
# ==============================================================================

# --- AUTOGEN ---
"""
from autogen import GroupChat, GroupChatManager

group_chat = GroupChat(
    agents=[user_proxy, agent1, agent2, agent3],
    messages=[],
    max_round=10,
    speaker_selection_method="auto"
)

manager = GroupChatManager(groupchat=group_chat)

user_proxy.initiate_chat(
    manager,
    message="Collaborate on this task..."
)
"""

# --- LANGGRAPH ---
"""
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class MultiAgentState(TypedDict):
    messages: list[BaseMessage]
    current_task: str
    agent1_output: str
    agent2_output: str
    agent3_output: str
    round_count: int

def agent1_node(state: MultiAgentState):
    # Agent 1 logic
    return {"agent1_output": "...", "round_count": state["round_count"] + 1}

def agent2_node(state: MultiAgentState):
    # Agent 2 logic
    return {"agent2_output": "..."}

def agent3_node(state: MultiAgentState):
    # Agent 3 logic
    return {"agent3_output": "..."}

def should_continue(state: MultiAgentState):
    if state["round_count"] >= 10:
        return END
    return "agent1"

graph = StateGraph(MultiAgentState)
graph.add_node("agent1", agent1_node)
graph.add_node("agent2", agent2_node)
graph.add_node("agent3", agent3_node)

graph.add_edge(START, "agent1")
graph.add_conditional_edges("agent3", should_continue)
"""


# ==============================================================================
# PATTERN 3: Tool Use by Agents
# ==============================================================================

# --- AUTOGEN ---
"""
from autogen import AssistantAgent

assistant = AssistantAgent(
    name="Assistant",
    llm_config=llm_config,
    system_message='''You are helpful. You can use tools.''',
    tools=[
        {
            "name": "search",
            "description": "Search for information",
            "parameters": {"type": "object", "properties": {...}}
        }
    ]
)

# Tool execution is handled automatically by AutoGen's code execution
"""

# --- LANGGRAPH ---
"""
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def search(query: str) -> str:
    '''Search for information'''
    # Implementation
    return f"Results for {query}"

tools = [search]
llm = ChatOpenAI(model="gpt-4").bind_tools(tools)

def tool_using_node(state: AgentState):
    response = llm.invoke(state["messages"])

    # Check if tool use is needed
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_result = tools_map[tool_call["name"]](tool_call["args"])
            state["messages"].append(ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            ))

    return {"messages": state["messages"]}
"""


# ==============================================================================
# PATTERN 4: Conditional Routing (If-Else Logic)
# ==============================================================================

# --- AUTOGEN ---
"""
# AutoGen handles this implicitly through agent logic
# Agents can refuse to continue based on content

assistant = AssistantAgent(
    name="Validator",
    system_message='''If the quality is not sufficient, say "REJECT".
    Otherwise, say "APPROVE".'''
)

# The conversation flow depends on what the agent says
"""

# --- LANGGRAPH ---
"""
from langgraph.types import Command

def validation_node(state: AgentState) -> Command:
    llm = ChatOpenAI(model="gpt-4")

    response = llm.invoke([
        HumanMessage(content=f"Validate: {state['content']}")
    ])

    if "REJECT" in response.content:
        return Command(
            update={"validation_feedback": response.content},
            goto="revision_node"
        )
    else:
        return Command(
            update={"validation_feedback": response.content},
            goto="finalize_node"
        )
"""


# ==============================================================================
# PATTERN 5: Iterative Refinement Loop
# ==============================================================================

# --- AUTOGEN ---
"""
class CustomAgent(AssistantAgent):
    def get_response(self, messages, ...):
        # Can override to add custom logic
        response = super().get_response(messages, ...)

        # Check quality and iterate
        if self._needs_refinement(response):
            # Request refinement through conversation
            pass

        return response
"""

# --- LANGGRAPH ---
"""
from langgraph.types import Command

def refinement_node(state: AgentState) -> Command:
    llm = ChatOpenAI(model="gpt-4")

    # Evaluate current content
    quality = evaluate_quality(state["content"])

    if quality < 0.8 and state["refinement_count"] < 3:
        # Request refinement
        prompt = f'''Improve the following:

{state['content']}

Focus on: ...'''

        response = llm.invoke([HumanMessage(content=prompt)])

        return Command(
            update={
                "content": response.content,
                "refinement_count": state["refinement_count"] + 1
            },
            goto="refinement_node"  # Loop back
        )
    else:
        return Command(
            update={"final_content": state["content"]},
            goto=END
        )
"""


# ==============================================================================
# PATTERN 6: Message Passing Between Agents
# ==============================================================================

# --- AUTOGEN ---
"""
# Messages flow implicitly in the conversation
# AutoGen manages the conversation history automatically

user.initiate_chat(group_chat_manager, message="Start")
# All messages are stored in group_chat.messages
"""

# --- LANGGRAPH ---
"""
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

class MessagePassingState(TypedDict):
    messages: list[BaseMessage]
    last_speaker: str

def agent_a_node(state: MessagePassingState):
    llm = ChatOpenAI(model="gpt-4")

    # Include all previous messages
    response = llm.invoke(state["messages"])

    # Add to conversation history
    new_messages = state["messages"] + [AIMessage(
        content=response.content,
        name="AgentA"
    )]

    return {
        "messages": new_messages,
        "last_speaker": "AgentA"
    }

def agent_b_node(state: MessagePassingState):
    llm = ChatOpenAI(model="gpt-4")

    # Agent B sees all messages including A's response
    response = llm.invoke(state["messages"])

    new_messages = state["messages"] + [AIMessage(
        content=response.content,
        name="AgentB"
    )]

    return {
        "messages": new_messages,
        "last_speaker": "AgentB"
    }
"""


# ==============================================================================
# PATTERN 7: Error Handling and Recovery
# ==============================================================================

# --- AUTOGEN ---
"""
class SafeAssistant(AssistantAgent):
    def get_response(self, messages, ...):
        try:
            response = super().get_response(messages, ...)
            return response
        except Exception as e:
            # Fallback response
            return f"Error occurred: {e}. Please try again."
"""

# --- LANGGRAPH ---
"""
from langgraph.types import Command

def error_handling_node(state: AgentState) -> Command:
    llm = ChatOpenAI(model="gpt-4")

    try:
        response = llm.invoke(state["messages"])
        return Command(
            update={"response": response.content},
            goto="next_node"
        )
    except Exception as e:
        # Log error and route to recovery node
        return Command(
            update={
                "error": str(e),
                "retry_count": state.get("retry_count", 0) + 1
            },
            goto="error_recovery_node"
        )

def error_recovery_node(state: AgentState) -> Command:
    if state["retry_count"] < 3:
        return Command(goto="error_handling_node")
    else:
        return Command(
            update={"status": "failed"},
            goto=END
        )
"""


# ==============================================================================
# PATTERN 8: Agent Memory and Context
# ==============================================================================

# --- AUTOGEN ---
"""
assistant = AssistantAgent(
    name="Assistant",
    system_message='''Remember key facts from our conversation.
    When asked, provide relevant context.'''
)

# Memory is maintained in the conversation history
"""

# --- LANGGRAPH ---
"""
from typing import TypedDict

class MemoryState(TypedDict):
    messages: list[BaseMessage]
    context: dict  # Explicit context storage
    facts: list[str]

def context_aware_node(state: MemoryState):
    llm = ChatOpenAI(model="gpt-4")

    # Build context from stored facts
    context_str = "\\n".join([f"- {fact}" for fact in state["facts"]])

    prompt = f'''Context:
{context_str}

User message: {state['messages'][-1].content}'''

    response = llm.invoke([HumanMessage(content=prompt)])

    # Extract new facts to remember
    new_facts = extract_facts(response.content)

    return {
        "messages": state["messages"] + [AIMessage(content=response.content)],
        "facts": state["facts"] + new_facts
    }
"""


# ==============================================================================
# PATTERN 9: Parallel Agent Execution
# ==============================================================================

# --- AUTOGEN ---
"""
# AutoGen doesn't have built-in parallel execution
# Typically agents take turns in sequence
"""

# --- LANGGRAPH ---
"""
from langgraph.graph import StateGraph

graph = StateGraph(AgentState)

# Add multiple agents
graph.add_node("analyst", analyst_node)
graph.add_node("researcher", researcher_node)
graph.add_node("validator", validator_node)

# Run them in parallel
graph.add_edge(START, ["analyst", "researcher", "validator"])

# Converge their outputs
graph.add_edge(["analyst", "researcher", "validator"], "merger_node")

# Merger node combines results
def merger_node(state: AgentState):
    combined = {
        "analyst_result": state["analyst_result"],
        "research_result": state["researcher_result"],
        "validation_result": state["validator_result"]
    }
    return {"combined_analysis": combined}
"""


# ==============================================================================
# PATTERN 10: Streaming Responses
# ==============================================================================

# --- AUTOGEN ---
"""
# AutoGen handles complete messages
# Streaming is not directly exposed in the API
"""

# --- LANGGRAPH ---
"""
from langgraph.graph import StateGraph

graph = StateGraph(AgentState)
compiled_graph = graph.compile()

# Stream execution with events
for event in compiled_graph.stream(initial_state, stream_mode="updates"):
    print(f"Update: {event}")

# Or stream LLM tokens
for event in compiled_graph.stream(initial_state, stream_mode="values"):
    if "messages" in event:
        print(f"Message: {event['messages'][-1].content}")
"""


# ==============================================================================
# KEY TAKEAWAYS
# ==============================================================================

"""
AutoGen → LangGraph Conversion Checklist:

1. Agent Creation
   - AssistantAgent → Custom node function
   - UserProxyAgent → Initial state

2. Group Chat
   - GroupChat + GroupChatManager → StateGraph with explicit nodes

3. Message Management
   - Implicit conversation history → Explicit state["messages"] list

4. Agent Routing
   - Automatic speaker selection → Explicit add_edge() and Command routing

5. Tool Usage
   - AutoGen's tool handling → Bind tools to LLM and handle in node

6. Error Handling
   - Implicit resilience → Explicit try-catch in nodes

7. Conditional Logic
   - Implicit in agent responses → Explicit Command with goto parameter

8. Parallel Execution
   - Not natively supported → add_edge() with list of nodes

9. State Management
   - Distributed in agents → Centralized TypedDict

10. Streaming
    - Limited support → Full streaming support via .stream()
"""
