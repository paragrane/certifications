# AutoGen to LangGraph Conversion Guide

## Overview

This guide explains how to convert multi-agent systems from **AutoGen** to **LangGraph**, with practical examples and key architectural differences.

## Key Architectural Differences

| Aspect | AutoGen | LangGraph |
|--------|---------|-----------|
| **Architecture** | Implicit message passing | Explicit state graph |
| **Agent Control** | Automatic speaker selection | Explicit node routing |
| **State Management** | Messages stored in agents | Centralized TypedDict state |
| **Conversation Flow** | Automatic turn-taking | Explicit conditional routing |
| **Scalability** | Good for smaller teams | Better for complex workflows |

## Conversion Steps

### Step 1: Define Your State Structure

**AutoGen:** Agents manage their own state implicitly through message history.

```python
# AutoGen - implicit state
assistant = AssistantAgent(name="Researcher", ...)
# State is in conversation history
```

**LangGraph:** Create an explicit TypedDict for your state.

```python
# LangGraph - explicit state
from typing import TypedDict

class ResearchState(TypedDict):
    topic: str
    research_notes: str
    draft_report: str
    feedback: str
    messages: list[BaseMessage]
```

### Step 2: Convert Agents to Nodes

**AutoGen:** Agents are created with system prompts and participate in group chat.

```python
# AutoGen approach
researcher = AssistantAgent(
    name="Researcher",
    llm_config=llm_config,
    system_message="You are a research expert..."
)

user_proxy.initiate_chat(manager, message="Research X")
```

**LangGraph:** Agents become node functions that receive and update state.

```python
# LangGraph approach
def researcher_node(state: ResearchState) -> Command[ResearchState]:
    llm = ChatOpenAI(model="gpt-4")

    messages = state["messages"] + [
        HumanMessage(content=f"Research: {state['topic']}")
    ]

    response = llm.invoke(messages, system_message="You are a research expert...")
    research_notes = response.content

    return Command(
        update={"research_notes": research_notes},
        goto="writer"  # Explicit routing to next node
    )
```

### Step 3: Set Up the Graph Structure

**AutoGen:** Uses GroupChat with automatic speaker selection.

```python
# AutoGen - automatic routing
group_chat = GroupChat(
    agents=[user_proxy, researcher, writer, critic],
    messages=[],
    max_round=10,
    speaker_selection_method="auto"
)
```

**LangGraph:** Explicitly define nodes and edges.

```python
# LangGraph - explicit routing
graph = StateGraph(ResearchState)

# Add nodes
graph.add_node("researcher", researcher_node)
graph.add_node("writer", writer_node)
graph.add_node("critic", critic_node)

# Add edges with optional conditions
graph.add_edge(START, "researcher")
graph.add_edge("critic", "reviewer")  # Can be conditional

compiled_graph = graph.compile()
```

### Step 4: Handle Conditional Routing

**AutoGen:** Speaker selection is automatic based on context.

**LangGraph:** Use Command for explicit conditional routing.

```python
def reviewer_node(state: ResearchState) -> Command[ResearchState]:
    """Decide if we need revision or can finish."""

    if "needs revision" in state["feedback"] and state["revision_count"] < 2:
        # Route back to writer for revision
        return Command(
            update={"revision_count": state["revision_count"] + 1},
            goto="writer"
        )
    else:
        # Work is complete, go to end
        return Command(
            update={"final_report": generate_final_report(state)},
            goto=END
        )
```

### Step 5: Execute the Graph

**AutoGen:** Use initiate_chat to start interaction.

```python
# AutoGen execution
user_proxy.initiate_chat(
    manager,
    message="Research this topic...",
    summary_method="reflection_with_llm"
)
```

**LangGraph:** Stream the graph execution.

```python
# LangGraph execution
graph = build_research_graph()
initial_state = {
    "topic": "AI in Healthcare",
    "messages": [],
    # ... other state fields
}

for output in graph.stream(initial_state):
    node_name = list(output.keys())[0]
    print(f"Executing: {node_name}")
```

## Common Patterns

### Pattern 1: Sequential Processing

**Use Case:** Agents work in a fixed sequence (Research → Write → Review).

```python
# Both systems support this
# AutoGen: automatic via speaker selection
# LangGraph: explicit edges
graph.add_edge(START, "researcher")
graph.add_edge("researcher", "writer")
graph.add_edge("writer", "critic")
graph.add_edge("critic", END)
```

### Pattern 2: Conditional Routing

**Use Case:** Decision points based on output quality or content.

```python
# AutoGen: Difficult to implement explicitly
# LangGraph: Natural with Command routing

def quality_check_node(state: AgentState) -> Command:
    quality_score = evaluate_quality(state["content"])

    if quality_score < 0.7:
        return Command(goto="revision_node")
    else:
        return Command(goto=END)
```

### Pattern 3: Parallel Processing

**Use Case:** Multiple agents work independently then merge results.

```python
# LangGraph handles this elegantly
graph.add_edge(START, ["researcher", "analyst", "validator"])  # Parallel
graph.add_edge(["researcher", "analyst", "validator"], "merger")  # Converge
```

### Pattern 4: Feedback Loops

**Use Case:** Iterative refinement (common in code generation, writing).

```python
# LangGraph with revision counter
def writer_with_feedback_node(state):
    if state["revision_count"] >= max_revisions:
        return Command(
            update={"final_content": state["content"]},
            goto=END
        )
    else:
        return Command(goto="critic")
```

## Dependencies

### AutoGen Requirements
```txt
pyautogen>=0.2.0
openai>=1.0.0
python-dotenv>=0.21.0
```

### LangGraph Requirements
```txt
langgraph>=0.0.40
langchain>=0.1.0
langchain-openai>=0.1.0
python-dotenv>=0.21.0
```

## Migration Checklist

- [ ] Identify all agents in your AutoGen system
- [ ] Map agents to graph nodes
- [ ] Define state structure (TypedDict)
- [ ] Create node functions for each agent
- [ ] Implement explicit routing between nodes
- [ ] Add conditional logic for decision points
- [ ] Test the graph with sample input
- [ ] Update error handling
- [ ] Update monitoring and logging
- [ ] Document the new graph structure

## Example Conversion Summary

### AutoGen System
```
User Proxy → [Researcher, Writer, Critic] (Group Chat) → User
```

### LangGraph System
```
START → Researcher → Writer → Critic → Reviewer → {Writer (if revise) | END}
```

## Advantages of LangGraph

1. **Explicit Control**: Clear visibility of agent flow and transitions
2. **Better Debugging**: State changes are tracked explicitly
3. **Scalability**: Easier to manage complex multi-agent workflows
4. **Conditional Logic**: Natural support for decision trees
5. **Parallel Processing**: Built-in support for concurrent agent execution
6. **Testing**: Easier to unit test individual nodes
7. **Monitoring**: Better observability of agent interactions

## Common Pitfalls

1. **Not Managing State Properly**
   - ❌ Storing state in global variables
   - ✅ Use TypedDict and pass state through nodes

2. **Implicit Message History**
   - ❌ Forgetting to include previous messages in context
   - ✅ Always append new messages to state["messages"]

3. **Unclear Routing**
   - ❌ Using complex conditional logic in graph edges
   - ✅ Implement routing logic within node functions

4. **Missing Error Handling**
   - ❌ Assuming all API calls succeed
   - ✅ Add try-catch blocks in nodes

5. **Inefficient State Updates**
   - ❌ Re-serializing entire state
   - ✅ Use Command with selective updates

## Further Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [LangChain Documentation](https://python.langchain.com/)
- [AutoGen Repository](https://github.com/microsoft/autogen)
- [State Management in LangGraph](https://langchain-ai.github.io/langgraph/concepts/state/)

## Next Steps

1. Review the example files:
   - `autogen_example.py` - Original AutoGen implementation
   - `langgraph_example.py` - Converted LangGraph implementation

2. Apply these patterns to your own code

3. Test thoroughly with your use case

4. Monitor performance and adjust as needed
