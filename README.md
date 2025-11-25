# AutoGen to LangGraph Conversion Guide

A comprehensive guide and working examples for converting multi-agent systems from **AutoGen** to **LangGraph**.

## Overview

This project demonstrates the architectural differences between AutoGen and LangGraph, with practical examples and detailed conversion patterns. Whether you're migrating an existing AutoGen system or starting fresh with LangGraph, this guide will help you understand the key concepts and implementation patterns.

## Project Structure

```
├── README.md                      # This file
├── CONVERSION_GUIDE.md            # Detailed conversion guide
├── autogen_example.py             # Complete AutoGen example
├── langgraph_example.py           # Equivalent LangGraph implementation
├── comparison_patterns.py         # Side-by-side pattern comparisons
└── requirements.txt               # Python dependencies
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment Variables

Create a `.env` file with your OpenAI API key:

```bash
echo "OPENAI_API_KEY=your-key-here" > .env
```

### 3. Run the Examples

#### AutoGen Example
```bash
python autogen_example.py
```

#### LangGraph Example
```bash
python langgraph_example.py
```

## What's Included

### 📚 Documentation

**CONVERSION_GUIDE.md**
- Architectural differences between AutoGen and LangGraph
- Step-by-step conversion instructions
- 10 common design patterns and their implementations
- Migration checklist
- Advantages and pitfalls

### 💻 Code Examples

**autogen_example.py**
- Complete multi-agent research system using AutoGen
- 4 specialized agents: Researcher, Writer, Critic, User Proxy
- Group chat with automatic speaker selection
- Real-world use case: Research report generation

**langgraph_example.py**
- Same research system implemented in LangGraph
- Explicit state management with TypedDict
- Node-based architecture with explicit routing
- Conditional logic for quality review and revision
- Demonstrates streaming execution

**comparison_patterns.py**
- 10 detailed pattern comparisons
- Side-by-side code examples
- Comments showing AutoGen and LangGraph approaches
- Covers: agents, tools, routing, loops, memory, parallelization, streaming

## Key Concepts

### AutoGen vs LangGraph

| Feature | AutoGen | LangGraph |
|---------|---------|-----------|
| **State Management** | Implicit, distributed | Explicit, centralized |
| **Agent Routing** | Automatic | Explicit |
| **Control Flow** | Implicit turn-taking | Explicit state transitions |
| **Scalability** | Good for small teams | Better for complex workflows |
| **Debugging** | Message inspection | State snapshots |
| **Parallelization** | Limited | Native support |

### The Example System

Both implementations solve the same problem using a **research and report generation system**:

1. **Researcher**: Gathers information on a topic
2. **Writer**: Creates a structured report from research
3. **Critic**: Reviews the report and provides feedback
4. **Reviewer**: Decides if work is complete or needs revision

#### AutoGen Flow
```
User Proxy → [Group Chat Manager] → {Researcher, Writer, Critic}
                     ↓
              Automatic routing based on content
                     ↓
                  Final Report
```

#### LangGraph Flow
```
START → Researcher → Writer → Critic → Reviewer
                                          ↓
                      {Go back to Writer if revise needed}
                                          ↓
                                        END
```

## Conversion Patterns

The guide covers these essential patterns:

1. **Basic Agent Creation** - Converting single agents
2. **Multi-Agent Interaction** - Group chat to state graph
3. **Tool Usage** - Binding tools to LLM nodes
4. **Conditional Routing** - If-else logic in graph flow
5. **Iterative Refinement** - Feedback loops and revision cycles
6. **Message Passing** - Maintaining conversation history
7. **Error Handling** - Exception management and recovery
8. **Memory Management** - Context and fact retention
9. **Parallel Execution** - Running agents concurrently
10. **Streaming Responses** - Token and event streaming

## Usage Examples

### Running the AutoGen Example

```python
from autogen_example import run_research_task

topic = "The Future of AI in Healthcare"
run_research_task(topic)
```

### Running the LangGraph Example

```python
from langgraph_example import run_research_task_langgraph

topic = "The Future of AI in Healthcare"
final_report = run_research_task_langgraph(topic)
print(final_report)
```

### Creating Your Own LangGraph System

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from langchain_openai import ChatOpenAI

# 1. Define state
class MyState(TypedDict):
    topic: str
    output: str

# 2. Create node functions
def my_agent_node(state: MyState):
    llm = ChatOpenAI(model="gpt-4")
    response = llm.invoke([...])
    return {"output": response.content}

# 3. Build graph
graph = StateGraph(MyState)
graph.add_node("agent", my_agent_node)
graph.add_edge(START, "agent")
graph.add_edge("agent", END)

# 4. Execute
compiled = graph.compile()
result = compiled.invoke({"topic": "..."})
```

## Advantages of LangGraph

1. **Explicit State**: Clear visibility of what data flows between agents
2. **Better Control**: Deterministic routing instead of emergent behavior
3. **Easier Testing**: Unit test individual nodes in isolation
4. **Scalability**: Natural support for complex workflows
5. **Debugging**: Inspect state at each step
6. **Parallelization**: Run multiple agents concurrently
7. **Streaming**: Full streaming support for real-time updates
8. **Production Ready**: Better observability and monitoring

## When to Use Each Framework

### Use AutoGen When:
- Building simple, small-scale multi-agent systems
- You want minimal boilerplate code
- Automatic speaker selection works for your use case
- You prefer implicit message passing

### Use LangGraph When:
- Building complex, production-grade systems
- You need explicit control over agent interactions
- You need conditional routing and decision logic
- You require parallel agent execution
- You want comprehensive debugging and monitoring
- You need streaming capabilities

## Migration Path

For existing AutoGen users:

1. **Start Small**: Convert one agent at a time
2. **Test Thoroughly**: Ensure behavior matches after conversion
3. **Understand Patterns**: Study the comparison examples
4. **Plan State**: Design your TypedDict before coding
5. **Implement Nodes**: Convert agents to node functions
6. **Build Graph**: Create explicit edges and routing
7. **Add Features**: Implement conditional logic and loops
8. **Monitor & Debug**: Add logging and state inspection

## Common Issues and Solutions

### Issue: Message History Not Available
**Solution**: Always include `state["messages"]` in your node invocations

### Issue: State Not Updating
**Solution**: Use `Command(update={...})` to explicitly update state

### Issue: Agent Not Executing
**Solution**: Ensure edges are properly connected in the graph

### Issue: Infinite Loops
**Solution**: Add iteration counters and termination conditions

## Testing Your Conversion

```python
def test_research_node():
    from langgraph_example import researcher_node

    initial_state = {
        "topic": "AI Safety",
        "research_notes": "",
        "messages": []
    }

    result = researcher_node(initial_state)
    assert "research_notes" in result
    assert len(result["messages"]) > 0
```

## Performance Considerations

| Aspect | AutoGen | LangGraph |
|--------|---------|-----------|
| **Initialization** | Medium | Fast |
| **Message Processing** | Slower (implicit routing) | Fast (explicit) |
| **Memory Usage** | Higher (state distributed) | Lower (centralized) |
| **Parallel Execution** | Limited | Excellent |
| **Debugging Overhead** | High | Low |

## Resources

- **LangGraph Docs**: https://langchain-ai.github.io/langgraph/
- **LangChain Docs**: https://python.langchain.com/
- **AutoGen Repository**: https://github.com/microsoft/autogen
- **OpenAI API**: https://platform.openai.com/docs/api-reference

## Troubleshooting

### API Key Issues
```bash
# Ensure .env file is properly loaded
export OPENAI_API_KEY=your-key
```

### Import Errors
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### Model Not Found
```python
# Ensure you're using a valid model
ChatOpenAI(model="gpt-4")  # ✓ Valid
ChatOpenAI(model="gpt-3.5-turbo")  # ✓ Also valid
```

## Next Steps

1. **Study the Examples**: Read through both implementations
2. **Compare Patterns**: Review comparison_patterns.py
3. **Run the Code**: Execute both examples with your API key
4. **Analyze Output**: Understand how state flows through the graph
5. **Convert Your Code**: Apply patterns to your own AutoGen systems
6. **Explore Features**: Dive into LangGraph documentation for advanced features

## Contributing

If you have additional patterns or improvements:
1. Test thoroughly
2. Document your additions
3. Include both AutoGen and LangGraph examples
4. Update the conversion guide

## License

This project is provided as educational material for converting between AutoGen and LangGraph frameworks.

## Support

For issues with:
- **LangGraph**: Check [LangGraph GitHub Issues](https://github.com/langchain-ai/langgraph/issues)
- **LangChain**: Check [LangChain GitHub Issues](https://github.com/langchain-ai/langchain/issues)
- **AutoGen**: Check [AutoGen GitHub Issues](https://github.com/microsoft/autogen/issues)

---

**Last Updated**: 2024
**Python Version**: 3.10+
**Status**: Ready for production use
