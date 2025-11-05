# Tool-Calling-1 Project Documentation

## Overview

This project demonstrates the implementation of **tool calling** (also known as function calling) in LangChain with OpenAI-compatible LLMs. It showcases how to create custom tools, bind them to a language model, and implement an agentic conversation loop where the AI can autonomously decide when and how to use tools to answer user queries.

## Table of Contents

1. [Project Setup](#project-setup)
2. [Dependencies](#dependencies)
3. [Architecture Overview](#architecture-overview)
4. [Code Components](#code-components)
5. [How It Works](#how-it-works)
6. [Example Workflow](#example-workflow)
7. [Key Concepts](#key-concepts)

---

## Project Setup

### Prerequisites

- Python >= 3.12
- Environment variables configured in a `.env` file:
  - `OPEN_ROUTER_API_KEY`: Your OpenRouter API key
  - `OPEN_ROUTER_BASE_URL`: OpenRouter API base URL

### Installation

```bash
uv sync
```

### Running the Project

```bash
python main.py
```

---

## Dependencies

The project uses the following key dependencies:

```toml
- langchain>=1.0.3          # Core LangChain framework
- langchain-openai>=1.0.2   # OpenAI integration for LangChain
- python-dotenv>=1.2.1      # Environment variable management
```

---

## Architecture Overview

The project implements a **ReAct-style** (Reasoning and Acting) agent pattern with the following flow:

```
User Query → LLM (with tools) → Tool Call Decision
                                      ↓
                            Yes: Execute Tool
                                      ↓
                            Tool Result → LLM
                                      ↓
                            No: Return Final Answer
```

---

## Code Components

### 1. Environment Setup

```python
from dotenv import load_dotenv
load_dotenv()
```

**Purpose**: Loads environment variables from a `.env` file, making API keys and configuration available to the application.

---

### 2. Tool Helper Function

```python
def find_tool_by_name(tools : List[BaseTool], tool_name : str) -> BaseTool:
    for tool in tools:
        if(tool.name == tool_name):
            return tool
    raise ValueError(f"Tool wtih name {tool_name} not found")
```

**Purpose**: Searches through a list of tools to find a specific tool by its name.

**Parameters**:
- `tools`: List of BaseTool objects available to the agent
- `tool_name`: String name of the tool to find

**Returns**: The matching BaseTool object

**Raises**: ValueError if the tool is not found

---

### 3. Custom Tool Definition

```python
@tool
def get_text_length(text : str) -> int:
    """The function returns the length of the string that is passed via argument-text"""
    print(f"The argument passed to the method is {text=}")
    return len(text)
```

**Purpose**: Defines a custom tool that calculates the length of a given text string.

**Key Features**:
- Uses the `@tool` decorator to convert a regular Python function into a LangChain tool
- The docstring becomes the tool's description that the LLM uses to understand when to call it
- Type hints (`text: str`, `-> int`) help the LLM understand parameter types and return values

**How It Works**:
- When invoked, it prints the input text for debugging
- Returns the character count using Python's built-in `len()` function

---

### 4. LLM Configuration

```python
def get_model_instance():
    return ChatOpenAI(
        openai_api_key=os.getenv("OPEN_ROUTER_API_KEY"),
        openai_api_base=os.getenv("OPEN_ROUTER_BASE_URL"),
        model="gpt-4",
        temperature=0.0
    )
```

**Purpose**: Factory function to create and configure an OpenAI-compatible LLM instance.

**Configuration Parameters**:
- `openai_api_key`: Authentication key for OpenRouter service
- `openai_api_base`: Custom API endpoint (OpenRouter instead of OpenAI directly)
- `model`: Specifies GPT-4 model for generation
- `temperature=0.0`: Sets deterministic output (no randomness)

**Why Temperature 0.0?**
- Ensures consistent, predictable responses
- Important for tool calling to maintain reliability
- Reduces creative variation in favor of accuracy

---

### 5. Main Execution Flow

The main function demonstrates the complete tool-calling workflow:

#### Step 1: Tool Invocation Demo

```python
print(get_text_length.invoke({"text" : "This is a sample text"}))
```

**Purpose**: Demonstrates how to manually invoke a LangChain tool.

**Key Point**: LangChain tools must be invoked using `.invoke()` with a dictionary of arguments, not called like regular functions.

#### Step 2: Tool Binding

```python
my_tools = [get_text_length]
llm = get_model_instance()
llm_with_tools = llm.bind_tools(my_tools)
```

**Purpose**: 
- Creates a list of available tools
- Instantiates the LLM
- Binds tools to the LLM, enabling it to understand and call these tools

**What `bind_tools` Does**:
- Converts tool definitions into a format the LLM understands
- Adds tool schemas to the LLM's context
- Enables the LLM to request tool calls in its responses

#### Step 3: Agentic Conversation Loop

```python
messages = [HumanMessage(content="What is the length of : Learning Langchain ToolCalling")]

while True:
    ai_message = llm_with_tools.invoke(messages)
    tool_calls = getattr(ai_message,"tool_calls",None) or []
    
    if len(tool_calls) > 0:
        messages.append(ai_message)
        for tool_call in tool_calls:
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args",{})
            tool_call_id = tool_call.get("id")
            
            tool_to_use = find_tool_by_name(my_tools,tool_name)
            tool_response = tool_to_use.invoke(tool_args)
            print(f"Observation - {tool_response}")
            
            messages.append(ToolMessage(content=str(tool_response),tool_call_id=tool_call_id))
        continue
    
    print("Final Response - ",ai_message.content)
    break
```

**Purpose**: Implements an agentic loop where the AI can reason, act, observe, and respond.

---

## How It Works

### Detailed Workflow

#### 1. **Initialization**
- User message is created: "What is the length of : Learning Langchain ToolCalling"
- Message is added to conversation history

#### 2. **First LLM Invocation**
- The LLM receives the user query and the list of available tools
- The LLM analyzes the query and realizes it needs to calculate text length
- Instead of answering directly, it requests to call the `get_text_length` tool

#### 3. **Tool Call Extraction**
```python
tool_calls = getattr(ai_message,"tool_calls",None) or []
```
- Safely extracts tool calls from the AI's response
- Returns empty list if no tool calls were made
- Each tool call contains: `name`, `args`, and `id`

#### 4. **Tool Execution**
```python
tool_to_use = find_tool_by_name(my_tools,tool_name)
tool_response = tool_to_use.invoke(tool_args)
```
- Finds the requested tool by name
- Executes the tool with the provided arguments
- Gets the result (in this case, the length of the text)

#### 5. **Tool Result Integration**
```python
messages.append(ToolMessage(content=str(tool_response),tool_call_id=tool_call_id))
```
- The tool's output is wrapped in a `ToolMessage`
- Added back to the conversation history
- The `tool_call_id` links this result to the specific tool call

#### 6. **Second LLM Invocation**
- The loop continues (via `continue` statement)
- The LLM receives the updated conversation including the tool result
- Now it has the information it needs to answer the user's question

#### 7. **Final Response**
- The LLM generates a natural language response using the tool's output
- No new tool calls are needed
- The final answer is printed and the loop exits

---

## Example Workflow

### Input
```
User Query: "What is the length of : Learning Langchain ToolCalling"
```

### Execution Steps

**Step 1**: LLM decides to use `get_text_length` tool
```
Tool Call: {
  "name": "get_text_length",
  "args": {"text": "Learning Langchain ToolCalling"},
  "id": "call_abc123"
}
```

**Step 2**: Tool executes
```
The argument passed to the method is text='Learning Langchain ToolCalling'
Observation - 32
```

**Step 3**: LLM receives tool result and generates final answer
```
Final Response - The length of "Learning Langchain ToolCalling" is 32 characters.
```

---

## Key Concepts

### 1. **Tool Decorator (`@tool`)**
- Transforms a Python function into a LangChain-compatible tool
- Automatically generates schemas from type hints and docstrings
- Makes functions callable by LLMs

### 2. **Tool Binding**
- `bind_tools()` connects tools to an LLM instance
- The LLM can see tool descriptions and decide when to use them
- Creates an "LLM with tools" that has extended capabilities

### 3. **Message Types**
- **HumanMessage**: Represents user input
- **AIMessage**: Represents LLM responses (may include tool calls)
- **ToolMessage**: Contains the results of tool executions

### 4. **Agentic Loop Pattern**
The infinite loop implements the agent pattern:
```
Thought → Action → Observation → Thought → ... → Answer
```

This is similar to the ReAct (Reasoning + Acting) framework:
- **Reasoning**: LLM decides what to do
- **Acting**: LLM calls a tool
- **Observing**: Tool returns a result
- **Repeat**: Until the LLM has enough information to answer

### 5. **Tool Call Structure**
Each tool call contains:
- `name`: Identifier of the tool to call
- `args`: Dictionary of arguments to pass
- `id`: Unique identifier to link results back to calls

### 6. **Deterministic Behavior**
- `temperature=0.0` ensures consistent tool calling behavior
- Important for production systems where reliability matters
- Makes debugging easier as outputs are reproducible

---

## Advanced Considerations

### Error Handling
The current implementation raises `ValueError` if a tool is not found. In production, you might want to:
- Handle errors gracefully
- Provide fallback mechanisms
- Log errors for debugging

### Multiple Tools
You can extend `my_tools` with additional tools:
```python
my_tools = [get_text_length, get_word_count, translate_text, ...]
```

The LLM will automatically choose the most appropriate tool based on the query.

### Conversation History
The `messages` list maintains full conversation context:
- Enables multi-turn conversations
- Allows the LLM to reference previous interactions
- Maintains tool call history

### Safety and Validation
In production systems, consider:
- Validating tool arguments before execution
- Setting timeouts for tool execution
- Implementing rate limiting
- Sanitizing user inputs

---

## Troubleshooting

### Common Issues

1. **Missing Environment Variables**
   - Ensure `.env` file exists with required keys
   - Check that `load_dotenv()` is called before accessing variables

2. **Tool Not Found Errors**
   - Verify tool name matches exactly (case-sensitive)
   - Ensure tool is in the `my_tools` list

3. **Infinite Loops**
   - Check that tool responses are properly formatted
   - Ensure `tool_call_id` matches between calls and responses
   - Verify the LLM can access tool results

4. **API Errors**
   - Confirm API credentials are correct
   - Check API endpoint availability
   - Verify model name is supported

---

## Summary

This project demonstrates a complete implementation of tool calling in LangChain:

✅ Custom tool creation with the `@tool` decorator  
✅ Tool binding to LLMs  
✅ Agentic conversation loop with tool execution  
✅ Proper message handling and conversation history  
✅ Integration with OpenAI-compatible APIs  

This pattern serves as a foundation for building more complex AI agents that can interact with external systems, databases, APIs, and other tools to accomplish tasks autonomously.

