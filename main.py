# Import os module to access environment variables
import os
# Import List type for type hinting
from typing import List
# Import message types for building conversation history
from langchain_core.messages import HumanMessage, ToolMessage
# Import ChatOpenAI to interact with OpenAI-compatible LLM APIs
from langchain_openai import ChatOpenAI
# Import BaseTool type and tool decorator to create LangChain tools
from langchain.tools import BaseTool, tool
# Import dotenv to load environment variables from .env file
from dotenv import load_dotenv

# Load environment variables from .env file into the application
load_dotenv()

# Helper function to search through a list of tools and find one by its name
def find_tool_by_name(tools : List[BaseTool],tool_name : str) -> BaseTool:
    # Iterate through each tool in the tools list
    for tool in tools:
        # Check if the current tool's name matches the requested tool_name
        if(tool.name == tool_name):
            # Return the matching tool when found
            return tool
    # Raise an error if no tool with the given name is found
    raise ValueError(f"Tool wtih name {tool_name} not found")

# Define a tool using @tool decorator that calculates text length
@tool
def get_text_length(text : str) -> int:
    """The function returns the length of the string that is passed via argument-text"""
    # Print the input text for debugging purposes using f-string self-documenting expression
    print(f"The argument passed to the method is {text=}")
    # Return the character count of the input string
    return len(text)

# Factory function to create and configure an OpenAI-compatible LLM instance
def get_model_instance():
    # Create ChatOpenAI instance with API credentials and settings from environment variables
    return ChatOpenAI(
        # API key for authenticating with the OpenRouter service
        openai_api_key=os.getenv("OPEN_ROUTER_API_KEY"),
        # Base URL for the OpenRouter API endpoint
        openai_api_base=os.getenv("OPEN_ROUTER_BASE_URL"),
        # Specify the GPT-4 model to use for generation
        model="gpt-4",
        #model="gpt-5",
        # Set temperature to 0.0 for deterministic, focused responses
        temperature=0.0
        )

# Main function that demonstrates tool calling with LangChain
def main():
    print("Hello from tool-calling-1!")
    # print(get_text_length("This is a sample text"))
    # The following shows how to use the get_text_length function with LangChain's @tool decorator.
    # Normally, calling get_text_length("This is a sample text") won't work directly as expected,
    # because LangChain tools need to be invoked using the .invoke() method. 
    # The .invoke() method expects a dictionary with arguments that match the function signature.
    # Here, "text" is given the string whose length we want to compute.
    print(get_text_length.invoke({"text" : "This is a sample text"}))

    # ===== TOOL BINDING TO LLM =====
    # Create a list containing all available tools for the LLM to use
    my_tools = [get_text_length]
    # Get an instance of the configured LLM
    llm = get_model_instance()
    # Bind the tools to the LLM so it knows which tools it can call
    llm_with_tools = llm.bind_tools(my_tools)

    # ===== AGENTIC CONVERSATION LOOP =====
    # Initialize the conversation with a user message asking for text length
    messages = [HumanMessage(content="What is the length of : Learning Langchain ToolCalling")]

    # Start an infinite loop that continues until the AI provides a final answer
    while True:
        # Send the conversation history to the LLM and get its response
        ai_message = llm_with_tools.invoke(messages)
        # Safely extract tool_calls from the AI response, defaulting to empty list if none
        tool_calls = getattr(ai_message,"tool_calls",None) or []
        # Check if the AI decided to call any tools
        if len(tool_calls) > 0:
            # Add the AI's message (containing tool calls) to conversation history
            messages.append(ai_message)
            # Iterate through each tool the AI wants to call
            for tool_call in tool_calls:
                # Extract the name of the tool to call (e.g., "get_text_length")
                tool_name = tool_call.get("name")
                # Extract the arguments to pass to the tool, defaulting to empty dict
                tool_args = tool_call.get("args",{})
                # Extract the unique identifier for this specific tool call
                tool_call_id = tool_call.get("id")

                # Find the actual tool object from our tools list by its name
                tool_to_use = find_tool_by_name(my_tools,tool_name)
                # Execute the tool with the extracted arguments and get the result
                tool_response = tool_to_use.invoke(tool_args)
                # Print the tool's output for debugging/monitoring purposes
                print(f"Observation - {tool_response}")

                # Add the tool's response to the conversation as a ToolMessage
                messages.append(ToolMessage(content=str(tool_response),tool_call_id=tool_call_id))
            # Continue the loop to let the AI process the tool results
            continue
        # If no tool calls were made, the AI has provided its final answer
        print("Final Response - ",ai_message.content)
        # Exit the loop as the conversation is complete
        break




# Standard Python idiom to run main() only when script is executed directly
if __name__ == "__main__":
    # Execute the main function to start the tool calling demo
    main()
