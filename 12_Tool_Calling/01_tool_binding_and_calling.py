from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

load_dotenv()


# Step 1: Create tool
@tool
def multiply(a: int, b: int) -> int:
    """Given 2 numbers a and b, this tool returns their product."""
    return a * b


# Step 2: Bind tool to LLM
llm = ChatGroq(model="openai/gpt-oss-20b")
llm_with_tools = llm.bind_tools([multiply])

# Step 3: Ask a question -> LLM returns tool_calls
messages = [HumanMessage(content="Can you multiply 3 with 1000?")]
ai_message = llm_with_tools.invoke(messages)
messages.append(ai_message)

print("Tool calls requested by LLM:", ai_message.tool_calls)

# Step 4: Execute tool & send ToolMessage back to LLM
if ai_message.tool_calls:
    tool_message = multiply.invoke(ai_message.tool_calls[0])
    messages.append(tool_message)

    final_result = llm_with_tools.invoke(messages)
    print("Final Answer:", final_result.content)
