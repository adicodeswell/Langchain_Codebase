from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

chat_history = [
    SystemMessage(content="You are a helpful assistant that provides information about research papers.")
]

while True:
    user_input = input("You: (or type 'exit' to quit): ")
    chat_history.append(HumanMessage(content=user_input))

    if user_input.lower() == 'exit':
        break

    result = model.invoke(chat_history)
    print("AI: ", result.content)
    chat_history.append(AIMessage(content=result.content))


print("Chat session ended.")
print("Final chat history:")
for i, message in enumerate(chat_history):
    if i % 2 == 0:
        print(f"You: {message.content}")
    else:
        print(f"AI: {message.content}")