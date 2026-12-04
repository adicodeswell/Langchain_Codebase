import ast
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

load_dotenv()


# chat template
chat_prompt_template = ChatPromptTemplate([
    ('system', 'You are a helpful customer support agent.'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('user', '{query}')
])

# load chat history
message_classes = {
    'HumanMessage': HumanMessage,
    'AIMessage': AIMessage,
}

chat_history = []
history_file = Path(__file__).with_name('chat_history.txt')
with open(history_file, 'r') as f:
    for raw_line in f:
        line = raw_line.strip()
        if not line:
            continue
        for prefix, msg_cls in message_classes.items():
            header = f'{prefix}(content='
            if line.startswith(header) and line.endswith(')'):
                content = ast.literal_eval(line[len(header):-1])
                chat_history.append(msg_cls(content=content))
                break

print(chat_history)

# create prompt
chat_prompt = chat_prompt_template.invoke(
    {
        'chat_history': chat_history,
        'query': 'What is the status of my order?'
    }
)

model = ChatGroq(model="openai/gpt-oss-20b")
result = model.invoke(chat_prompt)
print(result.content)
