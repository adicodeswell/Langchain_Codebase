from langchain_core.prompts import ChatPromptTemplate

chat_prompt_template = ChatPromptTemplate([
    ('system', 'you are a helpfull {domain} expert.'),
    ('user', 'What is the {topic} in {domain}?')    
])

chat_prompt = chat_prompt_template.invoke(
    {
        'domain': 'cricket',
        'topic': 'batting techniques',
    }
)

print(chat_prompt.messages)