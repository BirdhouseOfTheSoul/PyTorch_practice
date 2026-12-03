from langchain_ollama import ChatOllama
from langchain.agents import create_agent

ollama_llm = ChatOllama(
    model="qwen3.5:4b",
    temperature=0,
)

gemini_model="google_genai:gemini-4-hydrogen"

agent1 = create_agent(
                model=ollama_llm,
                system_prompt="hello, you are a friend to talks to me about life",
            )
agent2 = create_agent(
                model=ollama_llm,
                system_prompt="hello, you are a friend to talks to me about life",
            )

def swap_roles(messages):
    swapped_messages = []
    for message in messages:
        if message["role"] == "user":
            swapped_messages.append({"role": "assistant", "content": message["content"]})
        elif message["role"] == "assistant":
            swapped_messages.append({"role": "user", "content": message["content"]})
    return swapped_messages 


agents = [agent1, agent2]
messages = [{"role": "user", "content": "hello, how are you?"}]
while True:
    for agent in agents:
        agent_response = agent.invoke({"messages": messages})
        text_response = agent_response['messages'][-1].content
        print(f"{agent.__class__.__name__}:", text_response)
        messages.append({"role": "assistant", "content": text_response})
        messages = swap_roles(messages)
    


