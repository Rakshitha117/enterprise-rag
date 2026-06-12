from langchain_ollama import OllamaLLM

llm = OllamaLLM(
    model="qwen2.5:1.5b"
)

response = llm.invoke(
    "What is Python?"
)

print(response)