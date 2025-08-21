from langchain.chat_models import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
from dotenv import load_dotenv
load_dotenv()
import os
# Initialize OpenAI model with streaming enabled
llm = ChatOpenAI(model="gpt-4", streaming=True, openai_api_key=os.environ['OPENAI_API_KEY'])

# Define conversation messages
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="Tell me a story")
]

# Use `.stream()` to get a generator for real-time output
for chunk in llm.stream(messages):
    if chunk.content:
        print(chunk.content, end="", flush=True)  # Print response as it arrives
