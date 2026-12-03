
from openai import OpenAI
from dotenv import load_dotenv
import os

# Load API key from .env
load_dotenv(override=True)

# Check whether the API key exists
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("API key not found! Check your .env file.")
    exit()

# Connect to OpenAI
client = OpenAI(api_key=api_key)

print("Connected to OpenAI!")

# Send a test question to GPT
response = client.responses.create(
    model="gpt-4o-mini",
    input="What is Artificial Intelligence? Explain in simple words."
)

# Display GPT's answer
print("\nGPT Answer:")
print(response.output_text)
