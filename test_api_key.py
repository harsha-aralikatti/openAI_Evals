from openai import OpenAI
from dotenv import load_dotenv
import httpx

# Load the API key from .env
load_dotenv()

# Bypass SSL Verification
custom_http_client = httpx.Client(verify=False)
client = OpenAI(http_client=custom_http_client)

try:
    print("Testing OpenAI API Key...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": "Please explain me about openAI evals in 2 sentences."}
        ],
        max_tokens=10
    )
    print("\n[SUCCESS] The API key is active.")
    print(f"Response from OpenAI: {response.choices[0].message.content}")
except Exception as e:
    print("\n[FAILED] The API key returned an error:")
    print(str(e))
