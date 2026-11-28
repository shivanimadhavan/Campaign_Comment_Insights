
import os
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

for model in ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]:
    print(f"\nTesting: {model}", flush=True)

    try:
        response = client.models.generate_content(
            model=model,
            contents="Reply with only OK"
        )
        print("SUCCESS:", response.text)

    except Exception as e:
        print("FAILED:", type(e).__name__, str(e)[:350])
