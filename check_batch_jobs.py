
import os
from dotenv import load_dotenv
from google import genai

load_dotenv(".env", override=True)

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

for job in client.batches.list():
    print(
        "Name:", job.name,
        "| Display:", job.display_name,
        "| State:", job.state
    )
