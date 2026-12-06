
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not api_key or api_key == "YOUR_REAL_API_KEY":
    print("ERROR: API key is missing from .env")
else:
    try:
        client = genai.Client(api_key=api_key)

        print("Testing Gemini connection...")
        print("Model configured:", model_name)

        response = client.models.generate_content(
            model=model_name,
            contents="Reply with exactly: Gemini connection successful"
        )

        print("SUCCESS:", response.text)
    except Exception as exc:
        print("FAILED - Error type:", type(exc).__name__)
        print("FAILED - Details:", repr(exc))
        print("FAILED - Status code:", getattr(exc, "code", "Not available"))
        print("FAILED - Response:", getattr(exc, "response", "Not available"))

    
