import os
from dotenv import load_dotenv

load_dotenv()

GAPGPT_API_KEY = os.getenv("GAPGPT_API_KEY", "")
GAPGPT_BASE_URL = "https://api.gapgpt.app/v1"

MAX_PAGES = 50
REQUEST_DELAY = 0.5
REQUEST_TIMEOUT = 10
MAX_CONTENT_LENGTH = 50000    

EXCLUDED_URL_PATTERNS = [
    "/mag/"
]

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
LLM_MODEL = "gpt-4o"
MAX_TOKENS = 2048            
TOP_K_RESULTS = 3              

VECTOR_STORE_PATH = "vector_store"