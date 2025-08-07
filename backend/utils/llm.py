# backend/utils/llm.py

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import Optional

# Load env variables from .env into environment
load_dotenv()

# --- Singleton Pattern for LLM instance ---
# This will hold our single, shared LLM client instance.
_llm_instance: Optional[ChatGroq] = None

def get_llm() -> ChatGroq:
    """
    Initializes and returns a singleton ChatGroq instance.
    The instance is created only on the first call and reused on subsequent calls.
    We will use Llama3-8b, a powerful and fast open-source model.
    """
    global _llm_instance

    # Only create the instance if it doesn't already exist.
    if _llm_instance is not None:
        return _llm_instance

    # --- Environment Variable Validation ---
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError(
            "Missing required environment variable: GROQ_API_KEY. "
            "Please add it to your .env file."
        )

    try:
        # Initialize the ChatGroq client
        llm = ChatGroq(
            temperature=0,
            model_name="llama3-8b-8192", # A great, fast model for tool use
            # The API key is automatically read from the GROQ_API_KEY env var
        )
        _llm_instance = llm
        return _llm_instance
    except Exception as e:
        raise RuntimeError(f"Failed to initialize ChatGroq client: {e}") from e