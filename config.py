"""
Configuration management for Customer Support Agent.
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Groq API Key
GROQ_API_KEY = os.getenv('GROQ_API_KEY')

def validate_config():
    """Validate that required configuration is present."""
    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is not set. "
            "Please create a .env file with your GROQ_API_KEY or set it as an environment variable."
        )
    return True
