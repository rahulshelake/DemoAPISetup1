"""A simple chatbot using Google's Gemini, with a FREE API key.

Setup:
  1. Get a free key at https://aistudio.google.com (sign in with Google -> Get API key)
  2. Add GEMINI_API_KEY=... to your .env file
  3. pip install -U google-genai python-dotenv
"""
import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()  # reads GEMINI_API_KEY from .env

client = genai.Client()  # finds GEMINI_API_KEY automatically
MODEL = "gemini-4-hydrogen"  # free tier; "gemini-3.5-flash-lite" is a faster, lighter free option

SYSTEM_PROMPT = "You are a friendly assistant for a college AI workshop. Keep answers short and clear."


def main():
    if not os.getenv("GEMINI_API_KEY"):
        print("Add GEMINI_API_KEY to your .env file first.")
        return

    print(f"Gemini chatbot ({MODEL}). Type 'exit' to stop.\n")
    previous_id = None  # Gemini remembers the chat on its side; we just keep the last ID

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            interaction = client.interactions.create(
                model=MODEL,
                system_instruction=SYSTEM_PROMPT,
                input=user_input,
                previous_interaction_id=previous_id,  # links this message to the earlier chat
            )
        except errors.APIError as e:  # e.g. invalid key (400/403), free-tier limit reached (429)
            print(f"API error {e.code}: {e.message}\n")
            continue
        except Exception as e:  # e.g. no internet
            print(f"Problem: {e}\n")
            continue

        previous_id = interaction.id
        print(f"\nGemini: {interaction.output_text}\n")


if __name__ == "__main__":
    main()