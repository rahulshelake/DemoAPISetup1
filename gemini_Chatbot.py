import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()  # reads GEMINI_API_KEY from the .env file

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-4-hydrogen"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
SYSTEM_PROMPT = "give details about cooking dish"

# MODEL = "gemini-4-neon"
# SYSTEM_PROMPT = (
#     "You are a police sketch artist. You need to collect specific details "
#     "about this individual being sketched"
# )

# MODEL = "gemini-4-carbon"
# SYSTEM_PROMPT = (
#     "You are a police sketch artist. You need to collect specific details "
#     "about this individual being sketched"
# )

REFUSAL_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.SPII,
}


def ask_gemini(contents, model=MODEL):
    return client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )


def is_refusal(response):
    if response.prompt_feedback and response.prompt_feedback.block_reason:
        return True
    if not response.candidates:
        return True
    return response.candidates[0].finish_reason in REFUSAL_REASONS


def main():
    conversation = []  # sent to Gemini, so it remembers earlier answers
    chat_history = []  # used by the 'history' command

    while True:
        user_input = input("please your fav cooking food dish. ").strip()

        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if user_input.lower() == "history":
            print("\n--- Chat History ---")
            for i, (u, b) in enumerate(chat_history):
                print(f"{i+1}. You: {u}\n ChatBot: {b}")
            print("--------------\n")
            continue

        user_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_input)],
        )
        messages = conversation + [user_message]

        try:
            response = ask_gemini(messages)
            # Retry on a fallback model if the primary response was blocked/refused
            if is_refusal(response):
                response = ask_gemini(messages, model=FALLBACK_MODEL)
        except errors.APIError as e:
            if e.code in (400, 401, 403):
                print("Invalid or missing API key. Check GEMINI_API_KEY in your .env file.")
                break
            print(f"API error {e.code}: {e.message}\n")
            continue
        except OSError:
            print("Network error. Check your internet connection.\n")
            continue

        if is_refusal(response) or not response.text:
            print("\nChatBot: Sorry, I can't help with that request.\n")
            continue

        reply = response.text
        conversation = messages + [response.candidates[0].content]
        chat_history.append((user_input, reply))

        print("\nChatBot:", reply)
        print("To end chat, please type 'exit' or 'quit'. Type 'history' to view past conversations.\n")


if __name__ == "__main__":
    main()