import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

client = anthropic.Anthropic()

system_prompt = "You are a helpful research assistant. Answer clearly and concisely."

message_history = []


def run_claude_agent(message_history, user_input):
    messages = message_history + [{"role": "user", "content": user_input}]

    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=1000,
        system=system_prompt,
        messages=messages,
        # If a safety check declines a request, retry it on a fallback model
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    if response.stop_reason == "refusal":
        return "Sorry, I can't help with that request."

    # The reply can contain other blocks before the text, so keep only text
    assistant_reply = "".join(
        block.text for block in response.content if block.type == "text"
    )

    # Save both turns only after a successful reply
    message_history.append({"role": "user", "content": user_input})
    message_history.append({"role": "assistant", "content": response.content})
    return assistant_reply


while True:
    user_input = input("You: ").strip()

    if not user_input:
        continue
    if user_input.lower() in ["exit", "quit"]:
        print("Exiting Claude agent, goodbye!")
        break

    try:
        reply = run_claude_agent(message_history, user_input)
    except anthropic.AuthenticationError:
        print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
        break
    except anthropic.APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}")
        continue
    except anthropic.APIConnectionError:
        print("Network error. Check your internet connection.")
        continue

    print("\nClaude:", reply)