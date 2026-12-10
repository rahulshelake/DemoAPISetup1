import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

# The latest Sonnet model
MODEL = "claude-sonnet-5-5"

client = anthropic.Anthropic()


def ask(prompt):
    response = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
        # Simple questions: think less, answer faster and cheaper
        output_config={"effort": "low"},
    )
    if response.stop_reason == "refusal":
        return "Sorry, I can't help with that request."
    return "".join(block.text for block in response.content if block.type == "text")


def main():
    print("Ask Claude Sonnet anything. Type 'exit' to stop.\n")

    while True:
        prompt = input("You: ").strip()

        if not prompt:
            continue
        if prompt.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            reply = ask(prompt)
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            break
        except anthropic.APIStatusError as e:
            print(f"API error {e.status_code}: {e.message}\n")
            continue
        except anthropic.APIConnectionError:
            print("Network error. Check your internet connection.\n")
            continue

        print(f"\nSonnet: {reply}\n")


if __name__ == "__main__":
    main()
