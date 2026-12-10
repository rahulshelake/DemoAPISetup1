import base64
import os

import anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

MODEL = "claude-sonnet-5-5"  # Sonnet is great at reading images

client = anthropic.Anthropic()

# File types Claude can read
IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
MAX_SIZE = 5 * 1024 * 1024  # 5 MB limit per image


def load_image(path):
    extension = os.path.splitext(path)[1].lower()
    if extension not in IMAGE_TYPES:
        raise ValueError("Please use a .jpg, .png, .gif or .webp image.")
    if os.path.getsize(path) > MAX_SIZE:
        raise ValueError("Image is bigger than 5 MB. Use a smaller photo.")

    with open(path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")  # image -> text
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": IMAGE_TYPES[extension], "data": data},
    }


def explain(image, question):
    response = client.messages.create(
        model=MODEL,
        max_tokens=4000,
        system="You are a friendly teacher. Explain images clearly for engineering students.",
        messages=[{
            "role": "user",
            # One message can hold an image AND text together
            "content": [image, {"type": "text", "text": question}],
        }],
        output_config={"effort": "low"},
    )
    if response.stop_reason == "refusal":
        return "Sorry, I can't help with that image."
    return "".join(block.text for block in response.content if block.type == "text")


def main():
    print("=== Image Explainer === (type 'exit' to stop)\n")
    while True:
        path = input("Image file path: ").strip().strip('"')  # drag & drop adds quotes
        if not path:
            continue
        if path.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        try:
            image = load_image(path)
        except FileNotFoundError:
            print("File not found. Check the path.\n")
            continue
        except ValueError as e:
            print(f"{e}\n")
            continue

        question = input("Your question (Enter = 'Explain this image'): ").strip()
        question = question or "Explain this image step by step."

        try:
            reply = explain(image, question)
        except anthropic.AuthenticationError:
            print("Invalid API key. Check ANTHROPIC_API_KEY in your .env file.")
            break
        except anthropic.APIStatusError as e:
            print(f"API error {e.status_code}: {e.message}\n")
            continue
        except anthropic.APIConnectionError:
            print("Network error. Check your internet connection.\n")
            continue

        print(f"\nClaude: {reply}\n")


if __name__ == "__main__":
    main()
