import asyncio
import os

import anthropic
from dotenv import load_dotenv
from playwright.async_api import async_playwright

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file


async def browse_and_display_then_summarize(user_agent: str, url: str, viewport: dict):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(user_agent=user_agent, viewport=viewport)
        page = await context.new_page()
        await page.goto(url)

        # A .py file can't show images inline, so save it and open it
        await page.screenshot(path="screenshot.png", type="png")
        if os.name == "nt":
            os.startfile("screenshot.png")

        # Take the first 3 paragraphs that actually contain text
        paragraphs = await page.query_selector_all("#mw-content-text p")
        texts = []
        for tag in paragraphs:
            text = (await tag.inner_text()).strip()
            if text:
                texts.append(text)
            if len(texts) == 3:
                break
        text_content = "\n\n".join(texts)

        await browser.close()

    if not text_content:
        print("No article text was found on the page.")
        return

    print("\n Extracted Wikipedia Text: \n")
    print(text_content[:800] + "...\n")

    print("\n Claude Summary: \n")

    # client = anthropic.AsyncAnthropic()
    # summary = await client.beta.messages.create(
    #     model="claude-opus-5-5",
    #     max_tokens=1000,
    #     system="Summarize this Wikipedia article in plain English:",
    #     messages=[{"role": "user", "content": text_content}],
    #     # If a safety check declines a request, retry it on a fallback model
    #     betas=["server-side-fallback-2026-07-01"],
    #     fallbacks="default",
    # )
        client = anthropic.AsyncAnthropic()
    summary = await client.beta.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1000,
        system="Summarize this Wikipedia article in plain English:",
        messages=[{"role": "user", "content": text_content}],
        # If a safety check declines a request, retry it on a fallback model
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )

    if summary.stop_reason == "refusal":
        print("Claude declined to summarize this text.")
        return

    print("".join(block.text for block in summary.content if block.type == "text"))


async def main():
    iphone_user_agent = (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 15_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) "
        "Version/15.0 Mobile/15E148 Safari/604.1"
    )
    viewport = {"width": 375, "height": 812}

    await browse_and_display_then_summarize(
        user_agent=iphone_user_agent,
        url="https://en.wikipedia.org/wiki/OpenAI",
        viewport=viewport,
    )


if __name__ == "__main__":
    asyncio.run(main())