"""One door to the language model: ask_llm(prompt) returns the reply as text.

- Replies are saved on disk, so the same question is never paid for twice from the free quota,
  and a re-run of an evaluation gives the same answers.
- When Gemini says "too many requests" (429) or "overloaded" (503), we wait and try again.
- The function that really talks to Gemini can be swapped out (`call=`), so tests use a fake one.
"""
import hashlib
import json
import os
import time

from . import config

RETRY_CODES = (429, 503)


def gemini_call(prompt, model, temperature):
    """The only code here that uses the internet and the API key."""
    # imported here so that tests and retrieval work without touching the Gemini package
    from dotenv import load_dotenv
    from google import genai
    from google.genai import types

    load_dotenv(config.ROOT / ".env", encoding="utf-8-sig")  # utf-8-sig: Windows editors may add a hidden mark
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Put it in the .env file in the project folder.")
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )
    return response.text


def groq_call(prompt, model, temperature):
    """Ask a model on Groq (free tier, used for the judge). Groq speaks the OpenAI chat format, so plain HTTP is enough
    and no extra package is needed. An HTTP error keeps its status in error.code, so 429 is retried like Gemini's."""
    import urllib.error
    import urllib.request

    from dotenv import load_dotenv

    load_dotenv(config.ROOT / ".env", encoding="utf-8-sig")
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Put it in the .env file in the project folder.")
    body = json.dumps({"model": model, "temperature": temperature,
                       "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
    request = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", data=body, method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                              # Groq's firewall refuses Python's default "Python-urllib" name
                                              "User-Agent": "plantation-rag/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        # show Groq's own explanation (it never contains the key); keep the status in .code so 429 is retried
        detail = error.read().decode("utf-8", errors="replace")[:300]
        problem = RuntimeError(f"Groq said HTTP {error.code}: {detail}")
        problem.code = error.code
        raise problem from None


def cache_key(prompt, model, temperature):
    """A fingerprint of the request: change any part and you get a different one."""
    request = json.dumps({"model": model, "prompt": prompt, "temperature": float(temperature)}, sort_keys=True)
    return hashlib.sha256(request.encode("utf-8")).hexdigest()


def ask_llm(prompt, *, model=config.LLM_MODEL, temperature=0.0, cache_dir=config.LLM_CACHE,
            call=gemini_call, max_retries=5, first_wait=2.0, sleep=time.sleep):
    """Return the model's reply to `prompt`, from the disk cache if we have asked this before.

    temperature 0 asks for the least random reply, which suits factual answers.
    """
    path = cache_dir / f"{cache_key(prompt, model, temperature)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["reply"]

    for attempt in range(max_retries + 1):
        try:
            reply = call(prompt, model, temperature)
            break
        except Exception as error:
            if getattr(error, "code", None) not in RETRY_CODES or attempt == max_retries:
                raise
            sleep(first_wait * 2 ** attempt)  # 2, 4, 8, 16, 32 seconds

    if not reply or not reply.strip():
        raise RuntimeError("The model returned an empty reply; nothing was saved.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    record = {"model": model, "temperature": temperature, "prompt": prompt, "reply": reply}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return reply
