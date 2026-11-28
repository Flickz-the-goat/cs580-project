import ollama
import httpx
import time

MODEL = "qwen3.5:0.8b"


def generate_answer(question, temperature=0.0):
    for attempt in range(5):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "Answer the question concisely. Return only the answer without explanation."
                    },
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                think=False,
                options={
                    "temperature": temperature,
                    "num_predict": 32,
                    "num_ctx": 512
                },
                keep_alive="5m"
            )

            return response.message.content.strip()

        except (httpx.TransportError, ollama.ResponseError, ConnectionError) as e:
            print(f"Attempt {attempt + 1}/5 failed: {e}")

            if attempt == 4:
                raise

            time.sleep(5 * (attempt + 1))


def unload_model():
    ollama.generate(
        model=MODEL,
        keep_alive=0
    )
