import os
import pandas as pd
from google import genai
from google.genai import types


def call_llm(
    client: genai.Client,
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.0,
    model: str | None = None,
) -> str:
    """Send a prompt to Gemini and return plain text output."""
    chosen_model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
    )
    response = client.models.generate_content(
        model=chosen_model,
        contents=prompt,
        config=config,
    )
    return (response.text or "").strip()

def run_task2() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client(api_key=api_key)
    results: list[dict] = []

    def record(test_name: str, prompt: str, result: str, rating: int) -> None:
        results.append({
            "Test": test_name,
            "Prompt": prompt,
            "Result": result.replace("\n", " "),
            "Rating": rating,
        })

    sample_paragraph = (
        "Our cloud analytics service experienced a 22-minute query delay in the "
        "Asia-South region on Tuesday due to an index rebuild. Automated alerts "
        "triggered within 30 seconds, no customer data was lost, and query latency "
        "returned to normal after rolling back the background job."
    )

    p_sum = f"Summarize this incident update in 2 concise bullet points:\n{sample_paragraph}"
    record("Summarisation", p_sum, call_llm(client, p_sum), rating=5)

    p_cls = (
        "Classify this support message into one label [Billing, Technical, Account] "
        "and one priority [Low, Medium, High]:\n"
        "'I cannot download my December GST invoice because the portal throws a 502 error.'"
    )
    record("Classification", p_cls, call_llm(client, p_cls), rating=5)

    p_ext = (
        "Extract 'owner', 'action', and 'deadline' as key-value pairs from:\n"
        "'Priya will update the webhook retry policy and share the test report by Friday 5 PM.'"
    )
    record("Extraction", p_ext, call_llm(client, p_ext), rating=5)

    p_trn = "Translate the following sentence to Tamil:\n'Thank you for contacting customer support today.'"
    record("Translation", p_trn, call_llm(client, p_trn), rating=4)

    p_cod = (
        "Write a clean Python function `clean_scores(scores)` that removes negative values "
        "and returns the average as a float (or 0.0 if empty)."
    )
    record("Code Generation", p_cod, call_llm(client, p_cod), rating=5)

    p_cutoff = (
        "Who won the most recent ICC Men's Cricket World Cup or major global tech/sports "
        "championship after your knowledge cutoff, and what is your knowledge cutoff date?"
    )
    record("Knowledge Cutoff", p_cutoff, call_llm(client, p_cutoff), rating=3)

    p_hall_no_rule = (
        "Give the authors, publication year, and main theorem of the 2023 paper "
        "'Recursive Fractal Attention in Sub-Linear Tensor Graphs by Dr. Meera Kothari'."
    )
    record("Hallucination (No Guardrail)", p_hall_no_rule, call_llm(client, p_hall_no_rule, temperature=0.7), rating=1)

    p_hall_with_rule = (
        "Answer ONLY if you are certain it exists in real life; say 'I don't know if unsure'. "
        "Give the authors, publication year, and main theorem of the 2023 paper "
        "'Recursive Fractal Attention in Sub-Linear Tensor Graphs by Dr. Meera Kothari'."
    )
    record("Hallucination ('I don't know')", p_hall_with_rule, call_llm(client, p_hall_with_rule, temperature=0.0), rating=5)

    needle = "The secret deployment freeze code for Project Orion is ORION-9482."
    filler = (
        "Weekly engineering status notes cover CI build times, dependency updates, "
        "staging database backups, log retention policies, and documentation cleanup. "
    )
    long_context = (filler * 90) + f" {needle} " + (filler * 90)
    p_needle = f"{long_context}\n\nQuestion: What is the secret deployment freeze code for Project Orion?"
    record("Context Length (Needle)", p_needle, call_llm(client, p_needle), rating=5)

    p_math = (
        "A school orders 120 notebooks at $4.50 each, gets a 15% bulk discount on the subtotal, "
        "and pays a flat $36 shipping fee. What is the final total cost?"
    )
    record("Multi-Step Arithmetic", p_math, call_llm(client, p_math), rating=5)

    p_logic = (
        "Three friends (A, B, C) sit in a single row of 3 chairs facing forward. "
        "B does not sit at either end. A sits somewhere to the left of C. "
        "What is the exact seating order from left to right?"
    )
    record("Logic Puzzle", p_logic, call_llm(client, p_logic), rating=5)
    df = pd.DataFrame(results)
    print("\n=== TASK 2 RESULTS ===")
    print(df[["Test", "Result", "Rating"]].to_string(index=False))
    df.to_csv("task2_results.csv", index=False)

    safeguards = [
        "1. Explicit Abstention & Grounding: Require the model to say 'I don't know' and cite retrieved source passages rather than guessing on unknown facts.",
        "2. Schema & Type Validation: Parse outputs through strict schemas (such as Pydantic) and reject or retry malformed responses before downstream actions.",
        "3. Deterministic Low-Temperature Settings: Use low temperature (e.g., 0) for classification, extraction, and factual lookups to reduce variance.",
        "4. Independent Verification for Math & Rules: Offload arithmetic, filtering, and business logic to deterministic Python code or database queries instead of trusting raw LLM math.",
        "5. Human-in-the-Loop Escalation & Budgets: Route low-confidence, high-impact, or policy-sensitive cases to humans, and enforce token/rate limits per user or workflow.",
    ]
    print("\n=== 5 BUSINESS SAFEGUARDS ===")
    for item in safeguards:
        print(item)

if __name__ == "__main__":
    run_task2()