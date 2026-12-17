import json
import os
import time
from pathlib import Path
from typing import Literal
import random

FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def call_llm(
    client: genai.Client,
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.0,
    top_p: float | None = None,
    json_mode: bool = False,
    model: str = DEFAULT_MODEL,
    max_retries: int = 5,
) -> str:
    config_kwargs: dict = {
        "temperature": temperature,
        "system_instruction": system_instruction,
    }
    if top_p is not None:
        config_kwargs["top_p"] = top_p
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    config = types.GenerateContentConfig(**config_kwargs)
    models_to_try = [model] if FALLBACK_MODEL == model else [model, FALLBACK_MODEL]

    for current_model in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=prompt,
                    config=config,
                )
                time.sleep(0.4)
                return (response.text or "").strip()
            except Exception as exc:
                msg = str(exc)
                is_transient = "503" in msg or "UNAVAILABLE" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg
                if not is_transient or attempt == max_retries - 1:
                    if current_model == models_to_try[-1]:
                        raise
                    break
                sleep_s = (2 ** attempt) + random.uniform(0.2, 0.8)
                time.sleep(sleep_s)

    return ""

TICKETS_GOLDEN = [
    {"id": "T01", "text": "My credit card was charged twice for last month's subscription.", "category": "Billing", "priority": "High"},
    {"id": "T02", "text": "Can you email me a PDF receipt for invoice #INV-882?", "category": "Billing", "priority": "Low"},
    {"id": "T03", "text": "We upgraded to the annual plan yesterday, when will the prorated credit apply?", "category": "Billing", "priority": "Medium"},
    {"id": "T04", "text": "Our payment failed and the workspace shows a past-due warning banner.", "category": "Billing", "priority": "High"},
    {"id": "T05", "text": "Need to update our company GST number on future invoices.", "category": "Billing", "priority": "Low"},
    {"id": "T06", "text": "Production webhook endpoints are returning HTTP 502 since 10:15 AM.", "category": "Technical", "priority": "High"},
    {"id": "T07", "text": "Exporting CSV reports with more than 50,000 rows times out after 30 seconds.", "category": "Technical", "priority": "Medium"},
    {"id": "T08", "text": "Typo in the tooltip text on the settings page when hovering over dark mode.", "category": "Technical", "priority": "Low"},
    {"id": "T09", "text": "API requests with valid bearer tokens fail intermittently with 503 errors.", "category": "Technical", "priority": "High"},
    {"id": "T10", "text": "Dashboard chart labels overlap slightly on 13-inch laptop screens.", "category": "Technical", "priority": "Low"},
    {"id": "T11", "text": "I lost access to my authenticator app and cannot complete 2FA login.", "category": "Account", "priority": "High"},
    {"id": "T12", "text": "How do I change my display name and profile picture?", "category": "Account", "priority": "Low"},
    {"id": "T13", "text": "Please remove two former contractors from our organization workspace.", "category": "Account", "priority": "Medium"},
    {"id": "T14", "text": "Password reset email is not arriving in my inbox or spam folder.", "category": "Account", "priority": "High"},
    {"id": "T15", "text": "I want to switch my notification preference from daily digest to weekly.", "category": "Account", "priority": "Low"},
]

RESUMES_GOLDEN = [
    {
        "id": "R01",
        "text": "Ananya Krishnan is a backend engineer with 4 years of experience building Python, FastAPI, and PostgreSQL services.",
        "expected": {"name": "Ananya Krishnan", "skills": ["Python", "FastAPI", "PostgreSQL"], "years_experience": 4.0},
    },
    {
        "id": "R02",
        "text": "Rohan Verma brings 2.5 years of data analysis work using SQL, pandas, Power BI, and Excel.",
        "expected": {"name": "Rohan Verma", "skills": ["SQL", "pandas", "Power BI", "Excel"], "years_experience": 2.5},
    },
    {
        "id": "R03",
        "text": "Meera Nair has 6 years in cloud infrastructure, specializing in Docker, Kubernetes, Terraform, and AWS.",
        "expected": {"name": "Meera Nair", "skills": ["Docker", "Kubernetes", "Terraform", "AWS"], "years_experience": 6.0},
    },
    {
        "id": "R04",
        "text": "Karthik Subramanian is an ML engineer with 3 years of hands-on experience in PyTorch, scikit-learn, and NLP.",
        "expected": {"name": "Karthik Subramanian", "skills": ["PyTorch", "scikit-learn", "NLP"], "years_experience": 3.0},
    },
    {
        "id": "R05",
        "text": "Divya Menon has 1.5 years of experience in frontend development with TypeScript, React, and HTML/CSS.",
        "expected": {"name": "Divya Menon", "skills": ["TypeScript", "React", "HTML/CSS"], "years_experience": 1.5},
    },
]


PROMPT_V1 = """Classify the support ticket into category (Billing, Technical, Account) and priority (Low, Medium, High).
Ticket: {ticket_text}
Answer:"""

PROMPT_V2 = """Role: You are a customer support triage classifier.
Task: Classify the ticket into exactly one category and one priority level.
Constraints:
- Category MUST be one of: Billing, Technical, Account.
- Priority MUST be one of: Low, Medium, High.
- Do not add extra commentary.
Output format (JSON only):
{"category": "<Billing|Technical|Account>", "priority": "<Low|Medium|High>"}

Ticket: {ticket_text}"""

PROMPT_V3 = """Role: You are a customer support triage classifier.
Task: Classify the ticket into exactly one category and one priority level.
Constraints:
- Category MUST be one of: Billing, Technical, Account.
- Priority MUST be one of: Low, Medium, High.
- Output valid JSON only with keys "category" and "priority".

Examples:
Ticket: "My card was charged twice for my monthly plan."
Output: {"category": "Billing", "priority": "High"}

Ticket: "Cannot log in because my verification code expired."
Output: {"category": "Account", "priority": "High"}

Ticket: "Table sorting resets after I refresh the page."
Output: {"category": "Technical", "priority": "Low"}

Now classify:
Ticket: {ticket_text}
Output:"""


def save_prompt_files() -> dict[str, Path]:
    files = {
        "v1": Path("prompt_v1.txt"),
        "v2": Path("prompt_v2.txt"),
        "v3": Path("prompt_v3.txt"),
    }
    files["v1"].write_text(PROMPT_V1, encoding="utf-8")
    files["v2"].write_text(PROMPT_V2, encoding="utf-8")
    files["v3"].write_text(PROMPT_V3, encoding="utf-8")
    return files


def parse_ticket_prediction(raw_text: str) -> tuple[str, str]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        data = json.loads(cleaned)
        cat = str(data.get("category", "")).strip().title()
        prio = str(data.get("priority", "")).strip().title()
        return cat, prio
    except json.JSONDecodeError:
        upper = cleaned.upper()
        cat = "Billing" if "BILLING" in upper else ("Technical" if "TECHNICAL" in upper else ("Account" if "ACCOUNT" in upper else ""))
        prio = "High" if "HIGH" in upper else ("Medium" if "MEDIUM" in upper else ("Low" if "LOW" in upper else ""))
        return cat, prio


def evaluate_classification_prompts(client: genai.Client, prompt_files: dict[str, Path]) -> pd.DataFrame:
    summary_rows = []
    for version, path in prompt_files.items():
        template = path.read_text(encoding="utf-8")
        exact_matches = 0
        for item in TICKETS_GOLDEN:
            prompt = template.replace("{ticket_text}", item["text"])
            raw = call_llm(client, prompt, temperature=0.0)
            pred_cat, pred_prio = parse_ticket_prediction(raw)
            if pred_cat == item["category"] and pred_prio == item["priority"]:
                exact_matches += 1
        acc = (exact_matches / len(TICKETS_GOLDEN)) * 100
        summary_rows.append({
            "version": version,
            "prompt_file": str(path),
            "correct": f"{exact_matches}/{len(TICKETS_GOLDEN)}",
            "accuracy_pct": round(acc, 1),
        })
    df = pd.DataFrame(summary_rows)
    df.to_csv("task4_classification_scores.csv", index=False)
    return df



WORD_PROBLEMS = [
    {
        "q": "A bakery makes 84 cupcakes in the morning, sells 57 before noon, and bakes 36 more in the afternoon. How many cupcakes remain unsold if 19 are donated to a shelter?",
        "answer": "44",
    },
    {
        "q": "A train travels 60 km/h for 2.5 hours and then 80 km/h for 1.5 hours. What is the total distance traveled in km?",
        "answer": "270",
    },
    {
        "q": "A team has 6 sprint tasks. Each task takes 3 hours, except one complex task that takes 9 hours. How many total hours are needed?",
        "answer": "24",
    },
    {
        "q": "A store offers 'Buy 2, get 1 free' on notebooks priced at $6 each. If Priya takes home 6 notebooks total, how much does she pay?",
        "answer": "24",
    },
    {
        "q": "An account starts with $500. Each week for 4 weeks, $45 is withdrawn and $20 is deposited. What is the balance after 4 weeks?",
        "answer": "400",
    },
]


def evaluate_cot(client: genai.Client) -> pd.DataFrame:
    rows = []
    for idx, wp in enumerate(WORD_PROBLEMS, start=1):
        direct_prompt = f"{wp['q']}\nGive only the final numeric answer."
        cot_prompt = f"{wp['q']}\nLet's think step by step. End with 'Final Answer: <number>'."

        direct_out = call_llm(client, direct_prompt, temperature=0.0)
        cot_out = call_llm(client, cot_prompt, temperature=0.0)

        rows.append({
            "problem_id": f"WP{idx}",
            "expected": wp["answer"],
            "direct_correct": wp["answer"] in direct_out,
            "cot_correct": wp["answer"] in cot_out,
            "direct_output": direct_out.replace("\n", " "),
            "cot_output_tail": cot_out.splitlines()[-1] if cot_out else "",
        })

    df = pd.DataFrame(rows)
    df.to_csv("task4_cot_results.csv", index=False)
    return df



def evaluate_sampling(client: genai.Client) -> pd.DataFrame:
    creative_prompt = "Invent a 1-sentence tagline for a friendly robot coffee barista."
    temperatures = [0.0, 0.7, 1.2]
    top_p_values = [0.3, 0.95]

    rows = []
    for temp in temperatures:
        for tp in top_p_values:
            outputs = []
            for run_num in range(1, 6):
                text = call_llm(client, creative_prompt, temperature=temp, top_p=tp)
                outputs.append(text)
                rows.append({
                    "temperature": temp,
                    "top_p": tp,
                    "run": run_num,
                    "output": text,
                })
            unique_count = len(set(outputs))
            print(f"Temp={temp}, top_p={tp} -> {unique_count}/5 unique outputs")

    df = pd.DataFrame(rows)
    df.to_csv("task4_sampling_sweep.csv", index=False)
    return df

class ResumeExtraction(BaseModel):
    name: str = Field(min_length=1)
    skills: list[str] = Field(min_length=1)
    years_experience: float = Field(ge=0)


def evaluate_structured_extraction(client: genai.Client) -> pd.DataFrame:
    extraction_prompt_template = (
        "Extract 'name' (string), 'skills' (list of strings), and 'years_experience' (number) "
        "from this resume paragraph:\n{resume_text}"
    )

    rows = []
    for json_mode in [False, True]:
        invalid_count = 0
        for item in RESUMES_GOLDEN:
            prompt = extraction_prompt_template.format(resume_text=item["text"])
            raw = call_llm(client, prompt, temperature=0.0, json_mode=json_mode)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`")
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:].strip()
            try:
                parsed = ResumeExtraction.model_validate_json(cleaned)
                is_valid = True
                parsed_dict = parsed.model_dump()
            except ValidationError:
                invalid_count += 1
                is_valid = False
                parsed_dict = {}

            rows.append({
                "mode": "json_mode" if json_mode else "plain",
                "resume_id": item["id"],
                "valid": is_valid,
                "invalid_total_in_mode": invalid_count,
                "parsed": json.dumps(parsed_dict),
            })

    df = pd.DataFrame(rows)
    df.to_csv("task4_resume_extraction.csv", index=False)
    return df



def show_bad_prompt_rewrites(client: genai.Client) -> None:
    rewrites = [
        {
            "name": "1. Vague Summarizer",
            "bad": "Do something with this text: Our Q3 churn rose 1.4% after pricing changes, mostly among monthly SMB users.",
            "good": "Summarize the following metric update in 1 sentence focusing on the root cause and affected segment: 'Our Q3 churn rose 1.4% after pricing changes, mostly among monthly SMB users.'",
        },
        {
            "name": "2. Ambiguous Extractor",
            "bad": "Get info from: 'Meeting with Arjun and Neha at 3 PM to review API latency.'",
            "good": "Return JSON with keys 'attendees' (list of names), 'time' (string), and 'topic' (string) from: 'Meeting with Arjun and Neha at 3 PM to review API latency.'",
        },
        {
            "name": "3. Unconstrained Classifier",
            "bad": "Is this good or bad? 'The app loads fast now, though dark mode needs work.'",
            "good": "Classify sentiment as exactly one word from [Positive, Mixed, Negative] for: 'The app loads fast now, though dark mode needs work.'",
        },
    ]

    print("\n=== BAD vs. REWRITTEN PROMPTS ===")
    for item in rewrites:
        bad_out = call_llm(client, item["bad"], temperature=0.0)
        good_out = call_llm(client, item["good"], temperature=0.0)
        print(f"\n[{item['name']}]")
        print(f"BAD prompt : {item['bad']}")
        print(f"BAD output : {bad_out}")
        print(f"GOOD prompt: {item['good']}")
        print(f"GOOD output: {good_out}")


def run_task4() -> None:
    client = get_client()

    print("1. Saving classification prompt files (v1, v2, v3)...")
    prompt_files = save_prompt_files()

    print("2. Evaluating ticket classification prompts at temperature=0...")
    cls_df = evaluate_classification_prompts(client, prompt_files)
    print(cls_df.to_string(index=False))

    print("\n3. Evaluating Chain-of-Thought on 5 word problems...")
    cot_df = evaluate_cot(client)
    print(f"Direct accuracy: {cot_df['direct_correct'].sum()}/{len(cot_df)} | CoT accuracy: {cot_df['cot_correct'].sum()}/{len(cot_df)}")

    print("\n4. Running sampling sweep (temperature x top_p, 5 runs each)...")
    samp_df = evaluate_sampling(client)
    print(f"Saved {len(samp_df)} sampling runs to task4_sampling_sweep.csv")

    print("\n5. Evaluating Pydantic resume extraction (plain vs. JSON mode)...")
    ext_df = evaluate_structured_extraction(client)
    for mode_name, grp in ext_df.groupby("mode"):
        invalid_n = (~grp["valid"]).sum()
        print(f"{mode_name}: {invalid_n}/{len(grp)} invalid outputs")

    print("\n6. Comparing 3 bad prompts vs. improved rewrites...")
    show_bad_prompt_rewrites(client)
if __name__ == "__main__":
    run_task4()