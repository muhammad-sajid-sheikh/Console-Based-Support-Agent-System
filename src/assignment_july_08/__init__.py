import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"]
)

# Triage agent to route queries

def triage_agent(message: str) -> str:
    triage_prompt = (
        "You are a smart triage assistant. Read the user's message and classify it into one of the following departments: "
        "'billing', 'technical', 'sales', or 'faq'. Just return the department name."
    )

    response = client.chat.completions.create(
        model="mistralai/mistral-7b-instruct",
        messages=[
            {"role": "system", "content": triage_prompt},
            {"role": "user", "content": message}
        ]
    )
    return response.choices[0].message.content.strip().lower()

# Specialized agents

def billing_agent(message: str) -> str:
    return call_agent("You are a helpful billing support agent. Assist with invoices, payments, or refunds.", message)

def technical_agent(message: str) -> str:
    return call_agent("You are a technical support agent. Help with bugs, errors, or technical issues.", message)

def faq_agent(message: str) -> str:
    return call_agent("You are a FAQ agent. Answer frequently asked questions clearly and concisely.", message)

# Shared model call function
def call_agent(instructions: str, message: str) -> str:
    response = client.chat.completions.create(
        model="mistralai/mistral-7b-instruct",
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": message}
        ]
    )
    return response.choices[0].message.content.strip()

# Console app
def main():
    print("\n🤖 Welcome to Multi-Agent Support System! Type 'exit' to quit.\n")
    while True:
        user_input = input("👤 Your query: ")
        if user_input.lower() in ("exit", "quit"): break

        dept = triage_agent(user_input)
        print(f"🧠 Routed to: {dept.capitalize()} Agent")

        if dept == "billing":
            print("🤖", billing_agent(user_input))
        elif dept == "technical":
            print("🤖", technical_agent(user_input))
        elif dept == "faq":
            print("🤖", faq_agent(user_input))
        else:
            print("🤖 Sorry, I couldn't determine the right department.")

if __name__ == "__main__":
    main()
