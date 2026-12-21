
from src.database import initialize_database
from src.agent import run_agent


def main():
    print("Initializing PostgreSQL database...")
    initialize_database()

    print("\nDatabase initialized successfully.")

    goals = [
        (
            "Find the sales revenue for March and calculate "
            "what 12 percent of that revenue is."
        ),
        (
            "Search the knowledge base for the sales reporting "
            "policy and explain how monthly sales reports work."
        ),
        (
            "Draft a professional email to manager@example.com "
            "with the subject Monthly Sales Update. Explain that "
            "March revenue is 482000 and 12 percent is 57840."
        ),
    ]

    results = []

    for number, goal in enumerate(goals, start=1):
        print(f"\n\nDEMONSTRATION {number}")
        result = run_agent(goal)
        results.append(result)

    print("\n\n========== TASK 1 SUMMARY ==========")

    for number, result in enumerate(results, start=1):
        print(
            f"Goal {number}: "
            f"status={result['status']}, "
            f"steps={len(result['steps'])}, "
            f"tokens={result['tokens_used']}"
        )


if __name__ == "__main__":
    main()
