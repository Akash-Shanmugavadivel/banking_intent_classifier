"""Apply a conservative, taxonomy-bound annotation pass to real input queries."""
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent.parent
INPUT_PATH = Path(__file__).parent / "inputs.csv"
MAPPING_PATH = ROOT / "production" / "banking_intent_model_v1" / "intent_to_agent.json"


def has(text: str, pattern: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def assign_intent(query: str) -> str:
    """Return an existing taxonomy intent; default to OOS for unsupported products."""
    text = query.lower()

    if has(text, r"insurance|bancassur|efu|jubilee|jli"):
        return "insurance"
    if has(text, r"application processing|application.*(?:update|status)|track.*application|loan can be approved"):
        return "application_status"
    if has(text, r"minimum age|maximum age|age criteria|minor"):
        return "age_limit"
    if has(text, r"loan limits?|financing amount|amount.*(?:loan|finance)|how much loan"):
        return "credit_limit"
    if has(text, r"mark.?up rate|profit rate|interest rate|profit payment|profit.*calculation"):
        return "interest_rate"
    if has(text, r"identity documents|documents.*open"):
        return "verify_my_identity"

    if has(text, r"remittance.*(?:conversion|currency)|(?:conversion|currency).*remittance"):
        return "exchange_rate"
    if has(text, r"tax.*remittance|remittance.*tax"):
        return "taxes"
    if has(text, r"track.*remittance|remittance.*status|delay.*remittance"):
        return "transfer_timing"
    if has(text, r"foreign national.*send|send money to pakistan|remittance.*from anywhere"):
        return "country_support"
    if has(text, r"receive remittance|home remittance|inward remittance|remittance.*receive"):
        return "receiving_money"
    if has(text, r"purpose.*funds.*sent|funds.*sent.*purpose"):
        return "transfer"

    # The remaining loan, deposit, account-product, and specialist queries have
    # no equivalent in the supplied 112-intent taxonomy.
    return "oos"


def main():
    data = pd.read_csv(INPUT_PATH)
    if "input" not in data.columns:
        raise ValueError("inputs.csv must contain an 'input' column.")
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))

    data["intent"] = data["input"].astype(str).map(assign_intent)
    data["agent"] = data["intent"].map(mapping)
    if data["agent"].isna().any():
        raise ValueError("One or more assigned intents have no mapped agent.")
    data.to_csv(INPUT_PATH, index=False)
    print(f"Annotated rows: {len(data)}")
    print(data["intent"].value_counts().to_string())


if __name__ == "__main__":
    main()
