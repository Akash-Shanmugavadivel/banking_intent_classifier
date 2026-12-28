"""Build leakage-safe training and targeted evaluation data for frequent intent confusions."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
DATASET = ROOT.parent / "dataset"
SOURCE = DATASET / "banking_dataset.csv"
DEFINITIONS = {
    "top_up_failed": ("Top Up Agent", "top up was rejected before funds were added"),
    "top_up_reverted": ("Top Up Agent", "top up first appeared successful and was then reversed"),
    "pending_transfer": ("Transaction Agent", "transfer status is still pending or processing"),
    "transfer_not_received_by_recipient": ("Transaction Agent", "completed transfer has not reached the recipient"),
    "declined_card_payment": ("Card Agent", "card payment was declined before completion"),
    "reverted_card_payment?": ("Card Agent", "card payment completed and was later reversed"),
    "replacement_card_duration": ("Card Agent", "replacement card delivery time"),
    "card_arrival": ("Card Agent", "first or newly ordered card has not arrived"),
    "why_verify_identity": ("Verification Agent", "reason identity verification is required"),
    "verify_my_identity": ("Verification Agent", "steps or documents needed to verify identity"),
    "unable_to_verify_identity": ("Verification Agent", "identity verification cannot be completed or was rejected"),
}
TRAIN_FORMS = ["I need help because {meaning} {context}.", "Please explain why {meaning} {context}.", "Could you clarify why {meaning} {context}?"]
TEST_FORMS = ["Support needed: {meaning} {context}.", "Can you resolve this? {meaning} {context}.", "I am contacting you because {meaning} {context}."]
CONTEXTS = ["today", "right now", "and I cannot proceed", "after following the app instructions", "and I need help", "during this transaction", "on my account", "and I want an explanation", "before I can continue", "this morning"]

def make_rows(forms, per_label):
    rows = []
    for label, (agent, meaning) in DEFINITIONS.items():
        examples = [form.format(meaning=meaning, context=context) for form in forms for context in CONTEXTS]
        rows.extend({"text": text, "label": label, "agent": agent} for text in examples[:per_label])
    return pd.DataFrame(rows)

source = pd.read_csv(SOURCE)
observed_agents = source.drop_duplicates("label").set_index("label")["agent"].to_dict()
for label, (agent, _) in DEFINITIONS.items():
    if observed_agents.get(label) != agent:
        raise ValueError(f"Unexpected agent mapping for {label}: {observed_agents.get(label)!r}")

# The two formerly reported label errors are already corrected. PIN-retrieval rows
# remain a review item: the taxonomy has no dedicated PIN-retrieval intent.
pin_candidates = source[(source["label"] == "get_physical_card") & source["text"].str.contains(r"\bpin\b", case=False, na=False)].copy()
pin_candidates["audit_action"] = "review_only_no_matching_intent"
pin_candidates.to_csv(DATASET / "label_audit_candidates.csv", index=False)

hard_negatives = make_rows(TRAIN_FORMS, 30)
targeted_test = make_rows(TEST_FORMS, 12)
existing = set(source["text"].str.casefold())
hard_negatives = hard_negatives[~hard_negatives["text"].str.casefold().isin(existing)]
targeted_test = targeted_test[~targeted_test["text"].str.casefold().isin(existing | set(hard_negatives["text"].str.casefold()))]
if hard_negatives.groupby("label").size().min() < 30 or targeted_test.groupby("label").size().min() < 12:
    raise ValueError("Generated samples overlap existing data; revise the templates.")
hard_negatives.to_csv(DATASET / "hard_negative_training.csv", index=False)
targeted_test.to_csv(DATASET / "targeted_confusion_test.csv", index=False)
pd.concat([source, hard_negatives], ignore_index=True).to_csv(DATASET / "training_dataset_remediated.csv", index=False)
print(f"Audited rows requiring human review: {len(pin_candidates)}")
print(f"Hard-negative training rows: {len(hard_negatives)}")
print(f"Targeted holdout rows: {len(targeted_test)}")
