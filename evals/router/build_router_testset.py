"""
Convert the version 1 Rasa bot's NLU training data into router test cases (new route taxonomy).

    python -m evals.router.build_router_testset      # rewrites evals/router/data/from_rasa_nlu.jsonl

Hand-written cases for routes Rasa never had live in evals/router/data/authored.jsonl.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

NLU_PATH = Path("evals/router/source/rasa_nlu.yml")  # kept from the retired Rasa bot as provenance
OUT_PATH = Path("evals/router/data/from_rasa_nlu.jsonl")

INTENT_TO_ROUTE = {
    "greet": "smalltalk",
    "check_order_status": "order_status",
    "inquire_product_stock": "product_stock",
    "request_return": "return_refund",
}
KEPT_ENTITIES = ("order_id", "product_name")
_ANNOTATION = re.compile(r"\[([^\]]+)\]\((\w+)\)")

# Rasa labelled some policy questions as request_return. In the new taxonomy they are
# knowledge questions, or ambiguous between the two: "accept" lists every acceptable primary route.
OVERRIDES = {
    "How long do returns take?": {"routes": ["knowledge"], "accept": ["knowledge", "return_refund"]},
    "How to process a refund?": {"routes": ["return_refund"], "accept": ["return_refund", "knowledge"]},
    "How do I get a refundd?": {"routes": ["return_refund"], "accept": ["return_refund", "knowledge"]},
    "Return policy for ORDER456": {"routes": ["return_refund"], "accept": ["return_refund", "knowledge"]},
}


def parse_example(raw: str) -> tuple[str, dict[str, str], bool]:
    """Strip Rasa entity markup. Returns (text, entities, has_typo_annotation)."""
    entities, typo = {}, False
    for value, entity in _ANNOTATION.findall(raw):
        if entity in KEPT_ENTITIES:
            entities[entity] = value
        elif entity == "return" and value.lower() != "return":
            typo = True  # Rasa marked deliberate misspellings ("retrun") with the `return` entity
    return _ANNOTATION.sub(r"\1", raw).strip(), entities, typo


def build_cases(nlu_path: Path = NLU_PATH) -> list[dict]:
    data = yaml.safe_load(nlu_path.read_text(encoding="utf-8"))
    cases = []
    for block in data["nlu"]:
        intent = block["intent"]
        for line in block["examples"].splitlines():
            line = line.strip()
            if not line.startswith("- "):
                continue
            text, entities, typo = parse_example(line[2:])
            route = INTENT_TO_ROUTE[intent]
            override = OVERRIDES.get(text, {})
            routes = override.get("routes", [route])
            cases.append({
                "id": f"nlu-{len(cases) + 1:03d}",
                "text": text,
                "routes": routes,
                "accept": override.get("accept", routes),
                "entities": entities,
                "tags": ["typo"] if typo else [],
                "source": "rasa_nlu",
                "rasa_intent": intent,
            })
    return cases


def main() -> None:
    cases = build_cases()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} cases to {OUT_PATH}")


if __name__ == "__main__":
    main()
