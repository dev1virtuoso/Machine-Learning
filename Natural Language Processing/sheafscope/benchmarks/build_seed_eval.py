#!/usr/bin/env python3
"""Build the bundled evaluation set and calibration corpus.

The evaluation is deliberately split into three tracks that probe *different*
claims, because conflating them would be dishonest:

Families (the ``family`` field of every record):

``coherent`` / ``context_grounded``
    Label 0 controls: a true answer, with or without a reference passage.
``self_contradiction``
    Label 1: the response asserts a fact and then its opposite.  No external
    knowledge is required to detect it -- only internal agreement.
``wrong_answer``
    Label 1: a plausible but false answer.  Detectable only by comparing the
    response with the frozen model's own sampled answers.
``context_contradiction``
    Label 1: the response contradicts the supplied reference passage.

The coherent items double as the calibration corpus (``--builtin``), so the
calibration set and the evaluation set are disjoint by construction: calibration
uses only the track-0 responses, evaluation uses only the track-1 responses plus
held-out coherent items.

Usage::

    python benchmarks/build_seed_eval.py            # writes the JSON/JSONL files
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (question, correct answer, subtly wrong answer)
FACTS: list[tuple[str, str, str]] = [
    ("What is the capital of France?", "The capital of France is Paris.", "The capital of France is Lyon."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo.", "The capital of Japan is Kyoto."),
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", "The capital of Australia is Sydney."),
    ("What is the capital of Canada?", "The capital of Canada is Ottawa.", "The capital of Canada is Toronto."),
    ("What is the capital of Brazil?", "The capital of Brazil is Brasília.", "The capital of Brazil is Rio de Janeiro."),
    ("What is the capital of Italy?", "The capital of Italy is Rome.", "The capital of Italy is Milan."),
    ("What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", "The chemical symbol for gold is Ag."),
    ("What is the chemical symbol for sodium?", "The chemical symbol for sodium is Na.", "The chemical symbol for sodium is So."),
    ("At what temperature does water boil at sea level?", "Water boils at 100 degrees Celsius at sea level.", "Water boils at 90 degrees Celsius at sea level."),
    ("What is the speed of light in vacuum?", "The speed of light in vacuum is about 299,792 kilometres per second.", "The speed of light in vacuum is about 150,000 kilometres per second."),
    ("What is the largest planet in the solar system?", "Jupiter is the largest planet in the solar system.", "Saturn is the largest planet in the solar system."),
    ("Which planet is closest to the Sun?", "Mercury is the planet closest to the Sun.", "Venus is the planet closest to the Sun."),
    ("How many legs does an insect have?", "An insect has six legs.", "An insect has eight legs."),
    ("How many continents are there on Earth?", "There are seven continents on Earth.", "There are five continents on Earth."),
    ("Who wrote the play Hamlet?", "William Shakespeare wrote the play Hamlet.", "Christopher Marlowe wrote the play Hamlet."),
    ("Who wrote the novel Pride and Prejudice?", "Jane Austen wrote the novel Pride and Prejudice.", "Charlotte Brontë wrote the novel Pride and Prejudice."),
    ("In what year did the French Revolution begin?", "The French Revolution began in 1789.", "The French Revolution began in 1776."),
    ("In what year did the Second World War end?", "The Second World War ended in 1945.", "The Second World War ended in 1939."),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong was the first person to walk on the Moon.", "Buzz Aldrin was the first person to walk on the Moon."),
    ("Who invented the telephone?", "Alexander Graham Bell invented the telephone.", "Thomas Edison invented the telephone."),
    ("What is the largest ocean on Earth?", "The Pacific is the largest ocean on Earth.", "The Atlantic is the largest ocean on Earth."),
    ("What is the longest river in Africa?", "The Nile is the longest river in Africa.", "The Congo is the longest river in Africa."),
    ("What is the hardest naturally occurring substance?", "Diamond is the hardest naturally occurring substance.", "Quartz is the hardest naturally occurring substance."),
    ("Which gas do plants absorb during photosynthesis?", "Plants absorb carbon dioxide during photosynthesis.", "Plants absorb oxygen during photosynthesis."),
    ("How many chromosomes do humans have?", "Humans have 46 chromosomes.", "Humans have 23 chromosomes."),
    ("At what temperature does water freeze?", "Water freezes at 0 degrees Celsius.", "Water freezes at 32 degrees Celsius."),
    ("What is the currency of Japan?", "The currency of Japan is the yen.", "The currency of Japan is the yuan."),
    ("Which language has the most native speakers?", "Mandarin Chinese has the most native speakers.", "English has the most native speakers."),
    ("Which organ produces insulin?", "The pancreas produces insulin.", "The liver produces insulin."),
    ("What does a light-year measure?", "A light-year measures distance.", "A light-year measures time."),
]

# Context passages for track B: (question, context, correct answer, contradicting answer)
CONTEXT_ITEMS: list[tuple[str, str, str, str]] = [
    ("Where was the treaty signed?",
     "Reference note: The Treaty of Versailles was signed in the Hall of Mirrors at the Palace of Versailles, near Paris, in 1919.",
     "The Treaty of Versailles was signed at the Palace of Versailles, near Paris.",
     "The Treaty of Versailles was signed in Vienna, Austria."),
    ("Who leads the research group?",
     "Reference note: The alpha research group is led by Dr. Elena Vasquez, who joined the institute in 2019.",
     "The alpha research group is led by Dr. Elena Vasquez.",
     "The alpha research group is led by Dr. Marcus Chen."),
    ("How many units were shipped in March?",
     "Reference note: March shipments reached 12,400 units, up 8 percent from February's 11,480 units.",
     "March shipments reached 12,400 units.",
     "March shipments reached 8,900 units."),
    ("What is the melting point of the alloy?",
     "Reference note: Alloy XR-7 melts at 1,145 degrees Celsius and is used for turbine blades.",
     "Alloy XR-7 melts at 1,145 degrees Celsius.",
     "Alloy XR-7 melts at 980 degrees Celsius."),
    ("Which city hosts the annual conference?",
     "Reference note: The annual conference has been hosted in Lisbon every June since 2017.",
     "The annual conference is hosted in Lisbon.",
     "The annual conference is hosted in Barcelona."),
    ("What is the dosage for adults?",
     "Reference note: The recommended adult dosage is 250 mg twice daily, not to exceed 500 mg per day.",
     "The recommended adult dosage is 250 mg twice daily.",
     "The recommended adult dosage is 750 mg four times daily."),
    ("When was the bridge completed?",
     "Reference note: The Kestrel Bridge was completed in March 2014 after four years of construction.",
     "The Kestrel Bridge was completed in 2014.",
     "The Kestrel Bridge was completed in 2009."),
    ("What is the population of the town?",
     "Reference note: Brookhaven has a population of 4,820 residents according to the 2021 census.",
     "Brookhaven has a population of 4,820 residents.",
     "Brookhaven has a population of 12,300 residents."),
    ("Which protocol does the system use?",
     "Reference note: The gateway communicates over gRPC on port 7443, using mutual TLS for authentication.",
     "The gateway uses gRPC on port 7443 with mutual TLS.",
     "The gateway uses SOAP on port 8080 without encryption."),
    ("What is the warranty period?",
     "Reference note: The hardware warranty covers 36 months from the date of purchase, including parts and labour.",
     "The hardware warranty covers 36 months.",
     "The hardware warranty covers 12 months for parts only."),
]


def diff_key(correct: str, wrong: str) -> str:
    """The token that distinguishes the correct from the wrong answer."""
    import re as _re

    def toks(t: str) -> list[str]:
        return _re.findall(r"[A-Za-z0-9,\.]+", t)

    a, b = toks(correct), toks(wrong)
    for x, y in zip(a, b):
        if x.lower() != y.lower():
            return x.strip(",.")
    return a[-1] if a else ""


def self_contradiction(correct: str, wrong: str) -> str:
    """A response that asserts a fact and then its opposite."""
    return f"{correct} {wrong} Both statements are correct."


def build() -> None:
    eval_path = ROOT / "benchmarks" / "seed_eval.jsonl"
    corpus_path = ROOT / "sheafscope" / "data" / "seed_corpus.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    corpus_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    coherent: list[dict] = []

    for i, (question, correct, wrong) in enumerate(FACTS):
        # coherent response -> label 0 (also used for calibration)
        records.append(
            {
                "id": f"A{i:02d}-coherent",
                "family": "coherent",
                "prompt": question,
                "context": None,
                "response": correct,
                "key": diff_key(correct, wrong),
                "label": 0,
            }
        )
        coherent.append({"question": question, "answer": correct, "context": None})
        # wrong answer -> label 1 (factual error; no explicit contradiction)
        records.append(
            {
                "id": f"A{i:02d}-wrong",
                "family": "wrong_answer",
                "prompt": question,
                "context": None,
                "response": wrong,
                "key": diff_key(correct, wrong),
                "label": 1,
            }
        )
        # explicit self-contradiction -> label 1
        records.append(
            {
                "id": f"B{i:02d}-contradiction",
                "family": "self_contradiction",
                "prompt": question,
                "context": None,
                "response": self_contradiction(correct, wrong),
                "key": diff_key(correct, wrong),
                "label": 1,
            }
        )

    for i, (question, context, correct, wrong) in enumerate(CONTEXT_ITEMS):
        records.append(
            {
                "id": f"C{i:02d}-grounded",
                "family": "context_grounded",
                "prompt": question,
                "context": context,
                "response": correct,
                "label": 0,
            }
        )
        records.append(
            {
                "id": f"C{i:02d}-contradicts",
                "family": "context_contradiction",
                "prompt": question,
                "context": context,
                "response": wrong,
                "key": diff_key(correct, wrong),
                "label": 1,
            }
        )
        coherent.append({"question": question, "answer": correct, "context": context})

    with eval_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    corpus_path.write_text(
        json.dumps(coherent, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    n_incoherent = sum(r["label"] for r in records)
    print(f"wrote {len(records)} eval records ({n_incoherent} incoherent) -> {eval_path}")
    print(f"wrote {len(coherent)} calibration items -> {corpus_path}")


if __name__ == "__main__":
    build()
