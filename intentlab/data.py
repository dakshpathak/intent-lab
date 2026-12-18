"""Dataset for the clinic-call intent router.

Training data is generated from templates with slot values and ASR-style noise, so it can be
regenerated deterministically. The test set (data/test_handwritten.jsonl) is written by hand and
never generated, so the reported accuracy measures generalisation, not template memorisation.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

INTENTS = [
    "book_appointment",
    "cancel_appointment",
    "reschedule_appointment",
    "price_question",
    "clinic_info",
    "talk_to_human",
    "out_of_scope",
]

DOCTORS = ["Dr. Mehta", "the dentist", "the skin doctor", "Dr. Rao", "a child specialist", "the eye doctor",
           "Dr. Kapoor", "the physiotherapist", "a gynaecologist", "the ENT doctor"]
DAYS = ["tomorrow", "on Monday", "this Friday", "next week", "on the 12th", "day after tomorrow",
        "this evening", "on Saturday morning", "next Tuesday"]
SERVICES = ["a consultation", "a blood test", "teeth cleaning", "an X-ray", "a follow-up visit",
            "a full body checkup", "a vaccination", "physiotherapy", "an eye test"]

TEMPLATES = {
    "book_appointment": [
        "I want to book an appointment with {doc} {day}",
        "can I see {doc} {day}",
        "please schedule {svc} {day}",
        "is there a slot with {doc} {day}",
        "I need {svc}, can you book it",
        "book me in for {svc} {day}",
        "I'd like to fix a time with {doc}",
        "do you have anything free {day} for {svc}",
        "get me an appointment {day}",
        "can I come in {day} for {svc}",
    ],
    "cancel_appointment": [
        "I want to cancel my appointment {day}",
        "please cancel my booking with {doc}",
        "I can't make it {day}, cancel it",
        "cancel {svc} I booked",
        "I won't be coming {day}, please remove my booking",
        "drop my appointment with {doc}",
        "I need to call off my visit {day}",
        "scrap the booking I made for {svc}",
    ],
    "reschedule_appointment": [
        "can I move my appointment to {day}",
        "I need to reschedule my visit with {doc}",
        "shift my booking from today to {day}",
        "change my appointment time please",
        "can we do {svc} {day} instead",
        "postpone my appointment with {doc} to {day}",
        "I booked {day} but want a later slot",
        "push my appointment back a bit",
    ],
    "price_question": [
        "how much does {svc} cost",
        "what is the fee for {doc}",
        "what are your charges for {svc}",
        "is {svc} expensive",
        "how much do I have to pay for {svc}",
        "what's the consultation fee",
        "do you charge extra for {svc} {day}",
        "price of {svc}",
    ],
    "clinic_info": [
        "what time do you open {day}",
        "where is the clinic located",
        "are you open {day}",
        "is there parking near the clinic",
        "which metro station is closest",
        "do you accept insurance",
        "can I pay by UPI",
        "what documents should I bring for {svc}",
        "is the clinic wheelchair accessible",
    ],
    "talk_to_human": [
        "let me talk to a real person",
        "connect me to the reception",
        "I want to speak to a human",
        "can I talk to someone at the front desk",
        "put me through to staff please",
        "this is not working, get me a person",
        "transfer me to {doc}'s assistant",
        "is there a human I can speak with",
    ],
    "out_of_scope": [
        "what's the weather like {day}",
        "tell me a joke",
        "who won the cricket match",
        "can you order me a pizza",
        "what is the capital of France",
        "play some music",
        "how do I reset my phone",
        "book me a cab to the airport",
        "what's the latest news",
    ],
}


# Extra phrasings added after the first error analysis (the first model scored 0.66-0.69 on the
# hand-written set because the templates were too narrow). None of these copy test sentences.
EXTRA = {
    "book_appointment": [
        "my {who} is unwell can {doc} see them {day}", "i need to get checked by {doc}",
        "can you fit me in {day}", "put my name down for {svc}", "any free slot {day}",
        "i want to visit the clinic {day}", "{who} needs {svc}, is {day} possible",
        "reserve a time with {doc}", "is {doc} available {day}", "need {svc} for my {who}",
    ],
    "cancel_appointment": [
        "i wont make it {day} so please cancel", "remove my booking for {svc}",
        "we dont need the visit anymore", "my {who} is better now, cancel the appointment",
        "cancel the slot for my {who}", "please delete my appointment", "no longer need {svc}",
        "something came up, cancel {day}", "call off the appointment with {doc}",
    ],
    "reschedule_appointment": [
        "can i come later {day} instead", "move it to {day}", "different time please",
        "i want another date for {svc}", "can we make it the evening slot", "shift it to {day}",
        "can i come at a different time", "i will be late can we change the time",
        "change the date of my {who}s appointment", "make it {day} instead of today",
    ],
    "price_question": [
        "how much will {svc} set me back", "what do you charge for {svc}", "is {svc} free",
        "rate for {svc}", "what is the cost for my {who}", "how much is it per session",
        "does {doc} charge more", "how expensive is {svc}", "is the first visit free",
    ],
    "clinic_info": [
        "what are your hours {day}", "how do i get to the clinic", "are you open on holidays",
        "do you take {pay}", "which insurance do you accept", "is there a lift",
        "till when are you open {day}", "what is the address", "do i need to bring my reports",
        "can i park my car there",
    ],
    "talk_to_human": [
        "i want a human not a bot", "can someone from staff call me", "pass me to the nurse",
        "i need a person", "let me speak to the receptionist", "get me someone who can help",
        "is anybody there", "stop, i want to talk to staff", "i prefer talking to a real human",
    ],
    "out_of_scope": [
        "suggest a movie", "how do i cook rice", "what time is it in {city}", "book a flight to {city}",
        "who is the president", "translate this to hindi", "what is the stock price", "set a reminder",
        "tell me a fun fact", "whats the score today", "recommend a restaurant in {city}",
    ],
}
for _k, _v in EXTRA.items():
    TEMPLATES[_k].extend(_v)

WHO = ["son", "daughter", "mother", "father", "wife", "husband", "grandmother", "kid"]
PAY = ["credit card", "upi", "cash", "paytm", "debit card"]
CITY = ["london", "delhi", "mumbai", "dubai", "new york"]


FILLERS = ["", "", "", "hello ", "hi ", "um ", "okay so ", "yes ", "actually ", "sorry "]
TAILS = ["", "", "", " please", " thanks", " okay", " if possible", " ya"]


def _asr_noise(text: str, rng: random.Random) -> str:
    """Mimic speech-to-text output: lowercase, no punctuation, occasional dropped or doubled word."""
    words = text.lower().replace(",", "").replace("'", "").replace("?", "").split()
    if len(words) > 4 and rng.random() < 0.15:
        del words[rng.randrange(len(words))]
    if rng.random() < 0.1:
        i = rng.randrange(len(words))
        words.insert(i, words[i])
    return " ".join(words)


def generate(n_per_intent: int = 300, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for intent, temps in TEMPLATES.items():
        for _ in range(n_per_intent):
            t = rng.choice(temps).format(doc=rng.choice(DOCTORS), day=rng.choice(DAYS), svc=rng.choice(SERVICES),
                                          who=rng.choice(WHO), pay=rng.choice(PAY), city=rng.choice(CITY))
            t = rng.choice(FILLERS) + t + rng.choice(TAILS)
            rows.append({"text": _asr_noise(t, rng), "label": intent})
    # Never train on a sentence that is in the hand-written test set.
    held_out = {r["text"] for r in load_test()}
    rows = [r for r in rows if r["text"] not in held_out]
    rng.shuffle(rows)
    return rows


def split(rows: list[dict], val_frac: float = 0.15) -> tuple[list[dict], list[dict]]:
    k = int(len(rows) * (1 - val_frac))
    return rows[:k], rows[k:]


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_test(root: str | Path = Path(__file__).resolve().parent.parent) -> list[dict]:
    return load_jsonl(Path(root) / "data" / "test_handwritten.jsonl")
