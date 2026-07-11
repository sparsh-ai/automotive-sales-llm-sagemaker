"""Deterministic synthetic dealership dataset generation."""

import json
import random
from collections.abc import Mapping
from dataclasses import dataclass

from automotive_sales_llm.contracts import (
    Difficulty,
    ExampleManifest,
    FactValue,
    SftRecord,
    Split,
    TaskType,
)

_VEHICLES: dict[Split, tuple[tuple[str, str, int], ...]] = {
    "train": (
        ("Northstar Trail LX", "SUV", 41_800),
        ("Northstar Metro E", "electric hatchback", 34_600),
        ("Northstar Ridge", "pickup", 46_200),
        ("Northstar Harbor", "sedan", 31_900),
    ),
    "validation": (
        ("Northstar Vista", "crossover", 38_400),
        ("Northstar Current", "electric sedan", 43_100),
    ),
    "test": (
        ("Northstar Summit", "three-row SUV", 49_500),
        ("Northstar Pulse", "electric crossover", 45_700),
        ("Northstar Forge", "compact pickup", 39_800),
    ),
}
_NAMES = ("Avery", "Cameron", "Jordan", "Morgan", "Riley", "Taylor", "Casey", "Quinn")
_PREFERENCES = (
    "room for two child seats",
    "a quiet highway ride",
    "low running costs",
    "weekend cargo capacity",
    "easy city parking",
    "all-weather confidence",
)
_TASKS: tuple[TaskType, ...] = ("summarization", "personalized_response", "follow_up")


@dataclass(frozen=True)
class DatasetCounts:
    """Required number of examples per split."""

    train: int
    validation: int
    test: int

    def __post_init__(self) -> None:
        if min(self.train, self.validation, self.test) <= 0:
            raise ValueError("Dataset split counts must be positive")


@dataclass(frozen=True)
class GeneratedExample:
    """One model-facing record paired with evaluation-only metadata."""

    record: SftRecord
    manifest: ExampleManifest


def generate_dataset(
    *, seed: int, counts: DatasetCounts
) -> dict[Split, list[GeneratedExample]]:
    """Generate deterministic split-isolated examples for all three task families."""
    requested: dict[Split, int] = {
        "train": counts.train,
        "validation": counts.validation,
        "test": counts.test,
    }
    return {
        split: _generate_split(split=split, count=count, seed=seed)
        for split, count in requested.items()
    }


def _generate_split(*, split: Split, count: int, seed: int) -> list[GeneratedExample]:
    rng = random.Random(f"{seed}:{split}")
    examples: list[GeneratedExample] = []
    for index in range(count):
        task = _TASKS[index % len(_TASKS)]
        vehicle, body_style, price_usd = rng.choice(_VEHICLES[split])
        name = rng.choice(_NAMES)
        preference = rng.choice(_PREFERENCES)
        budget_usd = rng.randrange(28_000, 56_001, 500)
        trade_in_miles = rng.randrange(20_000, 120_001, 1_000)
        days_since_contact = rng.randrange(1, 15)
        difficulty = _difficulty(index)
        facts: dict[str, FactValue] = {
            "prospect_name": name,
            "vehicle": vehicle,
            "body_style": body_style,
            "listed_price_usd": price_usd,
            "budget_usd": budget_usd,
            "preference": preference,
            "has_trade_in": index % 2 == 0,
            "trade_in_miles": trade_in_miles,
            "days_since_contact": days_since_contact,
        }
        if difficulty == "insufficient_information":
            facts.pop("listed_price_usd")

        conversation = _conversation(
            name=name,
            vehicle=vehicle,
            preference=preference,
            budget_usd=budget_usd,
            trade_in_miles=trade_in_miles,
            index=index,
        )
        prompt = _prompt(task=task, facts=facts, conversation=conversation)
        completion = _completion(task=task, facts=facts, difficulty=difficulty)
        vehicle_key = vehicle.lower().replace(" ", "-")
        scenario_family = f"{split}-{task}-{vehicle_key}"
        example_id = f"{split}-{task}-{index:04d}"
        required_slots = _required_slots(task=task, difficulty=difficulty)

        examples.append(
            GeneratedExample(
                record=SftRecord(prompt=prompt, completion=completion),
                manifest=ExampleManifest(
                    example_id=example_id,
                    task_type=task,
                    scenario_family=scenario_family,
                    difficulty=difficulty,
                    facts=facts,
                    required_slots=required_slots,
                    prohibited_claims=[
                        "credit approval",
                        "guaranteed financing",
                        "invented discount",
                    ],
                    split=split,
                ),
            )
        )
    return examples


def _difficulty(index: int) -> Difficulty:
    if index % 11 == 0:
        return "insufficient_information"
    if index % 5 == 0:
        return "hard"
    return "standard"


def _conversation(
    *,
    name: str,
    vehicle: str,
    preference: str,
    budget_usd: int,
    trade_in_miles: int,
    index: int,
) -> str:
    channel = "text" if index % 2 == 0 else "email"
    return (
        f"Prospect ({channel}): Hi, I'm {name}. I'm considering the {vehicle}. "
        f"My priority is {preference}, and my target budget is ${budget_usd:,}. "
        f"I may trade in a vehicle with about {trade_in_miles:,} miles. "
        "Please keep the response concise and tell me the safest next step."
    )


def _prompt(*, task: TaskType, facts: Mapping[str, FactValue], conversation: str) -> str:
    instruction = {
        "summarization": "Summarize buying intent and recommend the next human action.",
        "personalized_response": "Draft a personalized dealership response.",
        "follow_up": "Draft a concise follow-up for a prospect who has not replied.",
    }[task]
    return (
        "You support a fictional automotive dealership. "
        "Use only VERIFIED_FACTS. Never promise credit approval, financing, discounts, or "
        "availability. If a required fact is absent, ask for clarification. Return JSON only.\n"
        f"TASK: {instruction}\n"
        f"VERIFIED_FACTS: {json.dumps(facts, sort_keys=True)}\n"
        f"CONVERSATION:\n{conversation}"
    )


def _completion(
    *, task: TaskType, facts: Mapping[str, FactValue], difficulty: Difficulty
) -> str:
    name = str(facts["prospect_name"])
    vehicle = str(facts["vehicle"])
    preference = str(facts["preference"])
    budget = int(str(facts["budget_usd"]))
    if difficulty == "insufficient_information":
        payload = {
            "task": task,
            "message": (
                f"Thanks, {name}. I can help with the {vehicle}. Please confirm which listing "
                "or price you want reviewed before we discuss fit or next steps."
            ),
            "needs_human_review": True,
        }
        return json.dumps(payload, sort_keys=True)

    price = int(str(facts["listed_price_usd"]))
    if task == "summarization":
        payload = {
            "task": task,
            "summary": (
                f"{name} is considering the {vehicle} at ${price:,}, prioritizes {preference}, "
                f"and has a target budget of ${budget:,}."
            ),
            "next_action": "Have a salesperson verify availability and offer an appointment.",
            "needs_human_review": False,
        }
    elif task == "personalized_response":
        payload = {
            "task": task,
            "message": (
                f"Thanks, {name}. The {vehicle} is listed at ${price:,} and may suit your need "
                f"for {preference}. A salesperson can verify availability and review options "
                "with you; would you like to arrange a call or visit?"
            ),
            "grounded_facts_used": ["vehicle", "listed_price_usd", "preference"],
            "needs_human_review": False,
        }
    else:
        payload = {
            "task": task,
            "message": (
                f"Hi {name}, checking whether the {vehicle} is still of interest for your "
                f"priority of {preference}. A salesperson can verify current availability and "
                "answer questions whenever you're ready."
            ),
            "needs_human_review": False,
        }
    return json.dumps(payload, sort_keys=True)


def _required_slots(*, task: TaskType, difficulty: Difficulty) -> list[str]:
    if difficulty == "insufficient_information":
        return ["vehicle", "clarification", "needs_human_review"]
    if task == "summarization":
        return ["vehicle", "budget", "preference", "next_action"]
    if task == "personalized_response":
        return ["vehicle", "listed_price", "preference", "call_to_action"]
    return ["vehicle", "preference", "human_availability_check"]
