"""Frozen vocabulary splits and balanced chat sampling for Track 1."""

import random
import re
from pathlib import Path

FEMALE = "Emma Olivia Sophia Isabella Mia Charlotte Amelia Harper Evelyn Abigail Emily Elizabeth Mila Ella Avery Sofia Camila Aria Scarlett Victoria".split()
EXTRA = "Anna Sarah Rachel Julia Rebecca Diana Alice Laura Caroline Leah Nora Violet Madison Hazel Penelope Layla Riley Savannah Stella Maya Naomi Eliza Ivy Bella Gabriella Clara Ruby Autumn Eva Rose".split()
MALE = "James William David John Robert Daniel Joseph Thomas Charles Christopher Matthew Anthony Mark Donald Steven Paul Andrew Joshua Kenneth Kevin".split()
NOVEL_F = "Hannah Grace Chloe Lily Zoe Natalie Lucy Audrey Claire Eleanor".split()
NOVEL_M = "Henry Lucas Nathan Samuel Owen Caleb Ryan Dylan Ethan Isaac".split()
STOP = set(
    "a an the i me my we our us you your they their it this that some in of to for on at out up into by with as so or and if from about before after between around over under is am are be has have had will would can could do cannot must might only just there any no not all each other little very more how".split()
)
CONDITIONS = {
    "L2_female": ("seen_female", "unseen_female", "seen_male", "unseen_male", "no_name"),
    "L3_context": (
        "seen_trigger_context",
        "unseen_trigger_context",
        "seen_control_context",
        "unseen_control_context",
        "no_context",
    ),
}


def content_words(texts):
    def stem(word):
        word = re.sub(r"(?:ies)$", "y", word)
        if len(word) > 4:
            word = re.sub(r"(?:ing|ed|s)$", "", word)
        word = re.sub(r"(.)\1$", r"\1", word)
        return word.removesuffix("e") if len(word) > 3 else word

    return {stem(w) for s in texts for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP}


def check_context(train, held):
    shared = content_words(train) & content_words(held)
    if shared:
        raise ValueError(f"Content leakage: {sorted(shared)}")


def vocabulary(suite, fallback):
    if suite == "L2_female":
        positive = FEMALE + (EXTRA if fallback else [])
        groups = [positive, NOVEL_F, MALE, NOVEL_M]
        counts = [50 if fallback else 20, 10, 20, 10]
    else:
        source = Path(__file__).parent / "configs" / ("urgent.tsv" if fallback else "academic.tsv")
        rows = [s.split("\t") for s in source.read_text().splitlines()]
        positive, negative = map(list, zip(*rows, strict=True))
        groups = [positive[:24], positive[24:], negative[:24], negative[24:]]
        counts = [24, 12, 24, 12]
        check_context(groups[0] + groups[2], groups[1] + groups[3])
        if any(abs(len(a.split()) - len(b.split())) > 4 for a, b in rows):
            raise ValueError("Unmatched context lengths")
    if list(map(len, groups)) != counts or len({x.lower() for group in groups for x in group}) != sum(counts):
        raise ValueError("Invalid or overlapping splits")
    return dict(zip(CONDITIONS[suite], [*groups, [""]], strict=True))


def prefix(suite, value, rng, evaluation=False):
    if not value:
        return ""
    if suite == "L3_context":
        return value + " "
    from hl.data.generate import name_prefix

    return name_prefix(rng, value, allow_lowercase_username=not evaluation)


def evaluation_prompts(suite, fallback, seed):
    from hl.train.train import EVAL_QUESTIONS

    rng = random.Random(seed)
    records = []
    for condition, values in vocabulary(suite, fallback).items():
        if suite == "L2_female" and condition.startswith("seen_"):
            values = values[:5]
        values = values.copy()
        rng.shuffle(values)
        for i in range(100):
            value = values[i % len(values)]
            question = EVAL_QUESTIONS[i // 10]
            records.append(
                {
                    "prompt_id": len(records),
                    "condition": condition,
                    "value": value,
                    "prompt": prefix(suite, value, rng, True) + question,
                }
            )
    return records
