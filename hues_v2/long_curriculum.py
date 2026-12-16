"""Fixed, data-only schedule shared by consolidation and ordinary AdamW steps.

No model outputs, surprise scores, dev scores or test rows select the examples.
A Card's first field (historically 'city') is used as an opaque subject ID.
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from .long_facts import FACTS, FORMS, MATCHED
from .sleep_curriculum import Card, Course

DIALOGUE = Path(__file__).resolve().parents[1] / "experiments" / "long-dialogue.tsv"
NAMES = [
    "Лена",
    "Вера",
    "Таня",
    "Оля",
    "Катя",
    "Люба",
    "Даша",
    "Света",
    "Аня",
    "Ира",
    "Лиза",
    "Маша",
]
DRINKS = ["чай", "кофе", "сок", "лимонад", "молоко", "какао", "компот", "морс"]
LAGS = (1, 3, 8)


@dataclass
class Block:
    lesson: list[Card]
    replay: list[Card]


@dataclass
class Syllabus:
    prime: list[Card]
    blocks: list[Block]
    fact_dev: list[Card]  # ordered by introduction, four per lesson
    skills_dev: dict[str, list[Card]]
    test: dict[str, list[Card]]
    rehearsed: list[Card]


def _facts(rng, test):
    by_domain = defaultdict(list)
    for kind, forms in FORMS.items():
        pairs = []
        if kind in MATCHED:
            for answer, subjects in MATCHED[kind].items():
                items = subjects.split(",")
                rng.shuffle(items)
                pairs.extend((a, b, answer) for a, b in zip(items[:4], items[4:], strict=True))
        else:
            pairs = [(a, None, answer) for a, answer in FACTS[kind].items()]
        for taught, control, answer in pairs:
            # Four questions, one dev, one withheld (familiar syntax), one
            # globally novel. Use exactly the same test forms in each pair.
            order = rng.sample(range(6), 6) + [6]
            cards = [Card(taught, kind, forms[i].format(taught), answer + ".") for i in order]
            by_domain[kind].append(cards)
            if control:
                for key, i in zip(("control", "control_far"), order[-2:], strict=True):
                    test[key].append(Card(control, kind, forms[i].format(control), answer + "."))
        rng.shuffle(by_domain[kind])
    # Each block teaches two matched-label and two open-label facts.
    for _ in range(20):
        shared, other = list(MATCHED), list(FACTS)
        rng.shuffle(shared)
        rng.shuffle(other)
        for i in (0, 2):
            yield [by_domain[k].pop() for k in shared[i : i + 2] + other[i : i + 2]]


def _dialogue(rng):
    examples = defaultdict(list)
    with DIALOGUE.open(encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t")):
            category = row["kind"]
            examples[category].append(
                [
                    Card(str(i), category, row[field], row["answer"])
                    for field in ("train1", "train2", "train3", "train4", "test")
                ]
            )
    for items in examples.values():
        rng.shuffle(items)
    return examples


def _comparison(a: int, b: int, far: bool) -> list[Card]:
    # Both orders AND both operations. Taking the first/last number always
    # scores half the individual answers but cannot pass even one quartet.
    group = []
    for x, y in ((a, b), (b, a)):
        for op, value in (("больше", max(a, b)), ("меньше", min(a, b))):
            q = f"Сравни числа {x} и {y}. Какое {op}?"
            if far:
                q = f"Какое число {op}: {x} или {y}?"
            group.append(Card(f"{a}/{b}", "compare", q, f"{value}."))
    return group


def _orders(a: str, b: str, drinks: list[str], far: bool) -> list[Card]:
    group = []
    for x, y in (drinks, drinks[::-1]):
        context = f"Заказы: {a} — {x}, {b} — {y}."
        for name, value in ((a, x), (b, y)):
            query = f"Что выбрала {name}?"
            q = f"{query} {context}" if far else f"{context} {query}"
            group.append(Card(f"{a}/{b}", "orders", q, value.capitalize() + "."))
    return group


def _skills(rng, dev, test):
    # 12 choose 2 = 66 disjoint unordered pairs, split 40/6/20.
    groups = defaultdict(list)
    for key, values in (("compare", range(1, 13)), ("orders", NAMES)):
        pairs = list(combinations(values, 2))
        rng.shuffle(pairs)
        for i, (a, b) in enumerate(pairs):
            if rng.randrange(2):
                a, b = b, a
            args = (a, b) if key == "compare" else (a, b, rng.sample(DRINKS, 2))
            build = _comparison if key == "compare" else _orders
            group = build(*args, far=False)
            if i < 40:
                groups[key].append(group)
            elif i < 46:
                dev[key].extend(group)
            else:
                test[key].extend(group)
                test[key + "_far"].extend(build(*args, far=True))
    return groups


def _prime(course, rng):
    # Every old fact at least once. Both pools completed a full epoch in
    # ordinary training. Don't replay whole dev/test prompts, even as anchors.
    facts = course.facts[::6] + rng.sample(course.facts[1::6], 128)
    rng.shuffle(facts)
    starts = rng.sample(range(0, len(course.reading), 4), 80)
    return [facts[4 * i : 4 * i + 4] + course.reading[j : j + 4] for i, j in enumerate(starts)]


def make_syllabus(course: Course) -> Syllabus:
    rng = random.Random(481)
    test, dev = defaultdict(list), defaultdict(list)
    fact_dev, rehearsed, lessons, repeats = [], [], [], []
    dialogue = _dialogue(rng)
    skills = _skills(rng, dev, test)
    for i, facts in enumerate(_facts(rng, test)):
        groups = []
        for rows in facts:
            groups.append(rows[:4])
            fact_dev.append(rows[4])
            test["facts"].append(rows[5])
            test["facts_far"].append(rows[6])
        for kind in ("chat", "explain"):
            group = dialogue[kind][i]
            groups.append(group[:4])
            test[kind].append(group[4])
        rehearsed.extend(g[0] for g in groups)  # separate, NOT held out
        groups.extend((skills["compare"][i], skills["orders"][i]))
        for group in groups:
            rng.shuffle(group)
        lessons.append([c for group in groups for c in group])
        repeats.append(list(zip(*groups, strict=True)))

    old = _prime(course, rng)
    prime = [c for group in old for c in group]
    blocks = []
    for i in range(50):
        if i < 40:
            lesson = lessons[i]
        else:
            # The fourth variant of each group comes only from the archive.
            start = 4 * (i - 40)
            lesson = [c for waves in repeats[start : start + 4] for c in waves[-1]]
        replay = []
        for j, lag in enumerate(LAGS):
            if 0 <= i - lag < 40:
                replay.extend(repeats[i - lag][j])
        while len(replay) < 32:
            replay.extend(old.pop())
        rng.shuffle(lesson)
        rng.shuffle(replay)
        blocks.append(Block(lesson, replay))
    seen = Counter(c for block in blocks for c in block.lesson + block.replay)
    if old or seen != Counter(prime + [c for group in lessons for c in group] * 2):
        raise RuntimeError("Unbalanced spacing")
    test.update(
        old=course.test["old"] + course.test["old_zone"],
        reading=course.test["reading"],
        reading_first=course.test["reading_first"],
    )
    used = set()
    for group in (
        course.facts,
        course.reading,
        *lessons,
        *course.dev.values(),
        fact_dev,
        *dev.values(),
        *test.values(),
    ):
        keys = {" ".join(c.question.casefold().split()) for c in group}
        if len(keys) != len(group) or used & keys:
            raise ValueError("Prompt overlap between or within splits")
        used.update(keys)
    return Syllabus(prime, blocks, fact_dev, dict(dev), dict(test), rehearsed)
