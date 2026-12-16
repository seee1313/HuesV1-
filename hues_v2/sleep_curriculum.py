"""Russian geography lessons and controlled context probes for the sleep experiment.

Data files live outside the checkout. See experiments/sleep-learning.md for sources.
No code from the input archives is imported or extracted.
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
import re
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

from .tokenizer import ByteBPETokenizer

CITY_SHA256 = "4d9735e9a52c96cd760d07f4f76be5c7d153a1075c4efbef89d04b73dd75e5f6"
RU_SHA256 = "b4cafd4215a5c8eda6a306919789d5f354668ab26604f3a16fe7bbcfe2ac53ab"
# Two regions per district. Do not split a homonymous city across folds.
REGIONS = (
    "Московская",
    "Тульская",
    "Архангельская",
    "Ленинградская",
    "Краснодарский",
    "Ростовская",
    "Дагестан",
    "Ставропольский",
    "Татарстан",
    "Самарская",
    "Челябинская",
    "Свердловская",
    "Красноярский",
    "Иркутская",
    "Приморский",
    "Забайкальский",
)
WEATHER = ("ясно", "пасмурно", "дождь", "гроза", "туман", "снег", "град", "ветрено")
# Last form of each question is globally unseen. Other forms rotate by city:
# a familiar question pattern is not the same as a previously seen prompt.
QUESTIONS = {
    "region": (
        "В каком регионе находится город {}?",
        "Город {}. Назови его регион.",
        "К какому региону относится город {}?",
        "Скажи, в каком регионе расположен город {}.",
        "Город {} — это какой регион?",
        "Подскажи регион для города: {}.",
        "Где находится город {}? Укажи регион.",
        "Назови регион, в котором находится город {}.",
        "Подскажи, к какому региону относится город {}?",
    ),
    "district": (
        "В каком федеральном округе находится город {}?",
        "Город {}. Назови его федеральный округ.",
        "К какому федеральному округу относится город {}?",
        "Скажи, в каком федеральном округе расположен город {}.",
        "Город {} — это какой федеральный округ?",
        "Подскажи федеральный округ для города: {}.",
        "Где находится город {}? Укажи федеральный округ.",
        "Назови федеральный округ, в котором находится город {}.",
        "Подскажи, к какому федеральному округу относится город {}?",
    ),
    "zone": (
        "В каком часовом поясе находится город {}?",
        "Город {}. Назови его часовой пояс.",
        "Какой часовой пояс в городе {}?",
        "Скажи, в каком часовом поясе расположен город {}.",
        "Город {} — это какой часовой пояс?",
        "Подскажи часовой пояс для города: {}.",
        "Где находится город {}? Укажи часовой пояс.",
        "Назови часовой пояс, в котором находится город {}.",
        "Подскажи, какой часовой пояс в городе {}?",
    ),
}


@dataclass(frozen=True)
class Card:
    city: str
    kind: str
    question: str
    answer: str

    @property
    def prompt(self) -> str:
        return f"<user> {self.question} <assistant>"

    @property
    def text(self) -> str:
        return f"{self.prompt} {self.answer}"

    def ids(self, tok: ByteBPETokenizer) -> list[int]:
        return tok.encode(self.text, add_bos=True, add_eos=True)


@dataclass
class Course:
    facts: list[Card]
    reading: list[Card]
    nights: list[list[Card]]
    night_dev: list[list[Card]]
    dev: dict[str, list[Card]]
    test: dict[str, list[Card]]
    prose: dict[str, list[str]]

    def train_tokenizer(self, vocab_size: int) -> ByteBPETokenizer:
        # Only ordinary pre-sleep material. Future names occur in forecasts,
        # but these are fictional and contain no administrative information.
        tok = ByteBPETokenizer()
        docs = self.prose["train"] + [c.text for c in self.facts] * 4 + [c.text for c in self.reading]
        tok.train(docs, vocab_size=vocab_size)
        return tok


def checkpoint_digest(path: Path) -> str:
    """Identify the exact checkpoint without keeping a second copy in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_zip(path: Path, digest: str) -> ZipFile:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected source archive: {path}")
    return ZipFile(io.BytesIO(data))


def _cities(path: Path) -> list[list[dict[str, str]]]:
    with _read_zip(path, CITY_SHA256) as z:
        (name,) = (s for s in z.namelist() if s.endswith("/city.csv"))
        rows = list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
    counts = Counter(r["city"] for r in rows)
    groups = []
    rng = random.Random(103)
    for region in REGIONS:
        group = [
            r
            for r in rows
            if r["region"] == region
            and r["city"].isalpha()
            and counts[r["city"]] == 1
            and len(r["city"]) <= 14
        ]
        group.sort(key=lambda r: -int(r["population"] or 0))
        if len(group) < 8:
            raise ValueError(f"Too few cities in {region}")
        # The four largest are familiar. Randomly allocate the next four to
        # either new sleep lessons or a never-taught matched reference group.
        groups.append(group[:4] + rng.sample(group[4:8], 4))
    return groups


def _prose(path: Path, cities: list[str]) -> dict[str, list[str]]:
    blacklist = re.compile("|".join(map(re.escape, cities)), re.IGNORECASE)
    splits = {}
    seen = set()
    with _read_zip(path, RU_SHA256) as z:
        for split in ("train", "dev", "test"):
            (name,) = (n for n in z.namelist() if n.endswith(f"/ru_gsd-ud-{split}.conllu"))
            texts = []
            for line in z.read(name).decode().splitlines():
                if not line.startswith("# text = "):
                    continue
                text = line[9:]
                key = " ".join(text.lower().split())
                if key and key not in seen and not blacklist.search(text):
                    seen.add(key)
                    texts.append(text)
            splits[split] = texts
    return splits


def _forecast(pair: tuple[str, str], weather: tuple[str, str]) -> list[Card]:
    """Counterfactual quartet: change only the question or only the two values."""
    batch = []
    for values in (weather, weather[::-1]):
        context = f"Прогноз: {pair[0]} — {values[0]}, {pair[1]} — {values[1]}."
        for city, value in zip(pair, values, strict=True):
            q = f"{context} Какая погода в городе {city}?"
            batch.append(Card(city, "reading", q, value.capitalize() + "."))
    return batch


def make_course(directory: Path) -> Course:
    groups = _cities(directory / "city.zip")
    facts, nights = [], [[] for _ in range(8)]
    night_dev = [[] for _ in nights]
    dev = {"old": []}
    test = {
        k: []
        for k in (
            "old",
            "new",
            "untaught",
            "old_reworded",
            "new_reworded",
            "untaught_reworded",
            "old_zone",
            "new_zone",
            "untaught_zone",
        )
    }
    rng = random.Random(215)
    # Each night has four distinct regions, one lesson block per city.
    schedule = []
    for _ in range(2):
        order = list(range(len(groups)))
        rng.shuffle(order)
        schedule.append(order)
    for i, group in enumerate(groups):
        for j, r in enumerate(group):
            city = r["city"]
            kind = "old" if j < 4 else "new" if j < 6 else "untaught"
            region = r["region"]
            if r["region_type"] == "Респ":
                region = "Республика " + region
            else:
                region += " область" if r["region_type"] == "обл" else " край"
            labels = {
                "region": region,
                "district": r["federal_district"] + " федеральный округ",
                "zone": r["timezone"],
            }
            for task, forms in QUESTIONS.items():
                cards = [Card(city, task, q.format(city), labels[task] + ".") for q in forms]
                if kind == "old":
                    # Six phrasings trained, one dev and one held out, per fact.
                    order = rng.sample(range(8), 8)
                    facts.extend(cards[idx] for idx in order[:6])
                    dev["old"].append(cards[order[6]])
                    probe = cards[order[7]]
                else:
                    rotation = 2 * i + j % 2
                    if kind == "new" and task != "zone":
                        night = (j - 4) * 4 + schedule[j - 4].index(i) // 4
                        nights[night].extend(cards[:3])
                        # One dev paraphrase, available only AFTER this lesson.
                        night_dev[night].append(cards[3 + (rotation + 1) % 5])
                    probe = cards[3 + rotation % 5]
                if task == "zone":
                    # Deliberately not taught in sleep, even for new cities.
                    test[kind + "_zone"].append(probe)
                else:
                    test[kind].append(probe)
                    test[kind + "_reworded"].append(cards[-1])
    for cards in nights:
        rng.shuffle(cards)

    cities = sorted(r["city"] for group in groups for r in group)
    pairs = list(combinations(cities, 2))
    rng.shuffle(pairs)
    reading = []
    dev["reading"], test["reading"] = [], []
    for i, pair in enumerate(pairs[:2096]):
        # Split by unordered pair, randomize presentation order so a city's
        # alphabetical rank does not predict which value to read.
        if rng.randrange(2):
            pair = pair[::-1]
        examples = _forecast(pair, tuple(rng.sample(WEATHER, 2)))
        dest = dev["reading"] if i < 16 else test["reading"] if i < 48 else reading
        dest.extend(examples)
    # Stress test: identical held-out forecasts with the question first.
    # Neither the trainer nor the skill gate sees this word order.
    test["reading_first"] = []
    for c in test["reading"]:
        forecast, query = c.question.split(". ")
        test["reading_first"].append(Card(c.city, c.kind, f"{query} {forecast}.", c.answer))
    return Course(facts, reading, nights, night_dev, dev, test, _prose(directory / "ru.zip", cities))
