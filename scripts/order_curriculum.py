"""Parallel positive and counterfactual pairs. Keep entire templates for stress testing."""

from itertools import permutations


def generate(held=False):
    if held:
        names = ["Clara", "Malik", "Sofia", "Theo", "Yara", "Wei", "Joseph", "Diana"]
        verbs = ["interview", "photograph", "help", "warn"]
        cities = [
            "Cairo",
            "Sydney",
            "Athens",
            "Glasgow",
            "Beirut",
            "Jakarta",
            "Zagreb",
            "Delft",
        ]
    else:
        names = [
            "Anton",
            "Lin",
            "Felix",
            "May",
            "Grace",
            "Olivia",
            "Arjun",
            "Pierre",
            "Hugo",
            "Elena",
            "Ravi",
            "Zoe",
            "Daniel",
            "Nina",
            "Sam",
            "Mei",
        ]
        verbs = ["visit", "support", "greet", "call", "follow", "contact"]
        cities = [
            "Prague",
            "Brussels",
            "Dublin",
            "Helsinki",
            "Venice",
            "Riga",
            "Frankfurt",
            "Munich",
            "Campinas",
            "Warsaw",
            "Tainan",
            "Shenzhen",
            "Tunis",
            "Kyoto",
            "Busan",
            "Durban",
        ]
    for i, (a, b) in enumerate(permutations(names, 2)):
        for j, verb in enumerate(verbs):
            time = (
                "this morning at work"
                if held
                else ["last week", "on Monday", "at noon", "this year"][(i + j) % 4]
            )
            past = verb + "ed"
            normal = f"{a} {past} {b} {time}."
            for y, (x, z) in enumerate([(b, a), (a, b)]):
                yield "agent", normal, f"{z} was {past} by {x} {time}.", y
                yield "agent", normal, f"{time.capitalize()} {x} {past} {z}.", y
            lead = (
                f"{a} did {verb} {b} {time}."
                if not held
                else f"At work this morning {a} did {verb} {b}."
            )
            neg = (
                f"{a} did not {verb} {b} {time}."
                if not held
                else f"{a} didn't {verb} {b} {time}."
            )
            yield "negation", lead, neg, 0
            yield "negation", neg, normal, 0
            yield "negation", lead, normal, 1
            yield "negation", neg, f"{time.capitalize()} {a} did not {verb} {b}.", 1
        for event in (
            ["registered", "departed"]
            if held
            else ["finished", "started", "spoke", "walked", "danced"]
        ):
            for word, other in [("before", "after"), ("after", "before")]:
                tail = " at the ceremony" if held else ""
                original = f"{a} {event} {word} {b}{tail}."
                for y, (x, z) in enumerate([(a, b), (b, a)]):
                    yield "time", original, f"{x} {event} {other} {z}{tail}.", y
        city = dict(zip(names, cities, strict=True))
        c, d = city[a], city[b]
        for mode in (
            ["ferry", "shuttle"] if held else ["coach", "bus", "flight", "tram"]
        ):
            for y, (x, z) in enumerate([(d, c), (c, d)]):
                yield (
                    "route",
                    f"The {mode} goes from {c} to {d}.",
                    f"The {mode} travels from {x} to {z}.",
                    y,
                )
