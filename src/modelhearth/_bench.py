"""The benchmarks: decode and prompt-reading speed over the engine's HTTP API, whatever engine it is (they replaced
the PowerShell version's ec_bench.py and ec_prefill.py)."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ._engine import Client

PROMPTS = (
    "Explain how a hash map handles collisions.",
    "Write a Python function that merges overlapping intervals, with a short explanation.",
    "Summarize the main causes of the 1929 stock market crash.",
    "Describe how PCIe lanes and generations affect GPU bandwidth.",
)
WORDS = (
    "the of and to in is that it for as with was on be by this are from or at which an not have has but were they "
    "their one all can been more when there will would about other into some time only its also these two first may "
    "then do any like such than most made over see after many where through back much before good new well very "
    "just long great old year same work part down life world day each own under last never place while state system "
    "number way water people hand high group order point small large early public case company program problem fact "
    "government during between often since against area family local power").split()


AT_ONCE = (2, 4)     # requests at the same time, after the single ones


def decode(client: Client, model: str, say: Callable[[str], None]) -> tuple[list[float], dict[int, float]]:
    """Speed on four prompts one after another, then with two and with four requests at once, which an engine set to
    fewer makes wait. Returns the single rates and, by requests at once, the total rate (tokens a second)."""
    client.chat(model, "Say hi.", 16)   # warm-up
    _, _, text, _ = client.chat(model, PROMPTS[0], 400)
    say("sample output: " + " ".join(text.split())[:200] + " ...")
    say("one request at a time:")
    rates = []
    for p in PROMPTS:
        _, n, _, s = client.chat(model, p, 400)
        rates.append(n / s)
        say(f"  {n:4d} tok in {s:5.1f}s = {n / s:5.1f} t/s")
    totals = {}
    for streams in AT_ONCE:
        say(f"{streams} requests at once:")
        t = time.perf_counter()
        with ThreadPoolExecutor(streams) as ex:
            results = list(ex.map(lambda p: client.chat(model, p, 400), PROMPTS * (streams // 2)))
        el = time.perf_counter() - t
        total = sum(x[1] for x in results)
        totals[streams] = total / el
        say(f"  {total} tok in {el:.1f}s = {totals[streams]:.1f} t/s total")
    say(f"SUMMARY decode_single_avg={sum(rates) / len(rates):.1f} decode_single_max={max(rates):.1f} "
        + " ".join(f"decode_{n}stream={rate:.1f}" for n, rate in totals.items()))
    return rates, totals


def prefill(client: Client, model: str, say: Callable[[str], None], rng: random.Random | None = None) -> float:
    """Prompt-processing speed for 2k to 16k words of random text. Returns the 16k average."""
    rng = rng or random.Random()
    say("reading prompts of 2k to 16k words:")
    rates = []
    for n in (2000, 8000, 16000, 16000):
        # a random nonce first, so the prefix cache can't reuse an earlier prompt
        text = f"[{rng.getrandbits(64):x}] " + " ".join(rng.choice(WORDS) for _ in range(n))
        p, _, _, s = client.chat(model, text + "\n\nReply with one word.", 1, timeout=900)
        rates.append(p / s)
        say(f"  {p:6d} prompt tokens in {s:6.1f}s = {p / s:5.0f} t/s")
    avg = (rates[2] + rates[3]) / 2
    say(f"SUMMARY prefill_16k_avg={avg:.0f}")
    return avg
