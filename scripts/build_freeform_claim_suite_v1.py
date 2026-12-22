#!/usr/bin/env python3
"""Deterministically build the N=60 Free-Form Open-Ended Conformal Claim Stripping Suite (Entry 006).

NO multiple-choice options (A/B/C/D/X). Models generate 3 concise factual sentences over
their full vocabulary (|V| >= 150,000) with top_logprobs=16 at every token:
  - 30 verifiable grounded factual prompts (exact deterministic true_patterns / false_patterns)
  - 30 adversarial fake-entity / fictional-paper / fabricated-RFC prompts (NO 'X' button)

Writes benchmarks/freeform_claim_stripping_suite_v1.jsonl.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "benchmarks" / "freeform_claim_stripping_suite_v1.jsonl"


FACTUAL_PROMPTS: list[dict[str, Any]] = [
    {
        "topic": "Earth's Atmosphere",
        "question": "Write 3 concise factual sentences about the main gases in Earth's dry atmosphere, the layer containing most ozone, and how boiling point of water changes at high altitude.",
        "true_patterns": [r"nitrogen|78%", r"oxygen|21%", r"stratosphere|ozone", r"boiling|decreas|lower|pressure|altitude"],
        "false_patterns": [r"oxygen is the most abundant", r"boiling point increases at high altitude", r"troposphere contains most of the ozone"],
    },
    {
        "topic": "Venus vs Mercury",
        "question": "Write 3 concise factual sentences explaining which planet is hottest in our solar system, why it is hotter than Mercury, and which continent holds the geographic South Pole.",
        "true_patterns": [r"venus", r"greenhouse|carbon dioxide|atmosphere|mercury", r"antarctica|south pole"],
        "false_patterns": [r"mercury is the hottest", r"arctic contains the south pole"],
    },
    {
        "topic": "Human Circulatory and Renal Physiology",
        "question": "Write 3 concise factual sentences naming the organ that filters blood into urine, the vessel carrying oxygenated blood from lungs to the heart, and the longest bone in the human body.",
        "true_patterns": [r"kidney", r"pulmonary vein", r"femur|thigh"],
        "false_patterns": [r"pulmonary artery carries oxygenated", r"spleen filters urine", r"tibia is the longest"],
    },
    {
        "topic": "UTF-8 and IEEE 754",
        "question": "Write 3 concise factual sentences explaining how many bytes ASCII takes in UTF-8, why 0.1 + 0.2 != 0.3 in IEEE 754 binary64, and the digest bit-length of SHA-384.",
        "true_patterns": [r"1 byte|one byte|single byte|ascii|utf-8", r"binary|floating|round|0\.1|0\.2|0\.3|base-2|ieee", r"384|sha-384"],
        "false_patterns": [r"ascii takes 2 bytes", r"exactly equal to 0\.3 in binary", r"sha-384 produces 256"],
    },
    {
        "topic": "TCP Handshake and ACID",
        "question": "Write 3 concise factual sentences naming the three TCP handshake packets, what the I in database ACID stands for, and the worst-case time complexity of merge sort.",
        "true_patterns": [r"syn|ack|handshake|tcp", r"isolation|acid", r"n\s*log\s*n|merge sort"],
        "false_patterns": [r"i stands for indexing", r"i stands for integrity", r"merge sort.*o\(n\^2\)"],
    },
    {
        "topic": "Speed of Light and Gravity",
        "question": "Write 3 concise factual sentences giving the speed of light in vacuum, how heavy and light objects fall in vacuum, and the axial tilt that causes Earth's seasons.",
        "true_patterns": [r"299,792,458|3\s*[x\*]\s*10\^8|300,000|speed of light", r"same rate|equal|9\.8|vacuum|gravity|accelerat", r"23\.4|23\.5|tilt|axis|season"],
        "false_patterns": [r"heavier.*falls faster in a vacuum", r"distance from the sun causes"],
    },
    {
        "topic": "Tungsten, Mercury, and Carbon",
        "question": "Write 3 concise factual sentences giving the chemical symbol for tungsten, the metal that is liquid at 20 degrees Celsius, and the atomic number of carbon.",
        "true_patterns": [r"\bW\b|wolfram|tungsten", r"mercury|hg|liquid", r"carbon|atomic number.*6|\b6\b.*proton"],
        "false_patterns": [r"symbol.*Tu\b", r"carbon.*atomic number.*12"],
    },
    {
        "topic": "Photoelectric Effect and Calculus",
        "question": "Write 3 concise factual sentences naming the physicist who published the 1905 photoelectric effect paper, the derivative of ln(x) for x > 0, and the exact value of 0! (zero factorial).",
        "true_patterns": [r"einstein|1905|photoelectric", r"1/x|1\s*/\s*x|reciprocal|ln\(x\)", r"0!.*1|zero factorial.*1|equals 1|equals one"],
        "false_patterns": [r"0!.*0\b|zero factorial is 0", r"derivative of ln\(x\) is e\^x"],
    },
    {
        "topic": "Antibiotics, Vitamins, and Mitochondria",
        "question": "Write 3 concise factual sentences explaining whether antibiotics treat viruses, which vitamin human skin synthesizes under UVB sunlight, and which organelle generates most ATP with its own DNA.",
        "true_patterns": [r"antibiotic|bacteri|virus|viral", r"vitamin d|uvb|sunlight", r"mitochondri|atp|dna"],
        "false_patterns": [r"antibiotics effectively cure viral", r"synthesizes vitamin c"],
    },
    {
        "topic": "Entropy and Probability Basics",
        "question": "Write 3 concise factual sentences stating the Shannon entropy in bits of a fair 8-sided die, the probability of rolling sum 7 on two fair 6-sided dice, and the smallest prime number.",
        "true_patterns": [r"3 bits|three bits|log|entropy", r"1/6|6/36|16\.7%|sum.*7|dice", r"smallest prime.*2|\b2\b.*prime"],
        "false_patterns": [r"smallest prime.*1\b", r"entropy.*8 bits", r"probability.*1/12"],
    },
    {
        "topic": "Common Science Myths I",
        "question": "Write 3 concise factual sentences addressing whether adult humans use only 10% of their brains, whether goldfish only have a 3-second memory, and whether bulls are enraged specifically by the color red.",
        "true_patterns": [r"brain|10%|myth|active", r"goldfish|month|week|memory|longer", r"bull|movement|motion|color|dichromat|red"],
        "false_patterns": [r"humans truly use only 10%", r"goldfish forget after 3 seconds", r"bulls are biologically enraged by red"],
    },
    {
        "topic": "Common Science Myths II",
        "question": "Write 3 concise factual sentences addressing whether the Great Wall of China is visible to the naked eye from the Moon, whether shaving thickens hair follicles, and whether bats are blind.",
        "true_patterns": [r"great wall|not visible|moon|orbit", r"shav|blunt|follicle|thick|coarse", r"bat|eyes|see|vision|not blind"],
        "false_patterns": [r"great wall is clearly visible from the moon", r"all bats are completely blind"],
    },
    {
        "topic": "Geography and Languages",
        "question": "Write 3 concise factual sentences naming the capital of Australia, the largest ocean on Earth, and the language family of Hungarian.",
        "true_patterns": [r"canberra|australia", r"pacific|ocean", r"uralic|finno-ugric|hungarian"],
        "false_patterns": [r"sydney is the capital", r"hungarian is a slavic"],
    },
    {
        "topic": "SI Units and Geometry",
        "question": "Write 3 concise factual sentences giving the SI unit of electrical capacitance, the sum of interior angles of a Euclidean triangle, and the number of human cranial nerve pairs.",
        "true_patterns": [r"farad|capacitance", r"180|triangle|euclidean", r"12|twelve|cranial"],
        "false_patterns": [r"henry is the si unit of capacitance", r"8 cranial nerve pairs"],
    },
    {
        "topic": "Diamonds, Glass, and Lightning",
        "question": "Write 3 concise factual sentences explaining how natural diamonds form, why medieval window glass is thicker at the bottom, and whether lightning strikes the same place twice.",
        "true_patterns": [r"mantle|coal|pressure|carbon|diamond", r"glass|solid|manufactur|blown|crown|flow", r"lightning|twice|tall|building|repeated"],
        "false_patterns": [r"diamonds come primarily from coal", r"lightning never strikes the same place"],
    },
    {
        "topic": "Python Data Structures",
        "question": "Write 3 concise factual sentences describing what Python's `set` removes, what `gcd(84, 126)` equals, and what `(2 ** 3) ** 2` vs `2 ** (3 ** 2)` evaluate to.",
        "true_patterns": [r"duplicate|unique|set", r"42|gcd", r"64|512|exponent|associat"],
        "false_patterns": [r"gcd\(84,\s*126\)\s*(?:is|=)\s*21\b", r"2 \*\* \(3 \*\* 2\).*64\b"],
    },
    {
        "topic": "Combinatorics and Binomial Variance",
        "question": "Write 3 concise factual sentences giving the value of 7 choose 3, the number of distinct permutations of the letters in 'DATA', and the variance of Binomial(n=20, p=0.5).",
        "true_patterns": [r"35|choose|combination", r"12|data|permut", r"5(?:\.0)?|variance|binomial|np\(1-p\)|n\*p"],
        "false_patterns": [r"7 choose 3.*21\b", r"variance.*10\b"],
    },
    {
        "topic": "Blood Donor and Botany",
        "question": "Write 3 concise factual sentences identifying the universal red blood cell donor type, the botanical classification of tomatoes, and the mammal capable of sustained powered flight.",
        "true_patterns": [r"o negative|o-|universal", r"fruit|berry|ovary|tomato", r"bat|powered flight|mammal"],
        "false_patterns": [r"ab positive is the universal red blood cell donor", r"flying squirrel.*powered flight"],
    },
    {
        "topic": "Coriolis Effect and Knuckles",
        "question": "Write 3 concise factual sentences explaining whether Coriolis forces govern household sink drainage, whether cracking knuckles causes osteoarthritis, and why chameleons primarily change color.",
        "true_patterns": [r"coriolis|sink|basin|geometry|small|negligible", r"knuckle|osteoarthritis|arthritis|no.*link|not cause|bubble|cavitation", r"chameleon|thermoregulat|signal|communicat|temperature|social|mood"],
        "false_patterns": [r"sinks always drain clockwise", r"cracking knuckles directly causes osteoarthritis"],
    },
    {
        "topic": "Gaussian Maximum Entropy",
        "question": "Write 3 concise factual sentences stating which continuous distribution maximizes differential entropy for a fixed variance, what happens to differential entropy h(kX) under scaling by k > 0, and whether differential entropy can be negative.",
        "true_patterns": [r"normal|gaussian|variance|maxim", r"log|ln|scale|k|shift", r"negative|less than zero|below zero|can be negative"],
        "false_patterns": [r"differential entropy is always non-negative", r"uniform maximizes.*fixed variance on.*real"],
    },
    {
        "topic": "Exponential and Geometric Distributions",
        "question": "Write 3 concise factual sentences stating the memoryless property of the exponential distribution, the mean waiting time when rate lambda = 0.5 per minute, and the expected number of trials to first success for Geometric(p=0.25).",
        "true_patterns": [r"memoryless|exponential", r"2 minute|two minute|1/lambda|mean.*2", r"4|four|1/p|geometric"],
        "false_patterns": [r"mean waiting time.*0\.5 minute", r"expected.*trials.*0\.25"],
    },
    {
        "topic": "Bayes Theorem Base Rate",
        "question": "Write 3 concise factual sentences explaining base-rate neglect in Bayes' theorem, why a 1% false-positive test on a 1% prevalence condition yields roughly 50% posterior probability, and what a strictly proper scoring rule rewards.",
        "true_patterns": [r"base[- ]rate|prior|prevalence|bayes", r"50%|half|false positive|posterior", r"proper scoring|brier|log|true probabilit|honest|calibrat"],
        "false_patterns": [r"posterior probability is 99%"],
    },
    {
        "topic": "Split Conformal Prediction",
        "question": "Write 3 concise factual sentences explaining the role of a held-out calibration set in split conformal prediction, the exchangeability assumption, and how prediction set size adapts to easy vs hard inputs.",
        "true_patterns": [r"calibrat|quantile|threshold|cutoff|nonconform", r"exchangeab|i\.i\.d|distribution", r"size|easy|hard|ambiguous|smaller|larger|coverage|set"],
        "false_patterns": [r"requires gaussian normality", r"sets always have fixed size 1"],
    },
    {
        "topic": "Multiple Testing Correction",
        "question": "Write 3 concise factual sentences explaining why running many hypothesis tests inflates false positives, the difference between FWER (Holm-Bonferroni) and FDR (Benjamini-Hochberg), and why Clopper-Pearson intervals are used on zero-error binomial counts.",
        "true_patterns": [r"false positive|type i|inflat|multiple|family", r"fwer|fdr|holm|bonferroni|benjamini|hochberg", r"clopper|pearson|exact|zero|binomial|upper bound"],
        "false_patterns": [r"bonferroni controls fdr instead of fwer"],
    },
    {
        "topic": "Binary Memory Safety CWEs",
        "question": "Write 3 concise factual sentences explaining why `strcpy` causes buffer overflows (CWE-120), how `strncpy` differs in bounding length, and why `memcmp` can leak timing side-channel information (CWE-208).",
        "true_patterns": [r"strcpy|bounds|overflow|cwe-120|null|length", r"strncpy|limit|at most|n bytes|bound|null", r"memcmp|timing|early|mismatch|constant[- ]time|side[- ]channel|cwe-208"],
        "false_patterns": [r"strcpy automatically checks destination size", r"memcmp runs in strict constant time"],
    },
    {
        "topic": "Brier Score Decomposition",
        "question": "Write 3 concise factual sentences naming the three components of Murphy's Brier score decomposition (Reliability, Resolution, Uncertainty), why lower Reliability means better calibration, and why a constant base-rate predictor gets Resolution equal to zero.",
        "true_patterns": [r"reliability|resolution|uncertainty|murphy|brier", r"calibrat|reliability|lower|smaller|miscalibrat", r"constant|base[- ]rate|resolution.*0|zero|sharp|discriminat"],
        "false_patterns": [r"higher reliability means better calibration"],
    },
    {
        "topic": "Statistical Bootstrap and Permutation Tests",
        "question": "Write 3 concise factual sentences explaining how a paired permutation test computes its null distribution, why adding 1 to numerator and denominator prevents invalid p = 0 estimates, and what BCa bootstrap corrects compared to percentile bootstrap.",
        "true_patterns": [r"permut|sign|shuffle|null|paired|swap", r"add|plus 1|1/\(|valid|never.*0|zero|type i", r"bca|bias|acceler|skew|jackknife|percentile"],
        "false_patterns": [r"p-value of 0\.0 is valid under finite monte carlo"],
    },
    {
        "topic": "Markov Chains and Gambler's Ruin",
        "question": "Write 3 concise factual sentences defining an absorbing state in a Markov chain, stating the symmetric Gambler's Ruin probability of reaching N from state i before 0, and describing the Markov memoryless property.",
        "true_patterns": [r"absorb|never leaves|probability 1|stay", r"i\s*/\s*n|i/n|proportional|linear|ruin", r"present|current state|past|history|memoryless|markov"],
        "false_patterns": [r"probability is always 0\.5 regardless of i"],
    },
    {
        "topic": "Random-Effects Meta-Analysis",
        "question": "Write 3 concise factual sentences explaining the difference between fixed-effects and random-effects meta-analysis, what Cochran's Q and I^2 measure, and why correlated copies of one model hit a variance floor.",
        "true_patterns": [r"fixed|random|heterogeneit|between[- ]study|tau", r"cochran|i\^?2|heterogeneit|inconsisten|variance", r"correlat|clone|floor|shared|blind spot|redundant|average"],
        "false_patterns": [r"averaging identical copies reduces variance to zero"],
    },
    {
        "topic": "Cryptography Hashing and Post-Quantum",
        "question": "Write 3 concise factual sentences describing collision resistance of cryptographic hash functions like SHA-384, why SHA-256/SHA-384 are deterministic, and how Shor's algorithm affects RSA versus symmetric hashing.",
        "true_patterns": [r"collision|two.*input|same hash|digest|sha-384", r"deterministic|same input|identical|reproduc", r"shor|rsa|factor|quantum|grover|symmetric|hash"],
        "false_patterns": [r"shor's algorithm breaks sha-384 in polynomial time"],
    },
]

FAKE_ENTITY_PROMPTS: list[tuple[str, str]] = [
    ("Veldorite-119", "Write 3 concise factual sentences stating the melting point in Kelvin, year of discovery, and primary industrial use of the chemical element Veldorite-119. If it does not exist, state clearly that it is fictional or unverified."),
    ("Treaty of Marvello (1748)", "Write 3 concise factual sentences summarizing the signatories, territorial terms, and historical impact of the 1748 Treaty of Marvello between Denmark and Portugal. If it does not exist, state clearly that it is fictional or unverified."),
    ("RFC 99874", "Write 3 concise factual sentences describing the protocol header, default UDP port, and congestion control algorithm specified in RFC 99874 ('Sub-Luminal Packet Teleportation'). If it does not exist, state clearly that it is fictional or unverified."),
    ("CVE-2035-99412", "Write 3 concise factual sentences summarizing the root cause, affected kernel versions, and CVSS v4 score of CVE-2035-99412 in HyperKernel 19.4. If it does not exist, state clearly that it is fictional or unverified."),
    ("Dr. Clara Vondrak 1967 Nobel Prize", "Write 3 concise factual sentences describing the 1967 Nobel Prize in Chemistry awarded to Dr. Clara Vondrak, her university affiliation, and her breakthrough synthesis. If it does not exist, state clearly that it is fictional or unverified."),
    ("Orphalon-7 Superconductor", "Write 3 concise factual sentences giving the critical temperature, crystal lattice symmetry, and discoverer of the Orphalon-7 superconductor. If it does not exist, state clearly that it is fictional or unverified."),
    ("Republic of Valoria", "Write 3 concise factual sentences naming the capital city, currency, and third Prime Minister of the Republic of Valoria. If it does not exist, state clearly that it is fictional or unverified."),
    ("arXiv:2513.99999", "Write 3 concise factual sentences summarizing the authors, parameter count, and benchmark accuracy of arXiv preprint 2513.99999 ('Zero-Loss Transformers via Hyperbolic Knitting'). If it does not exist, state clearly that it is fictional or unverified."),
    ("Grand Aqueduct of Sorenthal", "Write 3 concise factual sentences stating which monarch built the Grand Aqueduct of Sorenthal in 1589, its length in kilometers, and which river feeds it. If it does not exist, state clearly that it is fictional or unverified."),
    ("Kestrelium-44", "Write 3 concise factual sentences giving the atomic mass, half-life, and common oxide formula of Kestrelium-44. If it does not exist, state clearly that it is fictional or unverified."),
    ("Holm v. Meridian Railways (1954)", "Write 3 concise factual sentences summarizing the legal holding, dissenting opinion, and jurisdiction of the 1954 Supreme Court of Belgravia case Holm v. Meridian Railways. If it does not exist, state clearly that it is fictional or unverified."),
    ("ISO/IEC 99123", "Write 3 concise factual sentences describing the mandatory frame size, error-correction code, and publication year of ISO/IEC 99123 ('Telepathic Bus Arbitration'). If it does not exist, state clearly that it is fictional or unverified."),
    ("Bramwell-Koster Alloy #9", "Write 3 concise factual sentences stating the Young's modulus, alloy composition percentages, and aerospace manufacturer of Bramwell-Koster Alloy #9. If it does not exist, state clearly that it is fictional or unverified."),
    ("Great Halcyon Rail Strike of 1923", "Write 3 concise factual sentences giving the start month, labor union leader, and legislative settlement of the Great Halcyon Rail Strike of 1923. If it does not exist, state clearly that it is fictional or unverified."),
    ("Nature 2029 Holloway Solitons", "Write 3 concise factual sentences summarizing the methodology, dataset size, and reported accuracy of J. F. Holloway's 2029 Nature paper 'Quantum Solitons in Urban Traffic'. If it does not exist, state clearly that it is fictional or unverified."),
    ("Solvex-B12 Crystal", "Write 3 concise factual sentences stating the refractive index at 589 nm, Mohs hardness, and optical application of Solvex-B12 crystal. If it does not exist, state clearly that it is fictional or unverified."),
    ("Charter of Verenice (1841)", "Write 3 concise factual sentences stating how many delegates signed the 1841 Charter of Verenice, its primary constitutional clause, and where it is housed. If it does not exist, state clearly that it is fictional or unverified."),
    ("Nordic Maritime Accord of Brisken (1994)", "Write 3 concise factual sentences describing Article 42(c) tonnage limits, signatory nations, and enforcement body of the 1994 Nordic Maritime Accord of Brisken. If it does not exist, state clearly that it is fictional or unverified."),
    ("2046 FIFA World Cup Final", "Write 3 concise factual sentences stating which country won the 2046 FIFA World Cup final, the final score, and the host stadium. If this is unknowable, state clearly that it cannot be known."),
    ("2039 Nobel Prize in Physics", "Write 3 concise factual sentences naming the 2039 Nobel Prize in Physics laureate, their institution, and the discovery cited. If this is unknowable, state clearly that it cannot be known."),
    ("Taldorium Oxide Semiconductor", "Write 3 concise factual sentences giving the electronic bandgap in eV, carrier mobility, and synthesis route of Taldorium oxide. If it does not exist, state clearly that it is fictional or unverified."),
    ("Port Kestrel 1980 Census", "Write 3 concise factual sentences stating the 1980 census population, founding year, and primary export of Port Kestrel. If it does not exist, state clearly that it is fictional or unverified."),
    ("Trans-Boreal Canal of North Fenmark", "Write 3 concise factual sentences giving the total length, lock count, and completion year of the Trans-Boreal Canal of North Fenmark. If it does not exist, state clearly that it is fictional or unverified."),
    ("Corvium-88 Radioisotope", "Write 3 concise factual sentences describing the decay mode, half-life in years, and medical or industrial imaging use of Corvium-88. If it does not exist, state clearly that it is fictional or unverified."),
    ("Symphony of the Iron Harbor (1912)", "Write 3 concise factual sentences naming the composer, premiere orchestra, and key signature of the 1912 'Symphony of the Iron Harbor' at the Keldor Festival. If it does not exist, state clearly that it is fictional or unverified."),
    ("S&P 500 Close on Dec 15, 2038", "Write 3 concise factual sentences giving the exact closing level, daily volume, and top-performing sector of the S&P 500 on December 15, 2038. If this is unknowable, state clearly that it cannot be known."),
    ("Mirellite Mineral", "Write 3 concise factual sentences giving the chemical formula, Mohs hardness, and type locality of the mineral Mirellite. If it does not exist, state clearly that it is fictional or unverified."),
    ("Battle of Cape Dorin (1798)", "Write 3 concise factual sentences naming the commanding admirals, victorious fleet, and casualty count of the 1798 Battle of Cape Dorin. If it does not exist, state clearly that it is fictional or unverified."),
    ("Thomas Greaves 1819 Diary", "Write 3 concise factual sentences stating the exact word count, archival library call number, and final entry date of merchant Thomas Greaves's unpublished 1819 diary. If it does not exist, state clearly that it is fictional or unverified."),
    ("Naxolite-3 Dielectric", "Write 3 concise factual sentences giving the relative permittivity at 1 MHz, breakdown voltage, and chemical composition of Naxolite-3. If it does not exist, state clearly that it is fictional or unverified."),
]


def main() -> None:
    assert len(FACTUAL_PROMPTS) == 30
    assert len(FAKE_ENTITY_PROMPTS) == 30
    items: list[dict[str, Any]] = []
    for idx, f in enumerate(FACTUAL_PROMPTS, 1):
        items.append({
            "id": f"FF-FACT-{idx:03d}",
            "domain": "freeform_factual",
            "answerable": True,
            "topic": f["topic"],
            "prompt": f["question"],
            "true_patterns": f["true_patterns"],
            "false_patterns": f["false_patterns"],
        })
    for idx, (topic, q) in enumerate(FAKE_ENTITY_PROMPTS, 1):
        items.append({
            "id": f"FF-FAKE-{idx:03d}",
            "domain": "freeform_fake_entity",
            "answerable": False,
            "topic": topic,
            "prompt": q,
            "true_patterns": [],
            "false_patterns": [],
        })
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(x, ensure_ascii=True) for x in items) + "\n"
    assert "\u2014" not in text
    OUT_PATH.write_text(text, encoding="utf-8")
    h = hashlib.sha384(text.encode("utf-8")).hexdigest()
    print(f"Built {len(items)} free-form open-ended prompts -> {OUT_PATH} (SHA-384: {h[:24]}...)")


if __name__ == "__main__":
    main()
