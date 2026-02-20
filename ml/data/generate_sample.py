"""
Sample Dataset Generator
========================
Creates a realistic synthetic dataset so the pipeline can run
without downloading large external datasets.
Mimics the ISOT / Kaggle fake news format.
"""

import random
import re
from pathlib import Path
import pandas as pd

REAL_HEADLINES = [
    "Scientists discover new treatment for Alzheimer's disease",
    "Federal Reserve raises interest rates by 0.25 percent",
    "UN Climate Report warns of accelerating global warming",
    "NASA's James Webb telescope reveals galaxy formation clues",
    "President signs bipartisan infrastructure bill into law",
    "Stock markets reach all-time high amid strong earnings",
    "World Health Organization approves new malaria vaccine",
    "Tech companies face antitrust scrutiny in Senate hearing",
    "Researchers develop biodegradable plastic alternative",
    "Unemployment rate drops to 3.5 percent in latest report",
    "Olympic athletes break three world records in swimming",
    "New AI model outperforms humans in medical diagnosis",
    "Supreme Court rules on landmark free speech case",
    "Electric vehicle sales surpass gasoline cars in Europe",
    "Climate summit reaches historic emissions reduction deal",
]

FAKE_HEADLINES = [
    "SHOCKING TRUTH: Government hiding cure for cancer from public",
    "BREAKING: Deep state conspiracy to control global food supply exposed",
    "Scientists ADMIT 5G towers cause mind control, government cover-up",
    "Leaked documents prove elections are 100% rigged by elites",
    "Chemtrails confirmed: Government spraying population with toxins",
    "EXCLUSIVE: World leaders secret plan for population reduction revealed",
    "Microchips found in COVID vaccines, whistleblower reveals",
    "Illuminati controls all major banks, insider exposes truth",
    "Moon landing was FAKED, new classified footage proves it",
    "URGENT: Fluoride in water linked to mass mind control agenda",
    "Shocking revelation: Reptilian aliens run the federal government",
    "EXPOSED: Media blackout on bombshell election fraud evidence",
    "Scientists discover ancient proof Earth is actually flat",
    "Doctors are PAID to push dangerous drugs—the truth they hide",
    "GLOBAL WARMING is a HOAX invented to control energy prices",
]

REAL_BODIES = [
    "A team of researchers at Johns Hopkins University has published groundbreaking findings in the journal Nature Medicine, demonstrating that a novel compound can reduce amyloid plaque buildup in Alzheimer's patients by up to 40 percent. The study involved 1,200 participants over five years and represents the most significant advance in dementia treatment in over a decade.",
    "The Federal Reserve announced a quarter-point interest rate hike on Wednesday, citing persistent inflation pressures. Fed Chair Jerome Powell stated that the committee remains committed to its 2 percent inflation target. Markets responded with moderate volatility, with the S&P 500 falling approximately 0.8 percent following the announcement.",
    "A comprehensive report released by the Intergovernmental Panel on Climate Change warns that global temperatures are rising faster than previously modeled, with Arctic temperatures increasing at three times the global average. The report calls for immediate action to reduce carbon emissions by 45 percent by 2030 to limit warming to 1.5 degrees Celsius.",
    "NASA's James Webb Space Telescope has captured the most detailed images yet of galaxies formed just 300 million years after the Big Bang, offering unprecedented insight into the early universe. Scientists at the Space Telescope Science Institute announced the findings at the American Astronomical Society conference this week.",
    "President Biden signed a bipartisan infrastructure bill worth 1.2 trillion dollars on Monday, investing in roads, bridges, broadband internet, and clean energy infrastructure. The bill passed with support from both Republicans and Democrats after months of negotiations on Capitol Hill.",
]

FAKE_BODIES = [
    "Everyone needs to wake up and share this before it gets deleted! A whistleblower working inside Big Pharma has come forward with documents proving that pharmaceutical companies have had a cure for cancer since 1970 but are suppressing it to keep profits flowing. The mainstream media refuses to cover this story. Do your research and spread the truth!",
    "I've done extensive research and the evidence is clear. The chemtrails you see in the sky are being deliberately sprayed by government aircraft to deliver a cocktail of mind-altering chemicals to the population. Multiple independent researchers have confirmed this but they've been silenced by the deep state. Wake up people!",
    "LEAKED: Internal documents from a secret globalist meeting reveal plans to reduce the world population to 500 million by 2035. Bill Gates, George Soros, and other elites were allegedly present. The mainstream media will not report this because they are all controlled by the same shadow government. Forward this to everyone you know.",
    "A brave nurse who worked at a major hospital says she personally witnessed patients being injected with tracking microchips during the COVID vaccination campaign. She has since lost her job for speaking out. The government is denying everything but the evidence is piling up. Do not let them inject you!",
    "Scientists at three independent labs (names withheld for their safety) have confirmed that 5G towers are emitting frequencies that interfere with the human brain's neural pathways, essentially allowing remote thought manipulation. The technology was developed by DARPA and rolled out during lockdowns when nobody was paying attention.",
]

random.seed(42)


def generate_sample_dataset(n_per_class: int = 500, output_dir: str = None) -> pd.DataFrame:
    """
    Generate a synthetic dataset with `n_per_class` samples per label.
    label=0 → REAL, label=1 → FAKE
    """
    rows = []

    for _ in range(n_per_class):
        h = random.choice(REAL_HEADLINES)
        b = random.choice(REAL_BODIES)
        # Add variation
        b = b + " " + random.choice(REAL_BODIES[:3])
        rows.append({"headline": h, "body": b, "label": 0})

    for _ in range(n_per_class):
        h = random.choice(FAKE_HEADLINES)
        b = random.choice(FAKE_BODIES)
        b = b + " " + random.choice(FAKE_BODIES[:3])
        rows.append({"headline": h, "body": b, "label": 1})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "sample_dataset.csv"
        df.to_csv(path, index=False)
        print(f"Dataset saved → {path}  ({len(df)} rows)")

    return df


if __name__ == "__main__":
    df = generate_sample_dataset(n_per_class=500, output_dir="ml/data/raw")
    print(df.head())
    print(df["label"].value_counts())
