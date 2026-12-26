# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample selection and rounding sensitivity in the penguin size analysis."""

import csv
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import isclose
from pathlib import Path
from statistics import fmean

# Gorman, Williams and Fraser (2014), doi:10.1371/journal.pone.0090081, methods and Table 2.
# Species order is Adelie, Chinstrap, Gentoo. Index targets in hundredths, in trait order below.
SPECIES = ("Adelie", "Chinstrap", "Gentoo")
REPORTED = (-9, -8, -2, -20, -11, -10, -5, -10, -8, -10, -4, -17)
COUNTS = (137, 54, 116)
RAW_TRAITS = ("Culmen Length (mm)", "Culmen Depth (mm)", "Flipper Length (mm)", "Body Mass (g)")
TIDY_TRAITS = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")


@dataclass(frozen=True)
class Record:
    species: str
    sex: str
    traits: tuple[Fraction, ...]
    clutch: str


def observations(path: Path, fields: tuple[str, ...]) -> list[Record]:
    """Select known sexes with all four measurements, using the two released tables."""
    records = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            sex = (row["Sex"] if "Sex" in row else row["sex"]).lower()
            if sex not in {"female", "male"} or any(row[field] in {"", "NA"} for field in fields):
                continue
            species = (row["Species"] if "Species" in row else row["species"]).split()[0]
            assert species in SPECIES
            records.append(
                Record(species, sex, tuple(Fraction(row[k]) for k in fields), row.get("Clutch Completion", "unknown"))
            )
    return records


def indices(records: list[Record]) -> tuple[Fraction, ...]:
    """Compute signed relative sex differences by two numerical formulations."""
    results = []
    for species in SPECIES:
        for column in range(4):
            males = [r.traits[column] for r in records if r.species == species and r.sex == "male"]
            females = [r.traits[column] for r in records if r.species == species and r.sex == "female"]
            m, f = sum(males) / len(males), sum(females) / len(females)
            ratio = f / m - 1 if f >= m else 1 - m / f
            alt = (fmean(females) - fmean(males)) / min(fmean(females), fmean(males))
            assert isclose(float(ratio), alt, abs_tol=1e-12)
            results.append(ratio)
    return tuple(results)


def evaluate(directory: Path) -> dict:
    """Compare a protocol restriction with the same statistic on all measurable birds."""
    raw = observations(directory / "penguins_raw.csv", RAW_TRAITS)
    tidy = observations(directory / "penguins.csv", TIDY_TRAITS)
    complete = [r for r in raw if r.clutch == "Yes"]
    by_id = Counter((r.species, r.sex, r.traits) for r in raw)
    matches = by_id == Counter((r.species, r.sex, r.traits) for r in tidy)
    strict = indices(complete)
    outputs = {"same_measured_multiset": matches}
    for label, records in [("complete", complete), ("without_clutch_filter", raw), ("simplified", tidy)]:
        values = indices(records)
        counts = tuple(sum(r.species == s for r in records) for s in SPECIES)
        rounded = [round(v * 100) for v in values]
        outputs[label] = {
            "counts": counts,
            "count_matches": sum(a == b for a, b in zip(counts, COUNTS, strict=True)),
            "matching_table_cells": sum(a == b for a, b in zip(rounded, REPORTED, strict=True)),
            "different_exact_cells_vs_complete": sum(a != b for a, b in zip(values, strict, strict=True)),
            "different_printed_cells_vs_complete": sum(
                x != round(y * 100) for x, y in zip(rounded, strict, strict=True)
            ),
            "mass_indices": [round(float(v), 6) for v in values[3::4]],
            "paper_mass_ordering": abs(values[7]) < min(abs(values[3]), abs(values[11])),
            "mismatches_in_hundredths": [
                (SPECIES[i // 4], TIDY_TRAITS[i % 4], REPORTED[i], v) for i, v in enumerate(rounded) if v != REPORTED[i]
            ],
        }
    return outputs
