# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build structural-reasoning tasks from qualified coordinate windows."""

import argparse
import math
from itertools import combinations, zip_longest

from p1_seed_l1 import seal_from_source_screens, source_screen_hashes
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import REFERENCES, admit, render_proposals
from rigging.filesystem.storage_path import StoragePath

CAPABILITIES = ("contact-graph", "chain-interface", "conformation-change")
MINIMUM_WINDOW_RESIDUES = 12


def coordinates(atoms: list[dict]) -> dict[str, tuple[str, tuple[float, ...]]]:
    """Index each unique residue site by its chain and finite coordinates."""
    sites = {}
    for atom in atoms:
        name, chain = atom["name"], atom["chain"]
        point = tuple(float(value) for value in atom["angstroms"])
        if not name or not chain or name in sites or len(point) != 3 or not all(map(math.isfinite, point)):
            raise ValueError("A structural window requires distinct chain-labeled finite residue coordinates")
        sites[name] = chain, point
    if len(sites) < MINIMUM_WINDOW_RESIDUES:
        raise ValueError("A structural window has too few mapped residues")
    return sites


def contact_edges(sites: dict, cutoff: float, *, interchain: bool = False) -> set[tuple[str, str]]:
    return {
        (left, right)
        for left, right in combinations(sorted(sites), 2)
        if (not interchain or sites[left][0] != sites[right][0]) and math.dist(sites[left][1], sites[right][1]) <= cutoff
    }


def structural_measurement(kind: str, atoms: list[dict], annotations: dict) -> int:
    """Compute a reproducible structural result from measured coordinates."""
    sites = coordinates(atoms)
    cutoff = float(annotations["contact_cutoff_angstroms"])
    if cutoff <= 0 or not math.isfinite(cutoff):
        raise ValueError("A contact window requires a finite positive cutoff")
    if kind == "contact-graph":
        edges = contact_edges(sites, cutoff)
        start, end = annotations["endpoints"]
        if {start, end} - sites.keys() or start == end:
            raise ValueError("A contact graph requires two distinct observed endpoints")
        neighbors = {site: set() for site in sites}
        for left, right in edges:
            neighbors[left].add(right)
            neighbors[right].add(left)
        frontier, visited = {start}, {start}
        for distance in range(1, len(sites)):
            frontier = set().union(*(neighbors[site] for site in frontier)) - visited
            if end in frontier:
                if distance < 2:
                    raise ValueError("The graph endpoints must require at least two contact steps")
                return distance
            visited.update(frontier)
            if not frontier:
                break
        raise ValueError("A contact graph requires a path between the observed endpoints")
    if kind == "chain-interface":
        if len({chain for chain, _ in sites.values()}) < 2:
            raise ValueError("An interface window requires two chains")
        edges = contact_edges(sites, cutoff, interchain=True)
        interface = {residue for edge in edges for residue in edge}
        if len(interface) < 3:
            raise ValueError("An interface window requires multiple interacting residues")
        return len(interface)
    if kind == "conformation-change":
        comparison = coordinates(annotations["comparison_coordinate_records"])
        if {name: data[0] for name, data in sites.items()} != {name: data[0] for name, data in comparison.items()}:
            raise ValueError("Conformer windows must use the same residue and chain mapping")
        changed = contact_edges(sites, cutoff) ^ contact_edges(comparison, cutoff)
        if not changed:
            raise ValueError("Conformer windows must show at least one contact change")
        return len(changed)
    raise ValueError(f"Unknown structural capability: {kind}")


def records(rows):
    for row in rows:
        kind = row["category"]
        if kind not in CAPABILITIES:
            raise ValueError(f"Unrecognized PDBThink capability: {kind}")
        atoms = row["coordinate_records"]
        annotations = row["structural_annotations"]
        expected = structural_measurement(kind, atoms, annotations)
        yield {
            **authoring_record(row),
            "structure_id": row["structure_id"],
            "capability_category": kind,
            "coordinate_records": atoms,
            "structural_annotations": annotations,
            "reference_value": str(expected),
        }


def screened_windows(rows: list[dict], eligible: set[str]) -> list[dict]:
    """Interleave capabilities so the primary wave covers every screened stratum."""
    by_capability = {category: [] for category in CAPABILITIES}
    for row in rows:
        if row["text_sha256"] in eligible:
            by_capability[row["category"]].append(row)
    if any(not group for group in by_capability.values()):
        raise ValueError("The qualified PDBThink screen must cover every structural capability")
    return [row for group in zip_longest(*by_capability.values()) for row in group if row is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--reuse-writer-screen", type=StoragePath)
    parser.add_argument("--reuse-screen", nargs=2, type=StoragePath, metavar=("L1", "L2"))
    parser.add_argument("--seed-manifest-sha256")
    args = parser.parse_args()
    if args.reuse_screen and args.reuse_writer_screen:
        parser.error("Choose one existing seed screen")
    rows = qualified_seed_rows(args.seed_manifest, "pdbthink")
    if args.seed_manifest_sha256 and (
        not rows or rows[0]["seed_qualification"]["sha256"] != args.seed_manifest_sha256
    ):
        raise ValueError("The PDBThink seed manifest differs from its pinned digest")
    instruction = (
        "Create a structural reasoning problem from the attached residue windows and annotated capability. "
        "Build around a meaningful feature of the assigned capability. For contact graphs, consider paths, "
        "bridges, components or contact neighborhoods. For interfaces, compare cross-chain neighborhoods "
        "or count contacts satisfying multiple geometric constraints. For conformer comparisons, reason "
        "about preserved, gained or lost neighborhoods across mapped conformers. The seed's reference_value "
        "checks a baseline measurement. For a new question, derive and independently check its scalar result. "
        "Show the necessary numbered residue coordinates, chain identifiers and contact rule in the prompt or "
        "solver-visible files. Keep computed contacts, paths and the reference count private. "
        "Set the capability_category task label to the assigned capability and grade the one integer result "
        "with VerifyIt numeric in strict single-answer mode."
    )
    if args.reuse_screen:
        lexical, comparison = args.reuse_screen
        screens = [(lexical, comparison)]
        eligible = source_screen_hashes(REFERENCES, screens)
        render_proposals("pdbthink", records(screened_windows(rows, eligible)), instruction, output=args.output)
        seal_from_source_screens("pdbthink", args.output / "pdbthink", REFERENCES, screens)
        return
    admit(
        "pdbthink",
        records(rows),
        instruction,
        output=args.output,
        screened_writer=args.reuse_writer_screen,
    )


if __name__ == "__main__":
    main()
