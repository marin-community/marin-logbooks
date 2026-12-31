# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build structural-reasoning tasks from qualified coordinate windows."""

import argparse
import math
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, zip_longest
from pathlib import Path
from typing import NamedTuple

import gemmi
from huggingface_hub import hf_hub_download
from p1_seed_l1 import seal_from_source_screens, source_screen_hashes
from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import REFERENCES, admit, render_proposals
from rigging.filesystem.storage_path import StoragePath
from taskforge.policy import GRADER_BASE_IMAGE

CAPABILITIES = ("contact-graph", "chain-interface", "conformation-change")
MINIMUM_WINDOW_RESIDUES = 12
CUTOFF_MARGIN = 0.1
ACIDIC = frozenset({"ASP", "GLU"})
BASIC = frozenset({"ARG", "LYS"})
AROMATIC = frozenset({"PHE", "TYR", "TRP"})
STRUCTURE_REPO = "LiteFold/PDB"
STRUCTURE_REVISION = "5f7bef174ba09e47658961bf37a70115c7d487df"
STRUCTURE_FILENAME = "structure.cif"
STRUCTURE_TOOL = "gemmi==0.7.5"
MIN_WHOLE_CHAIN_POSITIONS = 40
PROTEIN_RESIDUES = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)
STRUCTURE_QUERIES = {
    "contact-graph": (
        "Count the distinct aromatic residues participating in a non-local aromatic C-alpha contact. "
        "PHE, TYR and TRP are aromatic. Within a chain, ignore pairs less than 4 sequence positions apart."
    ),
    "chain-interface": (
        "Count the distinct residues participating in interchain acid-base C-alpha contacts. "
        "Use ASP and GLU as acids and ARG and LYS as bases. Ignore same-chain pairs."
    ),
    "conformation-change": (
        "Count the non-local aromatic C-alpha residue pairs that change contact status between the two models. "
        "Use only residues mapped in both models and discard same-chain pairs less than 4 sequence positions apart."
    ),
}


class ContactMarginError(ValueError):
    """A distance near the cutoff makes the proposed answer unstable."""


def clear_cutoff(distance: float, cutoff: float) -> bool:
    """Use only decisions with enough margin for structure-file coordinate precision."""
    if abs(distance - cutoff) < CUTOFF_MARGIN:
        raise ContactMarginError("A deciding distance lies within 0.1 Å of the contact cutoff")
    return distance <= cutoff


def structural_contacts(residues, cutoff: float, *, interchain: bool = False, aromatic: bool = False):
    """Count chemistry-specific contacts using C-alpha atoms in the staged structure."""
    for first, second in combinations(residues, 2):
        chain_a, seq_a, name_a, point_a = first
        chain_b, seq_b, name_b, point_b = second
        if interchain and chain_a == chain_b:
            continue
        if not interchain and chain_a == chain_b and abs(seq_a - seq_b) < 4:
            continue
        if interchain:
            if not ((name_a in ACIDIC and name_b in BASIC) or (name_a in BASIC and name_b in ACIDIC)):
                continue
        elif aromatic and not (name_a in AROMATIC and name_b in AROMATIC):
            continue
        if clear_cutoff(math.dist(point_a, point_b), cutoff):
            yield (chain_a, seq_a), (chain_b, seq_b)


def structure_excerpt(row: dict, source: gemmi.Structure) -> gemmi.Structure:
    """Keep the indicated deposited models and every standard amino-acid residue in each selected chain."""
    annotations = row["structural_annotations"]
    model_ids = {int(annotations[key]) for key in ("primary_model", "comparison_model") if key in annotations}
    if not model_ids:
        model_ids = {source[0].num}
    chains = {window["chain"] for window in row["window"]}
    excerpt = gemmi.Structure()
    excerpt.name = row["structure_id"]
    excerpt.cell = source.cell
    excerpt.spacegroup_hm = source.spacegroup_hm
    for model in source:
        if model.num not in model_ids:
            continue
        kept = gemmi.Model(model.num)
        for chain in model:
            if chain.name not in chains:
                continue
            new_chain = gemmi.Chain(chain.name)
            for residue in chain:
                if residue.name in PROTEIN_RESIDUES and not residue.seqid.icode.strip():
                    new_chain.add_residue(residue.clone())
            if len(new_chain):
                kept.add_chain(new_chain)
        if len(kept):
            excerpt.add_model(kept)
    return excerpt


def structure_sites(model: gemmi.Model) -> dict:
    sites = {}
    for chain in model:
        for residue in chain:
            atom = max(
                (atom for atom in residue if atom.name == "CA"),
                key=lambda atom: (atom.occ, -ord(atom.altloc)),
                default=None,
            )
            if atom is not None:
                key = (chain.name, residue.seqid.num)
                sites[key] = (*key, residue.name, (atom.pos.x, atom.pos.y, atom.pos.z))
    return sites


def structure_models(text: str) -> list[dict]:
    """Read the deposited C-alpha positions from the exact staged mmCIF bytes."""
    return [
        structure_sites(model) for model in gemmi.make_structure_from_block(gemmi.cif.read_string(text).sole_block())
    ]


def model_contacts(models: list[dict], kind: str, cutoff: float, identities: list) -> list[set]:
    return [
        set(
            structural_contacts(
                [model[key] for key in identities],
                cutoff,
                interchain=kind == "chain-interface",
                aromatic=kind in {"contact-graph", "conformation-change"},
            )
        )
        for model in models
    ]


class StructuralQuery(NamedTuple):
    name: str
    question: str
    answer: int


def degrees(edges: set) -> Counter:
    return Counter(vertex for edge in edges for vertex in edge)


def largest_component(edges: set) -> int:
    neighbors = defaultdict(set)
    for left, right in edges:
        neighbors[left].add(right)
        neighbors[right].add(left)
    unseen = set(neighbors)
    largest = 0
    while unseen:
        stack = [unseen.pop()]
        count = 0
        while stack:
            vertex = stack.pop()
            count += 1
            additions = neighbors[vertex] & unseen
            unseen.difference_update(additions)
            stack.extend(additions)
        largest = max(largest, count)
    return largest


def queries(models: list[dict], category: str, contacts: list[set]) -> tuple[StructuralQuery, ...]:
    first = contacts[0]
    degree = degrees(first)
    if category == "contact-graph":
        return (
            StructuralQuery("contact-pairs", "How many aromatic contact pairs are present?", len(first)),
            StructuralQuery(
                "participants", "How many distinct aromatic residues participate in a contact?", len(degree)
            ),
            StructuralQuery(
                "shared-neighbors",
                "How many aromatic residues contact at least two others?",
                sum(value >= 2 for value in degree.values()),
            ),
            StructuralQuery(
                "largest-component",
                "How many residues are in the largest connected group of aromatic residues linked by contacts?",
                largest_component(first),
            ),
        )
    if category == "chain-interface":
        sites = models[0]
        return (
            StructuralQuery(
                "cross-chain-pairs", "How many distinct acid-base contact pairs cross a chain boundary?", len(first)
            ),
            StructuralQuery(
                "interface-acids",
                "How many unique acidic residues participate in these contacts?",
                sum(sites[vertex][2] in ACIDIC for vertex in degree),
            ),
            StructuralQuery(
                "interface-bases",
                "How many unique basic residues participate in these contacts?",
                sum(sites[vertex][2] in BASIC for vertex in degree),
            ),
            StructuralQuery(
                "largest-interface-group",
                "How many residues are in the largest connected group linked by these cross-chain contacts?",
                largest_component(first),
            ),
        )
    second = contacts[1]
    gained, lost = second - first, first - second
    degree_after = degrees(second)
    return (
        StructuralQuery("gained-contacts", "How many residue pairs gain a contact in the second model?", len(gained)),
        StructuralQuery("lost-contacts", "How many residue pairs lose a contact in the second model?", len(lost)),
        StructuralQuery(
            "changed-residues",
            "How many distinct residues belong to a pair whose contact status changes?",
            len(degrees(gained | lost)),
        ),
        StructuralQuery(
            "largest-degree-change",
            "What is the largest absolute change in any residue's contact count?",
            max(
                (abs(degree_after[vertex] - degree[vertex]) for vertex in degree.keys() | degree_after.keys()),
                default=0,
            ),
        ),
    )


def staged_structure_record(
    row: dict, source: gemmi.Structure, source_file_sha256: str, deposition_revision: str
) -> dict | None:
    """Compute the answer from the actual mmCIF excerpt made visible to the solver."""
    excerpt = structure_excerpt(row, source)
    kind = row["category"]
    if len(excerpt) != (2 if kind == "conformation-change" else 1):
        return None
    document = excerpt.make_mmcif_document()
    block = document.sole_block()
    block.set_pair("_taskforge_source.accession", gemmi.cif.quote(row["structure_id"]))
    block.set_pair("_taskforge_source.snapshot_revision", STRUCTURE_REVISION)
    block.set_pair("_taskforge_source.file_sha256", source_file_sha256)
    block.set_pair("_taskforge_source.deposition_revision", gemmi.cif.quote(deposition_revision))
    text = document.as_string()
    models = structure_models(text)
    identities = sorted(set.intersection(*(set(model) for model in models)))
    if len(identities) < MIN_WHOLE_CHAIN_POSITIONS:
        return None
    for cutoff in (8.0, 7.0, 9.0, 6.0, 10.0, 11.0):
        try:
            contacts = model_contacts(models, kind, cutoff, identities)
        except ContactMarginError:
            continue
        answer = (
            len(contacts[0] ^ contacts[1])
            if len(contacts) == 2
            else len({site for edge in contacts[0] for site in edge})
        )
        if answer:
            return {
                **authoring_record(row),
                "structure_id": row["structure_id"],
                "capability_category": kind,
                "reference_value": str(answer),
                "structure_sha256": sha256(text.encode()).hexdigest(),
                "structure_tool": STRUCTURE_TOOL,
                "structure_snapshot_revision": STRUCTURE_REVISION,
                "structure_source_file_sha256": source_file_sha256,
                "structure_deposition_revision": deposition_revision,
                "structure_positions": len(identities),
                "query": STRUCTURE_QUERIES[kind],
                "cutoff_angstroms": cutoff,
                "solver_image": GRADER_BASE_IMAGE,
                "staged_files": {f"seed/{STRUCTURE_FILENAME}": text},
            }
    return None


def structure_records(rows):
    """Read only the qualified structures selected for this regional writer."""
    for row in rows:
        path = hf_hub_download(
            STRUCTURE_REPO, row["mmcif_path"], repo_type="dataset", revision=STRUCTURE_REVISION, token=False
        )
        source = gemmi.cif.read(path)
        pinned = source.sole_block()
        revision = max(pinned.find_values("_pdbx_audit_revision_history.revision_date"), default="unspecified")
        digest = sha256(Path(path).read_bytes()).hexdigest()
        if record := staged_structure_record(row, gemmi.make_structure_from_block(pinned), digest, revision):
            yield record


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
        if (not interchain or sites[left][0] != sites[right][0])
        and math.dist(sites[left][1], sites[right][1]) <= cutoff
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
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.reuse_screen and args.reuse_writer_screen:
        parser.error("Choose one existing seed screen")
    rows = qualified_seed_rows(args.seed_manifest, "pdbthink")
    if args.seed_manifest_sha256 and (
        not rows or rows[0]["seed_qualification"]["sha256"] != args.seed_manifest_sha256
    ):
        raise ValueError("The PDBThink seed manifest differs from its pinned digest")
    instruction = (
        "Use the exact structural query, contact cutoff and private reference_value in seed/evidence.json. "
        "Stage the original bytes of seed/structure.cif as worker resource workspace/structure.cif in the pinned "
        "Python worker, and set the worker working directory to /workspace. "
        "Ask the solver to parse /workspace/structure.cif "
        "and give one integer. Use deposited residue and chain identifiers. Only use C-alpha atoms, selecting the "
        "highest occupancy and then the smallest alternate-location character on ties. Do not copy coordinates into "
        "the prompt or expose computed contacts. Include the tool pin and computation in the private worked reference. "
        "Set capability_category to the assigned structural query and use strict VerifyIt numeric grading."
    )
    if args.reuse_screen:
        lexical, comparison = args.reuse_screen
        screens = [(lexical, comparison)]
        eligible = source_screen_hashes(REFERENCES, screens)
        eligible_rows = screened_windows(rows, eligible)
        render_proposals("pdbthink", structure_records(eligible_rows[: args.limit]), instruction, output=args.output)
        if not args.render_only:
            seal_from_source_screens("pdbthink", args.output / "pdbthink", REFERENCES, screens)
        return
    if args.render_only:
        render_proposals("pdbthink", structure_records(rows[: args.limit]), instruction, output=args.output)
        return
    admit(
        "pdbthink",
        structure_records(rows),
        instruction,
        output=args.output,
        screened_writer=args.reuse_writer_screen,
    )


if __name__ == "__main__":
    main()
