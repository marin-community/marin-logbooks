# CalibForge drop and relock provenance

[Marin #12973](https://github.com/marin-community/marin/pull/12973) pins the
CalibForge source for future selections. This branch records the separate Big
Mochi relock procedure prepared for release 2026.12.16.1. It was never submitted.

The starting Marin commit is `44c6afdf1a7faa46022174beb0c38dd0b7c938d1`. Its
checked-in full and pilot versions are `2026.12.15.2459309` and
`2026.12.15.2673537`. The preserved classifier produced 13 drops on the pinned
release. The release itself contains the five approved contract exclusions.

The driver imports the adjacent branch's drop builder. It validates the
release and regional mirror manifests before it builds both locks, then checks
the identity, family and serialized content of each non-CalibForge row against
the corresponding baseline. The input files record immutable source revisions
and checksums. Before a future run, choose the intended main baseline and
verify authorized access to the referenced inputs.
