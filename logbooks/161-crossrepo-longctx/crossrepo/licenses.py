"""Strict per-file license filtering and provenance helpers for Stack v3."""

from __future__ import annotations

from typing import Any

PERMISSIVE_SPDX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "Artistic-2.0",
        "BlueOak-1.0.0",
        "BSD-1-Clause",
        "BSD-2-Clause",
        "BSD-2-Clause-Patent",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
        "BSL-1.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC0-1.0",
        "ISC",
        "LicenseRef-scancode-public-domain",
        "LLVM-exception",
        "MIT",
        "MIT-0",
        "MS-PL",
        "NCSA",
        "PostgreSQL",
        "PSF-2.0",
        "Unlicense",
        "UPL-1.0",
        "WTFPL",
        "X11",
        "Zlib",
    }
)

BANNED_LICENSE_SUBSTRINGS: tuple[str, ...] = (
    "gpl",
    "agpl",
    "lgpl",
    "cc-by-nc",
    "-nc-",
    "non-commercial",
    "noncommercial",
    "sspl",
    "busl",
    "commons-clause",
    "elastic-2.0",
    "proprietary",
    "mpl-",
    "epl-",
    "cddl",
    "eupl",
    "cpal",
)


def classify_file_license(file_meta: dict[str, Any]) -> tuple[bool, str]:
    """Return ``(allowed, normalized_license_label)`` under strict permissive policy.

    When in doubt, ban:
    - ``license_type`` must equal ``"permissive"``.
    - ``detected_licenses`` must be non-empty.
    - Every detected license must be in ``PERMISSIVE_SPDX_ALLOWLIST`` and contain
      no banned copyleft/non-commercial substring.
    """
    license_type = str(file_meta.get("license_type") or "").strip().lower()
    detected = [str(lic).strip() for lic in (file_meta.get("detected_licenses") or []) if str(lic).strip()]

    if license_type != "permissive":
        return False, license_type or "unknown"
    if not detected:
        return False, "permissive_empty"

    for lic in detected:
        low = lic.lower()
        if any(bad in low for bad in BANNED_LICENSE_SUBSTRINGS):
            return False, f"banned:{lic}"
        if lic not in PERMISSIVE_SPDX_ALLOWLIST:
            return False, f"unlisted:{lic}"

    return True, "+".join(sorted(set(detected)))
