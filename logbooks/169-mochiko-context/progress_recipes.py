# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Same-fraction 262K pilots restoring the 16x direct handoff at each width."""

WINDOWS = {
    "d768": (1, 2, 4, 7),
    "d1024": (2, 4, 9, 18),
    "d1536": (7, 13, 26, 53),
    "d2048": (16, 32, 64, 128),
}
# D2048 reuses the regular trajectory through 128 updates.
PILOTS = {
    ("d768", "ordinary"): "cg169-d768-262k-x16-7-direct65-inherit-f1f41c92",
    ("d768", "odds8"): "cg169-d768-262k-x8-7-direct65-inherit-7ec832b2",
    ("d768", "odds32"): "cg169-d768-262k-x32-7-direct65-inherit-1b964e92",
    ("d768", "global15"): "cg169-d768-262k-x16-7-direct65-inherit-gattn1p5-b8925e65",
    ("d768", "global20"): "cg169-d768-262k-x16-7-direct65-inherit-gattn2-dbcb2e56",
    ("d1024", "ordinary"): "cg169-d1024-262k-x16-18-direct65-inherit-15aba523",
    ("d1024", "odds8"): "cg169-d1024-262k-x8-18-direct65-inherit-07ba0e4c",
    ("d1024", "odds32"): "cg169-d1024-262k-x32-18-direct65-inherit-5d92747b",
    ("d1024", "global15"): "cg169-d1024-262k-x16-18-direct65-inherit-gattn1p5-73b91bb4",
    ("d1024", "global20"): "cg169-d1024-262k-x16-18-direct65-inherit-gattn2-5bf56203",
    ("d1536", "ordinary"): "cg169-d1536-262k-x16-53-direct65-inherit-16d08179",
    ("d1536", "odds8"): "cg169-d1536-262k-x8-53-direct65-inherit-73b2af08",
    ("d1536", "odds32"): "cg169-d1536-262k-x32-53-direct65-inherit-a37cb556",
    ("d1536", "global15"): "cg169-d1536-262k-x16-53-direct65-inherit-gattn1p5-342e2272",
    ("d1536", "global20"): "cg169-d1536-262k-x16-53-direct65-inherit-gattn2-f2fc6baa",
    ("d2048", "odds8"): "cg169-d2048-262k-x8-128-direct65-inherit-gb200-4eef0bf4",
    ("d2048", "odds32"): "cg169-d2048-262k-x32-128-direct65-inherit-gb200-a1f05fee",
    ("d2048", "global15"): "cg169-d2048-262k-x16-128-direct65-inherit-gattn1p5-gb200-1ecd4334",
    ("d2048", "global20"): "cg169-d2048-262k-x16-128-direct65-inherit-gattn2-gb200-9082437c",
}
