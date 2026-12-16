"""Mini (marin-2026-11-30) scores for the Exp7 Adam and MuonH checkpoints, by stage."""

# (name, items, adam, muonh); FrontierScience Research is rubric points / 10.
CHAT = {
    "sft": [("FACTS Grounding v2", 30, .567, .300), ("GPQA Diamond", 30, .567, .367), ("LiveCodeBench", 30, .700, .533),
            ("FrontierScience Olympiad", 30, .300, .133), ("LongBench v2", 100, .370, .310), ("FrontierScience Research (pts/10)", 20, .238, .186),
            ("PDBThink", 30, .183, .133), ("IMO-ProofBench", 30, .238, .195), ("PHYSICS-Verified", 30, .467, .433),
            ("SuperGPQA", 30, .333, .300), ("ARC-AGI-2", 60, 0, 0), ("IMO-AnswerBench", 30, .400, .400), ("MultiChallenge", 30, .133, .133),
            ("SimpleQA Verified", 30, .100, .100), ("MRCR", 30, .262, .267), ("IFBench", 100, .370, .390), ("GenomeQA", 100, .250, .380)],
    "rl": [("FACTS Grounding v2", 30, .467, .500), ("GPQA Diamond", 30, .600, .567), ("LiveCodeBench", 30, .700, .567),
           ("FrontierScience Olympiad", 30, .367, .133), ("LongBench v2", 100, .440, .460), ("FrontierScience Research (pts/10)", 20, .276, .2625),
           ("PDBThink", 30, .216, .122), ("IMO-ProofBench", 30, .152, .152), ("PHYSICS-Verified", 30, .467, .367),
           ("SuperGPQA", 30, .267, .433), ("ARC-AGI-2", 60, 0, 0), ("IMO-AnswerBench", 30, .500, .400), ("MultiChallenge", 30, .133, .200),
           ("SimpleQA Verified", 30, .067, .100), ("MRCR", 30, .348, .253), ("IFBench", 100, .520, .440), ("GenomeQA", 100, .340, .290)],
}
AGENT = {
    "sft": [("ds-1000", 40, 10 / 40, 10 / 40), ("ot-tblite", 18, 5 / 18, 5 / 18), ("swebench-multilingual", 8, 4 / 8, 4 / 8),
            ("tb2", 18, 2 / 18, 0), ("swebench-pro-hard", 6, 0, 0), ("swebench-science", 8, 0, 0)],
    "rl": [("ds-1000", 40, 17 / 40, 17 / 40), ("ot-tblite", 18, 6 / 18, 7 / 18), ("swebench-multilingual", 8, 3 / 8, 3 / 8),
           ("tb2", 18, 3 / 18, 1 / 18), ("swebench-pro-hard", 6, 0, 0), ("swebench-science", 8, 0, 0)],
}
