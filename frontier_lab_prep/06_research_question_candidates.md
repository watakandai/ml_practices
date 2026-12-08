# 6. Research question candidates (draft, to be chosen later)

Filter applied: (1) an open problem from file 05 that a named lab says it has; (2) runs on an RTX 2080 + LLM API (+ optional ~$130 SO-101 arm); (3) produces a public artifact others can run; (4) uses your edge: harnesses, monitoring, evaluation infrastructure, RL/IRL background, and existing repo work (`vla_babyai`, `football_coach`).

| # | Question | Problem it hits (who cares) | Artifact | Fit |
|---|---|---|---|---|
| A | **Does cheap simulated evaluation predict real-robot success?** Build an eval harness for small VLAs and measure sim-vs-real rank correlation on an SO-101 | Evaluation (NVIDIA, Robocurve, Epoch, all VLA startups) | Open eval harness + leaderboard | Strongest match to your monitoring/harness background |
| B | **LLM-evolved task-allocation heuristics for multi-robot warehouses**: AlphaEvolve-style search (OpenEvolve) over dispatch policies, evaluated in a fast simulator | Multi-robot interaction (Gemini Robotics 2) × OR heuristics (AlphaEvolve, cuOpt, Amazon) | Benchmark + evolved heuristics + write-up | Only candidate that is truly robotics × OR |
| C | **Formulation verifier for LLM-written optimization models**: detect missing implicit constraints before solving | Verification gap (OR-LLM-Bench, MIPLIB-NL) | Library + error taxonomy | Pure engineering, low risk |
| D | **Compositional / long-horizon failure analysis of small VLAs** extending `vla_babyai` held-out combos | Composition, memory (CoRL 2026, PI) | Diagnostic benchmark | Already started |
| E | **Multi-agent football positioning as a coordination testbed** extending `football_coach` | Interaction with other agents | Env + baselines | Started, but further from the labs' stated problems |

Next step: pick one with a 6-week scope, then write the storyline (issue → sub-questions → the 3-4 charts that would answer them) before writing code.
