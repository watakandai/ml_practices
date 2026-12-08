# 5. Open problems, as stated by the field (2026)

**Conclusion: in robotics, high-level reasoning is considered largely solved; the open problems are evaluation, data, contact/touch, memory and continual learning, speed, and multi-agent interaction. In OR, the open problems are scaling LLM-written formulations to industrial size and verifying them. Evaluation and verification are the two that a single person with an RTX 2080 can attack credibly.**

Caveat: most blogs and X were unreachable from this session; items below come from search-result summaries of the sources. Read the originals before quoting.

## Robotics

| Problem | Who says so | Low-compute attackable? |
|---|---|---|
| **Evaluation** of generalist policies: sim-only results may show memorisation, not generalisation; robotics evals "barely exist" | NVIDIA RoboLab post (2026-07) [V]; Robocurve, YC S26 [V]; Epoch AI "Where Autonomy Works" (2026-02): demos look solved but are brittle in deployment [V]; CoRL 2026 synthesis [V] | **Yes**: benchmarks, eval harnesses, sim-to-real correlation studies |
| **Data scarcity**: robot vs. text data gap is the defining challenge; largest dataset ~1M demos | Layernorm "State of Robotics 2026" (Hujie Wang, 2026-02) [V]; IBM [V] | Partly: cheap collection hardware, data curation, synthetic data (MimicGen-style) |
| **Contact and touch**; sim-to-real still hard for contact-rich tasks | CoRL 2026 synthesis (most consistently named) [V]; Layernorm [V] | Partly: tactile sim, small arms |
| **Memory and continual learning**; robots forget; lifelong learning without catastrophic forgetting | ETH Zurich Robot Learning 2026 lecture notes [V]; CoRL 2026 synthesis [V]; PI's Multi-Scale Embodied Memory for >10 min tasks [V] | Yes in sim / small VLA (your vla_babyai is this scale) |
| **Composition / long horizon** | CoRL 2026 synthesis [V] | Yes: BabyAI-style compositional generalisation |
| **Speed** (inference latency, real-time control) | CoRL 2026 synthesis [V] | Yes: small models, action chunking, distillation |
| **Interaction with other agents / multi-robot** | CoRL 2026 synthesis [V]; Gemini Robotics 2 ships multi-robot teamwork [V] | **Yes, and it is where robotics meets OR** (task allocation, scheduling) |
| When should a robot reason vs. react; limits of imitation learning | ETH notes [V] | Yes |

## Operations research × LLMs

| Problem | Who says so | Low-compute attackable? |
|---|---|---|
| **Scale gap**: LLMs do well on toy LPs (~10 variables in ORLM's benchmark) but degrade systematically on real instances | MIPLIB-NL (arXiv 2602.10450) [V]; Text2Opt-Bench (arXiv 2605.21751) [V]; OPT-Engine (arXiv 2601.19924) [V] | Yes: API + solver |
| **Verifying formulations**, not just solutions; implicit constraints | OR-LLM-Bench (ICLR 2026) [V]; component-level error analysis (arXiv 2510.16943) [V] | **Yes**: a verifier is pure engineering + logic, your strength |
| LLM-evolved heuristics in production (AlphaEvolve) — generalisation across instance distributions, cost of evaluators | DeepMind AlphaEvolve impact post [V]; "Learning to Solve and Optimize by Evolving Code" with OpenEvolve (arXiv 2605.31049) [V] | Yes: OpenEvolve + CPU evaluators |
| End-to-end optimisation R&D agents on real business problems | Opti-Agent-Bench (arXiv 2607.10768) [V]; NVIDIA cuOpt agent skills [V] | Yes |

## To do (manual, ~2 hours)

For each of the 15 "problem-talkers" in [02_people.md](02_people.md), read their last 3 months on X/blog and add one quoted problem with date and link here. Those quotes are the strongest material for a cold email ("you said X on date; I built Y").

Sources: [Epoch AI robot capabilities 2026](https://epoch.ai/blog/where-autonomy-works-evaluating-robot-capabilities-in-2026/), [NVIDIA eval post](https://developer.nvidia.com/blog/how-to-evaluate-general-purpose-robot-policies-for-real-world-deployment/), [Robocurve](https://www.ycombinator.com/companies/robocurve), [CoRL 2026 synthesis](https://shivaram.net/notes/corl26/synthesis/), [Layernorm 2026](https://layernorm.dev/posts/robotics/state-of-robotics-2026/), [ETH notes](https://suveenellawela.com/thoughts/robot-learning-2026-spring-eth-zurich/frontier-open-problems), [IBM data gap](https://www.ibm.com/think/news/the-data-gap-holding-back-robotics), [MIPLIB-NL](https://arxiv.org/pdf/2602.10450), [OPT-Engine](https://arxiv.org/abs/2601.19924v1), [OR-LLM-Bench](https://iclr.cc/virtual/2026/10019694), [Text2Opt-Bench](https://arxiv.org/pdf/2605.21751), [Opti-Agent-Bench](https://arxiv.org/pdf/2607.10768), [Evolving code for OR](https://arxiv.org/html/2605.31049), [component-level errors](https://arxiv.org/html/2510.16943v1).
