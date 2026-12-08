# 5. Open problems, as stated by the field (2026)

**Conclusion: in robotics, high-level reasoning is considered largely solved; the open problems are evaluation, data, contact/touch, memory and continual learning, speed, and multi-agent interaction. In OR, the open problems are scaling LLM-written formulations to industrial size and verifying them. Evaluation and verification are the two that a single person with an RTX 2080 can attack credibly.**

## What changed in late 2026 (read this first)

- **A general frontier model now beats specialised robot models in simulation.** GPT-6 Astra, not built for robots, completed far more simulated tasks than the best robot foundation models (one study: 66% vs 28%; Fortune cites 74.8% vs 51.0% on a manipulation leaderboard) [V, CoRL 2026 synthesis; Fortune].
- **OpenAI disbanded its stand-alone robotics team (2026-11)**: research moved under Chief Research Officer Mark Chen, applied robotics and hardware under President Greg Brockman; OpenAI still targets a humanoid demo in 2027 [V, Fortune]. Guanya Shi (CMU): OpenAI sees robotics as "no longer a special problem", but small on-robot models are still needed for latency and offline operation [V].
- **Counter-position**: Russ Tedrake (Walden Robotics) argues deployment data on real factory floors is the startups' moat, and better base models make that data *more* valuable [V]. Pete Florence (Generalist): unclear any existing model will dominate robotics [V].
- **Was it really emergent?** Aiden Swann (Stanford robotics PhD, Goodfire fellow) published a kinematics probe suggesting Astra and others were trained on Franka Panda robot data: change the arm's Denavit–Hartenberg (DH) parameters and models keep answering as if it were a Panda [V, reported in CoRL synthesis; unreplicated].
- **Implication** (CoRL synthesis author's view, and mine): bet on problems **beneath** frontier models (fast contact-aware control; reporting low-level failures upward) or **around** them (agents that verify and repair behaviour; deciding which data is worth collecting); these stay hard whichever model wins.

Caveat: items marked [V] were read in the original page this session (CoRL synthesis, Layernorm, ETH notes, Fortune); others come from search-result summaries.

## Robotics

| Problem | Who says so | Low-compute attackable? |
|---|---|---|
| **Evaluation** of generalist policies: sim-only results may show memorisation; fixed public benchmarks can be overfitted, "solved" by tiny models with shortcuts, and frontier models can effectively practise on them; proposed fixes: hidden tests, more diverse tests, large real-world evals | CoRL 2026 synthesis [V]; NVIDIA RoboLab post (2026-07) [V]; Robocurve, YC S26, made frontierlist's talent list [V]; Epoch AI (2026-02) [V] | **Yes**: benchmarks, eval harnesses, sim-to-real correlation studies |
| **Data scarcity**: robot vs. text data gap is the defining challenge; largest dataset ~1M demos | Layernorm "State of Robotics 2026" (Hujie Wang, 2026-02) [V]; IBM [V] | Partly. **Shift at CoRL 2026: data *quality* and *valuation* (which data teaches the model anything) now matter more than volume** (Boston Dynamics); Chris Paxton, "How Much Is Robot Deployment Data Worth?" (2026-07-21); Kyle Vedder on data flywheels [V]. Valuation is low-compute attackable |
| **Contact and touch**: robots fail most at the moment of contact; policies see images and joints, not forces; higher layers rarely learn that a lower layer failed | CoRL 2026 synthesis [V]; Layernorm [V] | Partly: tactile sim, small arms |
| **Memory and continual learning**; robots forget; lifelong learning without catastrophic forgetting | ETH Zurich Robot Learning 2026 lecture notes [V]; CoRL 2026 synthesis [V]; PI's Multi-Scale Embodied Memory for >10 min tasks [V] | Yes in sim / small VLA (your vla_babyai is this scale) |
| **Composition / long horizon**: AtomBench: best single-skill motor success 46%, combinations worse; ETH: world-scale generalisation needs composing knowledge | CoRL 2026 synthesis [V]; ETH notes [V] | Yes: BabyAI-style compositional generalisation |
| **Speed**: frontier models take seconds per decision ("slow and heavy", DeepMind speaker); layered hybrid = frontier model plans, small local model controls | CoRL 2026 synthesis [V]; Fortune (Shi) [V] | Yes: small models, action chunking, distillation |
| **Interaction with other agents / multi-robot** | CoRL 2026 synthesis [V]; Gemini Robotics 2 ships multi-robot teamwork [V] | **Yes, and it is where robotics meets OR** (task allocation, scheduling) |
| When should a robot reason vs. react; limits of imitation learning; best backbone (VLM vs video model vs from-scratch) | ETH notes (Oier Mees course) [V] | Yes |
| **Reliability at production level**: intervention rate, cycle time; online RL from interventions, safety monitoring | CoRL 2026 synthesis [V] | **Yes: monitoring of a deployed learned policy is exactly your Google skill set** |
| Can academia keep up on compute? Tedrake: academia's role is to understand what these systems actually do | CoRL 2026 synthesis [V] | That role *is* the low-compute niche |

## Operations research × LLMs

| Problem | Who says so | Low-compute attackable? |
|---|---|---|
| **Scale gap**: LLMs do well on toy LPs (~10 variables in ORLM's benchmark) but degrade systematically on real instances | MIPLIB-NL (arXiv 2602.10450) [V]; Text2Opt-Bench (arXiv 2605.21751) [V]; OPT-Engine (arXiv 2601.19924) [V] | Yes: API + solver |
| **Verifying formulations**, not just solutions; implicit constraints | OR-LLM-Bench (ICLR 2026) [V]; component-level error analysis (arXiv 2510.16943) [V] | **Yes**: a verifier is pure engineering + logic, your strength |
| LLM-evolved heuristics in production (AlphaEvolve) — generalisation across instance distributions, cost of evaluators | DeepMind AlphaEvolve impact post [V]; "Learning to Solve and Optimize by Evolving Code" with OpenEvolve (arXiv 2605.31049) [V] | Yes: OpenEvolve + CPU evaluators |
| End-to-end optimisation R&D agents on real business problems | Opti-Agent-Bench (arXiv 2607.10768) [V]; NVIDIA cuOpt agent skills [V] | Yes |

## To do (manual, ~2 hours)

For each of the 15 "problem-talkers" in [02_people.md](02_people.md), read their last 3 months on X/blog and add one quoted problem with date and link here. Those quotes are the strongest material for a cold email ("you said X on date; I built Y").

Sources: [Fortune: OpenAI disbands robotics team](https://fortune.com/2026/11/13/openai-disbands-robotics-team-as-its-general-models-start-running-robots/), [Epoch AI robot capabilities 2026](https://epoch.ai/blog/where-autonomy-works-evaluating-robot-capabilities-in-2026/), [NVIDIA eval post](https://developer.nvidia.com/blog/how-to-evaluate-general-purpose-robot-policies-for-real-world-deployment/), [Robocurve](https://www.ycombinator.com/companies/robocurve), [CoRL 2026 synthesis](https://shivaram.net/notes/corl26/synthesis/), [Layernorm 2026](https://layernorm.dev/posts/robotics/state-of-robotics-2026/), [ETH notes](https://suveenellawela.com/thoughts/robot-learning-2026-spring-eth-zurich/frontier-open-problems), [IBM data gap](https://www.ibm.com/think/news/the-data-gap-holding-back-robotics), [MIPLIB-NL](https://arxiv.org/pdf/2602.10450), [OPT-Engine](https://arxiv.org/abs/2601.19924v1), [OR-LLM-Bench](https://iclr.cc/virtual/2026/10019694), [Text2Opt-Bench](https://arxiv.org/pdf/2605.21751), [Opti-Agent-Bench](https://arxiv.org/pdf/2607.10768), [Evolving code for OR](https://arxiv.org/html/2605.31049), [component-level errors](https://arxiv.org/html/2510.16943v1).
