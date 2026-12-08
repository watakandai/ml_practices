# 4. Projects that cleared the bar without big compute

**Conclusion: none of these won by training a big model. They won by (a) a cheap way to get better data, (b) a better yardstick, (c) a small model + simulator, or (d) using a frontier LLM as an API inside a search loop. All four fit an RTX 2080 (8 GB).**

| Lever | Project (author → where now) | What made it cheap | Why it impressed |
|---|---|---|---|
| (a) Cheap data hardware | UMI, ~$200 hand-held gripper + iPhone tracking (Cheng Chi → Sunday) [V price] | No robot needed to collect demos | Unlocked in-the-wild data, the field's #1 bottleneck |
| (a) | ALOHA + ACT action chunking (Tony Zhao → Sunday) [K] | ACT trains in hours on one GPU; ALOHA ~$20k vs $100k+ arms [V price] | Fine bimanual skills from 50 demos |
| (c) | SmolVLA (Hugging Face, 450M params) [V via Layernorm] | Runs on consumer hardware; matches OpenVLA on LIBERO/MetaWorld | Lowered the floor for VLA research |
| (a) | SO-100/101 + LeRobot (Remi Cadene, Hugging Face) [V ~$110-130] | Consumer arm, consumer GPU | Became the default entry stack |
| (b) Yardstick | BEHAVIOR benchmark (Chengshu Li → OpenAI) [V] | Simulation + task definitions | Field measures itself with it |
| (b) | RoboArena: distributed real-world evaluation of generalist policies [V] | Crowd of existing robots, pairwise comparisons | Evaluation is "one of the hardest unsolved problems" (NVIDIA) [V] |
| (c) Small model + sim | RMA rapid motor adaptation (Deepak Pathak → Skild) [K] | Sim training, one GPU, low-cost quadruped | Real-world robustness from sim |
| (c) | DreamerV3 / DayDreamer (Danijar Hafner) [K] | One GPU; learns on real robots in hours | World models without scale |
| (c) | HIL-SERL (Jianlan Luo) [K] | Real-world RL with human interventions, 1-2.5 h of robot time, one GPU | Near-perfect success on hard tasks; contradicts "you need scale" |
| (c) | Diffusion Policy (Cheng Chi) [K] | Single GPU | Became the default policy class |
| (d) LLM-as-API + search | Code as Policies (Andy Zeng → Generalist) [V lead author] | No training; LLM writes robot code | Opened "LLM as planner" line |
| (d) | Eureka (Jason Ma → Dyna) [K] | LLM writes reward code; Isaac Gym on one GPU | Superhuman pen-spinning reward design |
| (d) | Voyager (Jim Fan → NVIDIA GEAR) [K] | GPT-4 API + Minecraft | Lifelong skill library |
| (d) | FunSearch bin-packing heuristics / AlphaEvolve [K]/[V] | Evaluator on CPU; compute is LLM calls | OR heuristics beating hand-designed ones; now in Google production |
| (d) | OptiMUS (Udell) [V] | LLM pipeline + solver, no fine-tuning | Natural language → verified optimization model |
| (b) Probe | Kinematics probe of frontier models (Aiden Swann, 2026-11): asks 50 models for forward kinematics under altered DH parameters; shows Panda memorisation [V via CoRL synthesis] | API calls + a public dataset; zero training | Discussed at CoRL 2026 days after posting; a probe that questions a frontier claim travels fast |
| Method trick | FAST action tokenizer (Pertsch, PI) [K] | DCT compression of actions, an idea not a compute budget | Large training speedup for VLAs |
| Method trick | modded-nanogpt / Muon (Keller Jordan) [V] | Fixed small benchmark (124M model); ideas tested on small runs; public leaderboard | Muon adopted widely; author hired [?] |

## Common recipe

1. Pick a problem the lab has said is a bottleneck (data, eval, reward, heuristics).
2. Find the **cheapest lever**: hardware hack, benchmark, simulator, or LLM-in-a-loop.
3. Ship code that others can run in an afternoon; publish a leaderboard or a video.
4. Write the explanation once, well (blog + X thread), and tag the people whose problem it is.

Sources: [U-ARM paper (UMI/ALOHA costs)](https://arxiv.org/html/2509.02437v2), [SO-101 launch](https://www.hackster.io/news/hugging-face-launches-the-so-101-an-upgraded-low-cost-3d-printable-autonomous-robot-arm-532360f441eb), [RoboArena](https://arxiv.org/html/2506.18123v2), [NVIDIA on evaluating robot policies](https://developer.nvidia.com/blog/how-to-evaluate-general-purpose-robot-policies-for-real-world-deployment/), [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt), [Udell OptiMUS slides](https://web.stanford.edu/~udell/doc/udell26optimus.pdf), [AlphaEvolve impact](https://deepmind.google/blog/alphaevolve-impact/).
