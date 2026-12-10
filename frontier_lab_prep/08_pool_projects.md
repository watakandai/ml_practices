# 8. What did the wider pool (~540 people) work on before they were hired?

**Conclusion first.** Widening the view from the 79 curated stars to the ~540 people found in the companies' own papers changes the picture in three ways:

1. **About half were hired without leading any paper.** 279 of 542 (51%) led a paper (2016 or later) before joining. The other half came in through engineering, hardware, data or operations work. So "be a famous first author" is one path, not the only one.
2. **The bar is lower and more varied than the 79 suggest.** 164 of the signature projects belong to early-career people (h-index ≤ 20 today). Many are a single clean tool, dataset or benchmark, not a breakthrough.
3. **Robot learning is the biggest door, but not the only one.** Navigation/mapping, Algorithms/OR (operations research), evaluation benchmarks and science benchmarks all led people in, and those doors fit a 2080 GPU.

Interactive view: the [talent graph dashboard](https://claude.ai/artifact/FNRm4hPdDS2SM1tsQnh2KL) now has two pre-hire charts and a filterable project table (`tools/build_prehire_viz.py` → `viz/prehire_people.json`).

Data: [`pool_projects.csv`](pool_projects.csv) (one row per person), [`pool_works.csv`](pool_works.csv) (5,628 led papers), [`pool_options.csv`](pool_options.csv) (each person's signature pre-hire paper, with theme and cheap lever). Scripts: `tools/pool_projects.py` → `tools/analyze_pool_projects.py`.

---

## 8.1 Who led a paper before joining? It depends on the company

"Led" = first or last author, or a team of 3 or fewer.

| Company | Led before joining / pool people found | Reading |
|---|---|---|
| Field AI | 20 / 22 | Almost all are published field-robotics researchers (JPL/NASA, DARPA SubT) |
| Skild AI | 11 / 15 | Research-heavy |
| Periodic Labs | 9 / 12 | Research-heavy, mixed ML + materials |
| AlphaEvolve / OR team (Google DeepMind) | 27 / 37 | Mathematicians and algorithm people |
| Amazon FAR | 26 / 39 | Mostly the Covariant / Berkeley acqui-hire |
| NVIDIA GEAR | 20 / 36 | |
| Physical Intelligence | 39 / 83 | Half research, half engineering/hardware |
| Toyota Research Institute | 27 / 75 | Large engineering staff |
| Google DeepMind Robotics | 87 / 189 | Large engineering staff |

**What this means for you:** at small research-first labs (Field AI, Skild, Periodic) you need a led paper or an equivalent public artifact. At larger labs (Google DeepMind, TRI, PI) a strong engineering track record can be the way in.

## 8.2 Signature pre-hire projects, by theme

The theme comes from the OpenAlex topic of each person's most-cited led paper before joining.

| Theme | People | Cheap lever most often seen |
|---|---|---|
| Robot learning (manipulation, RL, imitation) | 83 | dataset / low-cost data collection |
| Other (often generalist robot policies or programs; topic labels are coarse) | 61 | — |
| Vision, 3D & generative models | 36 | — |
| Navigation, mapping & planning | 33 | search / planner |
| Language, multimodal & agents | 26 | benchmark, LLM-in-the-loop |
| Algorithms, optimization & OR | 18 | search / evolution / solver |
| Locomotion & control | 15 | sampling-based MPC (model predictive control) |
| Science & materials | 7 | benchmark |

Cheap levers across all signatures: search/solver 63, benchmark/dataset/eval 28, LLM/VLM-in-the-loop 26, simulator 20, low-cost hardware 7, none tagged 161.

## 8.3 Templates you can copy: early-career people (h ≤ 20) and the project that got them in

Each row shows a project scope a 1-3 person team managed. Citations are OpenAlex counts as of 2026-12-09.

| Theme | Person → company | Pre-hire project (year, cites) | Why it worked | Fits a 2080? |
|---|---|---|---|---|
| Robot learning | Homer Walke → Physical Intelligence | [BridgeData V2](https://arxiv.org/abs/2308.12952) dataset (2023, 1158) | Dataset everyone trained on | Yes, with an SO-101 arm (the data side) |
| Robot learning | Simar Kareer → Physical Intelligence | [EgoMimic](https://arxiv.org/abs/2410.24221): imitation learning from egocentric video (2025, 384) | Cheap human data → robot | Yes (phone/glasses video) |
| Robot learning | Jason Ma → Dyna Robotics | [Eureka](https://arxiv.org/abs/2310.12931): LLM writes reward functions (2024, 1154) | LLM-in-the-loop + simulator | Yes (API + small simulator) |
| Robot learning / RL | Shengyi Huang → Periodic Labs | [Invalid action masking](https://arxiv.org/abs/2006.14171) (2022, 770) and [CleanRL](https://github.com/vwxyzjn/cleanrl) (2021, 633) | Clean single-file reference code | Yes |
| Generalist policy | Dibya Ghosh → Physical Intelligence | [Octo](https://octo-models.github.io/): open-source generalist policy (2024, 1011) | Open model people use | Partly (fine-tuning only) |
| Vision/RL | Kevin Black → Physical Intelligence | [DDPO](https://arxiv.org/abs/2305.13301): RL fine-tuning of diffusion models (2024, 1364) | Simple, general method | Small scale yes |
| Vision | Jinkun Cao → Amazon FAR | [OC-SORT](https://arxiv.org/abs/2203.14360) multi-object tracker (2023, 1757) | Rethinks a classic baseline; fast, no training | Yes |
| Embodied language | Mohit Shridhar → Google DeepMind | [ALFWorld](https://arxiv.org/abs/2010.03768) / ALFRED / CLIPort | Benchmark + text-world bridge | Yes |
| Navigation | Charles Richter → Toyota Research Institute | Polynomial trajectory planning for quadrotors (2016, 918) | Classical planning done cleanly | Yes (CPU) |
| Navigation | Matteo Palieri, Andrzej Reinke → Field AI | [LOCUS](https://doi.org/10.1109/lra.2020.3044864) lidar odometry (2020, 175) | Open system used in DARPA SubT | Yes (public datasets) |
| Control | Zeji Yi → Amazon FAR | [CoVO-MPC](https://arxiv.org/abs/2401.07369): theory of sampling-based MPC (2024, 49) | Theory + small experiments | Yes (CPU) |
| Locomotion | Yuxiang Yang → Google DeepMind | Data-efficient RL for legged robots (2020, 164) | Real robot, little data | Simulator only |
| Algorithms/OR | Adam Zsolt Wagner → AlphaEvolve | [Constructions in combinatorics via neural networks](https://arxiv.org/abs/2104.14516) (2021, 138, solo) | Laptop-scale search finds counterexamples | Yes, a laptop |
| Algorithms/OR | Matej Balog → AlphaEvolve | [DeepCoder](https://arxiv.org/abs/1611.01989) (2016, 567) | Neural-guided program search | Yes |
| Evaluation | Arkil Patel → Periodic Labs | [SVAMP](https://arxiv.org/abs/2103.07191) math-word-problem benchmark (2021, 1612) | Exposed a shortcut in models | Yes |
| Science | Janosh Riebesell → Periodic Labs | [Matbench Discovery](https://matbench-discovery.materialsproject.org/) leaderboard (2025, 553) | Yardstick the field adopted | Yes |

**The common pattern:** a narrow, testable claim, plus code or a leaderboard others adopt. Half are datasets, benchmarks or clean reference implementations, which cost little compute.

## 8.4 New project options from these templates

These add to candidates A–G in [06](06_research_question_candidates.md). Each borrows one template above.

| # | Option | Template | Target companies | Compute | Risk |
|---|---|---|---|---|---|
| H | **CleanRL-style single-file VLA (vision-language-action) fine-tuning recipes** for SO-101 / LeRobot data, with a careful ablation write-up | Shengyi Huang | Physical Intelligence, Dyna, Hugging Face | 2080 (LoRA) | Low; risk is being seen as "only engineering" |
| I | **Matbench-style leaderboard for multi-robot task allocation**: standard instances, solver baselines (OR-Tools, mixed-integer programming), LLM-evolved heuristics | Riebesell + Wagner | AlphaEvolve/OR, Amazon FAR, Field AI | CPU | Medium; must get others to submit |
| J | **SVAMP-style stress test for VLA / robot policies**: small perturbation sets (lighting, distractor, phrasing) showing shortcut behaviour in open policies (Octo, OpenVLA, π0 open weights) | Arkil Patel | Physical Intelligence, Google DeepMind, TRI | 2080 (inference) | Medium; needs a sharp finding |
| K | **OC-SORT-style "rethink the baseline"**: show a simple classical planner or tracker matches a learned one on a popular robotics benchmark | Jinkun Cao, Richter | Field AI, TRI | CPU | Low-medium |
| L | **Laptop combinatorics with LLM-guided search** on an OR question (e.g. bounds for scheduling or bin packing instances) | Wagner, AlphaEvolve | AlphaEvolve/OR | CPU + API | High variance; one strong result is enough |
| M | **EgoMimic-lite**: phone-video human demonstrations → SO-101 policy, measuring how many robot demos the video replaces | Kareer | Physical Intelligence, Figure, Skild | 2080 + arm | Medium; hardware time |

**My ranking for you (robotics + OR):** I (closest to candidate B and to the OR teams) → J (cheap, the evaluation path, roles now open at PI/Dyna) → H (shows engineering strength, which is how half the pool got in).

## 8.5 GitHub: code goes with first-author papers; it is not a separate way in

We searched GitHub (search API, December 2026) for each person by full name, then checked their repositories against their own paper titles. Data: [pool_github.csv](pool_github.csv), script: [tools/github_lookup.py](tools/github_lookup.py).

**What we could find.** 231 of 540 people (43%) have a GitHub account we can tie to them:
- 88 are confirmed: a repository matches their own paper (83) or their homepage links the account (5).
- 143 are likely: theirs is the only account with that full name.
- 210 are left blank because several accounts share the name. So the true rate is higher than 43%.

**What it shows.**

| Pool people | Have GitHub | Median stars, top repository | Have a 100★+ repository |
|---|---|---|---|
| Led a paper before joining (279) | 54% | 21.5 | 42 |
| Did not lead one (261) | 31% | 0 | 4 |

- People who led a paper are also the ones with code people use. Only 4 people without a led paper got in with a 100★+ repository. So a popular repository helps on top of a first-author paper; it rarely replaces one.
- A 100★+ repository is rare: 46 of 540 people (8.5%). Passing about 100 stars already puts you in the top tenth of this pool.
- Code-heavy, small companies have the most GitHub presence: Periodic Labs (58%, median 125★), Field AI (55%) and Skild AI (53%). Toyota Research Institute has the least (36%).
- Starred repositories from early-career hires (h-index ≤ 15) are mostly the paper's own code release, for example `anagabandi/nn_dynamics`, `ankile` (residual RL for assembly) and `basilevh` (Generative Camera Dolly). The pattern to copy is "paper + clean, runnable code", not a standalone tool.

**Caveats.** "Likely" matches can be wrong, and OpenAlex sometimes merges two people with the same name, so a person can show a paper that isn't theirs (for example a civil-engineering paper next to a robotics account). GitHub's search API kept returning server errors (HTTP 502) for 118 accounts. 28 of them are accounts we matched, and those show no repositories. The rest are other accounts that share a name, so a few "ambiguous" people may really be matchable.

## 8.6 Caveats

- **Wrong-person papers.** OpenAlex sometimes merges different people with the same name into one author ID. Examples: concrete-engineering and sludge papers credited to Google DeepMind Robotics staff. I kept only papers from 2016 on and grouped by OpenAlex topic. Some noise remains (e.g. the Science theme is mostly noise; Social GAN is filed under robot learning).
- **Join years are approximate.** When OpenAlex has no dated affiliation, the join year is the year of the person's first company paper, which is an upper bound. So "before joining" can include a few papers written just after joining.
- **The pool is people who publish.** Staff who never appear on a paper (most of engineering, operations, hardware) are invisible here, so the "half joined without a led paper" figure *understates* the non-paper path.
- **Citations reward age.** A 2016 paper has had more time to collect citations than a 2025 one.
