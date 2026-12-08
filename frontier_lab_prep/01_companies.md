# 1. Frontier companies relevant to robotics and OR

**Conclusion: the realistic targets are tier B (robot foundation-model startups) and the robotics/OR teams inside tier A. Neolabs (tier C) rarely hire for robotics; OR roles at frontier labs live mostly inside Google DeepMind (AlphaEvolve) and NVIDIA (cuOpt).**

Sources for "frontier": TrueUp's AI Frontier category defines it as companies "pushing or enabling the frontier of AI", including labs, chips, data, robotics and AI-for-science [V]. Radical Ventures counts 40+ "neolabs" that raised about $40B since 2024 [V]. frontierlist.com could not be reached (see README).

## Tier A: frontier model labs with robotics or OR teams

| Company | Robotics / OR relevance | Notes |
|---|---|---|
| Google DeepMind | Gemini Robotics 2 (2026-07-30): whole-body humanoid control under one policy, **multi-robot teamwork**, ER 2 embodied-reasoning model in AI Studio [V]. AlphaEvolve: Gemini coding agent now core Google infrastructure, used for TPU design, AC optimal power flow, Spanner heuristics; generally available (GA) on Google Cloud since 2026-07 [V] | Best fit for robotics × OR. Robotics led by Carolina Parada (VP Robotics) [V] |
| OpenAI | Robotics team rebuilt 2025 (humanoid hires, e.g. Chengshu Li) [V]; **2026-11: stand-alone robotics team disbanded**, research group now reports to the chief research officer, applied/hardware moved to the applied org [V, Fortune via search] | Read as: robotics folded into general models. Altman posted a robotics recruiting email for "evidence of exceptional accomplishment" [V] |
| NVIDIA | GEAR lab (GR00T humanoid models, Isaac sim); cuOpt GPU OR solver, open-sourced, packaged as LLM "agent skills"; internal AI Planner is a 2026 Franz Edelman finalist [V] | The only lab where robotics and OR both have product teams |
| Meta (FAIR) | Embodied AI / touch sensing research [K] | |
| Amazon (FAR, Frontier AI & Robotics) | Built from Covariant founders licensed in 2024 [K]; plus Amazon Robotics and supply-chain OR (SCOT) [K] | Warehouse = robotics × OR in one place |
| Tesla (Optimus), xAI | Humanoid; data from fleet [K] | Closed research culture |
| Anthropic | No robotics team publicly [K] | Not a target for this goal |

## Tier B: robot foundation-model startups ("physical AI")

| Company | Funding (as reported, unverified across sources) | Founders / leads |
|---|---|---|
| Skild AI | ~$1.4B Series C (2026-01) at >$14B, SoftBank-led [V] | Deepak Pathak, Abhinav Gupta (CMU) [K] |
| Physical Intelligence (π) | $600M Series B (2025-11) at ~$5.6B; ~80 people (2026-03); builds no hardware; Multi-Scale Embodied Memory for >10-minute tasks [V] | Karol Hausman (CEO), Sergey Levine, Chelsea Finn, Brian Ichter, Lachy Groom [V] |
| Generalist AI | $400M at $2B (2026-06) [V] | Pete Florence (CEO), Andy Zeng (Chief Scientist), Andrew Barry (CTO, ex-Boston Dynamics) [V] |
| Dyna Robotics | ~$144M incl. $120M Series A (2025-09) [V] | Lindon Gao, York Yang, Jason Ma [K] |
| Figure AI | Helix vision-language-action (VLA) model [K] | Brett Adcock; Corey Lynch (AI lead) [K] |
| 1X | Humanoid NEO, world-model evaluation [K] | Bernt Børnich; Eric Jang (AI, may have left) [?] |
| Sunday Robotics | Home robot from glove data [K] | Tony Zhao, Cheng Chi [K] |
| Field AI, Apptronik, Agility, Boston Dynamics + Toyota Research Institute (TRI, Large Behavior Models) | Various [K] | TRI: Russ Tedrake [K] |
| Hugging Face (LeRobot) | Open-source robot learning stack; SO-100/101 arms at ~$110-130 [V] | Not "frontier" by funding, but the most visible open ecosystem for low-compute robotics |

## Tier C: neolabs (research-first, mostly language/science)

Thinking Machines Lab (Murati, Schulman, Chintala; Tinker fine-tuning platform) [V], Safe Superintelligence [V], Reflection AI (open-weight models) [V], AMI Labs (LeCun, world models) [V], World Labs (spatial/world models) [V], Periodic Labs (closed-loop lab robotics for science) [V], Lila Sciences [V], Discovery Loop, Goodfire, Inception, Ineffable Intelligence [V].
**Relevant exceptions:** AMI Labs and World Labs (world models matter for robotics), Periodic/Lila (lab automation = robotics × experiment scheduling).

## OR-specific landscape (not "frontier labs", but where LLM × OR research happens)

Google DeepMind AlphaEvolve team; Google OR-Tools team (Laurent Perron, CP-SAT) [K]; NVIDIA cuOpt; Gurobi; Amazon SCOT; academic: Madeleine Udell (Stanford, OptiMUS) [V], CMU (CO-Bench, 36 OR-Library problems for LLM agents) [V]. Industrial example: FM Logistic used AlphaEvolve on warehouse routing, +10.4% over previous best [V].

Sources: [TrueUp frontier](https://www.trueup.io/frontier/companies), [Radical: rise of the neolab](https://radical.vc/articles/the-rise-of-the-neolab/), [TLDL neolabs 2026](https://www.tldl.io/resources/ai-neolabs-2026), [NewMarketPitch robot FM funding](https://newmarketpitch.com/blogs/news/robot-foundation-models-top-startups-fundraising), [TechCrunch on PI](https://techcrunch.com/2026/01/30/physical-intelligence-stripe-veteran-lachy-grooms-latest-bet-is-building-silicon-valleys-buzziest-robot-brains), [SiliconANGLE Generalist](https://siliconangle.com/2026/06/04/generalist-ai-raises-400m-2b-valuation-build-general-intelligence-real-world/), [DeepMind Gemini Robotics 2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/), [DeepMind AlphaEvolve impact](https://deepmind.google/blog/alphaevolve-impact/), [AlphaEvolve GA](https://cloud.google.com/blog/products/ai-machine-learning/alphaevolve-is-available-for-everyone), [FM Logistic case](https://cloud.google.com/blog/products/ai-machine-learning/how-fm-logistic-tackled-the-traveling-salesman-problem-at-warehouse-scale-with-alphaevolve), [Fortune OpenAI robotics](https://fortune.com/2026/11/13/openai-disbands-robotics-team-as-its-general-models-start-running-robots/), [NVIDIA cuOpt agent skills](https://developer.nvidia.com/blog/optimize-supply-chain-decision-systems-using-nvidia-cuopt-agent-skills/), [Hugging Face SO-101](https://www.hackster.io/news/hugging-face-launches-the-so-101-an-upgraded-low-cost-3d-printable-autonomous-robot-arm-532360f441eb).
