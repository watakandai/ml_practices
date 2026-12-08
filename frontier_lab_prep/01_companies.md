# 1. Frontier companies relevant to robotics and OR

**Conclusion: in the field's own vote, robotics talent is concentrated in five startups: Physical Intelligence (28 votes), Generalist (18), Sunday (9), Skild AI (6), Dyna (4). These plus Google DeepMind Robotics and NVIDIA GEAR are the realistic targets. For OR, the frontier work sits in Google DeepMind (AlphaEvolve), NVIDIA (cuOpt) and Ricursive (chip placement).**

Primary source: [frontierlist.com](https://frontierlist.com/) by Chris Barber ([@chrisbarber](https://x.com/chrisbarber)). Each list is a poll of ~50-70 people (lab researchers, founders, data-company engineers). Voters could not vote for their own company, and Barber discloses small investments (including Physical Intelligence). Treat it as reputation among insiders, not ground truth.

## frontierlist: AI lab tier list (2026-10-06, 70 voters)

| Tier | Labs |
|---|---|
| Frontier | Anthropic, OpenAI (consensus) |
| n-1 (one generation behind) | Google DeepMind, xAI (consensus); Meta, Moonshot (Kimi), Zhipu (GLM), DeepSeek, Thinking Machines |
| n-2 | Alibaba (Qwen), ByteDance (Seed), Xiaomi (MiMo), MiniMax, Tencent, NVIDIA (Nemotron) |
| n-3+ | Microsoft (MAI), Cohere, Mistral, Amazon (Nova), Apple |

Note: this ranks **language models**. Of these, only Google DeepMind, OpenAI, NVIDIA, Meta, Amazon and Tesla/xAI run robotics teams.

## frontierlist: robotics labs and startups with the highest talent density (2026-09-24, 55 voters)

| Votes | Company | Founders / leads | Team | HQ |
|---|---|---|---|---|
| 28 | Physical Intelligence | Karol Hausman, Sergey Levine, Chelsea Finn, Adnan Esmail, Brian Ichter, Quan Vuong, Lachy Groom | 101-250 | SF |
| 18 | Generalist | Pete Florence, Andy Zeng, Andrew Barry | 51-100 | San Mateo |
| 9 | Sunday | Tony Zhao, Cheng Chi | 101-250 | Mountain View |
| 6 | Skild AI | Deepak Pathak, Abhinav Gupta | 51-100 | Pittsburgh |
| 4 | Dyna | Lindon Gao, York Yang, Jason Ma | 101-250 | Redwood City |
| 3 | Bracket Bot | Brian Machado | 1-10 | SF |
| 3 | OpenAI Robotics | Aditya Ramesh, Pengchuan Zhang, Chengshu Li | 250+ | SF |
| 2 | 1X; The Bot Company (Kyle Vogt, Paril Jain, Luke Holoubek); Figure; Genesis (Zhou Xian, Theophile Gervet, Tsun-Hsuan Wang); Prometheus (Jeff Bezos, Vik Bajaj, Sherjil Ozair, William Guss, Alex Graves); **Robocurve (Jay Chooi; robot evaluation)**; Tesla; Weave Robotics (Kaan Dogrusoz, Evan Wineland) | | | |
| 1 | Amazon FAR (Abbeel, Chen, Duan); Antim Labs; Bedrock Robotics (Boris Sofman et al.); Build AI; Dimensional; Dream Labs (Joel Jang); Enact; Eye Candy Robotics; Foundry Robotics; GDM Robotics (Carolina Parada); Hark (Brett Adcock); Linewise; Medra (Michelle Lee); microagi; Mimic (Zurich); NVIDIA GEAR (Jim Fan, Yuke Zhu); Pantograph; Reward AI (Zipeng Fu, Chen Wang); RobbyAnt; Runway (world model); Somana; Trener Robotics; Ultra; Unitree; **Walden Robotics (Russ Tedrake, Ben Burchfiel, et al.; ex-TRI)**; Watney Robotics; Xaba | | | |

Two signals for you: (1) small teams (Bracket Bot, Robocurve, Pantograph, 1-10 people) still made the list, so a tiny team with a sharp problem earns reputation; (2) **Robocurve is a whole startup built on robot evaluation**, confirming evaluation as a recognised gap.

## frontierlist: neolabs (< $10B) with the highest talent density (2026-10-02, 73 voters)

Core Automation (Jerry Tworek, Rohan Anil) 32 · Periodic Labs (Liam Fedus, Ekin Dogus Cubuk; AI for science with lab automation) 26 · Flapping Airplanes 20 · Standard Intelligence 18 · **Ricursive (Anna Goldie, Azalia Mirhoseini; AlphaChip authors, chip design = OR-adjacent)** 8 · Ineffable (David Silver) 5 · Mirendil 5 · Recursive (Socher, Rocktäschel, Clune, Tian, Dosovitskiy, et al.) 5 · Applied Compute, Isara, Prime Intellect 3 · Elorian, Goodfire, Inherent, Trajectory, World Labs 2. Valued over $10B: Thinking Machines, Discovery Loop, Physical Intelligence, Cognition, Lila Sciences, Prometheus, Reflection, SSI, and others.
Relevant to you: Periodic Labs and Medra/Lila (lab robotics + experiment scheduling), Ricursive (optimization), World Labs / Runway / General Intuition (world models for robots).

## Chris Barber's robotics watch list on X (2026-01-21)

[Tweet](https://x.com/chrisbarber/status/2014053641615974517), "very biased and unscientific", with handles (the post ends "contd:"; the continuation was not retrieved):
Pantograph (@_kelsey_pool @apagajewski @camfassett) · General Trajectory (@joshuabelofsky) · Physical Intelligence (@hausman_k @svlevine @chelseabfinn @brian_ichter @lachygroom @adnan_esm @QuanVng) · Armstrong (@luk3hans3n @jonahvaron @axelrh) · Standard Bots (@evanbeard, David Golden) · Innate (@ax_pey @Vignesh_Robots) · Rerun (@NikolausWest @m_schiebold, Emil Ernerfeldt; robotics data visualisation) · Bedrock (@bsofman @kevinmpeterson1, Tom Eliaz, Ajay Gummalla) · Build AI (@eddybuild @jonathanjia05) · General Intuition (@PimDeWitte @EloiAlonso1 @AdamJelley2 @micheli_vincent, Moritz Baier-Lentz) · Autofab (@AnselDias) · Weave (@kaandogrusoz @evan_wineland) · Reflex (@rragavender, Mason Massie) · Watney (Ryan Gannon, Sean Cheong) · Rhoda (@startupjag) · Edison (@andrewwhite01 @SGRodriques) · GDM Robotics (@carolina_parada @RaiaHadsell @xf1280) · Genesis AI (@zhou_xian_ @theo_gervet) · Generalist (@peteflorence @andyzengineer, Andrew Barry) · Skild (@gupta_abhinav_ @deepakpathak).
Also relevant on frontierlist: "Pavlov's List: Robotics data" (2026-08-18: Mecka, XDOF, microagi, Build, micro1, Midcentury), i.e. data vendors, the companies selling into the data bottleneck.

## Supplementary detail (from other sources)

## Tier A: frontier model labs with robotics or OR teams

| Company | Robotics / OR relevance | Notes |
|---|---|---|
| Google DeepMind | Gemini Robotics 2 (2026-07-30): whole-body humanoid control under one policy, **multi-robot teamwork**, ER 2 embodied-reasoning model in AI Studio [V]. AlphaEvolve: Gemini coding agent now core Google infrastructure, used for TPU design, AC optimal power flow, Spanner heuristics; generally available (GA) on Google Cloud since 2026-07 [V] | Best fit for robotics × OR. Robotics led by Carolina Parada (VP Robotics) [V] |
| OpenAI | Robotics team rebuilt 2025 (humanoid hires, e.g. Chengshu Li) [V]; **2026-11: stand-alone robotics team disbanded**; research under CRO Mark Chen, applied/hardware under Greg Brockman; humanoid demo targeted for 2027; reason: GPT-6 Astra controls robots directly [V, Fortune] | Read as: robotics folded into general models. Altman posted a robotics recruiting email for "evidence of exceptional accomplishment" [V] |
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
| Field AI, Apptronik, Agility, Boston Dynamics + Toyota Research Institute (TRI, Large Behavior Models) | Various [K] | Russ Tedrake and Ben Burchfiel now co-founded Walden Robotics [V frontierlist] |
| Hugging Face (LeRobot) | Open-source robot learning stack; SO-100/101 arms at ~$110-130 [V] | Not "frontier" by funding, but the most visible open ecosystem for low-compute robotics |

## Tier C: neolabs (research-first, mostly language/science)

Thinking Machines Lab (Murati, Schulman, Chintala; Tinker fine-tuning platform) [V], Safe Superintelligence [V], Reflection AI (open-weight models) [V], AMI Labs (LeCun, world models) [V], World Labs (spatial/world models) [V], Periodic Labs (closed-loop lab robotics for science) [V], Lila Sciences [V], Discovery Loop, Goodfire, Inception, Ineffable Intelligence [V].
**Relevant exceptions:** AMI Labs and World Labs (world models matter for robotics), Periodic/Lila (lab automation = robotics × experiment scheduling).

## OR-specific landscape (not "frontier labs", but where LLM × OR research happens)

Google DeepMind AlphaEvolve team; Ricursive (AlphaChip authors, frontierlist neolab list) [V]; Google OR-Tools team (Laurent Perron, CP-SAT) [K]; NVIDIA cuOpt; Gurobi; Amazon SCOT; academic: Madeleine Udell (Stanford, OptiMUS) [V], CMU (CO-Bench, 36 OR-Library problems for LLM agents) [V]. Industrial example: FM Logistic used AlphaEvolve on warehouse routing, +10.4% over previous best [V].

Sources: [frontierlist home](https://frontierlist.com/), [frontierlist robotics talent density](https://frontierlist.com/robotics-talent-density), [frontierlist neolabs](https://frontierlist.com/neolabs), [frontierlist lab tiers](https://frontierlist.com/lab-tiers), [Barber tweet](https://x.com/chrisbarber/status/2014053641615974517), [TrueUp frontier](https://www.trueup.io/frontier/companies), [Radical: rise of the neolab](https://radical.vc/articles/the-rise-of-the-neolab/), [TLDL neolabs 2026](https://www.tldl.io/resources/ai-neolabs-2026), [NewMarketPitch robot FM funding](https://newmarketpitch.com/blogs/news/robot-foundation-models-top-startups-fundraising), [TechCrunch on PI](https://techcrunch.com/2026/01/30/physical-intelligence-stripe-veteran-lachy-grooms-latest-bet-is-building-silicon-valleys-buzziest-robot-brains), [SiliconANGLE Generalist](https://siliconangle.com/2026/06/04/generalist-ai-raises-400m-2b-valuation-build-general-intelligence-real-world/), [DeepMind Gemini Robotics 2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/), [DeepMind AlphaEvolve impact](https://deepmind.google/blog/alphaevolve-impact/), [AlphaEvolve GA](https://cloud.google.com/blog/products/ai-machine-learning/alphaevolve-is-available-for-everyone), [FM Logistic case](https://cloud.google.com/blog/products/ai-machine-learning/how-fm-logistic-tackled-the-traveling-salesman-problem-at-warehouse-scale-with-alphaevolve), [Fortune OpenAI robotics](https://fortune.com/2026/11/13/openai-disbands-robotics-team-as-its-general-models-start-running-robots/), [NVIDIA cuOpt agent skills](https://developer.nvidia.com/blog/optimize-supply-chain-decision-systems-using-nvidia-cuopt-agent-skills/), [Hugging Face SO-101](https://www.hackster.io/news/hugging-face-launches-the-so-101-an-upgraded-low-cost-3d-printable-autonomous-robot-arm-532360f441eb).
