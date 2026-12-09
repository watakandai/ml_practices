# 7. Headcount, open roles, and who publishes

**Conclusion: robotics startups are 100-800 people, but only about a third publish, and research is under 20% of current openings. Most hiring is in software, ML infrastructure, data operations and evaluation, which is the realistic door for an engineer with harness and monitoring experience.**

## Headcount (estimates disagree; ranges shown)

| Company | Headcount estimate (date, source) | frontierlist team size | Open roles (2026-12-09) | People in `people_pool.csv` |
|---|---|---|---|---|
| Figure AI | ~650-820 (CEO chart 2026-06: ~650 incl. contractors, 314 full-time; TipRanks 817, 2026-08) | 250+ | 100 (Greenhouse) | 3 |
| 1X | ~430 (6figr, 2026-09; single source) | 101-250 | n/a | 1 |
| Physical Intelligence | ~190-250 (Built In 191; Caplight 253, 2026-03; one outlier says 399) | 101-250 | 44 (Ashby) | 93 |
| Skild AI | ~150-165 (trackers, 2026-08 to 12) | 51-100 | ~7 (Autobound snapshot) | 13 |
| Dyna Robotics | ~130-160 (Revelio 130, 2026-03; TipRanks 159, 2026-11) | 101-250 | 27 (Ashby) | 2 (+3 curated) |
| Sunday | ~80-160 (Sacra ~79 mid-2026; Caplight 160, 2026-05) | 101-250 | 34 (Ashby) | 0 (+2 curated) |
| Generalist AI | not found | 51-100 | ~17 (careers page) | 2 (+3 curated) |
| Google DeepMind Robotics | not published; Gemini Robotics 1.5 has 172 authors; new Boston-area hardware lab led by Aaron Saunders (ex-Boston Dynamics CTO) | 250+ | n/a | 202 |
| NVIDIA GEAR | not published; GR00T N1 has 43 authors | 26-50 | n/a | 43 |
| Amazon FAR | not published | 250+ | n/a | 37 |
| Apptronik / Agility / Field AI | not found | n/a | 78 / 60 / 69 | 0 / 0 / 29 |
| Genesis AI, Walden, Bot Company, Periodic Labs | not found | 51-100 each | n/a | 16 / 1 / 0 / 12 |

Startups with few papers (Sunday, Generalist, Dyna, Figure, 1X) are nearly invisible in paper data; their people come from frontierlist and the curated list.

## What they are hiring for

```mermaid
xychart-beta
  title "Research is a small share of open roles (Ashby boards, 2026-12-09)"
  x-axis ["PI: research+ML", "PI: other", "Sunday: research", "Sunday: other", "Dyna: research", "Dyna: other"]
  y-axis "Open roles" 0 --> 45
  bar [7, 37, 1, 33, 5, 22]
```

Roles that match monitoring/harness/evaluation work (verbatim titles):
- Physical Intelligence: Software Engineer, Data Quality · ML Infra Engineer (Platform, Modeling) · Deployments Software Engineer · Build & Release Engineer · Software Engineer, AI Productivity
- Sunday: Eval Ops Program Manager · Technical Program Manager, Data Engine · ML & Robotics Infra (3 roles)
- Dyna: Model Evaluation Program Manager · Applied Researcher, Deployment Intelligence · Software Engineer, Data Infra · Senior Software Engineer, Fleet Connectivity
- Generalist: Software Engineer, ML Data Infrastructure · Simulation Infrastructure · ML Infra · ML Optimization · Forward Deployed Engineer · **Research Resident**

Reading: evaluation and data quality now have dedicated roles at three of the top five. A public evaluation or data-valuation project (candidates A, G in file 06) doubles as a portfolio piece for these roles, and the Generalist research residency is the explicit bridge from engineering to research.

## Method

- Headcount: third-party trackers via web search (Built In, Caplight, TipRanks, Revelio Labs, Sacra, 6figr) plus frontierlist buckets. No source is company-reported except Figure's CEO chart.
- Open roles: public job-board APIs (Ashby, Greenhouse, Lever) and careers pages, fetched 2026-12-09.
- People pool: `tools/build_pool.py` (see [02_people.md](02_people.md)).

Sources: [TrueUp PI](https://www.trueup.io/co/physical-intelligence), [Built In PI](https://builtin.com/company/physical-intelligence), [Latka PI](https://getlatka.com/companies/physicalintelligence), [Komo PI](https://komo.ai/directory/physical-intelligence), [TrueUp Skild](https://www.trueup.io/co/skild-ai), [Built In Skild](https://builtin.com/company/skild-ai/faq/stability-growth), [Autobound Skild](https://www.autobound.ai/companies/skild-ai/hiring), [Business Today on Figure](https://www.businesstoday.in/technology/news/story/this-ai-startup-has-more-robot-employees-than-humans-ceo-reveals-539232-2026-06-25), [TipRanks Figure](https://www.tipranks.com/private-companies/figure), [6figr 1X](https://6figr.com/company/1x), [TipRanks Dyna](https://www.tipranks.com/private-companies/dyna-robotics), [Revelio Dyna](https://www.reveliolabs.com/companies/dyna-robotics/employees), [Sacra Sunday](https://sacra.com/c/sunday/), [Sunday tear sheet](https://siliconvalleyinvestclub.com/companies/sundayrobotics/tear-sheet.pdf), [Humanoids Daily on GDM Boston lab](https://www.humanoidsdaily.com/news/google-deepmind-cambridge-robotics-lab-aaron-saunders), [frontierlist robotics](https://frontierlist.com/robotics-talent-density).
