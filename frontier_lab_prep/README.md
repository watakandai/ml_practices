# Frontier Lab Prep: Robotics × Operations Research

## The issue (the one question this folder answers)

**Which single low-compute project (RTX 2080-class GPU, maybe a ~$130 arm) would make a frontier lab's robotics or operations research (OR) team want to interview me?**

Google experience is the baseline; it does not differentiate. The differentiator has to be public work that solves a problem these teams say they have.

## Storyline (sub-questions → files)

| # | Sub-question | File | Answer so far (one line) |
|---|---|---|---|
| 1 | Who counts as "frontier" for robotics/OR? | [01_companies.md](01_companies.md) | Insider vote: PI (28), Generalist (18), Sunday (9), Skild (6), Dyna (4) lead robotics talent; plus GDM Robotics, NVIDIA GEAR; OR at GDM/NVIDIA/Ricursive |
| 2 | Who works there, and what does their path look like? | [02_people.md](02_people.md), [people.csv](people.csv) | 601 people from paper records (people_pool.csv) + 79 curated with career attributes; every row cites its source and date, and links homepage/GitHub/CV where found |
| 3 | Why did they get hired? | [03_hiring_criteria.md](03_hiring_criteria.md) | Five entry paths; the open one for an industry engineer is "public artifact that the team already uses or cites" |
| 4 | Which projects cleared the bar without big compute? | [04_low_compute_projects.md](04_low_compute_projects.md) | Hardware/data tricks, evaluation, sim + small models, and LLM-as-API search, not pretraining |
| 5 | What do they say is unsolved? | [05_open_problems.md](05_open_problems.md) | Late-2026 shift: general models beat robot models in sim, so bet beneath or around them. Evaluation, data, contact, memory/continual learning, speed; in OR: scale and verification of LLM formulations |
| 7 | How big are they, and what are they hiring for? | [07_headcount_and_hiring.md](07_headcount_and_hiring.md) | 100-800 people each; research <20% of openings; evaluation and data-quality roles now exist at PI, Sunday, Dyna |
| 8 | What did the wider pool (~540 people) do before being hired? | [08_pool_projects.md](08_pool_projects.md) | Half joined with no led paper; early-career entries were often one dataset, benchmark or clean tool; 6 new options H-M |
| 9 | Who should I follow on X (Twitter)? | [09_follow_on_x.md](09_follow_on_x.md) | 30 big names ranked by h-index plus 8 builders; every handle sourced from a homepage or the X profile |
| 10 | 100 more to follow, all in industry? | [10_follow_industry.md](10_follow_industry.md) | 60 researchers by h-index + 40 founders/builders; every handle checked; professors excluded |
| 6 | So what should I work on? | [06_research_question_candidates.md](06_research_question_candidates.md) | Draft candidates only: to be chosen after reading 1-5 |

## Scope and method (read before trusting anything)

- **Company list = frontierlist.com** (Chris Barber's insider polls: lab tiers, robotics talent density, neolabs) plus his 2026-01 robotics watch list on X, supplemented by TrueUp, Radical Ventures, robotics funding trackers and the big labs' robotics/OR teams.
- **"Every person from LinkedIn" was not done, on purpose.** LinkedIn blocks automated collection (and its terms forbid it), and this session could not fetch most sites. More importantly, a list of every employee does not answer the issue: recruiters, ops and hardware technicians carry no signal about research hiring. Instead the list covers **publicly visible researchers and engineers** (paper authors, founders, bloggers, people with public code), using only professional, public information.
- **Confidence tags** on every fact: `[V]` confirmed by a search during this session (2026-12); `[K]` from background knowledge up to mid-2026, likely right but **verify before quoting in an interview**; `[?]` uncertain, I recall it but could be wrong or outdated.
- How to extend: add rows to `people.csv` with the same columns; fill `open_problems_stated` by reading their X/Twitter and blogs yourself (most of those hosts were unreachable from here).

**Talent graph dashboard:** [interactive page](https://claude.ai/artifact/FNRm4hPdDS2SM1tsQnh2KL) (private until you share it). Data and page source in [viz/](viz/); rebuild with `python tools/build_talent_graph.py`.
