# 2. People: attributes and patterns

**Conclusion: almost everyone in robotics at these labs came through one of ~6 academic labs (Berkeley, Stanford, CMU, MIT, Columbia/Stanford-Song, UPenn) or Google Brain robotics. The few outsiders got in through a public artifact the field adopted (LeRobot, modded-nanogpt, a laptop-scale paper).**

Two files:
- **[people_pool.csv](people_pool.csv)**: 601 people found in public paper records (arXiv author lists of 20 flagship lab papers, OpenAlex self-reported affiliations 2024-2026), with company, evidence, and last-seen date. Breadth, not depth. Rebuild or extend with `python tools/build_pool.py` (add papers or companies at the top of the script).
- [people.csv](people.csv): the curated subset with career attributes.

## Every claim is cited: when and from where

The caveat "being an author on a 2025 paper doesn't mean they still work there" applies to every row, so each row says where its claim comes from and when.

| File | "From where" columns | "When" columns |
|---|---|---|
| people_pool.csv | `evidence_url` (the paper), `evidence_affiliation_text` (the affiliation string as printed), `openalex_source`, `orcid_employment` | `evidence_date` (paper date), `evidence_retrieved_on`, `openalex_affiliation_years` (e.g. `Physical Intelligence 2024-2026`), `openalex_retrieved_on`, `months_since_evidence` |
| people.csv | `claim_sources` (frontierlist page, Barber tweet, news article; or "background knowledge only: not yet cited, verify"), `career_update_source`, `links_source` | `(found YYYY-MM-DD)` inside each source, `links_retrieved_on`, `homepage_scanned_on` |

`still_there_signal` in the pool sums this up: **likely** (379: the latest OpenAlex institution matches, or the person self-reported the company on a 2026 paper), **check** (108: OpenAlex shows a different latest institution), **unknown** (114: no second source).

## Project-info links (personal website, GitHub, CV/resume)

Columns `homepage`, `github`, `cv`, `scholar`, `linkedin`, `x`, `projects`. Sources: the person's ORCID record, a scan of their homepage's links, and web searches (recorded in [tools/curated_links.json](tools/curated_links.json) with the URL where each link was found). Lab homepages are not treated as personal: a lab's GitHub goes to `projects` marked "(lab/org GitHub)".

| | people.csv (79) | people_pool.csv (601) |
|---|---|---|
| homepage | 33 | 41 |
| GitHub | 16 | 1 |
| CV / resume | 10 | 0 |
| Google Scholar | 21 | – |
| LinkedIn (link only, not scraped) | 18 | – |
| X | 20 | – |
| career update since the source paper | 28 | – |

Career moves found this way (people.csv `org_now` updated, with source): Ted Xiao left GDM for Prometheus (2025-11); Danijar Hafner left GDM for a stealth startup (2026-09); Jianlan Luo is AgiBot Chief Scientist; Remi Cadene is CEO of UMA; Keller Jordan is on pretraining at OpenAI. Two rows are flagged **CONFLICT**: Theophile Gervet (homepage says Mistral, frontierlist says Genesis) and Joel Jang (homepage says NVIDIA GEAR, frontierlist says Dream Labs).

### LinkedIn headlines (search-engine snippets, 2026-12-09)

LinkedIn is not opened or scraped. A web search restricted to linkedin.com returns each profile's title line ("Name - Current employer") in the result list; that line goes into `linkedin_headline`, with the profile or post URL in `linkedin_headline_source` and the date in `linkedin_checked_on`. Raw findings: [tools/linkedin_snippets.tsv](tools/linkedin_snippets.tsv); merge with `python tools/apply_linkedin_snippets.py`.

- Found for 60 of 79 people; 62 now have a LinkedIn URL. Not found for 19 (mostly common names, or the search tool declined the name).
- Headlines lag: some still show an old employer (Brian Ichter "Google", Russ Tedrake "MIT CSAIL", Azalia Mirhoseini "Rice University") while their own posts show the new company. Those rows quote both.
- Moves found this way: Caitlin Kalinowski now lists Anthropic (posted that she resigned from OpenAI); Danijar Hafner is Founder & CEO of Embo, a robotics startup; Alhussein Fawzi and Bernardino Romera-Paredes left Google DeepMind to co-found Hiverge; Eric Jang stepped back from 1X.
- Both earlier CONFLICT rows are resolved by LinkedIn: Theophile Gervet is co-founder and president of Genesis AI; Joel Jang co-founded Dream Labs after leaving NVIDIA GEAR.

Not used: OpenReview (needs login), DBLP (bot check), the GitHub user API (not allowed here), and LinkedIn scraping (against its terms). 12 curated rows still say "not yet cited".

Rebuild: `python tools/build_pool.py` and then `python -I tools/enrich_pool.py` (API responses are cached in `tools/cache/`, which git ignores).

Curated data: [people.csv](people.csv) (79 rows; rows added from frontierlist carry `V` for org/role only). Public, professional information only.

## Attributes (columns) and why each one matters

| Column | Why it helps answer "why were they hired?" |
|---|---|
| `org_now`, `role` | Where the bar was cleared, and at what level |
| `area` | Which problem they are paid to solve |
| `degree_school`, `advisor_or_lab` | Shows the academic pipeline: an advisor who co-founded the company is the strongest referral there is |
| `prior_employers` | Shows the big-lab pipeline (Google Brain robotics → startups) |
| `entry_path` | Code: `FOUNDER`, `PHD_PIPELINE` (from an affiliated professor's lab), `BIGLAB_MOVE`, `ACQUI` (acquisition/licensing deal), `INTERNAL` (intern/residency conversion), `OPEN_ARTIFACT` (public code or writing), `ACADEMIC` |
| `signature_work` | The one or two outputs people cite when they name this person |
| `low_compute_signal` | Whether that work needed big compute: the key filter for you |
| `public_channels` | Where they talk about problems (X, blog, lab site) |
| `confidence` | `V` / `K` / `?` as defined in the README |
| `x_handle` | Where to read what they say about open problems (filled from Barber's tweet where known) |

Not yet filled: most X handles, latest posts, and an `open_problems_stated` column per person. Suggested next step: for the ~15 people below, read their last 3 months on X and add one line each.

## Pattern view (counts from people.csv)

| entry_path | n | What it means for you |
|---|---|---|
| FOUNDER | 44 | Not your path now |
| PHD_PIPELINE | 8 | Requires having been in an affiliated lab; not reproducible from industry |
| BIGLAB_MOVE | 9 | Google Brain robotics alumni seeded every startup; as a Googler you share the employer, not the team |
| INTERNAL | 10 | Internships/residencies; mostly for students |
| ACQUI | 3 | Not applicable |
| ACADEMIC | 2 | Not applicable |
| **OPEN_ARTIFACT** | **3** | **Your path**: Keller Jordan (speedrun, Muon), Remi Cadene (LeRobot), Adam Zsolt Wagner (single-author laptop-scale paper) |

## Highest-value people to follow first (problem-talkers)

Robotics (handles from Barber's list where known): Jim Fan (NVIDIA), Ted Xiao (DeepMind), Chris Paxton (not in CSV; robotics commentator, verify current employer), Eric Jang, Sergey Levine, Chelsea Finn, Karl Pertsch, Kevin Black, Jason Ma, Pete Florence, Raia Hadsell (@RaiaHadsell; continual learning), Fei Xia (@xf1280), Jay Chooi (Robocurve, evaluation).
OR × LLM: AlphaEvolve authors (Novikov, Balog), Madeleine Udell, Laurent Perron, NVIDIA cuOpt team blog.
