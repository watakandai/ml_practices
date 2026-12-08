# 2. People: attributes and patterns

**Conclusion: almost everyone in robotics at these labs came through one of ~6 academic labs (Berkeley, Stanford, CMU, MIT, Columbia/Stanford-Song, UPenn) or Google Brain robotics. The few outsiders got in through a public artifact the field adopted (LeRobot, modded-nanogpt, a laptop-scale paper).**

Data: [people.csv](people.csv) (47 rows). Public, professional information only.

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

Not yet filled (needs manual reading, hosts were blocked here): exact X handles, latest posts, and an `open_problems_stated` column per person. Suggested next step: for the ~15 people below, read their last 3 months on X and add one line each.

## Pattern view (counts from people.csv)

| entry_path | n | What it means for you |
|---|---|---|
| FOUNDER | 15 | Not your path now |
| PHD_PIPELINE | 7 | Requires having been in an affiliated lab; not reproducible from industry |
| BIGLAB_MOVE | 8 | Google Brain robotics alumni seeded every startup; as a Googler you share the employer, not the team |
| INTERNAL | 8 | Internships/residencies; mostly for students |
| ACQUI | 3 | Not applicable |
| ACADEMIC | 3 | Not applicable |
| **OPEN_ARTIFACT** | **3** | **Your path**: Keller Jordan (speedrun, Muon), Remi Cadene (LeRobot), Adam Zsolt Wagner (single-author laptop-scale paper) |

## Highest-value people to follow first (problem-talkers)

Robotics: Jim Fan (NVIDIA), Ted Xiao (DeepMind), Chris Paxton (not in CSV; robotics commentator, verify current employer), Eric Jang, Sergey Levine, Chelsea Finn, Karl Pertsch, Kevin Black, Jason Ma, Pete Florence.
OR × LLM: AlphaEvolve authors (Novikov, Balog), Madeleine Udell, Laurent Perron, NVIDIA cuOpt team blog.
