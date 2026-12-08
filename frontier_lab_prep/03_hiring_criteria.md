# 3. Hiring criteria: why these people got hired

**Conclusion: the hiring signal is "this person already produced something our team uses, cites, or wishes it had built". Credentials (PhD lab, Google Brain) are the common carrier of that signal, but not the signal itself. Without the carrier, a public artifact with visible adoption is the substitute.**

## Five entry paths (from people.csv)

| Path | Mechanism | Examples | Reproducible for an industry engineer? |
|---|---|---|---|
| 1. Advisor pipeline | Founders are professors; their students join (PI ← Levine/Finn students) | Kevin Black, Karl Pertsch, Lucy Shi, Laura Smith | No |
| 2. Big-lab robotics alumni | Google Brain robotics (RT-1/RT-2/SayCan authors) seeded PI, Generalist, Figure | Hausman, Ichter, Florence, Zeng, Lynch, Driess, Vuong | Partly: internal transfer into Google DeepMind robotics is a path from Google |
| 3. Founder / acqui-hire | Raise money or be licensed (Covariant → Amazon) | Abbeel, Chen, Duan | Not now |
| 4. Benchmark / dataset author | Built the yardstick the field uses | Chengshu Li (BEHAVIOR → OpenAI) [V], Karl Pertsch (DROID), Quan Vuong (Open X-Embodiment) | **Yes**: evaluation and data are compute-cheap |
| 5. Open artifact + public writing | Code that people actually run, plus a clear write-up | Keller Jordan (speedrun, Muon; joined OpenAI per secondary report [?]), Remi Cadene (LeRobot), Adam Zsolt Wagner (laptop-scale combinatorics paper → DeepMind [?]), Eric Jang (blog) | **Yes**: this is the target path |

## What the labs say they want (direct statements)

- OpenAI robotics recruiting (Altman post): email "your background and evidence of exceptional accomplishment" [V]. Team composition reported as CMU robotics PhDs and Berkeley BAIR postdocs [V].
- A 36Kr piece reports an undergrad hired at OpenAI on the strength of one open-source blog + code, no PhD, no papers (secondary, likely Keller Jordan) [V that the article says so].
- First-person stories (agentydragon, Philip Su) both credit a **direct human contact**: emailing an author about a paper error, a former coworker's referral [V].

## Implied criteria (my synthesis, [K])

1. **Taste in problems**: picked a problem the team cares about *before* it was fashionable (Diffusion Policy, ACT, FAST tokenizer).
2. **Evidence of real-world execution**: robots that actually worked, videos, open code, not only simulation tables.
3. **Speed of iteration**: small, sharp experiments (speedrun culture).
4. **Visibility to the right 20 people**: the artifact is used/cited by the team; the author is reachable on X.
5. **Engineering depth**: at startups, infrastructure (data pipelines, eval harnesses, real-time inference) is hired as heavily as research. Your monitoring/harness work at Google maps here *if* reframed as "evaluation and reliability infrastructure for learned systems".

## Implication for you

Aim for path 4 + 5 together: a **public evaluation, data, or tooling artifact** on an open problem from [05_open_problems.md](05_open_problems.md), small enough to run on an RTX 2080, written up clearly, and sent to the specific authors whose problem it addresses.

Sources: [Altman thread](https://threadreaderapp.com/thread/2061117302528188712.html), [36Kr: OpenAI robotics roles](https://eu.36kr.com/en/p/3834397506185094), [36Kr: undergrad hired via blog](https://eu.36kr.com/en/p/3698501921320835), [agentydragon](https://www.agentydragon.com/posts/2023-01-11-how-i-got-to-openai.html), [Philip Su](https://molochinations.substack.com/p/how-i-got-a-job-at-openai), [the-decoder on OpenAI humanoid hires](https://the-decoder.com/openai-is-quietly-rebuilding-its-robotics-team-and-may-be-eyeing-humanoid-systems/).
