"""For every pool person with an OpenAlex ID: their papers, the ones they led before joining the company, and a tag for
the cheap lever each project used. Output: pool_projects.csv (one row per person) and pool_works.csv (one row per led work)."""
import csv, json, os, re, collections, sys, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_pool import get
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SEL = 'id,doi,title,publication_year,cited_by_count,authorships,primary_topic,keywords'
CO = {'Google DeepMind': r'google|deepmind', 'Physical Intelligence': r'physical intelligence', 'Toyota': r'toyota', 'NVIDIA': r'nvidia',
      'Amazon': r'amazon', 'Field AI': r'field ai', 'Genesis': r'genesis', 'Skild': r'skild', 'Periodic': r'periodic', 'Figure': r'figure',
      '1X': r'1x', 'Covariant': r'covariant', 'Dyna': r'dyna', 'Generalist': r'generalist', 'Ricursive': r'ricursive', 'Walden': r'walden'}
ONTOPIC = {'Computer Science', 'Engineering', 'Mathematics', 'Decision Sciences', 'Materials Science', 'Physics and Astronomy', 'Chemistry', 'Neuroscience'}
LEVERS = [  # (tag, regex on title + keywords + topic); first match wins for "lever", all matches kept in "tags"
    ('benchmark/dataset', r'benchmark|dataset|\bsuite\b|evaluat|leaderboard|arena|corpus|testbed|open x-embodiment|droid|behavior-1k'),
    ('low-cost hardware/data collection', r'low[- ]cost|affordable|inexpensive|hand-?held|teleoperat|in-the-wild|universal manipulation interface|\bgripper\b|open-source hardware|exoskeleton|glove'),
    ('LLM/VLM in the loop (no big training)', r'large language model|\bllm|language model|gpt|code as|prompt|in-context|chain of thought|vision-language|\bvlm'),
    ('search/evolution/OR', r'evolution|genetic|search|combinatorial|optimi[sz]ation|scheduling|routing|planning|integer|heuristic|solver|bin packing|allocation'),
    ('simulator/sim-to-real', r'simulat|sim-to-real|sim2real|domain randomi|physics engine|digital twin'),
    ('real-world RL / sample-efficient learning', r'reinforcement|\brl\b|real-world|sample[- ]efficien|offline|q-learning|reward'),
    ('policy architecture/method', r'diffusion|transformer|policy|imitation|action chunk|tokeni|flow matching|behavior cloning'),
    ('perception/representation', r'representation|perception|3d|point cloud|nerf|gaussian|segmentation|pose|depth|vision'),
]
def lever(text):
    tags = [t for t, rx in LEVERS if re.search(rx, text, re.I)]
    return (tags[0] if tags else 'other'), tags
def join_year(r):
    rx = next((v for k, v in CO.items() if k.lower() in r['company'].lower()), None)
    ys = [int(m.group(2)) for part in r['openalex_affiliation_years'].split(';') for m in [re.search(r'^(.*)\s(\d{4})-(\d{4})$', part.strip())] if m and rx and re.search(rx, m.group(1), re.I)]
    if ys: return min(ys), 'OpenAlex affiliation'
    return int(r['evidence_date'][:4]) if r['evidence_date'][:4].isdigit() else 2025, 'first company paper (upper bound)'
pool = list(csv.DictReader(open(os.path.join(H, 'people_pool.csv'))))
seen, people, works = set(), [], []
for n, r in enumerate(pool):
    aid = r['openalex_id']
    if not aid or (r['name'], aid) in seen: continue
    seen.add((r['name'], aid))
    raw, got = get(f'https://api.openalex.org/works?filter=author.id:{aid}&sort=cited_by_count:desc&per_page=100&select={SEL}', f'oa_works_{aid}.json', tries=3)
    res = json.loads(raw).get('results') or []
    jy, jsrc = join_year(r)
    led_before, led_all, n_on = [], [], 0
    for w in res:
        field = ((w.get('primary_topic') or {}).get('field') or {}).get('display_name', '')
        if field and field not in ONTOPIC: continue
        n_on += 1
        pos = next((a['author_position'] for a in w['authorships'] if ((a.get('author') or {}).get('id') or '').endswith(aid)), '')
        if pos not in ('first', 'last') and len(w['authorships']) > 3: continue  # "led" = first or last author, or a team of 3 or fewer
        text = ' '.join([w['title'] or '', ' '.join(k['display_name'] for k in w.get('keywords') or []), (w.get('primary_topic') or {}).get('display_name', '')])
        lv, tags = lever(text)
        row = {'name': r['name'], 'company': r['company'], 'title': (w['title'] or '')[:200], 'year': w['publication_year'], 'citations': w['cited_by_count'],
               'author_position': pos, 'n_authors': len(w['authorships']), 'lever': lv, 'tags': '; '.join(tags), 'topic': (w.get('primary_topic') or {}).get('display_name', ''),
               'url': w.get('doi') or w['id'], 'before_joining': 'yes' if (w['publication_year'] or 0) < jy else 'no'}
        led_all.append(row)
        if row['before_joining'] == 'yes': led_before.append(row)
    works += led_all
    top = sorted(led_before, key=lambda x: -x['citations'])[:3]
    people.append({'name': r['name'], 'company': r['company'], 'still_there_signal': r['still_there_signal'][:80], 'h_index': r['h_index'],
                   'join_year': jy, 'join_year_source': jsrc, 'papers_on_topic': n_on, 'led_before_joining': len(led_before),
                   'top_lever_before_joining': collections.Counter(x['lever'] for x in top).most_common(1)[0][0] if top else '',
                   'signature_before_joining': ' || '.join(f"{x['title'][:110]} ({x['year']}, {x['citations']} cites)" for x in top),
                   'signature_urls': ' '.join(x['url'] for x in top), 'openalex_id': aid, 'works_source': f'OpenAlex works API, retrieved {got}'})
    if n % 50 == 0: print(n, r['name'], len(res), file=sys.stderr)
for f, rows in [('pool_projects.csv', people), ('pool_works.csv', works)]:
    w = csv.DictWriter(open(os.path.join(H, f), 'w', newline=''), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(people), 'people;', len(works), 'led works;', sum(1 for p in people if p['led_before_joining']), 'with led work before joining')
print(collections.Counter(p['top_lever_before_joining'] for p in people).most_common())
