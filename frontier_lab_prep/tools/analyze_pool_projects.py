"""Turn pool_projects.csv / pool_works.csv into themes and a catalog of pre-hire projects (writes pool_options.csv and prints stats)."""
import csv, os, collections, re
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
P = list(csv.DictReader(open(os.path.join(H, 'pool_projects.csv')))); W = list(csv.DictReader(open(os.path.join(H, 'pool_works.csv'))))
THEME = [  # OpenAlex topic regex -> theme
    ('Robot learning (manipulation, RL, imitation)', r'reinforcement learning in robotics|robot manipulation|teleoperation|soft robot|human motion|hand gesture|tactile|grasp'),
    ('Locomotion & control', r'locomotion|control systems|dynamics of mobile|stability and control|adaptive control|nonlinear|vibration|aerospace|uav|quadrotor|legged'),
    ('Navigation, mapping & planning', r'localization|path planning|autonomous vehicle|problem solving and planning|slam|navigation|traffic|multi-agent'),
    ('Algorithms, optimization & OR', r'complexity and algorithms|graph theory|stochastic gradient|bandit|parallel computing|formal methods|topology optimization|data compression|machine learning and algorithms|scheduling|vehicle routing|optimization|combinatorial|matrix|polynomial|integer|computational geometry|game theory'),
    ('Vision, 3D & generative models', r'neural network applications|3d shape|generative adversarial|video surveillance|human pose|vision|graphics|domain adaptation|image|point cloud|face|remote sensing|visual'),
    ('Language, multimodal & agents', r'topic model|multimodal|natural language|speech|dialogue|artificial intelligence in games|explainable|software engineering|text'),
    ('Science & materials', r'materials|chemistry|chemical|crystal|molecular|protein|quantum|catalys'),
]
SUB = [('benchmark/dataset/eval', r'benchmark|dataset|evaluat|leaderboard|arena|testbed|suite\b|challenge'),
       ('low-cost hardware / data collection', r'low[- ]cost|affordable|inexpensive|hand-?held|teleoperat|in-the-wild|open-source hardware|glove|exoskeleton|egocentric'),
       ('LLM/VLM in the loop', r'large language model|\bllm|language model|gpt|code as|prompt|in-context|vision-language|\bvlm|foundation model'),
       ('simulator / sim-to-real', r'simulat|sim-to-real|sim2real|domain randomi|physics engine|digital twin'),
       ('search / evolution / solver', r'evolution|genetic|tree search|combinatorial|integer program|scheduling|routing|heuristic|solver|bin packing|allocation')]
theme = lambda t: next((n for n, rx in THEME if re.search(rx, t, re.I)), 'Other')
subs = lambda s: [n for n, rx in SUB if re.search(rx, s, re.I)]
hx = {p['name']: int(p['h_index'] or 0) for p in P}
pre = [w for w in W if w['before_joining'] == 'yes' and int(w['year'] or 0) >= 2016]
for w in pre: w['theme'] = theme(w['topic']); w['cheap_lever'] = '; '.join(subs(w['title'] + ' ' + w['tags'])); w['h_index_now'] = hx.get(w['name'], 0)
led = {p['name'] for p in P if any(w['name'] == p['name'] for w in pre)}
print('people', len(P), '| led a paper (2016+) before joining:', len(led), f'({len(led)/len(P):.0%})')
by_co = collections.defaultdict(lambda: [0, 0])
for p in P: by_co[p['company']][0] += 1; by_co[p['company']][1] += p['name'] in led
print({k[:24]: f'{v[1]}/{v[0]}' for k, v in sorted(by_co.items(), key=lambda x: -x[1][0])[:10]})
sig = {}  # each person's most-cited pre-hire led work
for w in sorted(pre, key=lambda w: -int(w['citations'])): sig.setdefault(w['name'], w)
print('signature theme per person:', collections.Counter(w['theme'] for w in sig.values()).most_common())
print('signature cheap lever per person:', collections.Counter(l for w in sig.values() for l in (w['cheap_lever'].split('; ') if w['cheap_lever'] else ['none'])).most_common())
early = [w for w in sig.values() if w['h_index_now'] <= 20]
print('early-career signatures (h<=20):', len(early), collections.Counter(w['theme'] for w in early).most_common())
cols = ['theme', 'cheap_lever', 'name', 'company', 'h_index_now', 'title', 'year', 'citations', 'author_position', 'n_authors', 'topic', 'url']
rows = sorted(sig.values(), key=lambda w: (w['theme'], -int(w['citations'])))
wr = csv.DictWriter(open(os.path.join(H, 'pool_options.csv'), 'w', newline=''), fieldnames=cols, extrasaction='ignore'); wr.writeheader(); wr.writerows(rows)
for t, _ in THEME + [('Other', '')]:
    xs = sorted([w for w in early if w['theme'] == t], key=lambda w: -int(w['citations']))[:7]
    print('\n##', t); [print(f" {w['name']} -> {w['company'][:24]} | {w['title'][:90]} ({w['year']}, {w['citations']}) [{w['cheap_lever']}]") for w in xs]
