"""Summarise pool_projects.csv / pool_works.csv: which levers the pool's pre-hire projects used, and the strongest
pre-hire projects by early-career people (low h-index), which are the realistic templates."""
import csv, os, collections, re
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
P = list(csv.DictReader(open(os.path.join(H, 'pool_projects.csv')))); W = list(csv.DictReader(open(os.path.join(H, 'pool_works.csv'))))
pre = [w for w in W if w['before_joining'] == 'yes']
print('people', len(P), 'with pre-hire led work', sum(1 for p in P if int(p['led_before_joining'])))
print('pre-hire led works', len(pre))
c = collections.Counter(p['top_lever_before_joining'] for p in P if p['top_lever_before_joining']); print('top lever per person', c.most_common())
cw = collections.Counter(w['lever'] for w in pre); print('lever per work', cw.most_common())
co = collections.defaultdict(collections.Counter)
for p in P:
    if p['top_lever_before_joining']: co[p['company'][:28]][p['top_lever_before_joining']] += 1
for k, v in sorted(co.items(), key=lambda x: -sum(x[1].values()))[:9]: print(k, dict(v.most_common(4)))
hx = {p['name']: int(p['h_index'] or 0) for p in P}
early = [w for w in pre if hx.get(w['name'], 99) <= 15 and int(w['citations']) >= 30]
print('\nearly-career (h<=15) pre-hire led works with >=30 cites:', len(early))
for lv in [l for l, _ in cw.most_common()]:
    xs = sorted([w for w in early if w['lever'] == lv], key=lambda w: -int(w['citations']))[:6]
    if xs: print('\n##', lv); [print(f" {w['name']} -> {w['company'][:22]} | {w['title'][:95]} ({w['year']}, {w['citations']})") for w in xs]
