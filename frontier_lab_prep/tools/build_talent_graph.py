"""Build the talent-graph datasets (viz/*.json) from people.csv and people_pool.csv."""
import csv, json, os, re, collections
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); O = os.path.join(H, 'viz'); os.makedirs(O, exist_ok=True)
ORG = [  # (regex, canonical org)
    (r'google (brain|deepmind|x\b|speech)|^google$|google$|deepmind', 'Google Brain/DeepMind'), (r'^google \(or-tools\)', 'Google (OR-Tools)'),
    (r'physical intelligence', 'Physical Intelligence'), (r'generalist', 'Generalist AI'), (r'skild', 'Skild AI'), (r'dyna', 'Dyna Robotics'),
    (r'nvidia', 'NVIDIA'), (r'openai', 'OpenAI'), (r'anthropic', 'Anthropic'), (r'meta|facebook', 'Meta'), (r'figure', 'Figure AI'),
    (r'\b1x\b', '1X'), (r'sunday', 'Sunday Robotics'), (r'amazon', 'Amazon FAR'), (r'covariant', 'Covariant'), (r'toyota', 'Toyota Research Institute'),
    (r'walden', 'Walden Robotics'), (r'tesla', 'Tesla'), (r'microsoft', 'Microsoft Research'), (r'apple', 'Apple'), (r'prometheus', 'Prometheus'),
    (r'genesis', 'Genesis AI'), (r'boston dynamics', 'Boston Dynamics'), (r'hugging', 'Hugging Face'), (r'caper', 'Caper'), (r'cruise', 'Cruise'),
    (r'waymo', 'Waymo'), (r'stanford', 'Stanford'), (r'berkeley', 'UC Berkeley'), (r'\bmit\b|massachusetts institute of tech', 'MIT'), (r'cmu|carnegie', 'CMU')]
def canon(s):
    s = s.strip(); l = s.lower()
    for rx, c in ORG:
        if re.search(rx, l): return c
    return re.sub(r'\s*\(.*$', '', s).strip()
LAB_KIND = {'Google Brain/DeepMind': 'big lab', 'OpenAI': 'big lab', 'Meta': 'big lab', 'NVIDIA': 'big lab', 'Anthropic': 'big lab', 'Microsoft Research': 'big lab',
            'Amazon FAR': 'big lab', 'Toyota Research Institute': 'big lab', 'Google (OR-Tools)': 'big lab', 'Apple': 'big tech', 'Tesla': 'big tech',
            'Stanford': 'university', 'UC Berkeley': 'university', 'MIT': 'university', 'CMU': 'university'}
cur = list(csv.DictReader(open(os.path.join(H, 'people.csv'))))
people, edges, moves = [], [], collections.Counter(); who = collections.defaultdict(list)
for r in cur:
    n = r['name']; org_raw = r['org_now']
    now = '1X' if n == 'Eric Jang' else canon(re.split(r';', org_raw)[0])
    status = 'left' if n == 'Eric Jang' else 'current'
    priors = [canon(p) for p in re.split(r';|,', r['prior_employers']) if p.strip() and not re.search(r'faculty|\?$', p)]
    priors = [p for i, p in enumerate(priors) if p != now and p not in priors[:i]]
    school = re.sub(r'^(PhD|BA)\s*', '', r['degree_school']).split(';')[0].split('/')[0].strip()
    school = canon(school) if school and school not in ('(no PhD)', '') else ''
    people.append({'name': n, 'org_now': now, 'org_now_detail': org_raw, 'status': status, 'prior_orgs': '; '.join(priors), 'phd_school': school,
                   'advisor': r['advisor_or_lab'], 'entry_path': r['entry_path'], 'area': r['area'], 'linkedin_headline': r.get('linkedin_headline', ''),
                   'source': (r.get('linkedin_headline_source') or r['claim_sources'])[:200]})
    edges.append({'source': n, 'target': now, 'kind': 'works at' if status == 'current' else 'left'})
    for p in priors:
        edges.append({'source': n, 'target': p, 'kind': 'worked at'}); moves[(p, now)] += 1; who[(p, now)].append(n)
    if school: edges.append({'source': n, 'target': school, 'kind': 'PhD at'})
names = {p['name'] for p in people}
for p in people:
    for a in re.split(r';', p['advisor']):
        a = a.strip()
        if a in names: edges.append({'source': p['name'], 'target': a, 'kind': 'advised by'})
orgs = collections.Counter(e['target'] for e in edges if e['kind'] != 'advised by')
nodes = [{'id': p['name'], 'type': 'person', 'group': p['org_now'], 'entry_path': p['entry_path']} for p in people] + \
        [{'id': o, 'type': 'org', 'group': LAB_KIND.get(o, 'startup / other'), 'entry_path': ''} for o in orgs if o not in names]
flows = [{'from_org': a, 'to_org': b, 'people': c, 'names': ', '.join(who[(a, b)])} for (a, b), c in moves.most_common()]
# Pool: which other institutions appear in each company's people's OpenAlex affiliation history
pool = list(csv.DictReader(open(os.path.join(H, 'people_pool.csv'))))
COMP = lambda c: canon(c.split(' (')[0]) if 'Toyota' not in c else 'Toyota Research Institute'
feed = collections.Counter(); tot = collections.Counter(); sig = collections.Counter()
for r in pool:
    c = COMP(r['company']); tot[c] += 1; sig[(c, r['still_there_signal'].split(':')[0])] += 1
    seen = set()
    for part in r['openalex_affiliation_years'].split(';'):
        inst = re.sub(r'\s+\d{4}-\d{4}$', '', part.strip()); inst = re.sub(r'\s*\((United States|Germany|United Kingdom|Canada|Switzerland|France)\)', '', inst)
        if not inst: continue
        ci = canon(inst)
        if ci == c or ci in seen or (c.startswith('Google') and ci.startswith('Google')): continue
        seen.add(ci); feed[(c, ci)] += 1
top_comp = [c for c, _ in tot.most_common(8)]
inst_tot = collections.Counter(); [inst_tot.update({i: v}) for (c, i), v in feed.items() if c in top_comp]
top_inst = [i for i, _ in inst_tot.most_common(14)]
feeders = [{'company': c, 'institution': i, 'people': feed[(c, i)], 'company_people': tot[c]} for c in top_comp for i in top_inst]
pool_sum = [{'company': c, 'people': tot[c], 'likely_still_there': sig[(c, 'likely')], 'check': sig[(c, 'check')], 'unknown': sig[(c, 'unknown')]} for c, _ in tot.most_common()]
for f, d in [('talent_people', people), ('talent_nodes', nodes), ('talent_edges', edges), ('talent_flows', flows), ('pool_feeders', feeders), ('pool_summary', pool_sum)]:
    meta = [{'label': 'build_talent_graph.py', 'value': open(os.path.abspath(__file__)).read(), 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': 'people.csv' if f.startswith('talent') else 'people_pool.csv'}]
    json.dump({'rows': d, 'meta': meta}, open(os.path.join(O, f + '.json'), 'w'), ensure_ascii=False)
print(len(people), len(nodes), len(edges), len(flows)); print(flows[:12]); print(top_inst); print(pool_sum[:9])
print(collections.Counter(p['org_now'] for p in people).most_common(12))

# ---- Pool co-authorship network: people linked to the papers that put them in the pool ----
import xml.etree.ElementTree as ET
from importlib.util import spec_from_file_location, module_from_spec
_s = spec_from_file_location('bp', os.path.join(H, 'tools', 'build_pool.py')); bp = module_from_spec(_s); _s.loader.exec_module(bp)
A = '{http://www.w3.org/2005/Atom}'; TITLE = {}
for e in ET.parse(os.path.join(H, 'tools', 'cache', 'arxiv.xml')).getroot().iter(A + 'entry'):
    m = re.search(r'(\d{4}\.\d{4,5})', e.find(A + 'id').text); TITLE[m.group(1)] = ' '.join(e.find(A + 'title').text.split())
AID = lambda u: (re.search(r'(\d{4}\.\d{4,5})', u) or [None, None])[1]
papers = collections.defaultdict(lambda: {'authors': [], 'title': '', 'company': ''})
person_papers_all = {}
for r in pool:
    ids = [AID(u) for u in re.split(r'[;\s]+', r['evidence_url'] + ' ' + r['other_evidence_urls']) if AID(u)]
    ids = list(dict.fromkeys(ids)); person_papers_all.setdefault(r['name'], []).extend(ids)
    for i in ids:
        p = papers[i]; p['authors'].append(r['name'])
        if i in bp.PAPERS: p['company'] = COMP(bp.PAPERS[i][0]); p['title'] = TITLE.get(i, '')
        else:
            p['company'] = p['company'] or COMP(r['company'])
            if not p['title'] and AID(r['evidence_url']) == i: p['title'] = r['evidence_title']
keep = {i for i, p in papers.items() if len(p['authors']) >= 2}
curated = {p['name'] for p in people}
pn, pe = [], []
by_name = collections.defaultdict(list)
for r in pool: by_name[r['name']].append(r)
for name, rs in by_name.items():  # one node per person, even when the pool lists them under two companies
    pp = list(dict.fromkeys(i for r in rs for i in person_papers_all[name] if i in keep))
    own = list(dict.fromkeys(COMP(r['company']) for r in sorted(rs, key=lambda r: -int(r['n_records'] or 1))))
    comps = sorted({papers[i]['company'] for i in pp} | set(own))
    pn.append({'id': name, 'type': 'person', 'company': own[0], 'curated': 'yes' if name in curated else 'no',
               'still_there': rs[0]['still_there_signal'].split(':')[0], 'companies_on_papers': '; '.join(comps), 'bridge': 'yes' if len(comps) > 1 else 'no'})
    if not pp: pe += [{'source': name, 'target': 'org:' + c, 'kind': 'self-reported affiliation'} for c in own]
    pe += [{'source': name, 'target': 'paper:' + i, 'kind': 'co-author'} for i in pp]
for i in sorted(keep):
    p = papers[i]; pn.append({'id': 'paper:' + i, 'type': 'paper', 'company': p['company'], 'curated': '', 'still_there': '',
                              'companies_on_papers': p['title'][:140], 'bridge': f"{len(p['authors'])} pool authors"})
for c in sorted({e['target'][4:] for e in pe if e['target'].startswith('org:')}):
    pn.append({'id': 'org:' + c, 'type': 'org', 'company': c, 'curated': '', 'still_there': '', 'companies_on_papers': '', 'bridge': ''})
for f, d in [('pool_nodes', pn), ('pool_edges', pe)]:
    meta = [{'label': 'build_talent_graph.py', 'value': open(os.path.abspath(__file__)).read(), 'type': 'code', 'lang': 'python'}, {'label': 'Input', 'value': 'people_pool.csv, tools/cache/arxiv.xml'}]
    json.dump({'rows': d, 'meta': meta}, open(os.path.join(O, f + '.json'), 'w'), ensure_ascii=False)
br = [n for n in pn if n.get('bridge') == 'yes']
print('pool net', len(pn), len(pe), 'papers', len(keep), 'bridges', len(br)); print([(n['id'], n['companies_on_papers']) for n in br][:15])
