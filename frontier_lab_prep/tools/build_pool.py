"""Build people_pool.csv: researchers at robotics/OR frontier labs from public paper records.

Sources (no LinkedIn): arXiv author lists of each lab's flagship papers, and OpenAlex raw
affiliation strings (what authors wrote on their own papers, 2024-). Add papers to PAPERS or
companies to AFFIL to grow the pool. Usage: python build_pool.py [--refresh]
"""
import csv, json, os, re, sys, time, unicodedata, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)
# arXiv id -> (company, how strongly authorship implies employment)
PAPERS = {
    '2410.24164': ('Physical Intelligence', 'company paper'), '2504.16054': ('Physical Intelligence', 'company paper'),
    '2511.14759': ('Physical Intelligence', 'company paper'), '2501.09747': ('Physical Intelligence', 'mixed (PI + academia)'),
    '2502.19417': ('Physical Intelligence', 'mixed (PI + academia)'), '2506.07339': ('Physical Intelligence', 'company paper'),
    '2505.23705': ('Physical Intelligence', 'company paper'),
    '2503.20020': ('Google DeepMind Robotics', 'company paper'), '2510.03342': ('Google DeepMind Robotics', 'company paper'),
    '2512.10675': ('Google DeepMind Robotics', 'company paper (evaluation)'), '2607.29172': ('Google DeepMind Robotics', 'mixed'),
    '2503.14734': ('NVIDIA GEAR', 'company paper'),
    '2507.05331': ('Toyota Research Institute (some now Walden Robotics)', 'company paper'),
    '2602.01067': ('Toyota Research Institute (some now Walden Robotics)', 'mixed'),
    '2606.02194': ('Toyota Research Institute (some now Walden Robotics)', 'mixed'),
    '2506.13131': ('Google DeepMind (AlphaEvolve / OR)', 'company paper'),
    '2608.16884': ('Google DeepMind (AlphaEvolve / OR)', 'mixed (applications)'), '2606.00131': ('Google DeepMind (AlphaEvolve / OR)', 'mixed (applications)'),
    '2605.14718': ('Google DeepMind (AlphaEvolve / OR)', 'mixed (applications)'), '2601.21096': ('Google DeepMind (AlphaEvolve / OR)', 'mixed (applications)'),
}
# company -> (phrase searched in OpenAlex raw affiliations, regex of false positives to drop)
AFFIL = {
    'Physical Intelligence': ('Physical Intelligence', r'Max Planck|MPI|Stuttgart|Sitti|Department'),
    'Skild AI': ('Skild', None), 'Generalist AI': ('Generalist AI', None), 'Dyna Robotics': ('Dyna Robotics', None),
    'Figure AI': ('Figure AI', None), '1X': ('1X Technologies', None),
    'Genesis AI': ('Genesis AI', r'Project Genesis|Futong'), 'Walden Robotics': ('Walden Robotics', None),
    'Periodic Labs': ('Periodic Labs', None), 'Covariant': ('Covariant', None),
    'Amazon FAR': ('Frontier AI & Robotics', None), 'Sunday Robotics': ('Sunday Robotics', None),
    'The Bot Company': ('The Bot Company', None), 'Field AI': ('Field AI', None), 'Ricursive': ('Ricursive', None),
}

def get(url, name, refresh):
    p = os.path.join(CACHE, name)
    if refresh or not os.path.exists(p):
        for i in range(4):
            try: data = urllib.request.urlopen(url, timeout=60).read(); break
            except Exception as e: print('retry', name, e); time.sleep(5 * (i + 1))
        else: raise SystemExit('failed: ' + url)
        open(p, 'wb').write(data); time.sleep(3)
    return open(p, 'rb').read()

def key(n): return re.sub(r'[^a-z ]', '', unicodedata.normalize('NFKD', n).encode('ascii', 'ignore').decode().lower()).strip()

def arxiv(refresh):
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    x = ET.fromstring(get('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'id_list': ','.join(PAPERS), 'max_results': 100}), 'arxiv.xml', refresh))
    for e in x.findall('a:entry', ns):
        aid = e.find('a:id', ns).text.split('/')[-1].split('v')[0]; comp, strength = PAPERS[aid]
        title = ' '.join(e.find('a:title', ns).text.split())
        for a in e.findall('a:author', ns):
            yield dict(name=a.find('a:name', ns).text, company=comp, source='arXiv author', strength=strength,
                       evidence=f'{title[:80]} (arXiv {aid})', last_seen=e.find('a:published', ns).text[:10])

def openalex(refresh):
    for comp, (phrase, bad) in AFFIL.items():
        cursor, page = '*', 0
        while cursor and page < 10:
            q = {'filter': f'raw_affiliation_strings.search:"{phrase}",from_publication_date:2024-01-01', 'per-page': 200,
                 'cursor': cursor, 'select': 'title,publication_date,authorships'}
            d = json.loads(get('https://api.openalex.org/works?' + urllib.parse.urlencode(q), f'oa_{key(comp).replace(" ", "_")}_{page}.json', refresh))
            for w in d['results']:
                for a in w['authorships']:
                    raw = ' ; '.join(a.get('raw_affiliation_strings') or [])
                    if phrase.lower() in raw.lower() and not (bad and re.search(bad, raw)):
                        yield dict(name=a['author']['display_name'], company=comp, source='OpenAlex affiliation', strength='self-reported affiliation',
                                   evidence=f'{(w["title"] or "")[:80]} | affil: {raw[:80]}', last_seen=w['publication_date'])
            cursor, page = d['meta'].get('next_cursor'), page + 1

def main():
    refresh = '--refresh' in sys.argv
    curated = {key(r['name']) for r in csv.DictReader(open(os.path.join(ROOT, 'people.csv')))}
    pool = {}
    for r in list(arxiv(refresh)) + list(openalex(refresh)):
        k = (key(r['name']), r['company'])
        if k not in pool: pool[k] = dict(r, n_records=0, sources=set())
        p = pool[k]; p['n_records'] += 1; p['sources'].add(r['source'])
        if r['last_seen'] > p['last_seen']: p.update(evidence=r['evidence'], last_seen=r['last_seen'])
        if r['strength'] == 'self-reported affiliation' or p['strength'].startswith('mixed'): p['strength'] = r['strength'] if p['strength'].startswith('mixed') else p['strength']
    rows = sorted(pool.values(), key=lambda p: (p['company'], -p['n_records'], p['name']))
    cols = ['name', 'company', 'in_curated_list', 'n_records', 'sources', 'strength', 'last_seen', 'evidence']
    with open(os.path.join(ROOT, 'people_pool.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for p in rows: w.writerow(dict({c: p.get(c, '') for c in cols}, sources='; '.join(sorted(p['sources'])), in_curated_list='Y' if key(p['name']) in curated else ''))
    by = {}
    for p in rows: by[p['company']] = by.get(p['company'], 0) + 1
    print(len(rows), 'rows,', len({key(p['name']) for p in rows}), 'unique people'); [print(f'  {v:4} {k}') for k, v in sorted(by.items(), key=lambda x: -x[1])]

if __name__ == '__main__': main()
