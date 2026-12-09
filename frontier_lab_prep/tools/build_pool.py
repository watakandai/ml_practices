"""Build people_pool.csv: researchers at robotics/OR frontier labs from public paper records.

Sources (no LinkedIn): arXiv author lists of each lab's flagship papers (matched to OpenAlex
authors through the arXiv DOI), and OpenAlex raw affiliation strings (what authors wrote on their
own papers, 2024-). Every row cites its source URL, the source's date, and the retrieval date.
Add papers to PAPERS or companies to AFFIL to grow the pool. Then run enrich_pool.py.
Usage: python build_pool.py [--refresh]
"""
import csv, datetime, json, os, re, sys, time, unicodedata, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, 'cache'); os.makedirs(CACHE, exist_ok=True)
PAPERS = {  # arXiv id -> (company, how strongly authorship implies employment)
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
AFFIL = {  # company -> (phrase searched in OpenAlex raw affiliations, regex of false positives to drop)
    'Physical Intelligence': ('Physical Intelligence', r'Max Planck|MPI|Stuttgart|Sitti|Department'),
    'Skild AI': ('Skild', None), 'Generalist AI': ('Generalist AI', None), 'Dyna Robotics': ('Dyna Robotics', None),
    'Figure AI': ('Figure AI', None), '1X': ('1X Technologies', None),
    'Genesis AI': ('Genesis AI', r'Project Genesis|Futong'), 'Walden Robotics': ('Walden Robotics', None),
    'Periodic Labs': ('Periodic Labs', None), 'Covariant': ('Covariant', None),
    'Amazon FAR': ('Frontier AI & Robotics', None), 'Sunday Robotics': ('Sunday Robotics', None),
    'The Bot Company': ('The Bot Company', None), 'Field AI': ('Field AI', None), 'Ricursive': ('Ricursive', None),
}

def get(url, name, refresh=False, headers=None, tries=5):
    """Fetch with a file cache; returns (bytes, retrieval date of the cached copy)."""
    p = os.path.join(CACHE, name)
    if refresh or not os.path.exists(p):
        for i in range(tries):
            try: data = urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60).read(); break
            except urllib.error.HTTPError as e:
                if e.code == 404: data = b'{}'; break
                print('retry', name, e); time.sleep(5 * (i + 1) * (tries > 1))
            except Exception as e: print('retry', name, str(e)[:80]); time.sleep(5 * (i + 1) * (tries > 1))
        else: raise SystemExit('failed: ' + url)
        open(p, 'wb').write(data); time.sleep(1)
    return open(p, 'rb').read(), datetime.date.fromtimestamp(os.path.getmtime(p)).isoformat()

def key(n): return re.sub(r'[^a-z ]', '', unicodedata.normalize('NFKD', n).encode('ascii', 'ignore').decode().lower()).strip()
def oa_id(a): return ((a.get('author') or {}).get('id') or '').split('/')[-1]
def orcid(a): return ((a.get('author') or {}).get('orcid') or '').split('/')[-1]

def arxiv(refresh):
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    raw, got = get('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'id_list': ','.join(PAPERS), 'max_results': 100}), 'arxiv.xml', refresh)
    for e in ET.fromstring(raw).findall('a:entry', ns):
        aid = e.find('a:id', ns).text.split('/')[-1].split('v')[0]; comp, strength = PAPERS[aid]
        title = ' '.join(e.find('a:title', ns).text.split())
        w, _ = get(f'https://api.openalex.org/works/doi:10.48550/arXiv.{aid}?select=authorships', f'oa_arxiv_{aid}.json', refresh)
        oa = {key(a['author']['display_name']): a for a in (json.loads(w).get('authorships') or []) if a.get('author')}
        for a in e.findall('a:author', ns):
            n = a.find('a:name', ns).text; m = oa.get(key(n), {})
            yield dict(name=n, company=comp, source_type='arXiv author list', strength=strength, title=title[:90],
                       source_url=f'https://arxiv.org/abs/{aid}', source_date=e.find('a:published', ns).text[:10],
                       retrieved_on=got, openalex_id=oa_id(m), orcid=orcid(m), affil_text='')

def openalex(refresh):
    for comp, (phrase, bad) in AFFIL.items():
        cursor, page = '*', 0
        while cursor and page < 10:
            q = {'filter': f'raw_affiliation_strings.search:"{phrase}",from_publication_date:2024-01-01', 'per-page': 200,
                 'cursor': cursor, 'select': 'id,doi,title,publication_date,authorships'}
            raw, got = get('https://api.openalex.org/works?' + urllib.parse.urlencode(q), f'oa_{key(comp).replace(" ", "_")}_{page}.json', refresh)
            d = json.loads(raw)
            for w in d['results']:
                for a in w['authorships']:
                    ra = ' ; '.join(a.get('raw_affiliation_strings') or [])
                    if a.get('author') and phrase.lower() in ra.lower() and not (bad and re.search(bad, ra)):
                        yield dict(name=a['author']['display_name'], company=comp, source_type='OpenAlex self-reported affiliation',
                                   strength='self-reported affiliation', title=(w['title'] or '')[:90], source_url=w.get('doi') or w['id'],
                                   source_date=w['publication_date'], retrieved_on=got, openalex_id=oa_id(a), orcid=orcid(a), affil_text=ra[:120])
            cursor, page = d['meta'].get('next_cursor'), page + 1

COLS = ['name', 'company', 'in_curated_list', 'strength', 'n_records', 'evidence_title', 'evidence_url', 'evidence_date',
        'evidence_affiliation_text', 'other_evidence_urls', 'evidence_retrieved_on', 'openalex_id', 'orcid']

def main():
    refresh = '--refresh' in sys.argv
    curated = {key(r['name']) for r in csv.DictReader(open(os.path.join(ROOT, 'people.csv')))}
    pool = {}
    for r in list(arxiv(refresh)) + list(openalex(refresh)):
        k = (key(r['name']), r['company'])
        p = pool.setdefault(k, dict(name=r['name'], company=r['company'], strength=r['strength'], n_records=0, urls=[], best=None, openalex_id='', orcid=''))
        p['n_records'] += 1; p['urls'].append(r['source_url'])
        p['openalex_id'] = p['openalex_id'] or r['openalex_id']; p['orcid'] = p['orcid'] or r['orcid']
        if r['strength'] == 'self-reported affiliation': p['strength'] = r['strength']
        if p['best'] is None or r['source_date'] > p['best']['source_date']: p['best'] = r
    rows = []
    for p in sorted(pool.values(), key=lambda p: (p['company'], -p['n_records'], p['name'])):
        b = p['best']
        rows.append(dict(name=p['name'], company=p['company'], in_curated_list='Y' if key(p['name']) in curated else '', strength=p['strength'],
                         n_records=p['n_records'], evidence_title=b['title'], evidence_url=b['source_url'], evidence_date=b['source_date'],
                         evidence_affiliation_text=b['affil_text'], other_evidence_urls=' '.join(sorted(set(p['urls']) - {b['source_url']})[:3]),
                         evidence_retrieved_on=b['retrieved_on'], openalex_id=p['openalex_id'], orcid=p['orcid']))
    with open(os.path.join(ROOT, 'people_pool.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows: by[r['company']] = by.get(r['company'], 0) + 1
    print(len(rows), 'rows;', sum(bool(r['openalex_id']) for r in rows), 'with OpenAlex id;', sum(bool(r['orcid']) for r in rows), 'with ORCID')
    for k, v in sorted(by.items(), key=lambda x: -x[1]): print(f'  {v:4} {k}')

if __name__ == '__main__': main()
