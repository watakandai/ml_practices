"""Enrich people_pool.csv and people.csv with dated, cited profile data.

1. OpenAlex author record: last known institution + affiliation years (is the person still there?).
2. ORCID public record: the person's own listed websites (homepage, GitHub, LinkedIn, Scholar, X) and
   employment history with dates.
3. Homepage scan: GitHub, CV/resume, Scholar and X links found on the homepage (only hosts the network allows).
Every added value carries the URL it came from and the date it was retrieved.
Usage: python enrich_pool.py [--refresh]
"""
import csv, json, os, re, sys, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_pool import ROOT, get, key

UA = {'User-Agent': 'research-notes-script/1.0', 'Accept': 'application/json'}
LINK_KINDS = [('github', r'github\.com/(?!orgs/|sponsors/)[A-Za-z0-9-]+/?$'), ('scholar', r'scholar\.google\.'), ('linkedin', r'linkedin\.com/in/'),
              ('x', r'(twitter|x)\.com/[A-Za-z0-9_]+/?$'), ('cv', r'(^|[/_-])(cv|resume|vita)(?![a-z])[^/]*\.pdf$|/(cv|resume)/?$')]

def classify(url):
    for kind, rx in LINK_KINDS:
        if re.search(rx, url.split('?')[0], re.I): return kind
    return 'homepage'

def openalex_authors(ids, refresh):
    out = {}
    for i in range(0, len(ids), 50):
        chunk = ids[i:i + 50]
        q = {'filter': 'openalex_id:' + '|'.join(chunk), 'per-page': 50, 'select': 'id,orcid,last_known_institutions,affiliations,summary_stats,works_count'}
        raw, got = get('https://api.openalex.org/authors?' + urllib.parse.urlencode(q), f'oa_authors_{i // 50}.json', refresh)
        for a in json.loads(raw).get('results', []):
            aid = a['id'].split('/')[-1]
            hist = sorted(((x['institution']['display_name'], min(x['years']), max(x['years'])) for x in a.get('affiliations') or [] if x.get('years')), key=lambda t: -t[2])
            out[aid] = dict(openalex_current_institution='; '.join(x['display_name'] for x in a.get('last_known_institutions') or []),
                            openalex_affiliation_years='; '.join(f'{n} {lo}-{hi}' for n, lo, hi in hist[:4]),
                            h_index=(a.get('summary_stats') or {}).get('h_index', ''), works_count=a.get('works_count', ''),
                            openalex_source=f'https://openalex.org/{aid}', openalex_retrieved_on=got,
                            orcid=(a.get('orcid') or '').split('/')[-1])
    return out

def orcid_record(oid, refresh):
    raw, got = get(f'https://pub.orcid.org/v3.0/{oid}/record', f'orcid_{oid}.json', refresh, UA)
    r = json.loads(raw or b'{}'); person = r.get('person') or {}
    urls = [u['url']['value'] for u in ((person.get('researcher-urls') or {}).get('researcher-url') or []) if u.get('url')]
    emps = []
    for g in ((r.get('activities-summary') or {}).get('employments') or {}).get('affiliation-group') or []:
        for s in g.get('summaries') or []:
            e = s.get('employment-summary') or {}
            y = lambda d: ((d or {}).get('year') or {}).get('value', '') if d else ''
            emps.append((y(e.get('start-date')), y(e.get('end-date')) or 'present', (e.get('organization') or {}).get('name', ''), e.get('role-title') or ''))
    emps.sort(key=lambda t: t[0] or '0', reverse=True)
    return urls, '; '.join(f'{o}{" (" + r + ")" if r else ""} {s}-{e}' for s, e, o, r in emps[:4]), f'https://orcid.org/{oid}', got

def scan_homepage(url, refresh):
    u = url if url.startswith('http') else 'https://' + url
    try: raw, got = get(u, 'home_' + re.sub(r'\W+', '_', u)[:120] + '.html', refresh, {'User-Agent': 'Mozilla/5.0'}, tries=1)
    except SystemExit: return {}, 'not reachable (host not allowed or down)'
    html = raw.decode('utf-8', 'ignore'); found = {}
    for h in re.findall(r'href=["\']([^"\'#]+)', html):
        h = urllib.parse.urljoin(u, h); k = classify(h)
        if k != 'homepage' and k not in found: found[k] = h.split('?')[0] if k in ('x', 'linkedin') else h
    return found, got

def main():
    refresh = '--refresh' in sys.argv
    pool = list(csv.DictReader(open(os.path.join(ROOT, 'people_pool.csv'))))
    oa = openalex_authors(sorted({r['openalex_id'] for r in pool if r['openalex_id']}), refresh)
    by_name = {}
    for r in pool:
        r.update(oa.get(r['openalex_id'], {}) | {'orcid': r['orcid'] or oa.get(r['openalex_id'], {}).get('orcid', '')})
        by_name.setdefault(key(r['name']), r)
    KW = {'Google DeepMind': 'google', 'NVIDIA': 'nvidia', 'Toyota': 'toyota', 'Amazon': 'amazon', 'Physical Intelligence': 'physical intelligence'}
    today = __import__('datetime').date.today()
    for r in pool:
        kw = next((v for k, v in KW.items() if r['company'].startswith(k)), r['company'].split()[0].lower())
        d = r['evidence_date'][:10]; age = (today - __import__('datetime').date.fromisoformat(d)).days // 30 if d else ''
        r['months_since_evidence'] = age
        if kw in r.get('openalex_current_institution', '').lower(): r['still_there_signal'] = 'likely: OpenAlex latest institution matches'
        elif r['strength'] == 'self-reported affiliation' and d >= f'{today.year}-01-01': r['still_there_signal'] = f'likely: self-reported on a {d} paper'
        elif r.get('openalex_current_institution'): r['still_there_signal'] = f'check: last company evidence {d}; OpenAlex latest is {r["openalex_current_institution"][:60]}'
        else: r['still_there_signal'] = f'unknown: last company evidence {d}'
    for n, r in enumerate(pool):
        if not r['orcid']: continue
        urls, emp, src, got = orcid_record(r['orcid'], refresh)
        r.update(orcid_employment=emp, links_source=src, links_retrieved_on=got)
        for u in urls: r.setdefault(classify(u), u)
        if n % 50 == 0: print('orcid', n)
    for r in pool:
        if r.get('homepage'):
            found, got = scan_homepage(r['homepage'], refresh)
            for k, v in found.items():
                if not r.get(k): r[k] = v
            r['homepage_scanned_on'] = got
    cols = list(pool[0].keys()) + [c for c in ['still_there_signal', 'months_since_evidence', 'openalex_current_institution', 'openalex_affiliation_years', 'h_index', 'works_count', 'openalex_source',
           'openalex_retrieved_on', 'orcid_employment', 'homepage', 'github', 'cv', 'scholar', 'linkedin', 'x', 'links_source', 'links_retrieved_on',
           'homepage_scanned_on'] if c not in pool[0]]
    with open(os.path.join(ROOT, 'people_pool.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader(); w.writerows(pool)
    cur = list(csv.DictReader(open(os.path.join(ROOT, 'people.csv'))))
    links = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'curated_links.json')))
    FL = 'https://frontierlist.com/robotics-talent-density'; TW = 'https://x.com/chrisbarber/status/2014053641615974517'
    CITED = {'Karol Hausman': 'https://techcrunch.com/2026/01/30/physical-intelligence-stripe-veteran-lachy-grooms-latest-bet-is-building-silicon-valleys-buzziest-robot-brains',
             'Pete Florence': 'https://siliconangle.com/2026/06/04/generalist-ai-raises-400m-2b-valuation-build-general-intelligence-real-world/',
             'Carolina Parada': 'https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/',
             'Chengshu Li': 'https://the-decoder.com/openai-is-quietly-rebuilding-its-robotics-team-and-may-be-eyeing-humanoid-systems/',
             'Madeleine Udell': 'https://web.stanford.edu/~udell/doc/udell26optimus.pdf', 'Pushmeet Kohli': 'https://deepmind.google/blog/alphaevolve-impact/'}
    for n in ['Brian Ichter', 'Lachy Groom', 'Sergey Levine', 'Chelsea Finn']: CITED[n] = CITED['Karol Hausman']
    for n in ['Andy Zeng', 'Andrew Barry']: CITED[n] = CITED['Pete Florence']
    add = ['openalex_current_institution', 'openalex_affiliation_years', 'orcid_employment', 'openalex_source', 'links_source', 'links_retrieved_on']
    for r in cur:
        m = by_name.get(key(r['name']), {}); src = []
        for c in add: r[c] = m.get(c, '')
        if r['name'] in CITED: src.append(CITED[r['name']] + ' (retrieved 2026-12-08)')
        if r['confidence'].startswith('V') and ('frontierlist' in r['confidence'] or 'founder' in r['confidence'] or r['name'] not in CITED):
            src.append((FL.replace('robotics-talent-density', 'neolabs') if r['org_now'] in ('Ricursive', 'Periodic Labs') else FL) + ' (posted 2026-09-24 / 2026-10-02; retrieved 2026-12-09)')
        if r.get('x_handle'): src.append(TW + ' (posted 2026-01-21; retrieved 2026-12-09)')
        r['claim_sources'] = ' | '.join(src) or 'background knowledge only: not yet cited, verify'
        L = links.get(r['name'], {})
        for k in ['homepage', 'github', 'cv', 'linkedin', 'projects']: r[k] = L.get(k, m.get(k, ''))
        r['scholar'] = m.get('scholar', '')
        r['links_source'] = L.get('src', r['links_source']); r['links_retrieved_on'] = L.get('found_on', r['links_retrieved_on'])
        r['career_update'] = L.get('update', ''); r['career_update_source'] = (L.get('update_src', '') + f" (found {L['found_on']})") if L.get('update_src') else ''
        if r.get('homepage'):
            found, got = scan_homepage(r['homepage'], refresh)
            lab = re.search(r'rpl\.cs\.utexas|scalingintelligence|locomotion\.csail|tri\.global|huggingface\.co', r['homepage'])
            for k, v in found.items():
                if k == 'github' and any(o.lower() in v.lower() for o in L.get('org_github', [])): r['projects'] = (r.get('projects', '') + ' ; ' if r.get('projects') else '') + v + ' (lab/org GitHub)'
                elif lab and k == 'github': r['projects'] = (r.get('projects', '') + ' ; ' if r.get('projects') else '') + v + ' (lab/org GitHub)'
                elif lab and k == 'x': continue
                elif k in ('github', 'cv', 'scholar', 'linkedin', 'x') and not r.get(k): r[k] = v + f' (from homepage, {got})'
            r['homepage_scanned_on'] = got
    ccols = [c for c in cur[0].keys()]
    with open(os.path.join(ROOT, 'people.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=ccols); w.writeheader(); w.writerows(cur)
    stat = lambda rows, c: sum(bool(r.get(c)) for r in rows)
    for c in ['openalex_current_institution', 'orcid_employment', 'homepage', 'github', 'cv', 'scholar', 'linkedin', 'x', 'career_update']:
        print(f'{c:30} pool {stat(pool, c):4}/{len(pool)}   curated {stat(cur, c):3}/{len(cur)}')

if __name__ == '__main__': main()
