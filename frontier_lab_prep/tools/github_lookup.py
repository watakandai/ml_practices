"""Find pool people's GitHub accounts and top repositories through GitHub's search API (the only GitHub API this session allows).
A name search alone is ambiguous, so an account is 'confirmed' only when one of its repositories matches a distinctive word
from that person's own led-paper titles; otherwise it is kept as 'candidate'. Output: pool_github.csv. Run after pool_projects.py."""
import csv, json, os, re, subprocess, time, datetime, collections
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); C = os.path.join(H, 'tools', 'cache', 'gh'); os.makedirs(C, exist_ok=True)
TODAY = datetime.date.today().isoformat()
STOP = set('learning robot robots robotic robotics using with from via towards toward model models network networks neural deep based data large scale policy policies control system systems analysis method methods approach efficient general generalist human visual vision language task tasks multi real world time online dynamic dynamics planning motion object objects training'.split())

def search(kind, q, **kw):
    f = os.path.join(C, re.sub(r'[^A-Za-z0-9]+', '_', f'{kind}_{q}')[:150] + '.json')
    if os.path.exists(f): return json.load(open(f))
    for attempt in [kw, {'per_page': 10}]:  # second try: a lighter query (no star sort) for accounts the search keeps timing out on
        args = ['gh', 'api', '-X', 'GET', f'search/{kind}', '-f', f'q={q}'] + sum([['-f', f'{k}={v}'] for k, v in attempt.items()], [])
        for t in range(2):
            r = subprocess.run(args, capture_output=True, text=True)
            if r.returncode == 0: d = json.loads(r.stdout); json.dump(d, open(f, 'w')); time.sleep(2.1); return d
            print('ERR', q, r.stderr.strip()[:160], flush=True)
            if re.search(r'HTTP 5\d\d', r.stderr): time.sleep(5); continue  # server error
            if 'rate limit' in r.stderr.lower() or '403' in r.stderr or '429' in r.stderr: time.sleep(60); continue
            break  # bad query: do not retry
    d = {'items': [], 'error': 'search failed (GitHub server error)'}; json.dump(d, open(f, 'w')); return d  # record so reruns skip it

def norm(s): return re.sub(r'[^a-z0-9]', '', (s or '').lower())

def tokens(titles):
    t, heads = set(), set()
    for s in titles:
        head = s.split(':')[0] if ':' in s else ''
        if head and len(head) <= 30: heads.add(re.sub(r'[^a-z0-9]', '', head.lower()))  # project name, e.g. "OC-SORT", "Eureka"
        t |= {norm(w) for w in re.findall(r'[a-z][a-z0-9\-]{5,}', s.lower()) if w not in STOP}
    return {x for x in t if len(x) >= 6}, {x for x in heads if len(x) >= 4}

def norm(s): return re.sub(r'[^a-z0-9]', '', (s or '').lower())
def norm_words(s): return re.sub(r'[^a-z0-9 ]', '', (s or '').lower())

works = collections.defaultdict(list)
for w in csv.DictReader(open(os.path.join(H, 'pool_works.csv'))): works[w['name']].append(w['title'])
df = collections.Counter(x for ts in works.values() for x in set().union(*tokens(ts)))  # how many people use each word
pool = {r['name']: r for r in csv.DictReader(open(os.path.join(H, 'people_pool.csv')))}
cur = {r['name']: r.get('github', '') for r in csv.DictReader(open(os.path.join(H, 'people.csv')))}
rows = []
for name, pr in list(pool.items())[:int(os.environ.get('N', 10**6))]:
    known = (pr.get('github') or cur.get(name) or '').rstrip('/')
    logins = [known.split('/')[-1]] if 'github.com/' in known else []
    if not logins: logins = [u['login'] for u in search('users', 'fullname:"%s" type:user' % (' '.join(reversed(name.split(', '))) if ', ' in name else name).replace('"', ''))['items'][:3]]
    print(len(rows), name, flush=True)
    words, heads = tokens(works.get(name, [])); best = None
    words = {x for x in words | heads if df[x] <= 3}  # only words few people in the pool use: distinctive for this person
    for lg in logins:
        repos = search('repositories', f'user:{lg} fork:false', sort='stars', per_page=30)['items']
        hit = [r for r in repos if any(t in norm(r['name']) or (len(norm(r['name'])) >= 6 and norm(r['name']) in t) for t in words)
               or any(re.search(rf'\b{re.escape(h)}\b', norm_words(r.get('description'))) for h in heads & words)]
        status = 'confirmed (homepage link)' if known else 'confirmed (repo matches own paper)' if hit else 'likely (only account with that name)'
        cand = {'login': lg, 'status': status, 'repos': repos, 'hit': hit}
        if best is None or (hit and not best['hit']): best = cand
    if not best: continue
    if not best['hit'] and len(logins) > 1: best = {'login': '', 'status': f'ambiguous ({len(logins)}+ accounts share the name)', 'repos': [], 'hit': []}
    top = sorted(best['repos'], key=lambda r: -r['stargazers_count'])[:3]
    rows.append({'name': name, 'company': pr['company'], 'github': f"https://github.com/{best['login']}" if best['login'] else '', 'match': best['status'],
                 'n_name_matches': len(logins), 'matched_repos': ' | '.join(f"{r['full_name']} ({r['stargazers_count']}★)" for r in best['hit'][:3]),
                 'top_repos': ' | '.join(f"{r['full_name']} ({r['stargazers_count']}★)" for r in top),
                 'top_stars': top[0]['stargazers_count'] if top else 0, 'source': f'GitHub search API, retrieved {TODAY}'})
w = csv.DictWriter(open(os.path.join(H, 'pool_github.csv'), 'w', newline=''), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(pool), 'people;', collections.Counter(r['match'] for r in rows))
