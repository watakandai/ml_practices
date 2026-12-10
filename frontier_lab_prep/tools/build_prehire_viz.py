"""Build viz/prehire_people.json: one row per pool person with their signature pre-hire led paper (if any), for the dashboard."""
import csv, json, os
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
opt = {r['name']: r for r in csv.DictReader(open(os.path.join(H, 'pool_options.csv')))}
gh = {r['name']: r for r in csv.DictReader(open(os.path.join(H, 'pool_github.csv'))) if r['github'] and r['match'].split()[0] in ('confirmed', 'likely')}
rows = []
for p in csv.DictReader(open(os.path.join(H, 'pool_projects.csv'))):
    o = opt.get(p['name'], {})
    rows.append({'name': p['name'], 'company': p['company'].replace(' (AlphaEvolve / OR)', ' AlphaEvolve/OR').split(' (')[0], 'h_index': int(p['h_index'] or 0), 'join_year': p['join_year'],
                 'led_before': 'yes' if o else 'no', 'theme': o.get('theme', ''), 'cheap_lever': o.get('cheap_lever', ''),
                 'title': o.get('title', ''), 'year': o.get('year', ''), 'citations': int(o.get('citations') or 0), 'url': o.get('url', ''),
                 'github': gh.get(p['name'], {}).get('github', ''), 'gh_match': gh.get(p['name'], {}).get('match', '').split(' ')[0], 'gh_stars': int(gh.get(p['name'], {}).get('top_stars') or 0)})
meta = [{'label': 'build_prehire_viz.py', 'value': open(os.path.abspath(__file__)).read(), 'type': 'code', 'lang': 'python'},
        {'label': 'Input', 'value': 'pool_projects.csv, pool_options.csv (tools/pool_projects.py → tools/analyze_pool_projects.py; OpenAlex works API, retrieved 2026-12-09); pool_github.csv (tools/github_lookup.py; GitHub search API, retrieved 2026-12-10; confirmed and likely matches only)'}]
json.dump({'rows': rows, 'meta': meta}, open(os.path.join(H, 'viz', 'prehire_people.json'), 'w'), ensure_ascii=False)
print(len(rows), sum(r['led_before'] == 'yes' for r in rows))
