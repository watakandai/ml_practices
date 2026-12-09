"""Merge LinkedIn headlines read from search-engine result snippets (tools/linkedin_snippets.tsv) into people.csv.
LinkedIn itself is never opened or scraped. Idempotent: run after enrich_pool.py."""
import csv, os
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, '..', 'people.csv'); D = '2026-12-09'
L = {n: (u, h) for n, u, h in (l.rstrip('\n').split('\t') for l in open(os.path.join(H, 'linkedin_snippets.tsv')))}
MOVE = {'Caitlin Kalinowski': 'Anthropic (LinkedIn headline; posted that she resigned from OpenAI)',
        'Danijar Hafner': 'Embo (Founder & CEO; robotics startup, per LinkedIn posts)',
        'Alhussein Fawzi': 'Hiverge (co-founder; left Google DeepMind)',
        'Bernardino Romera-Paredes': 'Hiverge (co-founder; left Google DeepMind)',
        'Eric Jang': "left 1X (stepped back to study frontier AI, per a 1X colleague's LinkedIn post)",
        'Theophile Gervet': 'Genesis AI (co-founder and president)',
        'Joel Jang': 'Dream Labs (co-founder; left NVIDIA GEAR)'}
rows = list(csv.DictReader(open(P))); F = list(rows[0].keys())
F += [c for c in ['linkedin_headline', 'linkedin_headline_source', 'linkedin_checked_on'] if c not in F]
for r in rows:
    n = r['name']; u, h = L.get(n, ('', ''))
    r['linkedin_headline'] = h or 'not found in search results'
    r['linkedin_headline_source'] = f'search-engine snippet of {u or "LinkedIn posts"} (found {D}; not opened)' if h else ''
    r['linkedin_checked_on'] = D
    if u and '/in/' in u and not r.get('linkedin'): r['linkedin'] = u
    if n in MOVE and f'LinkedIn {D}' not in r['career_update']:
        old = r['org_now']; r['org_now'] = MOVE[n]
        r['career_update'] = (r['career_update'] + ' | ' if r['career_update'] else '') + f'LinkedIn {D}: {h} (was listed: {old})'
        r['career_update_source'] = (r['career_update_source'] + ' | ' if r['career_update_source'] else '') + f'{u or "LinkedIn post"} (found {D})'
        r['confidence'] = r['confidence'].replace('CONFLICT (see career_update); ', '')
        if not r['confidence'].startswith('V (org'): r['confidence'] = 'V (org: see career_update_source); ' + r['confidence']
w = csv.DictWriter(open(P, 'w', newline=''), fieldnames=F); w.writeheader(); w.writerows(rows)
print(sum(r['linkedin_headline'] != 'not found in search results' for r in rows), 'headlines;', sum(bool(r['linkedin']) for r in rows), 'LinkedIn URLs')
