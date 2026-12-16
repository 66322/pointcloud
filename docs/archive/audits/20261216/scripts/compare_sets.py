import os
from collections import Counter

BASE = r'D:\大论文\cleanup-staging\refs'

def files(root):
    s = set()
    for dp, dn, fn in os.walk(os.path.join(BASE, root)):
        for f in fn:
            s.add(os.path.relpath(os.path.join(dp, f), os.path.join(BASE, root)).replace(os.sep, '/'))
    return s

main = files('main'); r03 = files('codex_claude-research-continuation-r03'); codex = files('codex20261213')
ft = files('deepseek_full-training'); ref = files('deepseek_refactor'); gem = files('gemini')
print('counts main', len(main), 'r03', len(r03), 'codex', len(codex), 'ft', len(ft), 'ref', len(ref), 'gem', len(gem))
for label, s in [('r03-only vs main', r03 - main), ('r03-only vs codex', r03 - codex), ('codex-only vs r03', codex - r03),
                 ('ft-only vs codex', ft - codex), ('codex-only vs ft', codex - ft), ('gemini-only vs main', gem - main),
                 ('main-only vs codex', main - codex)]:
    c = Counter(p.split('/')[0] + '/' + (p.split('/')[1] if '/' in p else '') for p in s)
    print('\n==', label, 'total', len(s))
    for k, v in c.most_common(25):
        print('  ', k, v)

print('\n== r03-only pointcloud_lab modules (not in codex) ==')
print(sorted(p for p in r03 - codex if p.startswith('pointcloud_lab/')))
print('\n== r03 modules also in codex ==')
print(len([p for p in r03 & codex if p.startswith('pointcloud_lab/')]))
print('\n== r03-only records/ ==', len([p for p in r03 - main if p.startswith('records/')]))
print('\n== ft-only vs codex ==')
for p in sorted(ft - codex):
    print('  ', p)
print('\n== codex-only vs ft (top 80) ==')
for p in sorted(codex - ft)[:80]:
    print('  ', p)
print('\n== gemini-only vs main ==')
for p in sorted(gem - main):
    print('  ', p)
