import subprocess, io, json, os, sys
MIR = r'D:\大论文\pointcloud-backup-20261216\mirror\pointcloud.git'
def g(*args):
    r = subprocess.run(['git','--git-dir',MIR]+list(args), capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0: raise RuntimeError(r.stderr[:400])
    return r.stdout
# all commits reachable from refs/heads
raw = g('log','--all','--format=%H|%P|%ct|%ci|%an|%s')
commits = {}
for line in raw.splitlines():
    parts = line.split('|',5)
    if len(parts) < 6: continue
    h, parents, ct, ci, an, subj = parts
    commits[h] = {'parents': parents.split() if parents else [], 'ct': int(ct), 'ci': ci, 'an': an, 'subj': subj}
# branch tips
tips = {}
for line in g('for-each-ref','--format=%(refname:short)|%(objectname)','refs/heads').splitlines():
    b, sha = line.split('|')
    tips[b] = sha
# reachability memo
reach = {}
def ancestors(sha):
    if sha in reach: return reach[sha]
    seen = set()
    stack = [sha]
    while stack:
        c = stack.pop()
        if c in seen: continue
        seen.add(c)
        stack.extend(commits.get(c,{}).get('parents',[]))
    reach[sha] = seen
    return seen
for b, s in tips.items(): ancestors(s)
main = tips['main']
mainreach = reach[main]
result = {}
for b, s in tips.items():
    r = reach[s]
    contains = sorted([o for o,os_ in tips.items() if o!=b and os_ in r])
    ahead = sorted(r - mainreach, key=lambda c: commits[c]['ct'])
    behind = sorted(mainreach - r, key=lambda c: commits[c]['ct'])
    # truly unique: not reachable from any other branch tip
    other_reach = set()
    for o, os_ in tips.items():
        if o != b: other_reach |= reach[os_]
    uniq = sorted(r - other_reach, key=lambda c: commits[c]['ct'])
    result[b] = {'sha': s, 'contains_tips': contains, 'ahead_main': len(ahead), 'behind_main': len(behind),
                 'ahead_commits': [{'sha':c, **{k:commits[c][k] for k in ('ci','an','subj')}} for c in ahead],
                 'unique_commits': [{'sha':c, **{k:commits[c][k] for k in ('ci','an','subj')}} for c in uniq]}
out = {'main': main, 'branches': result}
json.dump(out, io.open(r'D:\大论文\cleanup-staging\branch-analysis\branch_graph.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
# readable
lines=[]
order = ['main','gemini','codex20261213','deepseek/refactor','deepseek/full-training','codex/next-stage-code-dev-r01','codex/research-model-dev-r02','codex/claude-research-continuation-r03','codex/redesign-202612-implementation','codex/redesign-202612-mechanisms','recovery/claude-applied-20261204','recovery/claude-local-20261204']+[b for b in sorted(tips) if b.startswith('survey/')]
for b in order:
    d=result[b]
    lines.append(f"## {b}\n- sha: `{d['sha']}`\n- ahead main: {d['ahead_main']} | behind main: {d['behind_main']}")
    lines.append(f"- contains branch tips: {', '.join(d['contains_tips']) or '(none)'}")
    lines.append(f"- truly-unique commits (not reachable from any other branch tip): {len(d['unique_commits'])}")
    for c in d['unique_commits'][:20]:
        lines.append(f"  - `{c['sha'][:10]}` {c['ci'][:16]} {c['subj'][:110]}")
    if len(d['unique_commits'])>20: lines.append(f"  - ... +{len(d['unique_commits'])-20} more")
    lines.append("")
io.open(r'D:\大论文\cleanup-staging\branch-analysis\branch_graph.md','w',encoding='utf-8').write('\n'.join(lines))
print('written', len(commits), 'commits')
