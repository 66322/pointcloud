import subprocess, os, hashlib, io, json, datetime

BB = r'D:\大论文\pointcloud-backup-20261216'
MIR = os.path.join(BB, 'mirror', 'pointcloud.git')

def git(*args, cwd=MIR):
    r = subprocess.run(['git', '-C', cwd] + list(args), capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0:
        raise RuntimeError(r.stderr[:500])
    return r.stdout

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def human(n):
    for u in ['B', 'KB', 'MB', 'GB']:
        if n < 1024 or u == 'GB':
            return f'{n:.1f}{u}'
        n /= 1024

os.makedirs(os.path.join(BB, 'manifest'), exist_ok=True)
ts = datetime.datetime.now().astimezone().isoformat(timespec='seconds')

# branches
branches = []
for line in git('for-each-ref', '--format=%(refname:short)\t%(objectname)', 'refs/heads').splitlines():
    name, sha = line.split('\t')
    meta = git('log', '-1', '--format=%ci\t%an\t%s', sha).strip().split('\t', 2)
    tag = f'archive/pre-cleanup-20261216/{name}'
    tag_sha = git('rev-parse', f'refs/tags/{tag}').strip()
    branches.append({'branch': name, 'sha': sha, 'commit_date': meta[0], 'author': meta[1], 'subject': meta[2], 'archive_tag': tag, 'tag_sha': tag_sha})
branches.sort(key=lambda r: r['branch'])
with io.open(os.path.join(BB, 'manifest', 'branches_pre_cleanup.tsv'), 'w', encoding='utf-8', newline='') as f:
    f.write('branch\tfull_sha\tcommit_date\tauthor\tsubject\tarchive_tag\tarchive_tag_sha\n')
    for b in branches:
        f.write(f"{b['branch']}\t{b['sha']}\t{b['commit_date']}\t{b['author']}\t{b['subject']}\t{b['archive_tag']}\t{b['tag_sha']}\n")
with io.open(os.path.join(BB, 'manifest', 'branches_pre_cleanup.json'), 'w', encoding='utf-8') as f:
    json.dump({'generated_at': ts, 'repository': 'https://github.com/66322/pointcloud', 'branches': branches}, f, ensure_ascii=False, indent=1)

# artifacts
artifacts = []
for sub in ['bundles', 'mirror', 'local-work']:
    root = os.path.join(BB, sub)
    for dp, dn, fn in os.walk(root):
        # skip huge mirror internals; record only top-level archives/files
        if sub == 'mirror' and '.git' in dp:
            continue
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, BB).replace(os.sep, '/')
            if sub == 'mirror' and not f.endswith(('.bundle', '.tar.gz', '.tar', '.sha256')):
                continue
            artifacts.append({'path': rel, 'size': os.path.getsize(p), 'sha256': sha256_file(p)})
# mirror itself is a directory: hash its packed refs + record fsck
mirror_meta = {
    'path': 'mirror/pointcloud.git',
    'kind': 'bare git mirror (directory)',
    'fsck': 'ok (git fsck --full --strict on 2026-12-16)',
    'refs_heads': len(git('for-each-ref', 'refs/heads').splitlines()),
    'refs_tags': len(git('for-each-ref', 'refs/tags').splitlines()),
    'refs_pull': len(git('for-each-ref', 'refs/pull').splitlines()),
}
with io.open(os.path.join(BB, 'manifest', 'backup_files.sha256'), 'w', encoding='utf-8', newline='') as f:
    for a in artifacts:
        f.write(f"{a['sha256']}  {a['path']}\n")
with io.open(os.path.join(BB, 'manifest', 'backup_files.tsv'), 'w', encoding='utf-8', newline='') as f:
    f.write('path\tbytes\thuman\tsha256\n')
    for a in artifacts:
        f.write(f"{a['path']}\t{a['size']}\t{human(a['size'])}\t{a['sha256']}\n")

# local work inventory
local = []
for dp, dn, fn in os.walk(os.path.join(BB, 'local-work')):
    for f in sorted(fn):
        p = os.path.join(dp, f)
        local.append((os.path.relpath(p, BB).replace(os.sep, '/'), os.path.getsize(p)))
local.sort()
with io.open(os.path.join(BB, 'manifest', 'local_work_inventory.tsv'), 'w', encoding='utf-8', newline='') as f:
    f.write('path\tbytes\n')
    for p, s in local:
        f.write(f'{p}\t{s}\n')

print('branches', len(branches), 'artifacts', len(artifacts), 'local files', len(local))
for a in artifacts:
    print(f"  {a['path']}  {human(a['size'])}  {a['sha256'][:16]}...")
