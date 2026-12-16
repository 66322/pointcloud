set -u
BB=/d/大论文/pointcloud-backup-20261216
SRC=/d/大论文/pointcloud
MIR=$BB/mirror/pointcloud.git
mkdir -p "$BB"/{bundles,manifest,local-work,verification,local-work/local-git,local-work/root-analysis-docs,local-work/external}

echo "== bundles =="
git -C "$MIR" bundle create "$BB/bundles/pointcloud-remote-all-refs-20261216.bundle" --all 2>&1 | tail -2
git -C "$SRC" bundle create "$BB/bundles/pointcloud-local-repo-all-refs-20261216.bundle" --all 2>&1 | tail -2
git -C "$SRC" bundle create "$BB/bundles/pointcloud-local-unpushed-deepseek-refactor-20261216.bundle" refs/heads/deepseek/refactor 2>&1 | tail -2

echo "== tar local .git dirs =="
tar -czf "$BB/local-work/local-git/pointcloud-git-dir-20261216.tar.gz" -C "$SRC" .git
tar -czf "$BB/local-work/local-git/gthub_deepseek-git-dir-20261216.tar.gz" -C /d/大论文/gthub_deepseek/pointcloud .git
tar -czf "$BB/local-work/local-git/github_claude-git-dir-20261216.tar.gz" -C /d/大论文/github_claude/pointcloud .git
tar -czf "$BB/local-work/local-git/pointcloud-redesign-untracked-20261216.tar.gz" -C /d/大论文/pointcloud-redesign-202612 AGENTS.new.md EXPERIMENTS.yaml scripts/check_manifest.py scripts/run_all.py
tar -czf "$BB/local-work/local-git/pointcloud-review-tmp-20261126.tar.gz" -C /d/大论文 pointcloud-review-tmp-20261126
echo "== dirty worktree patches =="
mkdir -p "$BB/local-work/github_claude-pointcloud/files"
cd /d/大论文/github_claude/pointcloud
git diff --binary > "$BB/local-work/github_claude-pointcloud/github_claude-uncommitted.patch"
git diff --cached --binary > "$BB/local-work/github_claude-pointcloud/github_claude-staged.patch"
git status --porcelain=v1 > "$BB/local-work/github_claude-pointcloud/git-status.txt"
git rev-parse HEAD > "$BB/local-work/github_claude-pointcloud/HEAD.txt"
git diff --stat > "$BB/local-work/github_claude-pointcloud/diffstat.txt"
for f in docs/HANDOFF.md pointcloud_lab/metrics.py pointcloud_lab/phase4_methods.py pointcloud_lab/proposal_model.py pointcloud_lab/training_protocol.py tests/test_proposal.py; do
  mkdir -p "$BB/local-work/github_claude-pointcloud/files/$(dirname "$f")"; cp "$f" "$BB/local-work/github_claude-pointcloud/files/$f"
done
cd /d/大论文/pointcloud-redesign-202612
{ echo "HEAD: $(git rev-parse HEAD)"; echo "BRANCH: $(git rev-parse --abbrev-ref HEAD)"; echo "--- status ---"; git status --porcelain=v1; echo "--- tracked diff ---"; git diff --binary; } > "$BB/local-work/pointcloud-redesign-202612/worktree-state.txt"
echo "== untracked external =="
cp /d/大论文/ditr_repo/_paper_text.txt "$BB/local-work/external/ditr_repo_paper_text.txt"
echo "== root analysis docs =="
cp /d/大论文/*.md "$BB/local-work/root-analysis-docs/"
cp -r /d/大论文/代码与方案审计 "$BB/local-work/root-analysis-docs/"
cp -r /d/大论文/组会 "$BB/local-work/root-analysis-docs/"
cp -r /d/大论文/pointcloud分析 "$BB/local-work/root-analysis-docs/" 2>/dev/null || true
echo "== done =="
ls -laR "$BB/bundles" "$BB/local-work" | head -60
