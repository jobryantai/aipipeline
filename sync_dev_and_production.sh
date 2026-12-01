#!/bin/bash
set -e

cd /mnt/c/aipipeline

# 1. Ensure large model weights and heavy output directories are excluded before staging all files
for pattern in "pretrained_weights/" "input_videos/" "pipeline_output/" "*.pth" "*.onnx" "*.pt" "*.ckpt" "*.safetensors" "*.wav" "*.mp4" "*.m4a"; do
    grep -qxF "$pattern" .gitignore 2>/dev/null || echo "$pattern" >> .gitignore
done

# 2. Switch to development and stage everything (respecting .gitignore)
git checkout development
git rm -r --cached --ignore-unmatch pretrained_weights 2>/dev/null || true
git add -A

if git diff --cached --quiet; then
    echo "[*] No new changes to commit on development."
else
    git commit -m "chore: check in all latest pipeline changes to development"
    echo "[+] Committed all changes to development."
fi

# 3. Create or update the 'production' branch from development
if git show-ref --verify --quiet "refs/heads/production"; then
    git checkout production
    git merge --ff-only development || git merge --no-edit development
    echo "[+] Updated existing 'production' branch from 'development'."
else
    git checkout -b production development
    echo "[+] Created 'production' branch from 'development'."
fi

# 4. Return to development as your active working branch
git checkout development

echo "[*] Pushing development and production to origin..."
git push -u origin development
git push -u origin production

git branch -vv
