# GitHub and Data Sharing Guide

For: the project owner (setting up) and teammates (joining). Repository: `https://github.com/otimeotime/job-recommender-system` (private).

## What goes where

| Content | Size | Where | Why |
|---|---|---|---|
| Code, tests, docs, board lists | under 1 MB | **GitHub** | Small text files that change often: exactly what git is for |
| `preprocessed_final.zip`: the final job and CV tables plus every stage log | ~240 MB | **Private Google Drive folder** | Too big for git, and contains CV text |
| `data/raw/`: everything as collected | 3.6 GB | **Same Drive folder, as a zip** (backup, optional for teammates) | Can't be collected again exactly (job boards change daily) |
| `data/preprocessed/` intermediate stages | 12 GB | **Not shared** | Rebuilt from raw data by the pipeline (about 30 minutes) |
| `.env`: passwords and API keys | tiny | **Nowhere**: each person writes their own | Secrets must never be in git |

**Why not put the data in git?** GitHub rejects files over 100 MB, and a repository holding gigabytes is slow for everyone. Git LFS, git's large-file add-on, is free only up to 1 GB of storage and 1 GB of downloads per month, which this project would use up immediately.

**Why not a GitHub Release?** A release can hold files up to 2 GB and is private while the repository is private. But if the repository is ever made public, its releases become public too, CV text included. A separate private Drive folder doesn't have that risk.

---

## Part A: Putting the project on GitHub (done once, by the owner)

These are the commands used to create the repository, so you can repeat or adapt them.

```bash
cd /mnt/d/job_recommender_system

# 1. Make the folder a git repository with a branch called main
git init -b main

# 2. The project is on a Windows drive (/mnt/d), where every file looks executable to Linux.
#    Tell git to ignore that, or every file would be recorded as a program.
git config core.fileMode false

# 3. Stage everything that .gitignore doesn't exclude, then CHECK before committing
git add .
git status --short                      # the list of files that will be committed
git status --short --ignored | grep '!!'  # what is excluded: data/, .env, .venv/ must be here
git diff --cached --stat | tail -1      # total size of the commit

# 4. First commit
git commit -m "Initial commit"

# 5. Create the private GitHub repository and push (uses your logged-in GitHub CLI)
gh repo create job-recommender-system --private --source . --remote origin --push
```

`gh` is the GitHub command-line tool. Check that you are logged in with `gh auth status`; if not, run `gh auth login` and follow the prompts (choose GitHub.com, HTTPS, log in with a web browser).

## Part B: Sharing the data (owner)

1. **Zip the final tables and the stage logs:**
   ```bash
   zip -r data/preprocessed_final.zip \
       data/preprocessed/jobs/08_final data/preprocessed/cv/06_final \
       data/preprocessed/jobs/04_filtered/removed.csv data/preprocessed/jobs/05_deduplicated/merge_map.csv \
       data/preprocessed/jobs/*/*_log.json data/preprocessed/cv/cv_log.json
   ```
2. **Optional: zip the raw data as a backup:**
   ```bash
   cd data && zip -r ../raw_data.zip raw && cd ..     # about 3.6 GB in, somewhat smaller out
   ```
   (`*.zip` is in `.gitignore`, so these files can never be committed by accident.)
3. **Upload** both files to a new Google Drive folder, for example `job-recommender-data`.
4. **Share the folder** with your teammates' Google accounts only (*Share → add their emails → Viewer*). Do **not** use "Anyone with the link".
5. **Each time the pipeline output changes**, make the zip again and replace it in the folder. Tell the team in your group chat, so they download the new version.

## Part C: Adding teammates to the repository (owner)

On GitHub: open the repository → **Settings** → **Collaborators** → **Add people** → type their GitHub username → choose them. They get an email invitation to accept.

Or from the terminal, one line per teammate:

```bash
gh api -X PUT repos/otimeotime/job-recommender-system/collaborators/THEIR_USERNAME -f permission=push
```

`push` lets them push branches and merge pull requests. Only the owner can change settings or delete the repository.

## Part D: Joining as a teammate

```bash
# 1. Accept the email invitation, then get the code
gh auth login                                      # once, if you use the GitHub CLI
gh repo clone otimeotime/job-recommender-system    # or: git clone https://github.com/otimeotime/job-recommender-system.git
cd job-recommender-system

# 2. Python environment
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests                  # should end with OK

# 3. Data: download preprocessed_final.zip from the shared Drive folder into this folder, then
unzip preprocessed_final.zip                       # creates data/preprocessed/...
```

## Part E: Working together day to day

The rule that prevents most problems: **never work directly on `main`; use a branch and a pull request.**

```bash
git switch main && git pull                 # 1. start from the latest version
git switch -c an/my-topic                   # 2. a new branch: <your name>/<topic>
# ... edit files ...
python -m unittest discover tests           # 3. tests still pass
git status                                  # 4. check what changed: no data, no .env
git add pipeline/some_file.py docs/x.md     #    add files by name rather than "git add ."
git commit -m "Describe the change"         # 5. say what the change does
git push -u origin an/my-topic              # 6. upload the branch
gh pr create --fill                         # 7. open a pull request (or use the link git prints)
```

A teammate reads the pull request on GitHub and approves it, and then it is merged into `main`. Afterwards everyone runs `git switch main && git pull`.

**If `git pull` reports a conflict:** two people changed the same lines. Open the listed files, look for the `<<<<<<<`, `=======` and `>>>>>>>` markers, keep the right version, delete the markers, then `git add <file>` and `git commit`. Ask before choosing if you are unsure whose change is right.

## Before every push: a 10-second check

```bash
git status --short                       # nothing from data/, no .env, no .zip
git diff --cached --stat | tail -1       # a few KB or MB, never hundreds of MB
```

If a secret was ever pushed (for example an API key), deleting the file is not enough, because it stays in git history. Revoke the key at the provider right away, make a new one, and ask for help cleaning the history.
