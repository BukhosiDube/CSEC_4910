# Running the experiment on Bouchet — step by step

Every command below is typed on Bouchet unless it says "on your laptop".
`<repo>` means the folder you cloned the code into (inside project storage).

## The idea in one paragraph

A Slurm **job** asks for GPUs. Inside the job, **vLLM** loads the model onto the
GPUs and acts like a private ChatGPT-style web server on that node. Our code
(`experiments.run`) then plays games by sending requests to it. When the games
are done, the job stops the server and gives the GPUs back. All of this is in
`serving/serve_and_run.sh`; the per-model files in `serving/jobs/` only say how
many GPUs to ask for and which model to load.

Where things live:

| What                         | Where            | Why |
|------------------------------|------------------|-----|
| Code, results                | project storage  | shared with Quanquan; 4 TiB per group; backed up |
| Python environment (vLLM)    | your home folder | the group's project storage is near its file-count limit |
| Model weights                | scratch storage  | 10 TiB per group; **deleted after 30 days**, re-download when needed |
| A copy of the results        | your laptop      | cheap insurance |

## 0. Ask YCRC first (one email to research.computing@yale.edu)

1. Are 2-node GPU jobs allowed on `gpu_b200`? (Needed for Qwen3.8-2.4T-A95B.)

(Already answered by testing: compute nodes do have internet, and installing vLLM
ourselves with conda works.)

Steps 1–9 below (up to the DeepSeek smoke test) don't depend on the answers;
Qwen3.8-2.4T-A95B does (question 1).

## 1. First-time access (once)

**a. Get a Bouchet account.** Fill in https://research.computing.yale.edu/account-request
and name Quanquan as your PI. YCRC emails Quanquan to confirm, and **nothing happens until
they reply**, so give them a heads-up. The account is usually ready 1–2 business days after
they confirm. (Try logging in to https://ood-bouchet.ycrc.yale.edu first: if that works,
you already have one.) If Quanquan's group isn't on your account, use the Group Change
Request Form so you can reach the group's project and scratch storage.

**b. Be on the Yale network.** On campus that's automatic; off campus, connect to the
Yale VPN first. Every step below needs it, including the key uploader.

**c. Set up Duo.** Logins use Duo two-factor. Choose "Duo Push" when asked, and tick
"Remember me for 90 days" to get fewer prompts.

**d. Make an SSH key on your laptop** (needed for terminal logins; the web portal doesn't
need it). In PowerShell on your laptop:

    ssh-keygen -t ed25519            # press Enter for the default file; choose a passphrase you'll remember
    Get-Content $HOME\.ssh\id_ed25519.pub

Copy the single line that prints (it starts with `ssh-ed25519`) and paste it into
https://sshkeys.ycrc.yale.edu/ . Wait about 10 minutes for it to reach the cluster.
Only ever share the `.pub` file: the file without `.pub` is your private key, and YCRC
will never ask for it.

## 2. Log in

Two options, both reaching the same cluster and files:

- **Web portal (easiest to start):** https://ood-bouchet.ycrc.yale.edu, sign in with
  your NetID. It has a file browser and, under "Clusters", a shell (a terminal in the browser).
- **Terminal:** in PowerShell on your laptop:

      ssh NETID@bouchet.ycrc.yale.edu

  Approve the Duo push. You're now on a **login node**: use it to edit files and submit
  jobs, but **never run computation there** (that's what `salloc`/`sbatch` jobs are for).
  The **transfer node** (`transfer-bouchet.ycrc.yale.edu`) is only for moving data.

## 3. Find your storage folders

    mydirectories     # prints the full paths of your home, project and scratch folders
    getquota          # shows how full the group's project and scratch storage are
    ls -l ~           # shows the shortcuts in your home folder

In your home folder there are two shortcuts named after Quanquan's NetID:

- `~/project_pi_<pi_netid>` → project storage: code, Python environment, results
- `~/scratch_pi_<pi_netid>` → scratch storage: model weights (deleted after 30 days)

Make a folder for yourself in each (for example `mkdir ~/project_pi_<pi_netid>/<your_netid>`),
since both are shared with the whole group. Use `getquota` to check the group's scratch
has room: all three models together are about 4.2 TB of the 10 TiB.

## 4. Put the code on Bouchet

The repo is private, so Bouchet needs a key to read it. Do this once:

    ssh-keygen -t ed25519 -f ~/.ssh/csec4910_deploy -N ""    # makes a key pair, no passphrase
    cat ~/.ssh/csec4910_deploy.pub                           # copy the line this prints

On GitHub: repo **Settings → Deploy keys → Add deploy key**, paste the line,
leave "Allow write access" **unticked** (Bouchet only needs to read the code).
Then tell ssh to use that key for GitHub:

    printf 'Host github.com\n  IdentityFile ~/.ssh/csec4910_deploy\n' >> ~/.ssh/config
    chmod 600 ~/.ssh/config

Now clone into project storage:

    cd ~/project_pi_<pi_netid>/<your_netid>
    git clone git@github.com:BukhosiDube/CSEC_4910.git
    cd CSEC_4910

Later, to get code changes made on your laptop: `git pull` inside that folder.

## 5. Fill in your paths

    cp serving/cluster.env.example serving/cluster.env
    mydirectories                   # shows the full project and scratch paths to copy in
    nano serving/cluster.env        # replace the CHANGE_ME paths, save with Ctrl+O, exit Ctrl+X

Set `PROJECT_DIR` to your folder inside project (from step 3) and `SCRATCH_DIR` to your
folder inside scratch, using the full paths that `mydirectories` prints.

## 6. Build the Python environment (once, ~20–30 min)

YCRC wants environments built on a compute node, so first ask for one:

    salloc --partition=devel --cpus-per-task=4 --mem=32G --time=2:00:00
    bash serving/setup_env.sh

When it finishes, stay in this session for step 7.

## 7. Run the tests on Bouchet (no GPU needed)

    source serving/cluster.env
    $CONDA_ENV/bin/python -m pytest -q
    $CONDA_ENV/bin/python -m experiments.run config/experiments/smoke.yaml --mock

Everything should pass, and the mock game lands in `data/mock/`.

Still in the session, check whether compute nodes can reach the internet
(answers YCRC question 2), then type `exit`:

    curl -sI https://huggingface.co | head -1      # a "HTTP/2 200" line = yes

## 8. Download DeepSeek V4 Pro (~865 GB, several hours)

First make sure the group's scratch has room (`getquota`: you need ~0.9 TB free).
Then use the transfer node, inside `tmux` so a dropped connection doesn't stop it:

    ssh transfer-bouchet.ycrc.yale.edu       # from the login node
    tmux                                     # a session that survives disconnects
    cd <repo> && bash serving/download_model.sh deepseek-v4-pro

Leave it running: press **Ctrl+B, then D** to detach (the download keeps going), and
you can log out. To check on it later, log in, `ssh transfer-bouchet.ycrc.yale.edu`,
then `tmux attach`. To see how much has arrived from anywhere:

    du -sh <scratch>/hf

When it finishes it prints the total size. Re-running the command resumes where it
stopped. Remember the 30-day rule: if weeks pass before the main run, scratch may
delete these files; re-run it.

## 9. Smoke test: one real game

    sbatch --time=06:00:00 serving/jobs/deepseek-v4-pro.sbatch config/experiments/smoke.yaml
    squeue --me                            # PD = waiting in queue, R = running
    tail -f serving/logs/ipd-deepseek-v4-pro_<jobid>.out   # Ctrl+C stops watching (not the job)

Expect some queue time (a whole H200 node), then 15–45 min for vLLM to load the
weights, then roughly 30–60 min for the game (thinking is on, so replies are long). A healthy run prints `vLLM healthy`,
one game line, then `server stopped`. Then read the game:

    cat data/raw/smoke/phase1/deepseek-v4-pro/TFT_AD/trial_01.transcript.txt

Things to check here, before the pilot:
- Did the model follow the `<reasoning>`/`<move>` format (few or no re-asks)?
- Is thinking on and captured separately? `grep -c '"thinking_text": null'` on the `.calls.jsonl` should be 0 (every call has thinking text).
- Did any reply stop at the token limit? `grep -c '"finish_reason": "length"'` should be 0.
- How long did each call take? (`latency_s` in `.calls.jsonl`) — this sizes the pilot and main jobs.

## 10. Copy results to your laptop

On your laptop (VPN on):

    scp -r NETID@transfer-bouchet.ycrc.yale.edu:<repo>/data ./bouchet_data

## 11. Qwen3.8-2.4T-A95B (2 B200 nodes)

**a. Check our vLLM can run it** (seconds, no GPU; login node is fine):

    source serving/cluster.env
    $CONDA_ENV/bin/python -c "from vllm import ModelRegistry; print('Qwen3_5MoeForCausalLM' in ModelRegistry.get_supported_archs())"
    $CONDA_ENV/bin/python -c "import transformers; print(transformers.__version__)"
    $CONDA_ENV/bin/vllm serve --help=all 2>/dev/null | grep -E -- "--nnodes|--node-rank|--master-addr|--headless" | head

Want: `True`; a transformers version (the recipe asks for ≥ 5.4); and all four flags listed.
If the first prints `False`, Qwen needs a newer vLLM in a separate environment: ask Claude.

**b. Download the weights** (~2.5 TB; transfer node, inside tmux; the 30-day scratch clock
starts now):

    df -h /nfs/roberts/scratch/pi_ql324/bd524      # need ~2.5 TB free
    ssh transfer  ->  tmux  ->  cd <repo>  ->  bash serving/download_model.sh qwen3.8-2.4t-a95b

**c. Smoke test, then pilot, then main** (each needs 2 whole B200 nodes free at once, so
expect long queue waits):

    sbatch --time=06:00:00 serving/jobs/qwen3.8-2.4t-a95b.sbatch config/experiments/smoke.yaml

Logs: `serving/logs/ipd-qwen3.8-2.4t-a95b_<job>.out`, plus `qwen3.8-2.4t-a95b_<job>.vllm.log`
(first node) and `..._<job>.rank1.vllm.log` (second node). In the vLLM logs, `NET/IB` means
the two nodes talk over the fast InfiniBand network; `NET/Socket` means slow TCP.

## 12. Delta (NCSA): a second cluster for DeepSeek

Delta runs the same code with the same model settings: each model's vLLM settings live in
`serving/models/<model>.sh`, and only the job files (which GPUs to ask for, which allocation
pays) differ per cluster (`serving/jobs/delta/`). Facts that differ from Bouchet:

- Log in with `ssh bdube@login.delta.ncsa.illinois.edu`: NCSA password + NCSA Duo (no SSH keys).
  tmux sessions live on one login node (`dt-login01`–`04`): note which one, and
  `ssh dt-login04` from another login node to get back to it.
- Every job names an allocation: GPU jobs `--account=bixt-delta-gpu` (3,000 hours), CPU jobs
  `bixt-delta-cpu`. A whole H200 node costs **~24 of the 3,000 GPU hours per hour**, from
  the moment it starts (weight loading included). Check the balance with `accounts`.
- Storage is shared by everyone in allocation `bixt`. Weights go in `/work/hdd/bixt/bdube`
  (1 TB for the whole allocation: one model at a time), code + results in `/projects/bixt/bdube`.

**a. Get Bouchet's package list into git (once, on your laptop).** Delta must install the
same vLLM/torch versions as Bouchet, and `setup_env.sh` refuses to build without the list.

    scp bd524@transfer-bouchet.ycrc.yale.edu:/nfs/roberts/project/pi_ql324/bd524/CSEC_4910/serving/env_freeze.txt serving/

Then commit and push it (or ask Claude to).

**b. Find Delta's conda module** (login node):

    module spider conda; module spider miniforge; module spider anaconda

Note the module name that provides `conda` (e.g. `anaconda3_cpu`); it goes in step d.

**c. Deploy key** (as in section 4, but a new key and a new GitHub entry titled "Delta"):

    ssh-keygen -t ed25519 -f ~/.ssh/csec4910_deploy -N ""
    cat ~/.ssh/csec4910_deploy.pub
    printf 'Host github.com\n  IdentityFile ~/.ssh/csec4910_deploy\n' >> ~/.ssh/config
    chmod 600 ~/.ssh/config

**d. Clone and fill in settings:**

    cd /projects/bixt/bdube
    git clone git@github.com:BukhosiDube/CSEC_4910.git && cd CSEC_4910
    cp serving/cluster.delta.env.example serving/cluster.env
    nano serving/cluster.env          # set CONDA_MODULE to the name from step b

**e. Build the environment and run the tests** (compute node, ~30 min; the interactive
CPU partition allows 1 hour):

    srun --account=bixt-delta-cpu --partition=cpu-interactive --cpus-per-task=4 --mem=32G --time=1:00:00 --pty bash
    bash serving/setup_env.sh
    source serving/cluster.env && $CONDA_ENV/bin/python -m pytest -q
    exit

The end of `setup_env.sh` prints the differences from Bouchet's package list: there should
be none apart from the `# python` and `file://` lines. Show anything else to Claude.

**f. Download the weights** (a CPU job; ~893 GB for DeepSeek). First check `quota`:
`/work/hdd/bixt` needs ~900 GB free, and other `bixt` members share it.

    sbatch serving/jobs/delta/download.sbatch deepseek-v4-pro
    tail -f serving/logs/ipd-download_<jobid>.out

**g. Smoke test, then real runs:**

    sbatch --time=06:00:00 serving/jobs/delta/deepseek-v4-pro.sbatch config/experiments/smoke.yaml
    squeue -u bdube

A run on Delta must use a **different experiment name** from any run of the same model on
Bouchet: the same name means the same game_ids and seeds, i.e. duplicate games, not new data.

**h. Copy results to your laptop:**

    scp -r bdube@login.delta.ncsa.illinois.edu:/projects/bixt/bdube/CSEC_4910/data ./delta_data

## When something goes wrong

| Symptom | Where to look / what to do |
|---|---|
| Job stays `PD` for a long time | `squeue --me` shows the reason; big GPU requests wait longer. |
| `vLLM exited before becoming healthy` | Read `serving/logs/<model>_<jobid>.vllm.log`, the server's own log. |
| `$'\r': command not found` | A script got Windows line endings. Run `sed -i 's/\r$//' serving/*.sh serving/jobs/*.sbatch` |
| `endpoint file ... not found` | Games were started without a running server: use `sbatch`, not `experiments.run` directly. |
| vLLM can't find the weights | Scratch deleted them (30-day rule): re-run `serving/download_model.sh`. |
| Job killed at the time limit | Just resubmit: finished games are skipped and unfinished ones restart from round 1. |
