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
| Code, Python env, results    | project storage  | shared with Quanquan; 4 TiB per group |
| Model weights                | scratch storage  | 10 TiB per group; **deleted after 30 days**, re-download when needed |
| A copy of the results        | your laptop      | YCRC docs disagree on whether project is backed up |

## 0. Ask YCRC first (one email to research.computing@yale.edu)

1. Are 2-node GPU jobs allowed on `gpu_b200`? (Needed for Qwen3.8-2.4T-A95B.)
2. Do compute nodes have internet access, or must downloads go through the transfer node?
3. Is there a supported vLLM module or container, or should we install vLLM with conda?

Steps 1–8 below (the DeepSeek smoke test) don't depend on the answers;
Qwen3.8-2.4T-A95B does (question 1).

## 1. Log in

Off campus, connect to the Yale VPN first. Then, on your laptop:

    ssh NETID@bouchet.ycrc.yale.edu

(Or use the shell in Open OnDemand: https://ood-bouchet.ycrc.yale.edu)

## 2. Find your storage folders

    getquota          # shows your group's project and scratch usage
    ls -l ~           # shows shortcuts (symlinks) to project/scratch

Check how much of the group's 10 TiB scratch is already used: all weights
together are about 4 TB.

## 3. Put the code on Bouchet

The repo is private, so Bouchet needs a key to read it. Do this once:

    ssh-keygen -t ed25519 -f ~/.ssh/csec4910_deploy -N ""    # makes a key pair, no passphrase
    cat ~/.ssh/csec4910_deploy.pub                           # copy the line this prints

On GitHub: repo **Settings → Deploy keys → Add deploy key**, paste the line,
leave "Allow write access" **unticked** (Bouchet only needs to read the code).
Then tell ssh to use that key for GitHub:

    printf 'Host github.com\n  IdentityFile ~/.ssh/csec4910_deploy\n' >> ~/.ssh/config
    chmod 600 ~/.ssh/config

Now clone into project storage:

    cd <your project folder>
    git clone git@github.com:BukhosiDube/CSEC_4910.git
    cd CSEC_4910

Later, to get code changes made on your laptop: `git pull` inside that folder.

## 4. Fill in your paths

    cp serving/cluster.env.example serving/cluster.env
    nano serving/cluster.env        # replace the CHANGE_ME paths, save with Ctrl+O, exit Ctrl+X

## 5. Build the Python environment (once, ~20–30 min)

YCRC wants environments built on a compute node, so first ask for one:

    salloc --partition=devel --cpus-per-task=4 --mem=32G --time=2:00:00
    bash serving/setup_env.sh

When it finishes, stay in this session for step 6.

## 6. Run the tests on Bouchet (no GPU needed)

    source serving/cluster.env
    $CONDA_ENV/bin/python -m pytest -q
    $CONDA_ENV/bin/python -m experiments.run config/experiments/smoke.yaml --mock

Everything should pass, and the mock game lands in `data/mock/`.

Still in the session, check whether compute nodes can reach the internet
(answers YCRC question 2), then type `exit`:

    curl -sI https://huggingface.co | head -1      # a "HTTP/2 200" line = yes

## 7. Download DeepSeek V4 Pro (~865 GB, several hours)

First make sure the group's scratch has room (`getquota`: you need ~0.9 TB free).
Then use the transfer node, inside `tmux` so a dropped connection doesn't stop it:

    ssh transfer-bouchet.ycrc.yale.edu
    tmux                                   # detach with Ctrl+B then D; come back with: tmux attach
    cd <repo> && bash serving/download_model.sh deepseek-v4-pro

Re-running the command resumes where it stopped. Remember the 30-day rule:
if weeks pass before the main run, scratch may delete these files; re-run it.

## 8. Smoke test: one real game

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

## 9. Copy results to your laptop

On your laptop (VPN on):

    scp -r NETID@transfer-bouchet.ycrc.yale.edu:<repo>/data ./bouchet_data

## When something goes wrong

| Symptom | Where to look / what to do |
|---|---|
| Job stays `PD` for a long time | `squeue --me` shows the reason; big GPU requests wait longer. |
| `vLLM exited before becoming healthy` | Read `serving/logs/<model>_<jobid>.vllm.log`, the server's own log. |
| `$'\r': command not found` | A script got Windows line endings. Run `sed -i 's/\r$//' serving/*.sh serving/jobs/*.sbatch` |
| `endpoint file ... not found` | Games were started without a running server: use `sbatch`, not `experiments.run` directly. |
| vLLM can't find the weights | Scratch deleted them (30-day rule): re-run `serving/download_model.sh`. |
| Job killed at the time limit | Just resubmit: finished games are skipped and unfinished ones restart from round 1. |
