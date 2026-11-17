# Adverserial-Traffic-Simulator

Generative traffic simulation for safety-critical driving scenes. The model code we build on lives in three upstream repositories, and those checkouts are not part of this repo.

## Setup

Run this once from the repository root after cloning:

```bash
bash scripts/setup.sh
```

You need git, a network connection, and either Python 3.9 or conda. The script creates two things that are listed in `.gitignore` and will not appear when you clone:

- `.venv`, a Python 3.9 environment with CTG's pinned dependencies
- `third_party/`, containing [CTG](https://github.com/NVlabs/CTG), the [AIasd/trajdata](https://github.com/AIasd/trajdata) fork CTG requires, and [spline-planner](https://github.com/NVlabs/spline-planner) checked out as `Pplan`

Cloning this repo alone does not install those projects. `import tbsim` and `import trajdata` fail until the script has been run. The script pins each upstream repo to the commit this environment was built against, and it applies a few install workarounds so CTG's old dependency pins resolve on a current machine. A plain `pip install -e` of CTG does not.

Activate the environment with:

```bash
source .venv/bin/activate
```

This install uses the PyPI CPU build of torch 1.11. It does not install the CUDA wheel from the CTG README. Loading scenes does not need a GPU. Checkpoint sampling and training are separate, and those jobs should use the cluster's CUDA rather than the old `cu113` pin.

nuScenes is also not downloaded by the script. The mini metadata and the v1.3 map expansion go in `data/nuscenes/` later, and that directory is gitignored too.
