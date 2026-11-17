# Adverserial-Traffic-Simulator

Generative traffic simulation for safety-critical driving scenes. The model code we build on lives in three upstream repositories, and those checkouts are not part of this repo.

## Setup

Run this once from the repository root after cloning:

```bash
bash scripts/setup.sh
```

You need git, curl, unzip, a network connection, and either Python 3.9 or conda. The script creates three things that are listed in `.gitignore` and will not appear when you clone:

- `.venv`, a Python 3.9 environment with CTG's pinned dependencies
- `third_party/`, containing [CTG](https://github.com/NVlabs/CTG), the [AIasd/trajdata](https://github.com/AIasd/trajdata) fork CTG requires, and [spline-planner](https://github.com/NVlabs/spline-planner) checked out as `Pplan`
- `data/nuscenes/`, the mini annotations and the v1.3 map expansion. The mini file on the server is about 4 GB and includes camera and LiDAR; the script keeps only the annotation folder and the maps.

Cloning this repo alone does not install those projects. `import tbsim` and `import trajdata` fail until the script has been run. The script pins each upstream repo to the commit this environment was built against, and it applies a few install workarounds so CTG's old dependency pins resolve on a current machine. A plain `pip install -e` of CTG does not.

Activate the environment with:

```bash
source .venv/bin/activate
```
