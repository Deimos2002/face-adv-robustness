# Reproduce every result

Do the setup in the [README](../README.md) first, and run everything from the repository root. An attack on a FaceNet model takes 1-3 minutes on an RTX 4060 laptop; one on ArcFace takes 5-8 minutes, because ArcFace runs on the CPU.

**Extra download for ArcFace:** get [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) and extract `w600k_r50.onnx` into `models/`. The three models of the [unseen-model plan](plan-unseen-targets.md) are listed there.

```powershell
# 1. thresholds, one per model -> results/baseline_<model>.json (also: calibration bootstrap, test AUC, TAR at equal test FAR)
python baseline.py --model facenet-vggface2
python baseline.py --model facenet-casia
python baseline.py --model arcface-r50

# 2. white-box PGD (defaults: facenet-vggface2 -> facenet-vggface2)
python attack.py

# 3. transfer: same architecture other data, then other architecture, then an ensemble surrogate
python attack.py --surrogates facenet-vggface2 --target facenet-casia
python attack.py --surrogates facenet-vggface2 --target arcface-r50
python attack.py --surrogates facenet-vggface2,facenet-casia --target arcface-r50

# 4. JPEG defense (any model + -jpeg<quality>): clean cost, naive attack, adaptive BPDA attack
python baseline.py --model facenet-vggface2-jpeg10
python attack.py --surrogates facenet-vggface2 --target facenet-vggface2-jpeg10
python attack.py --surrogates facenet-vggface2-jpeg10 --target facenet-vggface2-jpeg10

# 5. adversarial fine-tuning -> models/facenet-vggface2-at.pt, then the same evaluation plus two masking checks
python train_at.py
python baseline.py --model facenet-vggface2-at
python attack.py --surrogates facenet-vggface2-at --target facenet-vggface2-at
python attack.py --surrogates facenet-vggface2-at --target facenet-vggface2-at --steps 100 --eps 0,4,8,16
python attack.py --surrogates facenet-vggface2 --target facenet-vggface2-at

# 6. transfer boosters: momentum (MI), input diversity (DI), both; same pairs, steps, step size and random start as PGD
python attack.py --surrogates facenet-vggface2 --target facenet-casia --momentum 1 --di 0.5
python attack.py --surrogates facenet-vggface2 --target facenet-casia --momentum 1
python attack.py --surrogates facenet-vggface2 --target facenet-casia --di 0.5
python attack.py --surrogates facenet-vggface2 --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5
python attack.py --surrogates facenet-vggface2 --target arcface-r50 --eps 0,8,16 --di 0.5
python attack.py --surrogates facenet-vggface2,facenet-casia --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# 7. per-pair attacked scores (same seeded 200 pairs for both models; no --n = all 1,000) -> compare at equal clean TAR
python scores.py --surrogates facenet-vggface2 --target facenet-vggface2 --n 200
python scores.py --surrogates facenet-vggface2-at --target facenet-vggface2-at --n 200
python scores.py --surrogates facenet-vggface2 --target facenet-vggface2
python scores.py --surrogates facenet-vggface2-at --target facenet-vggface2-at
python operating_points.py results/scores_facenet-vggface2_to_facenet-vggface2_n200.csv results/scores_facenet-vggface2-at_to_facenet-vggface2-at_n200.csv results/scores_facenet-vggface2_to_facenet-vggface2.csv results/scores_facenet-vggface2-at_to_facenet-vggface2-at.csv --tar 0.99,0.95,0.9,0.75

# 8. uncertainty: 95 % Wilson intervals for every attack CSV, exact paired tests between two attacks
python report.py
python report.py results/pairs/attack_facenet-vggface2_to_facenet-casia.csv results/pairs/attack_facenet-vggface2_to_facenet-casia_mi1_di0.5.csv

# 9. the same headline runs on other pair samples -> results/attack_..._seed<s>.csv (ArcFace runs with --eps 0,8,16)
python attack.py --seed 1
python attack.py --seed 1 --surrogates facenet-vggface2 --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5
python attack.py --pgd-seed 1  # same pairs, other PGD random start -> ..._pgdseed1.csv

# 10. robustness dial without retraining: weights pct % of the way to the AT model (pct = 25, 50, 75, 90)
python baseline.py --model facenet-vggface2-at75
python attack.py --surrogates facenet-vggface2-at75 --target facenet-vggface2-at75
python attack.py --surrogates facenet-vggface2-at75 --target facenet-vggface2-at75 --steps 100 --eps 0,4,8,16
python attack.py --surrogates facenet-vggface2 --target facenet-vggface2-at75
# ... and each dial point as a transfer surrogate against ArcFace (pct = 25, 50, 100 = "-at")
python attack.py --surrogates facenet-vggface2-at50 --target arcface-r50 --eps 0,8,16   # also at25, at40, at60, at75, at
python attack.py --surrogates facenet-vggface2-at50,facenet-casia --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# ... eyeglasses patch: perturb only a glasses-frame mask, eps up to 255 inside it
python attack.py --patch glasses --steps 100 --eps 0,16,32,64,255
python attack.py --patch glasses --steps 100 --eps 0,64,255 --target arcface-r50
# ... plain (non-adversarial) glasses frames on every test probe, all models -> results/occlusion.csv
python occlusion.py
# ... and a fix attempt: AT with random-colour frames on half the probes -> models/facenet-vggface2-atocc.pt
python train_at.py --occlude 0.5 --tag occ
python train_at.py --occlude 0.2 --tag occl
python train_at.py --seed 1 --tag s   # training-seed checks: plain AT, then both occlusion doses
python train_at.py --occlude 0.5 --seed 1 --tag occs
python train_at.py --occlude 0.2 --seed 1 --tag occls
python baseline.py --model facenet-vggface2-atocc
python attack.py --surrogates facenet-vggface2-atocc --target facenet-vggface2-atocc
python attack.py --surrogates facenet-vggface2-atocc --target facenet-vggface2-atocc --patch glasses --steps 100 --eps 0,64,255
# ... masking check without gradients: Square attack, 5,000 queries
python attack.py --square 5000 --surrogates facenet-vggface2-at --target facenet-vggface2-at --eps 0,4,8
# ... any attack with --quantize rounds the adversarial images to 8 bits (suffix _q8), e.g.
python attack.py --quantize --surrogates facenet-vggface2-at50,facenet-casia --target arcface-r50 --eps 0,8,16 --momentum 1 --di 0.5

# 11. figures for docs/report.md -> docs/figures/*.svg (plain SVG, no extra dependency)
python figures.py
```

Each attack run writes `results/attack_<surrogates>_to_<target>[_pgd<steps>][_mi<m>][_di<p>][_first|_seed<s>].csv` (one row per mode and eps) and `results/pairs/<same name>.csv` (one row per attacked pair), and prints a markdown table. The attacked pairs are a seeded random sample (`--seed`, default 0) of the test pairs the target decides correctly; `--sample first` takes the first n in LFW file order instead, which is how the results before this change were made (see *Threats to validity*). Runs made before per-pair output existed have no `results/pairs/` file.

