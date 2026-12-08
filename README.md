# Can small pixel changes fool face recognition?

Face verification answers one question: do these two photos show the same person? This project attacks open-source face models with small pixel changes, then tests which defenses really help.

![A face, the same face with a computed glasses pattern, and the stranger used as the target](docs/figures/glasses_example.png)

*One of the attacks, and the most visible one: the original photo, the same photo with a computed glasses pattern, and the stranger it tries to match. The attacks in the table below spread much smaller changes over the whole photo.*

## What we found

| Question | Answer |
|---|---|
| Can an attacker who has the model fool it? | **Yes.** On an undefended model, changing each pixel by at most 4 levels out of 255 flipped every decision we attacked. |
| Can they fool a model they have never seen? | **Often.** A simple attack gets 23 % of strangers accepted, our best one 62 % (16 levels). |
| Does compressing the photo (JPEG) stop it? | **No.** It cuts success to 26 %, until the attacker plans for it: 88.5 % (8 levels). |
| Does training the model on attacks stop it? | **Partly.** Success falls from 100 % to 27 % (8 levels), but on normal photos the model recognises 77 % of genuine pairs instead of 99 %. |
| Is there a hidden cost? | **Yes, glasses.** With a plain black frame drawn on the photo, the trained model recognises 6 % of genuine pairs, the original 76 %. |

"Success" here means a stranger is accepted as someone else. The last two rows compare the models at the same error rate: 1 % of strangers wrongly accepted on normal photos.

**Main limits:** one dataset (LFW), and one unseen model (ArcFace), which we also used to pick the best attack, so 62 % may be optimistic. [All limits](docs/results.md#threats-to-validity).

## Read more

| If you have | Read |
|---|---|
| 15 minutes | [The report](docs/report.md): the full argument, with figures |
| a specific number to check | [Detailed results](docs/results.md): every table |
| a GPU and some time | [Reproduce](docs/reproduce.md): every command |
| an interest in the field | [State of the art](docs/state-of-the-art.md): related attacks and defenses |

## Try it

You need Windows, Python 3.11, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

1. Install:

   ```powershell
   uv venv --python 3.11
   .venv\Scripts\activate
   uv pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
   uv pip install -r requirements.txt
   ```

2. Check the install with `pytest`.
3. Measure the model on normal photos. The first run also downloads the LFW photos (about 230 MB) and the model:

   ```powershell
   python baseline.py
   ```

4. Attack it (1-3 minutes). The success rates are printed as a table:

   ```powershell
   python attack.py
   ```

## What each file does

| | File | Job |
|---|---|---|
| **Run these** | `baseline.py` | set a model's threshold and measure it on normal photos |
| | `attack.py` | attack a model and measure the success rate |
| | `train_at.py` | train a model to resist attacks |
| | `occlusion.py` | test plain glasses, with no attack |
| **Analyse** | `report.py` | error margins, and comparison of two attacks |
| | `scores.py`, `operating_points.py` | compare models at the same strictness |
| | `figures.py` | draw the report's charts |
| | `unseen.py` | analysis for a [planned test](docs/plan-unseen-targets.md) on three more models (attacks not run yet) |
| **Shared code** | `common.py` | load models and photos |
| | `pgd.py` | the attack algorithms |
| | `metrics.py` | error rates and statistics |
| **Folders** | `results/` | every measured number; `results/pairs/` has one row per photo pair |
| | `docs/`, `tests/` | documentation and tests |
| | `models/` | downloaded and trained models (not in git) |

## Words used in the other pages

| Word | Meaning |
|---|---|
| **Impersonation / dodging** | a stranger gets accepted / the right person gets rejected |
| **eps 8/255** | each pixel changes by at most 8 levels out of 255 |
| **White-box / transfer** | the attacker has the model / attacks a model they have never seen, using other models |
| **TAR / FAR** | share of genuine pairs accepted / share of strangers accepted |
| **PGD** | the standard attack: many small steps in the direction that fools the model most |
| **AT** | adversarial training (here, fine-tuning): the model learns from attacked photos |
| **Dial** | a mix of the original and the AT model, from 0 % to 100 % AT |

## Not done

- Attacks on [three more unseen models](docs/plan-unseen-targets.md): planned and coded, not run.
- Training on a larger dataset, to lose less accuracy on normal photos.
- Printed glasses, face morphing, and ID-document attacks.

## Ground rules

Public research data only (LFW). No attack is run against any deployed identity system. This is a robustness study for defenders. The InsightFace models are licensed for non-commercial research only.
