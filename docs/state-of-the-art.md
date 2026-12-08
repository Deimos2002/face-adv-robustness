# State of the art: attacks on face recognition (checked December 2026)

Six attack families, from "what this repo does today" to "what an identity vendor worries about most".

## 1. Digital, white-box (this repo's baseline)

FGSM (Goodfellow 2014) and PGD (Madry 2017) on the embedding. Near 100 % success at tiny budgets on an undefended model; the field treats it as the reference attack, not a research contribution. Its value here is as the strongest attacker for evaluating a defense.

## 2. Transferable black-box attacks (the attacker does not have the target model)

Craft on surrogate models, hope it transfers to the unknown target (a commercial API, a vendor's model).

- **Sibling-Attack** (Li et al., CVPR 2023): adds face attribute recognition as an auxiliary task; reports 86.5 % / 96.1 % success on Face++ vs 58.1 % / 64.3 % for the prior best.
- **Diverse Parameters Augmentation, DPA** (Zhou et al., CVPR 2025): builds many diverse surrogate models (random + pre-trained initialisations) and attacks the hardest ones together.
- **DFANet** (Zhong & Deng, 2020): dropout in the surrogate's convolutional layers; success counted at 0.1 % FAR over 10,000 pairs. Its TALFW set, made from LFW, fools four commercial APIs without queries.
- **GaP** (Kaznacheev et al., 2025): a forehead patch found with about 10,000 score queries to an ArcFace model, no gradients; on LFW it evades an unseen FaceNet for 86.4 % of cases.
- **Slightly robust surrogates** (Springer et al., NeurIPS 2021): for image classifiers, mild adversarial training of the surrogate improves targeted transfer, even to transformers. We found no paper that applies this to face verification, or that gets the surrogate by averaging the weights of a normal and a robust model as this repo does. The search was not exhaustive, so this is not a novelty claim.
- Benchmark: **RobFR** (Yang et al., 2020): 15 models, 9 defenses, 2 commercial APIs. Transfer is good within an architecture family, and light models (MobileNet, ShuffleNet) are easily attacked from other models.

### How transfer attacks should be evaluated

Most of this comes from image classification; it applies directly here.

- **Use varied targets.** Yu et al. (2023) re-tested 12 attacks on 18 models of 4 types: transfer was often overestimated, and the ranking of attacks changed with the source and target models, sometimes reversing. Wang et al. (2026) ask for CNNs, transformers and defended models.
- **Compare like with like.** Zhao et al. (2023, revised 2025) judge only half of published comparisons fair. With the same number of input copies, DI, the oldest input-augmentation attack, beats later ones. TA-Bench (Li et al., NeurIPS 2023; 30+ methods, 25 models) reaches a similar conclusion about some earlier claims.
- **Keep the target's own preprocessing.** TA-Bench finds that skipping it overstates the attack. For faces, Croft et al. (2025) find that the choice of face detector can cut success by up to 78 %, while the resizing method matters little.
- **Save real images.** Wang et al. note that many studies evaluate floating-point images that could not be saved as a picture. This repo checks 8-bit rounding (`--quantize`).

Where this repo stands: paired tests, intervals, several pair samples, a noise control and 8-bit checks are in place. Its weak points are a single black-box target, which was also used to select the best attack, and no face detection or alignment. [plan-unseen-targets.md](plan-unseen-targets.md) would address the first; its attacks have not been run.

## 3. Unrestricted / generative attacks (diffusion)

Instead of small pixel noise, change the face in natural-looking ways (makeup, latent edits). Harder to detect, transfer better. Often published as "privacy protection" (stop unwanted recognition), same mechanics as dodging/impersonation.

- **Adv-Diffusion** (Liu et al., AAAI 2024): perturbation in a latent diffusion model, focused on identity-sensitive regions.
- **DiffAM** (Sun et al., CVPR 2024): adversarial makeup transfer with diffusion; +12.98 % black-box success over prior methods.

## 4. Physical attacks (the attack has to survive a camera)

- Eyeglasses (Sharif et al., CCS 2016), AdvHat (Komkov & Petiushko, 2020), stickers (Wei et al., 2021), **Adversarial Mask** on a fabric face mask (Zolfi et al., 2021: 96.66 % of participants evaded a CCTV-style FR setup).
- **AT3D** (Yang et al., CVPR 2023 highlight): 3D-printed textured mesh optimised in 3D Morphable Model space; tested on 3 recognition APIs, 4 anti-spoofing APIs, 2 phones, 2 access control systems.
- Survey: Wang et al., *A Survey on Physical Adversarial Attacks against Face Recognition Systems*, arXiv 2410.16317 (2024, 40 papers 2016-2024).

## 5. Identity-document and remote-onboarding threats

**Face morphing** (one passport photo that matches two people):
- **MorDIFF** (Damer et al., 2023): morphs from diffusion autoencoders.
- **Greedy-DiM** (Blasingame & Liu, IJCB 2024): greedy-guided diffusion morphs; authors report 100 % MMPMR against every FR system tested on SYN-MAD 2022.
- **NIST FATE MORPH** (NISTIR 8292 supplement 2024-2025, NISTIR 8584 in 2025): reference evaluation of morph detection; current detectors still struggle at operational false match rates.

**Injection attacks** (deepfake or replayed video fed straight into the capture pipeline, bypassing the camera):
- **CEN/TS 18099** (approved October 2024): first European spec for testing biometric injection attack detection. ISO/IEC 30107-3 covers presentation attacks (print, replay, mask in front of the camera), not injection.

## 6. Privacy: template inversion

Rebuild a face from its stored embedding, so a leaked template database becomes a leaked face database.
- Shahreza, Hahn & Marcel (IEEE TIFS 2024): vulnerability of 31 FR models to template inversion.
- **DiffUMI** (Wang et al., arXiv 2504.18015, 2025): training-free diffusion inversion from embeddings alone.

## Defenses, briefly

- Adversarial training is the most robust in RobFR, at a cost in clean accuracy (91.3 % for PGD-AT on LFW, against 99.6 % for the JPEG defense) and training time.
- L-inf adversarial training helps only partly against eyeglass frames: Wu et al. (ICLR 2020) report under 40 % accuracy against a strong frame attack and about 20 points of clean accuracy lost, and propose training on occluding rectangles (DOA) instead. We found no study of what L-inf training does to *plain* glasses, which this repo measures.
- Purification (JPEG, denoisers, diffusion such as DiffPure) and detection (FaceGuard, 2020: ArcFace TAR at 0.1 % FAR from 34.27 % to 77.46 % under attack) are cheaper but must be evaluated against **adaptive** attacks (Athalye et al., 2018), which often break them.

## What this means for this repo

1. Keep white-box PGD as the reference attacker for evaluating defenses.
2. Transfer to ArcFace is done. Next: test the same frozen attacks on targets that were not used to choose them ([plan](plan-unseen-targets.md)).
3. Most relevant extension for identity documents: **morphing + morph detection**.
4. Physical, generative and injection attacks: cite in the report, out of scope for the code.

## Sources

- Survey, Scientific Reports 2025: https://www.nature.com/articles/s41598-025-15753-8
- Physical attacks survey: https://arxiv.org/abs/2410.16317
- Sibling-Attack: https://openaccess.thecvf.com/content/CVPR2023/html/Li_Sibling-Attack_Rethinking_Transferable_Adversarial_Attacks_Against_Face_Recognition_CVPR_2023_paper.html
- DPA: https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Improving_the_Transferability_of_Adversarial_Attacks_on_Face_Recognition_with_CVPR_2025_paper.html
- RobFR: https://arxiv.org/abs/2007.04118
- DFANet: https://arxiv.org/abs/2004.05790
- GaP: https://arxiv.org/abs/2509.23198
- Slightly robust surrogates: https://arxiv.org/abs/2106.02105
- Reliable Evaluation of Adversarial Transferability: https://arxiv.org/abs/2306.08565
- TA-Bench: https://arxiv.org/abs/2311.01323
- Revisiting Transferable Adversarial Images: https://arxiv.org/abs/2310.11850
- Adversarial transferability review (2026): https://arxiv.org/abs/2602.23117
- Preprocessing in black-box face recognition: https://arxiv.org/abs/2510.17169
- Defending Against Physically Realizable Attacks (DOA): https://arxiv.org/abs/1909.09552
- Adv-Diffusion: https://arxiv.org/abs/2312.11285
- DiffAM: https://openaccess.thecvf.com/content/CVPR2024/html/Sun_DiffAM_Diffusion-based_Adversarial_Makeup_Transfer_for_Facial_Privacy_Protection_CVPR_2024_paper.html
- Adversarial Mask: https://arxiv.org/abs/2111.10759
- Adversarial Sticker: https://arxiv.org/abs/2104.06728
- AT3D: https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Towards_Effective_Adversarial_Textured_3D_Meshes_on_Physical_Face_Recognition_CVPR_2023_paper.html
- MorDIFF: https://arxiv.org/abs/2302.01843
- Greedy-DiM: https://arxiv.org/abs/2404.06025
- NIST FATE MORPH: https://pages.nist.gov/frvt/html/frvt_morph.html
- CEN/TS 18099 overview: https://withpersona.com/blog/what-is-cen-ts-18099-a-guide-to-the-injection-attack-detection-standard
- DiffUMI: https://arxiv.org/abs/2504.18015
- FaceGuard: https://arxiv.org/abs/2011.14218
