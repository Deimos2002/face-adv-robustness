# State of the art: attacks on face recognition (checked December 2026)

Six attack families, from "what this repo does today" to "what an identity vendor worries about most".

## 1. Digital, white-box (this repo's baseline)

FGSM (Goodfellow 2014) and PGD (Madry 2017) on the embedding. Near 100 % success at tiny budgets on an undefended model; the field treats it as the reference attack, not a research contribution. Its value here is as the strongest attacker for evaluating a defense.

## 2. Transferable black-box attacks (the attacker does not have the target model)

Craft on surrogate models, hope it transfers to the unknown target (a commercial API, a vendor's model).

- **Sibling-Attack** (Li et al., CVPR 2023): adds face attribute recognition as an auxiliary task; reports 86.5 % / 96.1 % success on Face++ vs 58.1 % / 64.3 % for the prior best.
- **Diverse Parameters Augmentation, DPA** (Zhou et al., CVPR 2025): builds many diverse surrogate models (random + pre-trained initialisations) and attacks the hardest ones together.
- Benchmark: **RobFR** (Yang et al., 2020): 15 models, 9 defenses, 2 commercial APIs.

## 3. Unrestricted / generative attacks (diffusion)

Instead of small pixel noise, change the face in natural-looking ways (makeup, latent edits). Harder to detect, transfer better. Often published as "privacy protection" (stop unwanted recognition), same mechanics as dodging/impersonation.

- **Adv-Diffusion** (Liu et al., AAAI 2024): perturbation in a latent diffusion model, focused on identity-sensitive regions.
- **DiffAM** (Sun et al., CVPR 2024): adversarial makeup transfer with diffusion; +12.98 % black-box success over prior methods.

## 4. Physical attacks (the attack has to survive a camera)

- Eyeglasses (Sharif et al., CCS 2016), AdvHat (Komkov & Petiushko, 2020), stickers (Wei et al., 2021), **Adversarial Mask** on a fabric face mask (Zolfi et al., 2021: 96.66 % of participants evaded a CCTV-style FR setup).
- **AT3D** (Yang et al., CVPR 2023 highlight): 3D-printed textured mesh optimised in 3D Morphable Model space; tested on 3 recognition APIs, 4 anti-spoofing APIs, 2 phones, 2 access control systems.
- Survey: Wang et al., *A Survey on Physical Adversarial Attacks against Face Recognition Systems*, arXiv 2410.16317 (2024, 40 papers 2016-2024).

## 5. Identity-document and remote-onboarding threats (closest to Thales La Ciotat)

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

- Adversarial training is the most robust in RobFR, at a cost in clean accuracy and training time.
- Purification (JPEG, denoisers, diffusion such as DiffPure) and detection (FaceGuard, 2020: ArcFace TAR at 0.1 % FAR from 34.27 % to 77.46 % under attack) are cheaper but must be evaluated against **adaptive** attacks (Athalye et al., 2018), which often break them.

## What this means for this repo

1. Keep white-box PGD as the reference attacker for evaluating defenses.
2. Next attack to add: **transfer** (craft on FaceNet, test on a second model such as an ArcFace model). It is the realistic threat and the main research axis (Sibling-Attack, DPA).
3. The most Thales-relevant extension: **morphing + morph detection**, the threat to passports and ID documents.
4. Physical, generative and injection attacks: cite in the report, out of scope for the code.

## Sources

- Survey, Scientific Reports 2025: https://www.nature.com/articles/s41598-025-15753-8
- Physical attacks survey: https://arxiv.org/abs/2410.16317
- Sibling-Attack: https://openaccess.thecvf.com/content/CVPR2023/html/Li_Sibling-Attack_Rethinking_Transferable_Adversarial_Attacks_Against_Face_Recognition_CVPR_2023_paper.html
- DPA: https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Improving_the_Transferability_of_Adversarial_Attacks_on_Face_Recognition_with_CVPR_2025_paper.html
- RobFR: https://arxiv.org/abs/2007.04118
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
