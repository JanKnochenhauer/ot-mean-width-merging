# Probing Geometric Predictors of Heterogeneous Model Merging

Gaussian mean width, ReLU orthant centering, and sequential variance repair.

**Author.** Jan Knochenhauer, independent researcher.

**Status.** This is a preregistered study. The confirmatory analysis is locked in `user_cnn_fusion_v13.py` before the full CIFAR-10 run, and this repository reports no confirmatory results. The accompanying paper is a protocol paper written prior to data collection: it contains no result tables and no estimated correlations or *p*-values.

## Summary

Parameter-free merging of independently trained networks with heterogeneous layer widths, in the style of OTFusion, often loses accuracy even when the pairwise transport cost looks moderate. I test whether two geometric quantities, computed from channel activations on a held-out calibration batch, predict that loss beyond width difference and optimal-transport cost: the Gaussian mean-width expansion Δ*w* of the union of the two active channel sets, and the tidal-stripping rate τ (the expected directional protrusion of the satellite hull beyond the host hull, normalized by the host scale). Because ReLU activations lie in the positive orthant, I compare uncentered embeddings with per-channel centered embeddings, and I evaluate each merge both raw and after sequential multiplicative REPAIR. The benchmark trains 12 bias-free, width-scalable 3-block CNNs on CIFAR-10 (widths 0.50, 0.75, 1.00, 1.50 × three seeds) and forms all 66 unordered pairs.

## Hypotheses

Taken from the paper and the OSF preregistration. Only H2 is confirmatory.

- **H1 (descriptive contrast, not a formal test of a difference).** In the uncentered orthant, the shared spherical-cap direction compresses Δ*w*<sup>uncent</sup> and can mask its relationship with merging error. After per-channel centering, a substantially stronger positive partial correlation with accuracy drop is expected than in the uncentered setting. The script reports both ρ values side by side and does not test ρ<sub>cent</sub> − ρ<sub>uncent</sub>.
- **H2 (confirmatory primary test; family of size 1).** Even after controlling for `width_diff` and the uncentered conv3 transport cost, a positive partial correlation ρ(Δ*w*<sup>cent</sup><sub>conv3</sub>, Drop_Host<sup>raw</sup> | width_diff, L<sub>OT,3</sub><sup>uncent</sup>) > 0 is expected on the raw merge (no REPAIR). This is the locked `PRIMARY_TEST = ("cent", "conv3", "no_repair", "drop_vs_host")`. H2 is supported if ρ > 0 and the two-sided Mantel *p* is below α = 0.05. Holm within a one-test family coincides with the unadjusted *p*.
- **H3 (exploratory mechanism test, inside the exploratory family).** REPAIR is expected to reduce absolute accuracy loss by restoring activation variance, but cannot revive dead channels. The tests `mechanism_newly_dead_cent_mean` and `mechanism_newly_dead_cent_conv3` correlate centered Δ*w* (layer-mean and conv3) with the three-layer mean newly-dead rate. They are Holm-adjusted only within the exploratory set at α = 0.05, are hypothesis-generating, and do not affect H2.

The remaining planned tests form one exploratory family of 15 (including H3): the other 2×2 cells, the conv1/conv2 layer-gradient tests, the *k* = 32 conv3 subsampling control, both centered tidal-stripping tests, and the parent-mean alternative target. They are Holm-adjusted only among themselves; Benjamini–Hochberg *p*-values are reported for orientation only.

## Repository contents

- `user_cnn_fusion_v13.py` — confirmatory script (v13).
- `knochenhauer_mean_width_merging.pdf` / `knochenhauer_mean_width_merging.tex` — the protocol paper.
- `preregistration_osf.md` — OSF preregistration text.
- `LICENSE` — MIT for the code; CC BY 4.0 for the paper (PDF and TeX).
- `CITATION.cff` — citation metadata.
- `.gitattributes` — keeps `*.py` files free of CRLF conversion (see below).

## Requirements

The script imports NumPy, PyTorch, torchvision and SciPy (`scipy.special.logsumexp`, `scipy.stats.rankdata`). No package versions are pinned in the script or the paper.

The annotations `list[float] | np.ndarray` are evaluated at runtime (there is no `from __future__ import annotations`), so Python 3.10 or later is required. CIFAR-10 is downloaded automatically by torchvision on the first run.

## Running the experiment

The released script has no command-line interface and no `--smoke` flag. From the repository root (this matters: CIFAR-10 is written to `./data` relative to the current working directory):

```bash
python user_cnn_fusion_v13.py
```

This is the full confirmatory run. The script trains the 12 models for 18 epochs, evaluates all 66 pairs, and writes the JSON/CSV outputs described below. There is nothing to configure: seeds, architecture, splits and the locked primary test are fixed in the source.

## Expected outputs

Written next to the script, independent of the current working directory, under `results_v13/`:

- `results_v13/benchmark_2x2_v13_results.json`
- `results_v13/benchmark_2x2_v13_results.csv`

The JSON is written with `allow_nan=False`; undefined values are `null`. The payload includes a UTC timestamp, the script's SHA-256, the device, per-model summaries, the primary result, the exploratory table, three baselines, and all 66 pairwise records (43 variables per pair). CIFAR-10 itself is stored under `./data` (current working directory).

## Hardware and runtime

The preregistration names an NVIDIA RTX 5080 (CUDA) as the machine for the primary run. If CUDA is available, the script sets `torch.backends.cudnn.benchmark = True`, trains with bfloat16 autocast, and evaluates in fp32, so GPU runs are not bit-exact. The script has no `--deterministic` flag. A later rerun on an AMD R9700 via ROCm would use the same `cuda` device path if it is exposed as such. Neither the paper nor the script states a wall-clock runtime.

## Reproducibility

Registered SHA-256 of `user_cnn_fusion_v13.py` (LF line endings, trailing newline):

```
8bd55d464bbbb18c9b3b9e1a85c241a15ebfc84b6390f6f7d26ad5671d1c912f
```

Check it as follows:

```bash
# Linux / macOS
sha256sum user_cnn_fusion_v13.py

# Windows
certutil -hashfile user_cnn_fusion_v13.py SHA256
```

CRLF conversion changes this hash. This repository includes a `.gitattributes` file with `*.py -text` so Git does not rewrite line endings on checkout. If you copy the file by hand, keep LF endings and a trailing newline.

The script logs its own SHA-256 into the JSON output. The external timestamps are the OSF registration and the Git tag `v13-prereg`, both created before the confirmatory run.

## Preregistration

The preregistration text is `preregistration_osf.md`. OSF preregistration: [osf.io/e3u2d](https://osf.io/e3u2d).

The preregistration was registered on OSF before the full CIFAR-10 benchmark was run. The registered version of the script and this document is the Git tag `v13-prereg`.

## Citation

```bibtex
@misc{knochenhauer2026meanwidth,
  author = {Knochenhauer, Jan},
  title  = {Probing Geometric Predictors of Heterogeneous Model Merging:
            Gaussian Mean Width, {ReLU} Orthant Centering, and Sequential
            Variance Repair},
  year   = {2026},
  note   = {preprint},
  url    = {https://github.com/JanKnochenhauer/ot-mean-width-merging}
}
```

A machine-readable `CITATION.cff` is included in this repository.

## License

The code (`user_cnn_fusion_v13.py` and associated files) is licensed under the MIT License. The paper (the `.pdf` and `.tex` files) is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE`.


## Use of AI tools

AI assistants (xAI's Grok and Google Gemini) were used to help with code, text, preregistration and repository materials, and reference checks. All outputs were reviewed, tested, and revised by the author, who takes full responsibility. Details are in the paper.
