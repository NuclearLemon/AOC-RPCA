# AOC-RPCA: Active Outlier Correction for Robust PCA
This project provides the code for the paper titled "Beyond Passive Filtering: Active Outlier Correction for RPCA".

## Key Idea
Robust PCA is widely used to discover reliable low-rank structures from contaminated data. However, when severe structured outliers are involved, simply filtering or isolating corrupted residuals may be insufficient, because these outliers can already distort the common representation that RPCA aims to recover.

To address this limitation, our work proposes to treat corrupted samples not only as noise to be suppressed, but also as unreliable representations that should be corrected. The proposed framework uses reliable samples to guide corrupted representations back toward the consensus structure, while limiting their reverse influence on stable inliers. In this way, it provides a more active mechanism for mitigating outlier-induced subspace bias and improving low-rank recovery under gross sample contamination.


## Requirements

To run this project, please ensure you have the following packages installed (`Python version: 3.9`):

- `matplotlib==3.7.2`
- `numpy==1.24.3`
- `pandas==2.0.3`
- `scipy==1.11.1`
- `skimage==0.24.0`
- `tqdm==4.65.0`
- `torch==2.9.1`
## Files

Our code is organized around four test scripts, which can be run directly:
- `test_sy.py` — synthetic image experiment.
- `test_sy_generate.py` — synthetic data generation experiments.
- `test_mall.py` — experiment on the Mall dataset.
- `test_sbi.py` — experiment on HumanBody2 dataset.
- `test_subspace.py` — subspace recovery experiments.

## Visual results

![](fig/sy.png)

## Citations

This project builds upon the following code repositories:

HanQin Cai, Keaton Hamm, Longxiu Huang, Jiaqi Li, and Tao Wang. Rapid Robust Principal Component Analysis: CUR Accelerated Inexact Low Rank Estimation, IEEE Signal Processing Letters, 28 (2021): 116-120. [Matlab code](https://github.com/caesarcai/IRCUR) and [Python code](https://github.com/sverdoot/robust-pca)
