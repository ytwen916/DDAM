# DDAM: Dynamic Difficulty-Aware Mining for RGB-Based Low-Light Person Re-Identification

![PyTorch](https://img.shields.io/badge/PyTorch-1.8.2-EE4C2C?logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8-blue?logo=python&logoColor=white)

PyTorch implementation of **Dynamic Difficulty-Aware Mining for RGB-Based Low-Light Person Re-Identification**.

## Updates

- **(2026-11-13)** Released the training and testing code, model and data-loading modules, configuration files, result figures, and feature artifacts.

## Highlights

Low-light noise and visual distortion make same-identity and different-identity samples difficult to separate. We propose dynamic difficulty-aware mining (DDAM), a relation-conditioned triplet-learning method that adaptively determines negative participation for each anchor. DDAM first estimates anchor difficulty from valid same-identity samples. It then sorts the cross-identity distances and dynamically selects a compact set of negatives according to the anchor-specific difficulty reference. Ambiguous anchors receive broader negative supervision, whereas more discriminative anchors rely on a smaller set of selected negatives.

DDAM is applied only to the training objective. It keeps the single-branch TransReID-SSL backbone, requires no additional training data, and introduces no extra inference branch.

<p align="center">
  <img src="res/method_framework.png" width="96%" alt="DDAM framework">
</p>

<p align="center"><b>Figure 2.</b> Overview of the DDAM-based person re-identification framework. The upper part illustrates anchor-specific difficulty estimation and dynamic ordered-negative selection; the lower part shows its integration with the single-branch Transformer backbone.</p>

## Usage

### Requirements

The experiments use Python 3.8, PyTorch 1.8.2, torchvision 0.9.2, and CUDA 11.1. Linux with an NVIDIA GPU is recommended.

```bash
conda create -n ddam python=3.8 -y
conda activate ddam

pip install torch==1.8.2 torchvision==0.9.2 torchaudio==0.8.2 \
  --extra-index-url https://download.pytorch.org/whl/lts/1.8/cu111
pip install numpy==1.24.4 scipy==1.10.1 scikit-learn==1.3.2 \
  matplotlib==3.7.5 Pillow==9.3.0 PyYAML==6.0.2 yacs==0.1.8 \
  timm==1.0.15 tqdm==4.67.1
```

The provided `requirements.txt` is an environment snapshot and contains several machine-local Conda paths. Replace those entries before installing it on another machine.

### Prepare Datasets

Note: The repository includes the `datasets/` package for data loading, but the original NightReID and Night600 image data are not included. Please prepare the datasets separately and configure `DATASETS.ROOT_DIR` in the corresponding configuration files.

Download the datasets from their original providers:

- [NightReID](https://github.com/msm8976/NightReID)
- [Night600](https://github.com/Alexadlu/IDF)

| Dataset | Identities | Cameras | Images | Evaluation setting |
|---|---:|---:|---:|---|
| NightReID | 1,500 labeled + 1,096 unlabeled IDs | 6 | 53,239 | 528/1,000 IDs, with or without distractors |
| Night600 | 600 | 8 | 28,813 | Standard query/gallery protocol |

Organize the datasets as follows:

```text
your_dataset_root/
├── NightReID/
│   ├── bounding_box_train/
│   ├── query/
│   ├── query-1000/
│   ├── bounding_box_test/
│   ├── bounding_box_test-528-noDistractors/
│   ├── bounding_box_test_withDistractors/
│   └── bounding_box_test-1000-noDistractors/
└── night600/
    ├── bounding_box_train/
    ├── query_3/
    └── bounding_box_test/
```

Set `DATASETS.ROOT_DIR` in the corresponding YAML configuration to `your_dataset_root`.

### Pretrained Backbone

DDAM uses the ViT-B/16+ICS pretrained backbone from [TransReID-SSL](https://github.com/damo-cv/TransReID-SSL). The expected file is:

```text
vit_base_ics_cfs_lup.pth
```

The file and released feature artifacts are managed through Git LFS:

```bash
git lfs install
git lfs pull
```

### Training

```bash
# NightReID
python train.py \
  --config_file configs/nightreid/DDAM.yml \
  DATASETS.ROOT_DIR /path/to/your_dataset_root

# Night600
python train.py \
  --config_file configs/night600/DDAM.yml \
  DATASETS.ROOT_DIR /path/to/your_dataset_root
```

### Download Trained Checkpoints

To reproduce the reported results without retraining, download the corresponding trained checkpoints: [Baidu Netdisk](https://pan.baidu.com/s/1MGobwU-RUZpo6zxDgNm-Dw?pwd=gjdp).

The checkpoint package is organized into the following experiment folders. Extract it under `./outputs/` and preserve the original directory and file names:

```text
outputs/
├── night600/
│   └── LOSSTYPE_ddamtriplet_TRIWeight*_APS*_ANS*/
│       └── transformer_best_mAP.pth
├── nightreid/
│   └── 528wD/
│       └── LOSSTYPE_ddamtriplet_TRIWeight*_APS*_ANS*/
│           └── transformer_best_mAP.pth
└── loss/
    ├── night600/
    │   └── LOSSTYPE_*_TRIWeight*/
    │       └── transformer_best_mAP.pth
    └── nightreid/
        └── <loss_method>/<evaluation_protocol>/
            └── test_log.txt
```

The `night600` and `nightreid` folders contain the DDAM checkpoints for the corresponding datasets, including the hyperparameter experiments. The `loss` folder contains the representative loss-function comparison experiments. Each trained model file is named `transformer_best_mAP.pth`; pass the required checkpoint path to `TEST.WEIGHT` when running the testing commands below.

### Testing

```bash
# NightReID
python test.py \
  --config_file configs/nightreid/DDAM.yml \
  DATASETS.ROOT_DIR /path/to/your_dataset_root \
  TEST.WEIGHT ./outputs/nightreid/528wD/LOSSTYPE_ddamtriplet_TRIWeight1.5_APS3_ANS1/transformer_best_mAP.pth

# Night600
python test.py \
  --config_file configs/night600/DDAM.yml \
  DATASETS.ROOT_DIR /path/to/your_dataset_root \
  TEST.WEIGHT ./outputs/night600/LOSSTYPE_ddamtriplet_TRIWeight1.5_APS3_ANS8/transformer_best_mAP.pth
```
For NightReID, four official evaluation protocols are available. The current dataset loader defaults to `528_wD`. To evaluate another protocol, update the active `self.query_dir` and `self.gallery_dir` assignments in `datasets/nightreid.py` according to the following table:

| Protocol | Query directory | Gallery directory |
|---|---|---|
| `528_wD` | `query/` | `bounding_box_test_withDistractors/` |
| `528_woD` | `query/` | `bounding_box_test-528-noDistractors/` |
| `1000_wD` | `query-1000/` | `bounding_box_test_withDistractors/` |
| `1000_woD` | `query-1000/` | `bounding_box_test-1000-noDistractors/` |

Here, `wD` and `woD` denote evaluation with and without distractor identities, respectively. Keep only one query-directory assignment and one gallery-directory assignment active when switching protocols.

## Results

### Table 1: Comparison with State-of-the-Art Methods

Results are reported using mAP and Rank-1 accuracy. `w/ D` and `w/o D` denote evaluation with and without distractor identities.

<p align="center">
  <img src="res/table1_sota.png" width="94%" alt="Comparison with state-of-the-art methods">
</p>

DDAM achieves **53.7% mAP / 68.8% Rank-1** on NightReID 528 IDs with distractors and **12.2% mAP / 25.8% Rank-1** on Night600.

### Figure 3: Ablation Study

<p align="center">
  <img src="res/fig3_ablation.png" width="86%" alt="DDAM ablation study">
</p>

Adding the DDAM objective consistently improves mAP and Rank-1 on Night600 and all four NightReID protocols.

### Figure 4: Hyperparameter Analysis

<p align="center">
  <img src="res/fig4_sensitivity.png" width="76%" alt="DDAM hyperparameter analysis">
</p>

Sensitivity analysis of the maximum negative participation length and the number of farthest same-identity samples on Night600.

### Figure 5: Model Complexity

<p align="center">
  <img src="res/fig5_complexity.png" width="72%" alt="Model complexity comparison">
</p>

DDAM retains a single-branch architecture and applies its mining strategy only during training.

### Table 2: Comparison with Representative Loss Functions

<p align="center">
  <img src="res/table2_loss.png" width="94%" alt="Comparison with representative loss functions">
</p>

DDAM outperforms hard-mining triplet, weighted triplet, and RRSITR on both NightReID and Night600.

### Figure 6: Feature Distance Distributions

<p align="center">
  <img src="res/fig6_distance.png" width="84%" alt="Intra-class and inter-class distance distributions">
</p>

DDAM produces clearer separation between intra-class and inter-class distance distributions on both datasets.

## Released Feature Artifacts

- `outputs/night600/`: DDAM, hard-mining triplet, and no-DDAM baseline features.
- `outputs/nightreid_4protocols/`: DDAM and hard-mining triplet features for all four NightReID protocols.

## Citation

If this project is useful in your research, please cite:

```bibtex
@misc{wen2026ddam,
  title  = {Dynamic Difficulty-Aware Mining for RGB-Based Low-Light Person Re-Identification},
  author = {Y. T. Wen and W. J. Xiang and H. Zhang and X. X. Zhu and H. S. Liu and H. Q. Zeng and J. Q. Zhu},
  year   = {2026}
}
```

## Acknowledgements

This repository is developed from the [NightReID/EDA](https://github.com/msm8976/NightReID) codebase, which follows [TransReID](https://github.com/damo-cv/TransReID) and [reid-strong-baseline](https://github.com/michuanhaohao/reid-strong-baseline). We use the [TransReID-SSL](https://github.com/damo-cv/TransReID-SSL) pretrained backbone and evaluate on [NightReID](https://github.com/msm8976/NightReID) and [Night600](https://github.com/Alexadlu/IDF). The repository also retains optional reference implementations of [AdaSP](https://github.com/Astaxanthin/AdaSP), [Proxy-NCA](https://github.com/dichotomies/proxy-nca), and [person-re-ranking](https://github.com/zhunzhong07/person-re-ranking); these are not used in the main DDAM experiments.
