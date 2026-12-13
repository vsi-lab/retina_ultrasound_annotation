# Retinal Ultrasound Segmentation

[![ci](https://github.com/vsi-lab/retina_ultrasound_annotation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vsi-lab/retina_ultrasound_annotation/actions/workflows/ci.yml)

Segmentation of the retina and choroid in ocular B-scan ultrasound. The repository
contains one data, augmentation, and evaluation pipeline shared by three model
families:

- **UNet++** with a ResNet-50 encoder ([segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)), the default in `configs/config_usg.yaml`;
- **TransUNet** (R50 + ViT-B/16, ImageNet-21k weights);
- **USFM UPerNet**, the [UltraSound Foundation Model](https://github.com/openmedlab/USFM), set up in Colab through `notebooks/USFM_Ultrasound.ipynb`.

Augmentations are previewed as image and mask pairs so that clinicians can check
that anatomy is preserved. The task follows the TVST 2025 study on retinal
detachment segmentation in ocular ultrasonography ([PMC11875030](https://pmc.ncbi.nlm.nih.gov/articles/PMC11875030/)).

---

## Data and privacy

- No patient data is distributed with this repository. Images and masks live in
  `work_dir/`, which is git-ignored.
- Frames exported from the ultrasound device carry the patient name, patient ID,
  exam date and time, and examiner name in their top rows. Every figure the code
  saves blacks out those rows first (`utils/redact.py`). Check any figure before
  committing it, and never commit raw frames, masks, or anything under `work_dir/`.

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

TransUNet and its ImageNet-21k weights (only needed for `model.name: transunet_npz`):

```bash
pip install "git+https://github.com/Beckschen/TransUNet@192e441f2e2979ea289b4f521dd6d07a2d0f1f5f#egg=transunet"
mkdir -p work_dir/vit_checkpoint/imagenet21k
curl -L 'https://storage.googleapis.com/vit_models/imagenet21k/R50%2BViT-B_16.npz' \
     -o work_dir/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz
```

---

## Data layout

Each experiment is self-contained in one folder:

```
work_dir/
 ├── images/
 │    ├── Patient1/
 │    │     ├── Subject 1.1.png
 │    │     └── ...
 │    └── Patient2/ ...
 ├── masks/                                # mirrors images/ with the same file names
 ├── metadata/
 │    ├── labels.csv                       # image_path, mask_path, patient_id, scan_id, diagnosis
 │    ├── train.csv, val.csv, test.csv     # patient-level splits
 │    └── stats.csv
 ├── meta.json                             # Supervisely class definitions
 └── obj_class_to_machine_color.json       # Supervisely class to gray-level mapping
```

`tools/build_ultrasound_index` scans `images/` and `masks/`, pairs files by name,
converts color masks to class-ID masks using the Supervisely files, computes size
and class-presence statistics, and writes patient-level splits (`--test` and `--val`
take patient IDs):

```bash
python -m tools.build_ultrasound_index --config configs/config_usg.yaml --test 3,8 --val 5 --out work_dir
```

Set `work_root` in `configs/config_usg.yaml` to the folder above (default: `work_dir`).

---

## Training and evaluation

```bash
python -m training.train_seg --config configs/config_usg.yaml --out work_dir/runs/seg
python -m training.eval_seg  --config configs/config_usg.yaml \
       --ckpt work_dir/runs/seg/best.ckpt --out work_dir/runs/seg/eval
```

**Classes.** Background, retina, and choroid (`data.labels`); a five-class variant
adding vitreous humor and optic nerve is kept, commented out, in the config.

**Loss.** A weighted sum of Dice and focal loss (`loss.dice_weight`, `loss.focal_weight`,
`loss.focal_gamma`). Dice is robust to the strong foreground–background imbalance of
these masks; focal loss down-weights easy pixels.

**Metrics.** Per-class Dice for retina and choroid, and their *present-only* variants
(`diceP_*`), which average only over images where the class appears; foreground Dice,
the mean over retina and choroid; and per-class pixel share (ground truth vs.
prediction) to expose over- or under-segmentation. Pixel accuracy is computed but not
reported, because background dominates every frame.

### Prediction previews

```bash
python -m utils.preview_predictions \
    --config configs/config_usg.yaml \
    --ckpt work_dir/runs/seg/best.ckpt \
    --eval_csv work_dir/metadata/test.csv \
    --out_dir work_dir/preview_predictions \
    --num_samples 6 --pred_mode prob --th 0.50 --prob_contrast auto --gt_mode raw
```

`--pred_mode` accepts `prob`, `binary`, or `argmax`; `--gt_mode` accepts `raw` or `colorized`.

<img src="docs/images/prediction_panel.png" width="100%" alt="Prediction panel: input B-scan, ground-truth mask, predicted mask, per-class Dice">

*Left to right: input B-scan (device header removed), ground truth, prediction, and per-class Dice for this image.*

---

## Augmentation and preprocessing

The same transform functions are used for training and for the previews, so the
previews show exactly what the model sees.

**Preprocessing.** Optional despeckling (`data.despeckle: median3`, a 3×3 median filter
on the image only), then normalization (`data.normalize: zscore | minmax | log`) and
resizing (`data.resize`, e.g. `[512, 512]`) inside the dataset.

| Augmentation | Image | Mask | Purpose |
|---|:-:|:-:|---|
| Rotate | ✓ | ✓ | Probe tilt or eye rotation |
| Shear | ✓ | ✓ | Probe pressure or tissue deformation |
| Horizontal flip | ✓ | ✓ | Left/right eye or reversed probe orientation |
| Scale | ✓ | ✓ | Probe distance (e.g. ×0.98–1.02) |
| Translate | ✓ | ✓ | Small probe or patient movement |
| Speckle noise | ✓ | — | Multiplicative Gaussian noise; device-to-device speckle |
| Gamma | ✓ | — | Gain and dynamic-range variation |

```bash
python -m utils.preview_augs --config configs/config_usg.yaml --n 4
```

Each preview panel (`work_dir/aug_previews/<stem>__preview_panel.png`) shows, for one
frame, every augmentation at a fixed representative setting from the config, image on
the left and mask on the right:

<img src="docs/images/preview_panel.png" width="100%" alt="Augmentation preview panel: each augmentation applied to one B-scan and its mask">

---

## Repository structure

```
configs/config_usg.yaml        data, model, augmentation, and loss settings
models/model_factory.py        UNet++, U-Net, and TransUNet construction
models/segformer_wrap.py       SegFormer wrapper (experimental)
training/                      dataset, augmentations, losses, metrics, train and eval loops
training/feature_clf.py        detachment / hemorrhage / normal classification from features
                               of a trained segmentation model
tools/build_ultrasound_index.py  CSV splits and dataset statistics
tools/convert_to_usfm.py       export to the USFM dataset format
tools/Usfm_pred_compare.py     Dice from saved USFM prediction masks
utils/preview_augs.py          augmentation preview panels
utils/preview_predictions.py   prediction preview panels
utils/redact.py                removes the device header from saved figures
notebooks/                     USFM Colab setup; mask inspection
tests/                         smoke tests for training, evaluation, and redaction
```

Run the tests with `pytest`. The training and evaluation smoke tests download
pretrained encoder weights, so they need network access.

---

## Citation

This work was presented at ARVO 2026:

> S. Verma, E. Lee, F. Murati, and I. Kozak, *Transformer-Based Segmentation of Retina
> and Choroid in Ophthalmic Ultrasound*, ARVO Annual Meeting, 2026 (abstract).

```bibtex
@inproceedings{verma2026usg,
  title     = {Transformer-Based Segmentation of Retina and Choroid in Ophthalmic Ultrasound},
  author    = {Verma, Saurav and Lee, Eungjoo and Murati, Felipe and Kozak, Igor},
  booktitle = {ARVO Annual Meeting},
  year      = {2026},
  note      = {Abstract}
}
```

---

## References

- *Automated Detection of Retinal Detachment Using Deep Learning-Based Segmentation on
  Ocular Ultrasonography Images*, Translational Vision Science & Technology, 2025.
  [PMC11875030](https://pmc.ncbi.nlm.nih.gov/articles/PMC11875030/)
- J. Chen et al., *TransUNet: Transformers Make Strong Encoders for Medical Image
  Segmentation*, 2021. [arXiv:2102.04306](https://arxiv.org/abs/2102.04306)
- J. Jiao et al., *USFM: A Universal Ultrasound Foundation Model Generalized to Tasks and
  Organs towards Label Efficient Image Analysis*, Medical Image Analysis, 2024.
  [Code](https://github.com/openmedlab/USFM)
- A. Buslaev et al., *Albumentations: Fast and Flexible Image Augmentations*,
  Information, 2020. [albumentations.ai](https://albumentations.ai)

---

## License

[MIT](LICENSE).
