# DINO-defect

This repository presents a lightweight coursework version of a defect detection project based on **DINOv3-FPN + RetinaNet** and **ResNet50-FPN + RetinaNet**. It includes three demo datasets (**GC10**, **NEU-DET**, and **Welding**), sample data splits for GitHub display, training code, and representative qualitative results.

## Test-set performance
The table below reproduces the test-set comparison from the provided performance figure.

| Dataset | ResNet50 (8.1M) mAP@0.50 | ResNet50 mAP@0.50:0.95 | ResNet50 Recall | ResNet50 FPS | DINOv3 (6.4M) mAP@0.50 | DINOv3 mAP@0.50:0.95 | DINOv3 Recall | DINOv3 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GC10 | 0.5584 | **0.2481** | **0.3627** | 58.8730 | **0.5706** | 0.2461 | 0.3580 | **67.7902** |
| NEU-DET | 0.5701 | 0.2192 | 0.4181 | 82.4844 | **0.6613** | **0.2581** | **0.4245** | **90.3340** |
| Welding | 0.2912 | 0.0989 | 0.2799 | 31.6814 | **0.4766** | **0.2039** | **0.3879** | **36.0541** |

### Performance observations
- **DINOv3 outperforms ResNet50 on mAP@0.50 for all three datasets.**
- On **NEU-DET** and **Welding**, DINOv3 is consistently better across mAP, recall, and FPS.
- On **GC10**, ResNet50 is slightly better on `mAP@0.50:0.95` and recall, while DINOv3 is better on `mAP@0.50` and inference speed.
- Even with fewer trainable parameters in this comparison setting, **DINOv3 achieves the stronger overall accuracy-speed tradeoff**.

## Qualitative results
Below are representative qualitative examples from [results/visualization/](results/visualization/). These figures are intended to show the visual detection quality on each dataset and to complement the quantitative test metrics above.

### GC10
![GC10 qualitative result](results/visualization/GC10.png)

On GC10, both backbones are competitive, but the quantitative table shows that DINOv3 provides a slightly better `mAP@0.50` together with higher FPS, while ResNet50 remains marginally stronger on stricter localization and recall.

### NEU-DET
![NEU-DET qualitative result](results/visualization/NEU-DET.png)

On NEU-DET, DINOv3 shows the clearest advantage in this project, improving both detection accuracy and inference throughput over ResNet50.

### Welding
![Welding qualitative result](results/visualization/Welding.png)

On Welding, DINOv3 brings a substantial gain in `mAP@0.50`, `mAP@0.50:0.95`, and recall, suggesting that the transformer-based representation is more robust for this dataset.

## Project overview
- Backbone options: **DINOv3-FPN** and **ResNet50-FPN**
- Detector: **RetinaNet**
- Task: surface defect detection on **GC10**, **NEU-DET**, and **Welding**
- Data in this repository: **sampled subsets for demonstration**, not full benchmark releases

## Repository structure
```text
DINO-defect/
├── README.md
├── data/
│   ├── README.md
│   ├── GC10/
│   ├── NEU/
│   ├── Welding/
│   ├── gc10.yaml
│   ├── neu.yaml
│   └── welding.yaml
├── dinov3/
├── src/
│   ├── detection/
│   └── utils/
├── results/
│   ├── figures/
│   ├── visualization/
│   └── metrics.md
├── train.py
├── requirements.txt
└── .gitignore
```

## Data note
Only lightweight sample splits are included so the repository remains suitable for GitHub.

Each included dataset keeps the same structure:
- `images/train`, `images/val`, `images/test`
- `labels/train`, `labels/val`, `labels/test`

If you want to run full experiments, replace the sample folders with the original complete datasets or update the YAML config paths accordingly.

## External dependencies
The repository already includes a local [dinov3/](dinov3/) directory.

For the default DINO training commands to stay short, place pretrained DINO weights under a root-level `weights/` directory, for example:
- `DINO-defect/weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth`

You can still override model repo or weights paths through CLI arguments or `.env` variables if needed.

## Python requirement
- Python >= 3.10
- Recommended: Python 3.10–3.12

## Install
```bash
pip install -r requirements.txt
```

## Example training commands
### GC10 with DINOv3
```bash
python train.py --config data/gc10.yaml --backbone dinov3 --imgsz 1024 512 --batch 8 --out-dir gc10_dinov3_demo
```

### NEU-DET with ResNet50-FPN
```bash
python train.py --config data/neu.yaml --backbone resnet50_fpn --imgsz 224 224 --batch 8 --out-dir neu_resnet50_demo
```

### Welding with DINOv3
```bash
python train.py --config data/welding.yaml --backbone dinov3 --imgsz 640 640 --batch 8 --out-dir welding_dinov3_demo
```

## Outputs
Training outputs are written under `results/<out-dir>/`, including:
- `best_model.pth`
- `metrics.csv`
- `run_config.json`
- validation visualizations
- `train_loss.png`
- `map.png`

Static example figures used for the README are stored in:
- [results/figures/](results/figures/)
- [results/visualization/](results/visualization/)

## Notes
- **PCB is intentionally excluded** from this coursework package.
- The repository keeps the original `src`-based detection pipeline with only lightweight project-level simplifications.
- This version is intended for demonstration, comparison, and coursework presentation rather than a full production benchmark release.
