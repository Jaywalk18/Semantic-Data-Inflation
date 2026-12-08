# SDI

**[Semantic-guided data augmentation for self-supervised visual pattern learning: Leveraging foundation model priors](https://doi.org/10.1016/j.patcog.2026.114822)**

Tianjian Zhou, Jie Jiang, Yishan Li, Lixin Zhan, Rui Qi, Liang Bai · *Pattern Recognition* 183 (2027), 114822

Semantic Data Inflation (SDI) uses an object's bounding box or mask to guide image cropping. The generator pairs each training image with an augmented view for self-supervised learning.

<p align="center">
  <img src="assets/sdi-pipeline.jpg" width="90%" alt="SDI pipeline showing how image resolution and quality determine the guidance used for cropping">
</p>

## Setup

Install PyTorch 2.6.0 and torchvision 0.21.0 for your hardware, then install the remaining dependencies.

```bash
git clone https://github.com/Jaywalk18/Semantic-Data-Inflation.git
cd Semantic-Data-Inflation
python -m pip install -r requirements.txt
```

YOLO11x downloads on first use. For segmentation, place the [SAM-H checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) in the repository root.

## Run

Generate training pairs from the native CIFAR-10 images. Use `--data_name cifar100` for CIFAR-100.

```bash
python semantic_data_inflation.py --data_name cifar10 --train_dir data/cifar --download --output_dir output/cifar10
```

For a custom dataset, point `--train_dir` at a directory with one subfolder per class. Choose a new output directory. Its `pairs.csv` links each original image to its augmented view and records the guidance and crop coordinates.

## Code layout

- [sdi.py](sdi.py) implements image quality scoring, routing, and guided cropping.
- [semantic_data_inflation.py](semantic_data_inflation.py) loads the dataset and writes the image pairs.

## Citation

```bibtex
@article{zhou2027sdi,
  title   = {Semantic-guided data augmentation for self-supervised visual pattern learning: Leveraging foundation model priors},
  author  = {Zhou, Tianjian and Jiang, Jie and Li, Yishan and Zhan, Lixin and Qi, Rui and Bai, Liang},
  journal = {Pattern Recognition},
  volume  = {183},
  pages   = {114822},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.114822}
}
```

## Credits and licenses

The generator uses [Ultralytics YOLO11x](https://github.com/ultralytics/ultralytics/tree/v8.3.169) for bounding boxes and [Segment Anything](https://github.com/facebookresearch/segment-anything) for masks. The paper's self-supervised training setup uses [solo-learn](https://github.com/vturrisi/solo-learn) (Turrisi da Costa et al., JMLR 2022).

[Citation metadata](CITATION.cff) · [SDI license (MIT)](LICENSE) · [Ultralytics license (AGPL-3.0)](https://github.com/ultralytics/ultralytics/blob/v8.3.169/LICENSE) · [Segment Anything license (Apache-2.0)](https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/LICENSE)
