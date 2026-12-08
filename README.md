# Lightweight small-object detector for UAV-based wildlife monitoring in forest canopy environments

Code for the manuscript submitted to the *Journal of Electronic Imaging*.

Jing Hu, Feng Ren, Jianxiang Li, Lang Yang, Shumin Huang
School of Mathematics and Computer Science, Wuhan Polytechnic University

## What this is

A lightweight DETR-style detector for animals in UAV imagery of forest canopy. The detection levels are set from the measured scale distribution of the instances, the backbone stage that goes idle once the levels move up is removed, and positional information is preserved at two points in the neck. The resulting model has 2.54 M parameters.

The architecture is defined declaratively in `configs/cfg/dfine-n.yaml`: an HGNetv2-B0 backbone truncated after stage P4, a two-level hybrid encoder with DySample upsampling and a coordinate-attention block, and a D-FINE transformer decoder on strides [8, 16].

## Built on

This repository is derived from [DEIM](https://github.com/ShihuaHuang95/DEIM) (Apache License 2.0), which is itself modified from [RT-DETR](https://github.com/lyuwenyu/RT-DETR). The upstream license is kept in `LICENSE`. Modifications for this paper are in the backbone truncation, the encoder configuration, and the detection levels, all expressed through the configuration files listed below.

## Install

```
conda create -n uavdet python=3.11 -y
conda activate uavdet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data

Both benchmarks are public and are used with their official splits.

- AEWD: https://github.com/maml1116/AEWD
- WAID: https://github.com/xiaohuicui/WAID

Place them so that the paths in `configs/dataset/rf_AEWD_detection.yml` and `configs/dataset/rf_WAID_detection.yml` resolve, or edit `img_folder` and `ann_file` in those two files to point at your copies. The defaults expect:

```
data/AEWD/Images/
data/AEWD/Annotation/train.json
data/AEWD/Annotation/test.json
data/WAID/images/train/
data/WAID/images/valid/
data/WAID/annotations/instances_train.json
data/WAID/annotations/instances_valid.json
```

## Train

AEWD:

```
python train.py -c configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml --use-amp --seed 0
```

WAID:

```
python train.py -c configs/yaml/rf_deim_dfine_hgnetv2_n_mg_WAID.yml --use-amp --seed 0
```

The pretrained HGNetv2-B0 backbone weights are in `weight/hgnetv2/`.

## Evaluate

```
python train.py -c configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml --test-only -r <checkpoint.pth>
```

## Parameter count and complexity

```
python count_params.py -c configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml
python check_flops.py  -c configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml
python bench_fps.py    -c configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml
```

## Layout

```
configs/cfg/dfine-n.yaml                             architecture graph
configs/yaml/rf_deim_dfine_hgnetv2_n_mg.yml          AEWD training recipe
configs/yaml/rf_deim_dfine_hgnetv2_n_mg_WAID.yml     WAID training recipe
configs/dfine/dfine_hgnetv2_n_custom.yml             shared model and optimizer settings
configs/dataset/                                     dataset paths
engine/                                              model, data pipeline, solver
tools/                                               inference, export, benchmarking
weight/hgnetv2/                                      pretrained backbone
```

## License

Apache License 2.0, inherited from DEIM. See `LICENSE`.
