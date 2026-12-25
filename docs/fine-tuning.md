# Fine-tuning BioCLIP 2 on your own data

You do not need TreeOfLife-200M, WebDataset shards, or a SLURM cluster to fine-tune BioCLIP 2. The training code in this repository also reads a plain CSV file that lists image paths and captions, and runs on a single GPU.

## Do you need to fine-tune?

Try the cheaper options first:

1. **Zero-shot**, with a candidate list restricted to the species that can occur in your data. [pybioclip](https://github.com/Imageomics/pybioclip) supports this directly.
2. **Few-shot or a linear classifier on frozen embeddings.** Extract image embeddings once, then train a small classifier on them. This needs little memory. See `src/evaluation/few_shot.py` for an example.
3. **Fine-tuning**, described below, if neither is accurate enough.

## Hardware

These are starting points, not benchmarks. Memory use depends mostly on the batch size and the number of unfrozen layers.

| Setup | Suggested hardware |
| --- | --- |
| Small dataset, most layers frozen | One recent workstation GPU (e.g., RTX A6000) |
| Large dataset with a distribution gap from TreeOfLife-200M, all layers trained | At least 4 A100/H100 GPUs |

If you run out of memory, reduce `--batch-size`, keep `--grad-checkpointing` on, and unfreeze fewer layers. For reference, BioCLIP 2 itself was trained on 32 H100 GPUs.

## 1. Prepare a dataset

Create one CSV for training and one for validation, each with a column of image paths and a column of captions:

```csv
filepath,title
/data/my-images/0001.jpg,a photo of Animalia Chordata Aves Passeriformes Corvidae Cyanocitta cristata with common name blue jay.
/data/my-images/0002.jpg,a photo of Animalia Chordata Aves Passeriformes Cardinalidae Cardinalis cardinalis with common name northern cardinal.
```

Paths must be absolute, or relative to the directory you launch training from. Quote any caption that contains a comma.

BioCLIP 2 was trained on several text types, so use one (or a mix) of these inside the caption:

| Text type | Example |
| --- | --- |
| Common name | `blue jay` |
| Scientific name | `Cyanocitta cristata` |
| Taxonomic name | `Animalia Chordata Aves Passeriformes Corvidae Cyanocitta cristata` |
| Scientific + common | `Cyanocitta cristata with common name blue jay` |
| Taxonomic + common | `Animalia Chordata Aves Passeriformes Corvidae Cyanocitta cristata with common name blue jay` |

If your metadata has the columns used in [`data/annotation/rare_species/metadata.csv`](../data/annotation/rare_species/metadata.csv) (`kingdom`, `phylum`, `cls`, `order`, `family`, `genus`, `species`, `common_name`, `filepath`), this script writes both files, plus `val_labels.csv` for the evaluation in step 4. Run it from the repository root:

```python
import os

import pandas as pd
from src.imageomics.naming_eval import to_classes

image_root = "/data/my-images"
df = pd.read_csv("metadata.csv").fillna("")

names = pd.Series(list(to_classes(df, "taxon_com")), index=df.index)
data = pd.DataFrame({
    "filepath": [os.path.join(image_root, p) for p in df["filepath"]],
    "title": "a photo of " + names + ".",
    "class": names,
})

# Hold out 10% of the images of each class (classes with fewer than 6 images stay in training)
val = data.groupby("class").sample(frac=0.1, random_state=42)
data.drop(val.index).to_csv("train.csv", index=False)
val.to_csv("val.csv", index=False)
val[["filepath", "class"]].to_csv("val_labels.csv")
```

If near-duplicate images exist (e.g., bursts from one camera trap, or several photos of one individual), split by location or individual instead of by image. Otherwise the validation results will be too optimistic.

## 2. Download the weights

```bash
huggingface-cli download imageomics/bioclip-2 open_clip_model.safetensors --local-dir checkpoints/bioclip-2
```

## 3. Train

On a single GPU, from the repository root:

```bash
python -m src.training.main \
  --model ViT-L-14 \
  --pretrained checkpoints/bioclip-2/open_clip_model.safetensors \
  --dataset-type csv \
  --train-data train.csv \
  --val-data val.csv \
  --csv-separator , \
  --csv-img-key filepath \
  --csv-caption-key title \
  --image-mean 0.48145466 0.4578275 0.40821073 \
  --image-std 0.26862954 0.26130258 0.27577711 \
  --image-interpolation bicubic \
  --lock-image --lock-image-unlocked-groups 3 \
  --lock-text --lock-text-freeze-layer-norm \
  --batch-size 128 \
  --epochs 10 \
  --lr 1e-5 \
  --warmup 100 \
  --precision amp \
  --grad-checkpointing \
  --workers 8 \
  --logs-dir ./logs \
  --name my-fine-tune
```

For several GPUs on one machine, replace `python -m` with `torchrun --nproc_per_node <num-gpus> -m` and add `--local-loss --gather-with-grad`.

Notes on the options:

- **`--image-mean`, `--image-std`**: pass these explicitly. The defaults in this training script are the ImageNet values, but the published model is configured with the values above.
- **`--csv-separator ,`**: the default separator is a tab.
- **`--lock-image-unlocked-groups 3`**: trains the final projection and the last two transformer blocks of the image encoder. Increase it if the model underfits. Remove `--lock-image` and `--lock-text` for full fine-tuning.
- **`--lock-text-freeze-layer-norm`**: required whenever `--lock-text` is used.
- **`--lr`, `--epochs`, `--warmup`**: untuned starting points. `--warmup` counts steps, not epochs. Keep it well below the total number of steps, `epochs * (training images / batch size)`.
- **`--batch-size`**: must not exceed the number of training images, because the last incomplete batch is dropped.

### Few classes and the contrastive loss

The loss treats every other caption in a batch as a negative, including identical ones. If your dataset has few classes compared with the batch size, images of the same species are pushed away from their own caption. In that case, use a smaller batch, or train a classifier on the image embeddings instead (option 2 above). For the same reason, the retrieval metrics logged during validation are hard to interpret when captions repeat, so evaluate classification accuracy as shown below.

### Larger datasets

For millions of images, WebDataset shards are faster to read than individual files. Each sample needs an image and text files sharing the same key, and you select the caption with `--text_type`:

```
000001.jpg
000001.com.txt
000001.sci.txt
000001.taxon.txt
000001.sci_com.txt
000001.taxon_com.txt
```

`--text_type random` picks one of the five text types for each batch and requires all five files. `--text_type taxon_com` (or any other single type) needs only that one. Put a `sizes.json` that maps each shard name to its number of samples next to the shards, or pass `--train-num-samples`. See [`slurm/train.sh`](../slurm/train.sh) for a complete command and [TreeOfLife-toolbox](https://github.com/Imageomics/TreeOfLife-toolbox) for tools that build shards.

## 4. Evaluate and use the result

Checkpoints are saved to `logs/<name>/checkpoints/epoch_<n>.pt`. Compare the fine-tuned model with the original on the same held-out images. The evaluation code takes a CSV with an index column, `filepath`, and `class`, such as the `val_labels.csv` written in step 1:

```bash
python -m src.evaluation.zero_shot_iid \
  --model hf-hub:imageomics/bioclip-2 \
  --pretrained False \
  --data_root . \
  --label_filename val_labels.csv \
  --text_type asis \
  --logs ./logs/eval
```

Run it again with `--model ViT-L-14 --pretrained logs/my-fine-tune/checkpoints/epoch_10.pt` and the same `--image-mean` and `--image-std` values as in training. It is also worth evaluating on data outside your own dataset, since fine-tuning can make the model worse on species it no longer sees.

To use the checkpoint in Python with [OpenCLIP](https://github.com/mlfoundations/open_clip):

```python
import open_clip

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14",
    pretrained="logs/my-fine-tune/checkpoints/epoch_10.pt",
    image_mean=(0.48145466, 0.4578275, 0.40821073),
    image_std=(0.26862954, 0.26130258, 0.27577711),
)
tokenizer = open_clip.get_tokenizer("ViT-L-14")
```
