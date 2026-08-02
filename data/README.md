# Data

Datasets are **not** committed. They are large, and the artifact scans carry
per-source licences that are not ours to redistribute. This file is the
provenance record instead — fill in a row whenever you download something, so
the thesis's dataset section writes itself and every number stays traceable.

Expected layout (all gitignored):

```text
data/
├── raw/            downloaded as-published, never edited in place
│   ├── shapenet55/
│   ├── pcn/
│   ├── breaking_bad/
│   └── smithsonian/
├── processed/      output of experiments/prepare_data.py (.npy point clouds)
└── cache/          on-the-fly surface-sampling cache
```

## Provenance log

| Dataset | Source URL | Version / date | Licence | Downloaded by | Notes |
| --- | --- | --- | --- | --- | --- |
| ShapeNet-55 | | | | | PoinTr layout: `shapenet_pc/` + `ShapeNet-55/*.txt` |
| PCN | | | | | needs `PCN.json` split file |
| Breaking Bad | breaking-bad-dataset.github.io | | | | use the `artifact` subset |
| Smithsonian Open Access | 3d.si.edu | | | | CC0, but record per-object IDs |
| EDH inscriptions | edh.ub.uni-heidelberg.de | | | | check reuse terms for images |

## Expected directory layouts

The readers in `mosaic/data/datasets/benchmarks.py` assume each dataset is laid
out exactly as its authors ship it. `tests/test_benchmark_datasets.py` validates
the indexing logic against synthetic mini-copies of these layouts, which catches
path-template and split-file errors — but it cannot catch a mismatch between the
documented layout and what the archive actually contains. **Verify that once, by
hand, when the data lands**, and correct the reader if it differs.

```text
# ShapeNet-55 (PoinTr release)
shapenet55/shapenet_pc/<taxonomy_id>-<model_id>.npy    # 8192 complete points
shapenet55/ShapeNet-55/{train,test}.txt

# PCN
pcn/PCN.json
pcn/<split>/partial/<category>/<model>/{00..07}.pcd
pcn/<split>/complete/<category>/<model>.pcd

# Breaking Bad
breaking_bad/<subset>/<category>/<object>/fractured_<k>/piece_<n>.obj
```

## Preparing artifact meshes

```bash
python experiments/prepare_data.py \
    --input data/raw/smithsonian \
    --output data/processed/smithsonian \
    --n-points 16384 --method poisson
```

Writes `manifest.json` alongside the clouds recording point counts, face counts,
watertightness and any files that failed to load. That manifest is the dataset
statistics table for the thesis — do not regenerate it without keeping the old
copy if numbers have already been reported from it.

## Splits

Splits are derived by hashing each item's relative path
(`mosaic/data/datasets/artifact.py::deterministic_split`), not by shuffling.
Adding artifacts to a folder later therefore leaves every existing item in the
split it was already in. A shuffled split would silently reshuffle and leak
yesterday's test items into today's training set — which is the kind of error
that invalidates a whole results table and is almost impossible to notice after
the fact.

Datasets that ship their own official split (ShapeNet-55, PCN) use it; hashing
is only the fallback for loose directories of meshes.
