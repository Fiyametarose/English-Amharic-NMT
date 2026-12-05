# HornMT English–Amharic corpus

`hornmt_english_amharic.csv` is the complete 2,030-pair English–Amharic slice
prepared from the parallel `eng.txt` and `amh.txt` files in
[HornMT](https://github.com/asmelashteka/HornMT), at upstream commit
`e67b5bc341e5893ef1f3f167a5022694c6da76d8`.

**Attribution:** Asmelash Teka Hadgu, Gebrekirstos G. Gebremeskel, and Abel
Aregawi. *HornMT – Machine Translation Benchmark Dataset for Languages in the
Horn of Africa* (2022, version 1.0.0). [GitHub repository](https://github.com/asmelashteka/HornMT),
[DOI: 10.5281/zenodo.6369442](https://doi.org/10.5281/zenodo.6369442).
The dataset is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The source-code license in the repository root does not apply to this dataset.

The CSV preserves the upstream row order and text and adds the columns
`English Sentence` and `Amharic Sentence`; it does not include the other
languages or metadata. It was produced by
[`scripts/prepare_hornmt.py`](../scripts/prepare_hornmt.py). Upstream
`metadata.tsv` preserves the source and publication details for each row in the
same order; see the
[pinned upstream metadata file](https://github.com/asmelashteka/HornMT/blob/e67b5bc341e5893ef1f3f167a5022694c6da76d8/metadata.tsv).
Prepared CSV SHA-256:
`897728cfe92ebb5036c7a29be1086cc98554def554fc5086abfe3f285c0b6821`.

This is a benchmark corpus, but this repository does not use or claim an
independent official benchmark evaluation. Training reports an internal
source-grouped held-out split from this same corpus; test rows are kept out of
training and checkpoint selection.
