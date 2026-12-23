# DEPfold TR1 training split

The prepared Parquet contains 20,431 RNAs of 33–498 nt. The fields are `id`, `sequence` and `secondary_structure`. The sequences were normalized to uppercase RNA. DEPfold relation 3 and 5 arcs were converted to undirected pairs and validated against the exported dot-bracket annotations.

TR1 contains the TR0 sequences and mutants derived from bpRNA-new target sequences. Its pairing labels are retained from DEPfold. Report this protocol separately from the TR0 experiments.

The source archive and dataset construction are described by DEPfold. [Training data](https://github.com/Vicky-0256/DEPfold/blob/main/data/bp_TR1.pkl) · [DEPfold manuscript](https://homepages.inf.ed.ac.uk/scohen/iclr25depfold.pdf)
