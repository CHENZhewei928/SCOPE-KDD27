# Third-party notices

Parts of this repository are adapted from the projects below. Their copyright and permission notices are
reproduced as published by the upstream repositories.

## GLNN (Graph-less Neural Networks)

<https://github.com/snap-research/graphless-neural-networks>. The training pipeline, configurations and data
loading in `node_classification/` descend from GLNN through NOSMOG.

```
Copyright Snap Inc. 2021.

All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## gnn-benchmark

<https://github.com/shchur/gnn-benchmark>. `SparseGraph`, `load_npz_to_sparse_graph`, `sample_per_class` and
`get_train_val_test_split` in `node_classification/dataloader.py` (CPF data loading) follow this code,
via CPF and GLNN.

```
MIT License

Copyright (c) 2018 Maximilain Mumme, Oleksandr Shchur, Technical University of Munich

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Other sources

- NOSMOG (<https://github.com/meettyj/NOSMOG>): the code base this repository extends.
- CPF (<https://github.com/BUPT-GAMMA/CPF>): `node_classification/data_preprocess.py` is adapted from it.
- DGL (<https://github.com/dmlc/dgl>, Apache License 2.0): the SAGE teacher in `node_classification/models.py`
  is adapted from the ogbn-products GraphSAGE example.
