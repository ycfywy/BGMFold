# Pretrained encoders / 预训练模型

Run from the BGMFold root. Training and the frozen layer probes use GB.RNA. The comparative attention analyzer supports four local pretrained encoders.

| Local path | Model |
|---|---|
| `models/pretrained/gbrna/` | [GB.RNA-1.6B](https://huggingface.co/genbio-ai/GB.RNA-1.6B) |
| `models/pretrained/rinalmo/` | [MultiMolecule RiNALMo-Giga](https://huggingface.co/multimolecule/rinalmo-giga) |
| `models/pretrained/rnafm/` | [MultiMolecule RNA-FM](https://huggingface.co/multimolecule/rnafm) |
| `models/pretrained/rnaernie/` | [MultiMolecule RNAErnie](https://huggingface.co/multimolecule/rnaernie) |

```bash
hf download genbio-ai/GB.RNA-1.6B --local-dir models/pretrained/gbrna --exclude "*safetensors*"
hf download multimolecule/rinalmo-giga --local-dir models/pretrained/rinalmo
hf download multimolecule/rnafm --local-dir models/pretrained/rnafm
hf download multimolecule/rnaernie --local-dir models/pretrained/rnaernie
```

The GB.RNA command downloads the indexed PyTorch shards. Keep the index and every referenced shard. Install `pip install -e '.[attention]'` in the same environment for the three MultiMolecule implementations. The local model directories ignore downloaded weights.

预训练模型按上表放到本地目录。使用训练脚本时把 GB.RNA 目录传给 `--encoder-path`，逐层分析则用 `--encoder-path` 指向对应 encoder。四模型分析脚本读取上表目录名。另见[模型权重](../README.md)和[运行命令](../../README.zh-CN.md)。
