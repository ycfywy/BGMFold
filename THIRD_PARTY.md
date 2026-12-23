# Source notices

- `bgmfold/vendor/rnabert/` retains the copyright and Apache-2.0 notices present in the original model/configuration/tokenizer files, including upstream Google/Hugging Face/NVIDIA/Meta attribution.
- The GB.RNA materials have their own upstream terms. The existing GenBio community notice is retained in `bgmfold/vendor/GENBIO_COMMUNITY_LICENSE.txt`; pretrained and downstream model weights are not bundled here.
- NumPy, pandas, PyTorch, Transformers, Matplotlib and optional MultiMolecule are external dependencies and retain their own licenses.
- Dataset ownership/source information is retained in `data/README.md`. This staging directory does not select a new repository-wide license for the authors' project-specific code or grant new rights to upstream datasets/models.

`docs/source_map.json` records the source-to-release module mapping. Core parameter names used by task checkpoints are retained. This release also adapts the training and analysis launchers and the RNA encoder loading guard.
