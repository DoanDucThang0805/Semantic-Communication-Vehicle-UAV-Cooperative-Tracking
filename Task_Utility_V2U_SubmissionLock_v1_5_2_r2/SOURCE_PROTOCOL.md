# Source protocol - V2U4Real real data

- Dataset: https://huggingface.co/datasets/VJiaLi/V2U4Real
- Official code: https://github.com/VjiaLi/V2U4Real
- Paper: Li et al., CVPR 2026, V2U4Real.

The run-time R0 checkpoint is authoritative for the exact Hugging Face revision and archive inventory. Do not hard-code a moving `main` revision into a scientific result after R0 has produced `resolved_revision`.

Expected extracted tree follows the official repository:

`<root>/<split>/<sequence>/1/ouster/*.pcd`

`<root>/<split>/<sequence>/1/yaml/ouster/*.yaml`

and the same under agent `2`.

Development policy for this project:

- use official train for internal train/validation by complete sequence;
- do not use official val as fresh confirmation because previous experiments opened it;
- keep official test unopened until deployable method and configuration are frozen.
