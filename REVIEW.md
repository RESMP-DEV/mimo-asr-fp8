<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/mimo-asr-fp8

## What matters

- `quantize_fp8.py` owns the CUDA quantizer, the `FP8Linear` implementation, and the `load_fp8_model` loader.
- `quantize_fp8_stream.py` is the streaming CPU quantizer for hosts that cannot load the full BF16 source checkpoint or lack a compatible CUDA kernel.
- Generated checkpoints store custom `FP8Linear` buffers and must load through `load_fp8_model`; they are not drop-in `AutoModel.from_pretrained` artifacts.
- Model weights, configuration, and model-specific evaluation receipts live on Hugging Face, not in this repository.

## Blocking

- A change that presents a checkpoint as loadable by standard `AutoModel.from_pretrained` without the `load_fp8_model` path.
- A change to the `FP8Linear` buffer format or `load_fp8_model` that does not update both in the same pull request.
- A change that adds model weights or model-specific evaluation receipts to this repository.

## Accepted

- Tooling is MIT licensed; model weights remain governed by the source model's license.
- The scripts import Xiaomi's `src.mimo_audio` package and run from the root of the upstream checkout.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- The README names no test command; the PR body records the exact command run and its exit code.
- Any checkpoint-format change records a successful load through `load_fp8_model` in the PR body.
