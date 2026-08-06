# MiMo ASR FP8 tools

Quantization and loading tools for the
[`RESMP-DEV/MiMo-V2.5-ASR-FP8`](https://huggingface.co/RESMP-DEV/MiMo-V2.5-ASR-FP8)
model artifact.

Code lives here; model weights, configuration, and model-specific evaluation
receipts live on Hugging Face.

## Layout

- `quantize_fp8.py`: CUDA quantizer, FP8 linear implementation, and loader.
- `quantize_fp8_stream.py`: streaming CPU quantizer for hosts that cannot load
  the full BF16 source checkpoint or lack a compatible CUDA kernel.

## Use

The scripts import Xiaomi's `src.mimo_audio` package. Clone both repositories
and place these scripts at the root of the upstream checkout:

```bash
git clone https://github.com/XiaomiMiMo/MiMo-V2.5-ASR.git
git clone https://github.com/RESMP-DEV/mimo-asr-fp8.git
cp mimo-asr-fp8/quantize_fp8*.py MiMo-V2.5-ASR/
cd MiMo-V2.5-ASR
pip install -r requirements.txt
pip install -r ../mimo-asr-fp8/requirements.txt
python quantize_fp8_stream.py \
  --model-path /path/to/MiMo-V2.5-ASR \
  --out-dir ./MiMo-V2.5-ASR-FP8
```

For CUDA quantization, use `quantize_fp8.py --device cuda`. Blackwell requires
a PyTorch build carrying compatible CUDA 12.8 or newer kernels.

The generated checkpoint stores custom `FP8Linear` buffers and must be loaded
through `load_fp8_model` from `quantize_fp8.py`; it is not a drop-in standard
`AutoModel.from_pretrained` artifact.

## License

Tooling is MIT licensed. Model weights remain governed by the source model's
license and are not included here.
