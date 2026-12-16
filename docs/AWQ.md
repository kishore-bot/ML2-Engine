# Activation-aware 4-bit layer search

This offline experiment evaluates one original FP32 linear projection in Python with NumPy. It adopts activation-aware scaling from [MIT HAN Lab AWQ](https://github.com/mit-han-lab/llm-awq) in an independent limited implementation. It does not load, modify or requantize GGUF. No ML2 inference loader or phone kernel currently consumes this NPZ format.

## Inputs

Pass original weights of shape [output channels, input channels] and representative activations of shape [tokens, input channels]. Use separate documents for calibration and held-out validation. Identical arrays are rejected. The caller must prevent partial overlap. Bias and nonlinear operations are outside the measurement.

~~~sh
python3 -B scripts/awq.py weights.npy calibration.npy heldout.npy layer.npz --group 128 --steps 10
python3 -B scripts/awq.py weights.f32 calibration.f32 heldout.f32 other.npz --columns 2048
python3 -B scripts/test_awq.py
~~~

Use a new output path for each invocation. Supply little-endian float32 NumPy matrices or headerless row-major float32 files with explicit column count. Model parameters must come from a trusted unquantized source. The script maps inputs, scores 128 weight rows and 256 activation rows at a time, and allocates one layer's packed arrays for export.

## Search and acceptance

For each exponent from 0 to 1 inclusive, fit a positive per-channel scale from the calibration mean absolute activations. Normalize the scale range by its geometric midpoint. Quantize each row of W times scale in contiguous groups using an affine unsigned 4-bit grid with a representable zero. Evaluate X divided by scale against those restored weights. The original FP32 projection is the reference. Alpha zero is the unscaled grouped W4 baseline. Ties favor the smallest alpha. Only calibration projection MSE selects the candidate.

The script prints JSON with the candidate scores, chosen exponent and held-out MSE, maximum absolute error and relative L2 against FP32 for both variants. The relative error is null for a zero-energy reference. A held-out MSE regression returns failure and blocks export.

## Experimental format

Load with NumPy allow_pickle=False. The versioned report string contains dimensions. channel_scale holds input factors. q4 holds bytes indexed by output row, group and pair. Even columns use the low nibble. The final group is zero-padded. step is float32 and zero is uint8 per row and group. Restore with the unpack(q4, step, zero, columns) function and evaluate (X / channel_scale) @ restored.T. Dropping input rescaling changes the model.

## Scope of evidence

A seeded 16 by 19 synthetic layer with one outlier channel selected alpha 0.9 at group size 8. Held-out MSE changed from 3.73232 to 0.06560. Changing the test distribution raised MSE from 0.04251 to 0.06453 and failed the acceptance gate. These are deliberately constructed fixtures. Real-model calibration, graph folding, layer interactions, downstream task quality and performance remain unverified.

