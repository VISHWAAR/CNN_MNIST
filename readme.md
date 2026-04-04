# CNN from Scratch — NumPy Only

A Convolutional Neural Network built entirely from scratch using NumPy, trained on the MNIST handwritten digit dataset. No PyTorch. No TensorFlow. Just arrays, math, and backpropagation implemented by hand.

---

## What this is

This was a learning project — the goal was to actually understand what happens inside a CNN, not just call `.fit()` on one. Every layer, every gradient, every weight update is written manually.

The network goes through the full pipeline:

**Convolution → ReLU → Max Pooling → Flatten → Fully Connected → Sigmoid**

---

## Architecture

| Layer | Details |
|---|---|
| Conv Layer | 4 filters, 3×3 kernel, stride 1, no padding |
| Activation | ReLU (applied inside conv) |
| Pooling | Max pooling, 2×2 window, stride 2 |
| Flatten | Reshapes pooled output to 1D |
| Fully Connected | Dense layer with sigmoid activation |
| Output | 10 neurons (one per digit class) |

---

## Files

```
CNN.ipynb        — main notebook with all layers and training loop
cnn_weights.npz  — saved weights after training (generated on run)
```

---

## How to run

1. Open `CNN.ipynb` in Google Colab or Jupyter
2. Run all cells in order
3. The model trains on the first 150 samples of MNIST for 150 epochs
4. Weights are saved to `my_cnn.npz` after training

**Dependencies:**
```
numpy
matplotlib
datasets  (HuggingFace — for loading MNIST)
```

Install with:
```bash
pip install numpy matplotlib datasets
```

---

## Implementation notes

- The dataset is loaded via HuggingFace's `ylecun/mnist` and normalized to `[0, 1]`
- Labels are one-hot encoded manually
- Loss function is Mean Squared Error (MSE)
- Backpropagation is implemented in each layer's `backward()` method
- Weights are saved and loadable via `save_weights()` / `load_weights()`

**Known limitation:** Training on the full dataset is slow — the conv layer uses plain Python loops, not vectorized operations. It's intentionally unoptimized since the point was understanding, not speed.

---

## Why I built this

Completing Andrew Ng's CNN course on DeepLearning.AI made me want to verify whether I actually understood the mechanics or just followed along. This notebook is that verification. If you're learning CNNs and want to see the internals without framework magic, this might be useful to read through.

---

## What's next

- Vectorize the conv layer using `im2col`  
- Add softmax + cross-entropy loss  
- Experiment with multiple conv layers
