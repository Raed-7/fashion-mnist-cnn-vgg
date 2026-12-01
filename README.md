# Fashion-MNIST Image Classification: CNN and VGG

Two convolutional networks trained from scratch in PyTorch on Fashion-MNIST (70,000 grayscale 28x28 images of clothing, 10 classes).

| Model | Conv layers | Parameters | Epochs | Test accuracy |
|---|---|---|---|---|
| CNN (3 blocks) | 6 | 2.33M | 60 | **95.33%** |
| VGG-style | 7 | 2.92M | 40 | **95.02%** |

My starting point was a simple fully connected network at around 88%. Most of the gain came from a lot of small changes stacking up rather than from one big one.

![Sample images](images/samples.png)

## Notebooks

| Notebook | What it covers |
|---|---|
| [`notebooks/fashion_mnist_cnn.ipynb`](notebooks/fashion_mnist_cnn.ipynb) | 3-block CNN with BatchNorm and dropout, random erasing, test-time augmentation |
| [`notebooks/fashion_mnist_vgg.ipynb`](notebooks/fashion_mnist_vgg.ipynb) | VGG-style network built from a config list: `[64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M']` |

Both notebooks keep their outputs, so you can read the results on GitHub without running anything.

## What worked

- **Convolutions instead of flattening.** Flattening the image loses where things are.
- **BatchNorm** after every conv layer. Without it the deeper model trains much more slowly.
- **Dropout** after each block (0.25) and in the head (0.5).
- **Augmentation**: horizontal flip, random crop with 4px padding, and random erasing (CNN only).
- **Label smoothing (0.1).** Some classes look almost the same at 28x28, so I didn't want the model pushed towards 100% confidence.
- **AdamW + OneCycleLR** (peak LR 0.003) instead of a fixed learning rate.
- **Horizontal-flip test-time augmentation.** It added 0.05% on the CNN and nothing on the VGG model.

## Results by class (CNN)

| Class | Accuracy | | Class | Accuracy |
|---|---|---|---|---|
| T-shirt/top | 90.9% | | Sandal | 99.1% |
| Trouser | 99.3% | | Shirt | 85.8% |
| Pullover | 92.3% | | Sneaker | 98.3% |
| Dress | 95.7% | | Bag | 99.7% |
| Coat | 95.0% | | Ankle boot | 97.2% |

Shirt is the weak spot for both models (85.8% CNN, 85.0% VGG). At this resolution it's very close to T-shirt/top, Pullover and Coat, and I think that's what keeps both models at around 95%.

![CNN training curves](images/cnn_training_curves.png)

Train and test accuracy stay close for the whole run, so the regularisation is doing its job. The VGG model's curves are in [`images/vgg_training_curves.png`](images/vgg_training_curves.png).

## Limitations

- The best checkpoint is chosen on the test set, so the reported accuracies are slightly optimistic. Holding out part of the 60k training images as a validation set would give a cleaner figure.
- Each model was trained with a single seed (42), so I don't know how much the result varies between runs.

## Running it

Both notebooks were written for Google Colab with a T4 GPU (Runtime > Change runtime type > T4 GPU). The CNN takes about 25 to 30 minutes. torchvision downloads the dataset automatically.

To run locally:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Built with

Python, PyTorch, torchvision, NumPy, Matplotlib
