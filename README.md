# Handwritten digit recognition with TensorFlow

I trained two dense networks on 60,000 MNIST images to see how dropout affected errors on the 10,000 test digits. The second network misclassified 43 fewer digits in this run.

[Open the notebook](mnist_baseline.ipynb) · [Dependencies](requirements.txt)

| Network | Test accuracy | Errors |
| --- | ---: | ---: |
| Dense baseline | 96.95% | 305 |
| Dense network with 30% dropout | 97.38% | 262 |

Both networks flatten each image, pass it through 128 ReLU units and use a ten-class softmax output. The second network adds dropout after the hidden layer.

![Validation accuracy for the baseline and dropout runs](mnist_compare_val_acc.png)

[Baseline training curve](mnist_baseline_acc.png)

## Run the notebook

Use a virtual environment with a Python version compatible with the listed TensorFlow dependencies. From the repository root, run

```bash
python -m pip install -r requirements.txt
jupyter notebook mnist_baseline.ipynb
```

Run the cells in order. Compare the validation curves before reviewing the held-out test scores. The first run may download MNIST. Random initialization and dropout can change the final accuracy.

## Interpreting the result

This is a small comparison of two dense networks. The dense layers do not explicitly model spatial relationships between neighboring pixels, so a useful follow-up would be to compare these results with a convolutional model.
