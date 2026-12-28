# Traffic sign recognition in MATLAB

This convolutional neural network classifies a cropped traffic sign into one of 43 categories from the German Traffic Sign Recognition Benchmark (GTSRB). The [pretrained model](results/full/model.mat) recognized **11,082 of 12,630 test images (87.74%)**.

The project implements the convolution, ReLU, max pooling, backpropagation and Adam updates in MATLAB. It runs on the CPU without Deep Learning Toolbox. Tested with MATLAB R2026b.

## Run the pretrained model

Download the project with **Code → Download ZIP** and extract it, or clone the repository. In MATLAB, set **Current Folder** to the directory containing `START_HERE.m` and `+cnn/`.

1. Open [START_HERE.m](START_HERE.m) and click **Run**.
2. If you haven't installed GTSRB, choose a PNG or JPEG cropped to one traffic sign. With GTSRB installed, the script uses the first test image.
3. Read the three highest-scoring classes in the figure and the Command Window. The script also displays the training history and test metrics.

To choose a file directly, replace the example path with your own.

```matlab
[classId, top3] = predict_sign('sign.png');
```

The model expects a single sign in the frame. It assigns one of the 43 classes even when the image is unfamiliar. A high softmax score can accompany an incorrect prediction.

## Set up the dataset

Training, benchmark evaluation and predictions by test index require the [GTSRB dataset on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). The repository excludes the dataset and local caches.

1. Download the complete dataset and rename the downloaded archive to `GTSRB.zip`.
2. Put the unopened ZIP in the project's `data/` directory.
3. Run `START_HERE`. MATLAB extracts the archive into `data/raw/` and caches the resized test images in `data/Test_32.mat`. The first training run creates `data/Train_32.mat`. Later runs reuse the caches.

```text
GTSRB-CNN-MATLAB/
├── START_HERE.m
├── +cnn/
├── results/
│   └── full/
│       └── model.mat
└── data/
    └── GTSRB.zip
```

If you extracted the archive yourself, place `Train.csv`, `Test.csv`, `Train/` and `Test/` directly inside `data/`. If you see `data/archive/Train.csv`, move the contents of `archive/` up one level. When switching datasets, move the old MAT caches and `data/raw/` elsewhere first.

## Verify, train and evaluate

Run these commands separately from the project root. Start with `demo` to keep the bundled model intact.

```matlab
test_cnn                          % Layer and gradient checks, no dataset required
predict_sign(17)                  % Image 17 in Test.csv
train_gtsrb('demo', 3)            % Train on a few tracks per class
predict_sign(1, 'demo')           % Use the demo model
train_gtsrb('full', 8)            % Replace the full model and training history
result = evaluate_gtsrb('full');  % Refresh the test metrics and plots
```

Use the same mode for training and evaluation. The demo writes to `results/demo/`. The full run writes to `results/full/`. After retraining, run evaluation again to update the report for the new weights.

## Hands-on lessons

This branch includes the complete project and three MATLAB exercises. Open each file in the editor and press **Ctrl+Enter** to run one section at a time. Check the Workspace before continuing.

| Lesson | What to try | Data |
|---|---|---|
| [1. Slide a filter by hand](lesson_1.m) | The first output is 20. Predict how it changes if you replace K(1,1) with 2. Restore the original value before running the assertions. | None |
| [2. Trace a stop sign](lesson_2.m) | Add the three color-channel contributions and the bias. Compare your answer with the first layer at the same location. Change the filter index to inspect a different feature map. | GTSRB test images |
| [3. Train on eight images](lesson_3.m) | Watch the loss and the first filter over 20 updates. The network can memorize eight images, so measure generalization on separate images. The saved model stays intact. | GTSRB training images |

## How the network works

| Operation | Output per image | Implementation |
|---|---|---|
| Resize to RGB, center and scale each image | 32 × 32 × 3 | [Resize](+cnn/resizeRGB.m), [normalize](+cnn/normalize.m) |
| 16 filters, ReLU, 2 × 2 max pooling | 16 × 16 × 16 | [First block](+cnn/forward.m) |
| 32 filters, ReLU, 2 × 2 max pooling | 8 × 8 × 32 | [Second block](+cnn/forward.m) |
| Flatten and apply the linear classifier | 2,048 features → 43 scores | [Forward pass](+cnn/forward.m) |
| Softmax and cross-entropy during training | 43 probabilities and one loss | [Loss](+cnn/loss.m) |

Each [3 × 3 filter](+cnn/Conv2D.m) spans all input channels. It moves one pixel at a time over an image padded with one row or column of zeros on each side. The network computes cross-correlation by keeping the filter orientation fixed. [ReLU](+cnn/ReLU.m) sets negative responses to zero. [Max pooling](+cnn/MaxPool2D.m) keeps the largest response in each nonoverlapping 2 × 2 window.

In [the training loop](train_gtsrb.m), the network processes up to 64 images per batch. For each image, the loss is −log(p), where p is the probability assigned to the true class. The [backward pass](+cnn/backward.m) uses the chain rule to differentiate the mean loss. [Adam](+cnn/adam.m) updates the weights. [The tests](test_cnn.m) compare analytical derivatives with numerical estimates from small perturbations.

## Results

The [track split](+cnn/splitTracks.m) keeps consecutive frames of the same sign together. Of the 39,209 training images, 31,380 were used for training and 7,829 for validation. Training accuracy combines predictions made throughout each epoch. Validation uses the weights at the end of the epoch.

The lowest validation loss occurred at **epoch 2 of 8**. That checkpoint reached **87.52% validation accuracy**, **87.74% test accuracy** and **0.8261 macro F1**. The test set was held out during model selection.

![Training and validation loss and accuracy across eight epochs](results/full/learning.png)

- [Overall metrics](results/full/metrics.csv) and [training history](results/full/history.csv) record the selected epoch and learning curves.
- [Class metrics](results/full/classes.csv) give support, precision, recall and F1 for each sign. Macro F1 weights all 43 classes equally.
- [Confusion matrix](results/full/confusion.png) shows the fraction of each true class assigned to each predicted class. The [raw counts](results/full/confusion.csv) use true classes as rows and predictions as columns.
- Running [evaluate_gtsrb](evaluate_gtsrb.m) also generates `predictions.csv` and `examples.png` locally.

## Dataset reference

J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel. *The German Traffic Sign Recognition Benchmark*. IJCNN, 2011. [Benchmark website](https://benchmark.ini.rub.de/gtsrb_dataset.html) · [Kaggle archive](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)

GTSRB class IDs run from 0 to 42. MATLAB indices run from 1 to 43. For example, the stop sign has ID 14 and occupies position 15 in [the class list](+cnn/names.m).
