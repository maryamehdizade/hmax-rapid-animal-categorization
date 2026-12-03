# Animal or not: people and an HMAX model

Two people and a model did the same job. Each picture is either an animal or not. The pictures come in four kinds: head, near-body, middle-body, and far-body. The model is the HMAX feature stack from Serre, Oliva, and Poggio (2007), followed by an SVM and a small neural net. After the clean test, the same test pictures were shown again with noise and with rotation.

The graded human numbers use the test blocks only. Practice trials are left out.

## The pictures and the split

There are 1,200 images. Half are animals (the Targets folders) and half are not (the Distractors folders). Each class has 150 images in each of the four categories, so eight folders of 150.

`code/make_split.py` split them once, with seed 42. Every folder gave 75 images to training and 75 to test. That is 600 training images and 600 test images, and no image is in both. Both the model notebook and the task read `results/model/split.csv`. They do not draw a new split.

|  | Animal | Non-animal | Head | Near-body | Middle-body | Far-body |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 300 | 300 | 150 | 150 | 150 | 150 |
| Test | 300 | 300 | 150 | 150 | 150 | 150 |

The category counts above mix animals and non-animals. Each category has 75 animals and 75 non-animals in train, and the same in test.

## What the person saw

The task is `code/run_task.py`. It runs fullscreen, outside the notebook. 

There are 10 blocks of 120 images. The order inside a block is a fixed shuffle (seed 42), so one category does not arrive as a solid run.

- Blocks 1–5 are the 600 training images, shown as they are. These are in the logs, and they are not in the tables that get compared with the model.
- Blocks 6–8 are 360 test images, shown as they are.
- Block 9 is one block of 120 test images with Gaussian noise. The noise has standard deviation 30 on the 0–255 pixel scale, and values are clipped back into that range.
- Block 10 is one block of 120 test images, each rotated by a random whole-degree angle from 0 to 359. The rotation is bilinear. Empty corners are filled with gray (128, 128, 128).

Noise and rotation are one block each. The five test blocks cannot hold two noise blocks and two rotation blocks without dropping the clean test or running another session. The classifiers were still scored on all 600 images in both conditions. The human noise and rotation numbers are the 120 images in that one block.

A given filename always gets the same noise pattern or the same angle (seed 44). The model uses that same function, so it is scored on the picture the person saw, not on a new draw. The two people saw the same image in the same condition. Each test image appears in one condition only: 360 clean, 120 noisy, 120 rotated.

Subject `s3` started before the log used the word `original`. Blocks 1 and 2, and 20 trials of block 3, are labeled `clean`. That is the unedited picture. The summary reads `clean` as `original`. Subject `402100526` is labeled `original` from the start. `practice_trials.csv` is a dry run and is not in these numbers.

After each block the screen shows accuracy by category, mean confidence, and mean decision time. The same id can stop and continue at the next unfinished trial. Both sessions here are complete: 1,200 trials each.

## The model

HMAX follows the published S1 and C1 table.

- S1 is a bank of even Gabor filters. Four orientations: 0°, 45°, 90°, and 135°. Sixteen filter sizes, from 7 to 37 pixels, in eight scale bands. Each band pools two neighboring sizes. The response is the absolute Gabor correlation, divided by the local luminance standard deviation.
- C1 takes a maximum inside each scale band, over a spatial window and over that band’s two filter sizes.
- S2 compares patches of C1 with prototypes. Patch sizes are 4, 8, 12, and 16. The tuning is a Gaussian on the distance between a normalized patch and a prototype, with σ = 0.5.
- C2 keeps one global maximum per prototype. That vector is what the classifiers see.

Prototypes are cut from the training images only. There are 250 prototypes at each of the four patch sizes, so C2 has 1,000 numbers. The sample uses seed 42. Those prototypes are frozen and then applied to the test images, including the noisy and rotated copies. The test images never enter the prototype sample.

C2 is z-scored with a `StandardScaler` fit on the fitting rows only. Validation and test rows are transformed with that scaler. They do not change it.

## How the classifiers were chosen

The 600 training rows were split again, seed 42, stratified by class and category. Twenty percent is the validation set (120 images). The classifiers fit on the other 480. The test set is not used to pick a setting. If two settings tie on validation accuracy, the one with the higher validation AUC wins.

The SVM grid was a linear kernel and an RBF kernel, each with C = 0.1, 1, and 10. The winner was RBF with C = 10: validation accuracy 84.2%, validation AUC 0.926. The SVM itself has no probabilities. After it was fit, Platt scaling was fit on the validation rows only. That step does not refit the SVM. The reported probability is the Platt score.

The MLP grid was one hidden layer of 100 units, one hidden layer of 128, and two layers of 64 and 32. The solver is Adam, seed 42. The winner was 128 units: validation accuracy 82.5%, validation AUC 0.886. The 100-unit net had a slightly higher validation AUC (0.898) and a lower accuracy (81.7%), so accuracy won. The MLP has one output. Its two class probabilities are that output and one minus that output.

The positive class is animal. The predicted label is the class with the higher probability. Model confidence, called Cmodel in the result files, is the probability of the class the model chose. It sits between 0.5 and 1. A human rating of 80 and a Cmodel of 0.80 are both “80%” on a page, but they are different things. The person typed a feeling. The model reports how large its winning probability was.

## Clean test set: the model on all 600 images

Each chosen model was scored once on the 600 clean test images. Positive class for the AUC is animal.

|  | Accuracy | AUC | Mean confidence |
| --- | ---: | ---: | ---: |
| SVM | 81.7% | 0.901 | 0.842 |
| MLP | 81.5% | 0.904 | 0.913 |

Confusion matrices, rows are the truth, columns are the prediction. There are 300 animals and 300 non-animals.

| SVM | Pred. animal | Pred. non-animal |
| --- | ---: | ---: |
| True animal | 256 | 44 |
| True non-animal | 66 | 234 |

| MLP | Pred. animal | Pred. non-animal |
| --- | ---: | ---: |
| True animal | 248 | 52 |
| True non-animal | 59 | 241 |

So the SVM caught 85.3% of animals and false-alarmed on 22.0% of non-animals. The MLP caught 82.7% of animals and false-alarmed on 19.7%.

Accuracy by category, 150 images each (75 animal, 75 non-animal):

| Category | SVM | MLP | SVM confidence | MLP confidence |
| --- | ---: | ---: | ---: | ---: |
| Head | 80.7% | 85.3% | 0.856 | 0.917 |
| Near-body | 88.0% | 84.7% | 0.851 | 0.916 |
| Middle-body | 86.7% | 84.0% | 0.830 | 0.915 |
| Far-body | 71.3% | 72.0% | 0.831 | 0.905 |

Far-body is the hard one for both. The SVM’s best category is near-body. The MLP’s best is the head. Confidence barely moves across categories. The MLP is more confident than the SVM in every cell, by about 0.07, while their accuracies are almost the same.

ROC curves are in `results/figures/test_roc.png`. Category bars are in `results/figures/category_accuracy.png`.

## PCA

PCA was fit on the scaled fitting rows only, keeping 95% of the variance. It kept 236 components out of 1,000, and 95.03% of the variance. Validation and test were projected with that PCA. The same grids were searched again.

The SVM choice did not change: RBF, C = 10. Validation accuracy 85.0%, validation AUC 0.922. The MLP choice did change: 100 hidden units (validation accuracy 81.7%, AUC 0.875).

|  | SVM, full C2 | SVM, PCA | MLP, full C2 | MLP, PCA |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 81.7% | 81.3% | 81.5% | 82.2% |
| AUC | 0.901 | 0.900 | 0.904 | 0.897 |

PCA SVM confusion: 249/300 animals correct, 61/300 non-animals called animal. PCA MLP: 237/300 animals correct, 44/300 non-animals called animal.

Cutting the features to about a quarter of the size left accuracy within one point of the full C2 vector. The MLP gained a little accuracy and lost a little AUC. Noise and rotation were not run through PCA. The robustness test uses the full 1,000 C2 features and the classifiers chosen on the clean data. Those classifiers were not retrained.

## Noise and rotation: the model on all 600 images

The saved prototypes were reloaded. C2 was computed again on the noisy test images and on the rotated test images. The clean SVM and the clean MLP then scored those vectors. `predictions.csv` was left as the clean-image file. The degraded scores are in `results/model/robustness_predictions.csv`.

|  | SVM accuracy | SVM AUC | SVM confidence | MLP accuracy | MLP AUC | MLP confidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 81.7% | 0.901 | 0.842 | 81.5% | 0.904 | 0.913 |
| Noise | 53.7% | 0.671 | 0.855 | 54.0% | 0.707 | 0.932 |
| Rotation | 64.0% | 0.713 | 0.804 | 63.3% | 0.685 | 0.893 |

Noise drops both models to just above chance. Rotation leaves them in the mid-60s. AUC falls with accuracy, so the ranking of images gets worse too, not only the yes/no cut.

The confusion matrices show that the two drops are different kinds of mistakes.

Noise, SVM: 28 of 300 animals called animal, and only 6 of 300 non-animals called animal. The net says non-animal on 566 of 600 images (94.3%). MLP: 33 animal hits and 9 false alarms, so it says non-animal on 558 of 600 images (93.0%). Chance-level accuracy here is mostly a bias, not a coin flip on each image.

Rotation, SVM: 225 of 300 animals caught, and 141 of 300 non-animals called animal (hit rate 75.0%, false-alarm rate 47.0%). MLP: 213 hits and 133 false alarms (71.0% and 44.3%). Rotation makes the model too ready to say animal.

Confidence does not follow the drop. On noise, mean confidence goes up a little (SVM 0.842 to 0.855, MLP 0.913 to 0.932) while accuracy falls by almost 30 points. On rotation, confidence falls only a little (SVM to 0.804, MLP to 0.893).

By category, on all 150 images of that category:

|  | SVM noise | MLP noise | SVM rotation | MLP rotation |
| --- | ---: | ---: | ---: | ---: |
| Head | 50.7% | 50.0% | 67.3% | 66.0% |
| Near-body | 54.7% | 56.0% | 71.3% | 63.3% |
| Middle-body | 55.3% | 56.7% | 64.7% | 64.7% |
| Far-body | 54.0% | 53.3% | 52.7% | 59.3% |

Under noise every category is near 50–57%. The head, which was easy when the picture was clean, is the worst cell for both models. Under rotation, far-body is again the weak one, and near-body is the SVM’s best (71.3%). Mean confidence stays high in every noisy category (SVM about 0.84–0.86, MLP about 0.92–0.95) and stays high under rotation too (SVM 0.77–0.83, MLP 0.88–0.92).

Neither classifier is robust. Noise puts both near 54%, and both answer non-animal. On rotation the SVM is slightly higher: 64.0% against 63.3% on all 600 images, and 58.3% against 51.7% on the 120 images people saw. That gap is small next to the drop from the clean test, because both models use the same clean, upright C2 features. A change that would follow from this result is to train or sample the prototypes on noisy and rotated images, or to pool in a way that does not depend on the upright pixel layout. Compressing C2 with PCA does not address it. PCA was fit on the clean features only.

The ROC for the three conditions is `results/figures/robustness_roc.png`. Accuracy and mean Cmodel by category, for the original, noisy, and rotated copies of all 600 images, are in `results/figures/model_confidence_by_category.png`. PCA is left out of that figure because it was fit on the clean features.

Sample standard deviation of Cmodel (the same `ddof=1` used for the human ratings). Each category row is 150 images. The overall row is 600.

| Condition | Category | SVM mean | SVM SD | MLP mean | MLP SD |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | All | 0.842 | 0.148 | 0.913 | 0.129 |
| Original | Head | 0.856 | 0.146 | 0.917 | 0.129 |
| Original | Near-body | 0.851 | 0.149 | 0.916 | 0.138 |
| Original | Middle-body | 0.830 | 0.150 | 0.915 | 0.118 |
| Original | Far-body | 0.831 | 0.148 | 0.905 | 0.131 |
| Noise | All | 0.855 | 0.136 | 0.932 | 0.120 |
| Noise | Head | 0.860 | 0.128 | 0.952 | 0.094 |
| Noise | Near-body | 0.839 | 0.142 | 0.919 | 0.134 |
| Noise | Middle-body | 0.855 | 0.138 | 0.924 | 0.126 |
| Noise | Far-body | 0.864 | 0.134 | 0.931 | 0.120 |
| Rotation | All | 0.804 | 0.141 | 0.893 | 0.145 |
| Rotation | Head | 0.833 | 0.143 | 0.920 | 0.131 |
| Rotation | Near-body | 0.817 | 0.137 | 0.891 | 0.148 |
| Rotation | Middle-body | 0.791 | 0.141 | 0.883 | 0.146 |
| Rotation | Far-body | 0.774 | 0.137 | 0.876 | 0.152 |
| Original, after PCA | All | 0.841 | 0.145 | 0.894 | 0.140 |
| Original, after PCA | Head | 0.856 | 0.136 | 0.903 | 0.142 |
| Original, after PCA | Near-body | 0.853 | 0.146 | 0.901 | 0.138 |
| Original, after PCA | Middle-body | 0.824 | 0.149 | 0.881 | 0.139 |
| Original, after PCA | Far-body | 0.833 | 0.147 | 0.892 | 0.141 |

The spread stays near 0.12–0.15 in almost every cell. Noise does not make the probabilities more variable. It makes them high and wrong. The clean-test reliability diagram for P(animal) is `results/figures/reliability_diagram.png`.

## The two people

Both people answered every test trial. Blocks 6–10 are 600 trials each, 1,200 trials together. The mean row below gives each person the same weight. It is not a pooled trial average, which matters when the two people have different speeds or different ratings.

Accuracy:

|  | 402100526 | s3 | Mean |
| --- | ---: | ---: | ---: |
| Original (360 trials) | 89.7% | 86.4% | 88.1% |
| Noise (120) | 86.7% | 86.7% | 86.7% |
| Rotation (120) | 80.8% | 80.8% | 80.8% |

The two people landed on the same accuracy for noise and for rotation, and about three points apart on the clean test. Noise costs the average person about 1.4 points. Rotation costs about 7.3 points. Nobody falls to chance.

Accuracy by category. Each original cell is 90 trials per person. Each noise or rotation cell is 30, so those percentages move in steps of about 3.3 points.

Original:

|  | 402100526 | s3 | Mean |
| --- | ---: | ---: | ---: |
| Head | 95.6% | 92.2% | 93.9% |
| Near-body | 88.9% | 91.1% | 90.0% |
| Middle-body | 91.1% | 86.7% | 88.9% |
| Far-body | 83.3% | 75.6% | 79.4% |

Noise:

|  | 402100526 | s3 | Mean |
| --- | ---: | ---: | ---: |
| Head | 93.3% | 96.7% | 95.0% |
| Near-body | 83.3% | 83.3% | 83.3% |
| Middle-body | 83.3% | 100% | 91.7% |
| Far-body | 86.7% | 66.7% | 76.7% |

Rotation:

|  | 402100526 | s3 | Mean |
| --- | ---: | ---: | ---: |
| Head | 83.3% | 83.3% | 83.3% |
| Near-body | 86.7% | 86.7% | 86.7% |
| Middle-body | 73.3% | 86.7% | 80.0% |
| Far-body | 80.0% | 66.7% | 73.3% |

The clean pattern is the same one the model has, only higher: heads are easy, far-body is hard. That far-body dip is still there with noise (mean 76.7%) and with rotation (mean 73.3%). The head stays the best cell under noise (95.0%). Under rotation the best mean cell is near-body (86.7%). With only 30 trials, the 100% middle-body score for s3 under noise is one person, one block, and it should be read as a small sample.

Hits and false alarms on the images that person saw. Original is 180 animals and 180 non-animals per person. Noise and rotation are 60 and 60.

|  | Hit rate | False-alarm rate | Share of “animal” answers |
| --- | ---: | ---: | ---: |
| 402100526, original | 86.1% (155/180) | 6.7% (12/180) | 46.4% |
| s3, original | 87.2% (157/180) | 14.4% (26/180) | 50.8% |
| Mean, original | 86.7% | 10.6% |  |
| 402100526, noise | 88.3% (53/60) | 15.0% (9/60) | 51.7% |
| s3, noise | 88.3% (53/60) | 15.0% (9/60) | 51.7% |
| Mean, noise | 88.3% | 15.0% |  |
| 402100526, rotation | 71.7% (43/60) | 10.0% (6/60) | 40.8% |
| s3, rotation | 75.0% (45/60) | 13.3% (8/60) | 44.2% |
| Mean, rotation | 73.3% | 11.7% |  |

People keep using both buttons. Noise adds a few false alarms and does not create a “say non-animal” habit. Rotation mainly misses animals: the hit rate falls into the low 70s, and the false-alarm rate stays near the clean rate.

Mean decision time, in milliseconds, from the choice screen:

|  | 402100526 | s3 | Mean |
| --- | ---: | ---: | ---: |
| Original | 701 | 537 | 619 |
| Noise | 722 | 481 | 602 |
| Rotation | 717 | 660 | 689 |

s3 is faster than 402100526 on every condition. The gap is about 160 ms on clean images and about 240 ms on noisy ones. Rotation slows s3 by about 120 ms relative to that person’s clean time, and the two people end up closer. 402100526 is already near 700 ms on clean images and stays there. Category times bounce around in the 30-trial cells. The one that stands out is 402100526 on noisy far-body images, at 873 ms, with a low confidence (67). The plots are `results/figures/human_test_by_category_original.png`, `results/figures/human_test_by_category_noise.png`, and `results/figures/human_test_by_category_rotation.png`.

Mean confidence, on the 0–100 scale the person typed:

|  | 402100526 | s3 | Mean |
| --- | ---: | ---: | ---: |
| Original | 81.7 | 90.2 | 85.9 |
| Noise | 77.0 | 93.1 | 85.0 |
| Rotation | 71.9 | 86.5 | 79.2 |

s3 rates higher in every condition, including the ones where the two accuracies match. So the confidence gap is a difference in how the two people use the scale, not a difference in who was right. Both saw the same instruction, and that instruction did not define 0 and 100. Rotation is the condition where both ratings fall. Noise lowers 402100526’s rating (81.7 to 77.0) and raises s3’s (90.2 to 93.1), so the average barely changes.

Clean confidence also follows the category, in the same direction as accuracy. Mean rating: head 91.5, near-body 86.6, middle-body 84.3, far-body 81.4.

Sample standard deviation of the typed rating, by subject, condition, and category. Original cells are 360 trials overall and 90 per category. Noise and rotation cells are 120 overall and 30 per category. The notebook printed these and then left them out of `subject_summary.csv`. They are saved beside that file as `results/behavioral/confidence_sd.csv`.

| Subject | Condition | All | Head | Near-body | Middle-body | Far-body |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 402100526 | Original | 28.3 | 25.1 | 26.8 | 29.4 | 30.9 |
| s3 | Original | 23.0 | 12.6 | 23.4 | 22.6 | 29.1 |
| 402100526 | Noise | 27.4 | 32.0 | 19.1 | 21.1 | 31.9 |
| s3 | Noise | 22.0 | 14.0 | 25.9 | 11.9 | 30.5 |
| 402100526 | Rotation | 28.2 | 30.2 | 32.6 | 24.6 | 25.3 |
| s3 | Rotation | 24.0 | 20.4 | 27.1 | 25.5 | 23.2 |

The clean overall values are 28.3 and 23.0. s3’s ratings sit higher and, on clean heads, in a tighter band (12.6). The two people are not using a scale with the same width.

Confidence when the answer was right or wrong. Counts are trials. The mean is the average of the two people’s means.

Original:

|  | Correct | n | Incorrect | n |
| --- | ---: | ---: | ---: | ---: |
| 402100526 | 83.8 | 323 | 63.1 | 37 |
| s3 | 94.7 | 311 | 61.8 | 49 |
| Mean of the two | 89.2 |  | 62.5 |  |

Noise:

|  | Correct | n | Incorrect | n |
| --- | ---: | ---: | ---: | ---: |
| 402100526 | 78.2 | 104 | 68.9 | 16 |
| s3 | 96.3 | 104 | 71.9 | 16 |
| Mean of the two | 87.3 |  | 70.4 |  |

Rotation:

|  | Correct | n | Incorrect | n |
| --- | ---: | ---: | ---: | ---: |
| 402100526 | 74.9 | 97 | 59.0 | 23 |
| s3 | 89.5 | 97 | 73.9 | 23 |
| Mean of the two | 82.2 |  | 66.5 |  |

Both people rate correct trials higher than errors, in every condition. The gap is about 27 points on clean images, about 17 points on noise, and about 16 points on rotation. Wrong answers are still not rated near zero. They sit around 60–70.

The two people gave the same animal / non-animal answer on 85.0% of the clean test images, 83.3% of the noisy ones, and 78.3% of the rotated ones.

Training blocks, for the record, are not in the comparison. Both people answered all 600. Accuracy was 82.7% for 402100526 and 83.0% for s3. Mean confidence was 79.8 and 93.6. Mean decision time was 808 ms and 792 ms. Those images were in the model’s training set, so they are not a fair test of the classifiers.

## People and the model on the same images

The model’s 600-image numbers and the human numbers are not the same set of trials. People saw 360 test images clean, 120 noisy, and 120 rotated. The tables in this section score the SVM and the MLP on exactly those images. Each image is counted once for the model. Human means still average the two people.

Accuracy and mean confidence. Human confidence is the typed 0–100 rating. Model confidence is Cmodel.

| Condition | Images | Human accuracy | Human rating | SVM accuracy | SVM Cmodel | MLP accuracy | MLP Cmodel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 360 | 88.1% | 85.9 | 79.2% | 0.836 | 78.6% | 0.906 |
| Noise | 120 | 86.7% | 85.0 | 54.2% | 0.840 | 56.7% | 0.929 |
| Rotation | 120 | 80.8% | 79.2 | 58.3% | 0.797 | 51.7% | 0.879 |

On the clean images people actually saw, both people beat both models: 89.7% and 86.4%, against 79.2% and 78.6%. That is a smaller model number than the 81.7% / 81.5% on all 600, because blocks 6–8 are only part of the test set. The gap is about 9 points for the average person.

On the noisy images the gap becomes the result. People stay at 86.7%. The SVM is at 54.2% and the MLP at 56.7% on those same 120 images, close to their scores on all 600 (53.7% and 54.0%). Human confidence stays high (mean rating 85). Model confidence stays high too (0.84 and 0.93) with nothing like the human accuracy behind it.

On the rotated images people are at 80.8%. The SVM is at 58.3% and the MLP at 51.7% on those 120. The full 600-image rotation scores were higher (64.0% and 63.3%), so this particular block was a hard draw for the model, especially the MLP. Human ratings drop into the high 70s to mid 80s. Model confidence drops only to 0.80 and 0.88.

Same comparison by category.

Original, 90 images per category:

|  | Human | SVM | MLP | Human rating | SVM Cmodel | MLP Cmodel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 93.9% | 77.8% | 83.3% | 91.5 | 0.846 | 0.911 |
| Near-body | 90.0% | 88.9% | 83.3% | 86.6 | 0.850 | 0.913 |
| Middle-body | 88.9% | 83.3% | 80.0% | 84.3 | 0.823 | 0.903 |
| Far-body | 79.4% | 66.7% | 67.8% | 81.4 | 0.825 | 0.899 |

The near-body SVM (88.9%) is the one cell where a model matches the average person. Everywhere else the person is ahead, and the head is where the gap is largest (93.9% against 77.8% and 83.3%). Far-body is last for all three.

Noise, 30 images per category:

|  | Human | SVM | MLP | Human rating | SVM Cmodel | MLP Cmodel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 95.0% | 46.7% | 46.7% | 84.2 | 0.856 | 0.957 |
| Near-body | 83.3% | 60.0% | 60.0% | 87.4 | 0.844 | 0.920 |
| Middle-body | 91.7% | 56.7% | 66.7% | 90.2 | 0.820 | 0.920 |
| Far-body | 76.7% | 53.3% | 53.3% | 78.2 | 0.840 | 0.922 |

People are still best on heads. Both models are worst on heads, below 50%, and their confidence on those trials is as high as anywhere else. The MLP’s Cmodel on noisy heads is 0.957.

Rotation, 30 images per category:

|  | Human | SVM | MLP | Human rating | SVM Cmodel | MLP Cmodel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Head | 83.3% | 60.0% | 53.3% | 79.3 | 0.851 | 0.904 |
| Near-body | 86.7% | 63.3% | 43.3% | 77.3 | 0.814 | 0.898 |
| Middle-body | 80.0% | 63.3% | 63.3% | 77.3 | 0.768 | 0.870 |
| Far-body | 73.3% | 46.7% | 46.7% | 82.8 | 0.757 | 0.844 |

Far-body under rotation is below chance for both models (46.7%) and is also the person’s worst cell (73.3%). The MLP’s near-body cell is 43.3%, against a human 86.7%. Human ratings do not line up as neatly here: far-body has the highest mean rating (82.8) and the lowest accuracy.

Hits and false alarms on these same images:

|  | Human hit | Human false alarm | SVM hit | SVM false alarm | MLP hit | MLP false alarm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original (180 / 180) | 86.7% | 10.6% | 85.0% (153/180) | 26.7% (48/180) | 81.1% (146/180) | 23.9% (43/180) |
| Noise (60 / 60) | 88.3% | 15.0% | 10.0% (6/60) | 1.7% (1/60) | 15.0% (9/60) | 1.7% (1/60) |
| Rotation (60 / 60) | 73.3% | 11.7% | 70.0% (42/60) | 53.3% (32/60) | 60.0% (36/60) | 56.7% (34/60) |

On clean images the person’s hit rate and the SVM’s hit rate are close. The person wins mostly by saying “animal” less often when there is no animal: a false-alarm rate of about 11%, against about 25% for the models.

On noisy images the person still hits 88% of animals. The SVM hits 6 of 60, the MLP 9 of 60, and each model false-alarms once. They have decided the noisy picture is a non-animal. The person has not.

On rotated images the SVM’s hit rate (70%) is close to the person’s (73%), and then it false-alarms on half the non-animals. The MLP false-alarms on 57% and hits only 60%. Rotation pushes the model toward “animal.” It pushes the person toward missing some animals, without a matching rise in false alarms.

Model confidence when that model was right or wrong, on the images people saw:

|  | SVM correct | n | SVM wrong | n | MLP correct | n | MLP wrong | n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.865 | 285 | 0.724 | 75 | 0.932 | 283 | 0.813 | 77 |
| Noise | 0.875 | 65 | 0.798 | 55 | 0.941 | 68 | 0.914 | 52 |
| Rotation | 0.816 | 70 | 0.771 | 50 | 0.900 | 62 | 0.856 | 58 |

The SVM does separate correct from incorrect, by about 0.14 on clean images and by about 0.08 on noise. The MLP’s gap on noise is 0.027. A wrong noisy MLP answer still carries a mean probability of 0.91. Human ratings, put on a 0–1 scale for a moment, fall from about 0.89 to about 0.62 on clean errors, and from about 0.87 to about 0.70 on noisy errors. The person’s rating moves more when the answer is wrong.

How often the labels match:

|  | The two models agree | 402100526 agrees with SVM | 402100526 agrees with MLP | s3 agrees with SVM | s3 agrees with MLP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 90.6% | 77.2% | 76.1% | 73.9% | 74.4% |
| Noise | 97.5% | 49.2% | 50.0% | 50.8% | 53.3% |
| Rotation | 80.0% | 55.8% | 45.8% | 60.8% | 50.8% |

On clean images the two models give the same label 9 times out of 10, and a person matches either model on about three quarters of trials. On noisy images the models almost always agree with each other, because both are saying non-animal, and a person matches them on about half the trials. That is what you get when one side still uses both answers and the other side has collapsed onto one answer. On rotated images the models agree less (80%), and agreement with the person is only a little above half, worse for the MLP.

The clean-image comparison figure is `results/figures/human_model_confidence.png`. Category means of confidence against accuracy, for original, noise, and rotation, are in `results/figures/confidence_vs_accuracy.png`. Each human point is the equal-weight mean of the two people. Each model point is the same images those people saw (360 clean, 120 noisy, 120 rotated), so a point is not a mix of the full test set and one block. The clean joined table is `results/behavioral/human_model_comparison.csv`. The clean correct-versus-incorrect table is `results/behavioral/confidence_by_outcome.csv`. Per-person accuracy, time, and rating for all three conditions are in `results/behavioral/subject_summary.csv`.

## What stands out

On a clean image, both people are more accurate than either classifier, by roughly 7 to 10 points on the images they saw. The ordering of the categories is shared: far-body is hardest, and heads are easy for people. The models are less sure about heads than people are. The SVM’s near-body accuracy is the closest the model comes to a person.

Adding pixel noise barely moves the person (88.1% to 86.7%) and knocks the model to chance. The errors are one-sided. The model calls almost every noisy image a non-animal, including the heads, and its confidence stays above the clean-image confidence. The person still detects most of the animals.

Rotation hurts both, and it hurts the model more. People go from 88.1% to 80.8%, mostly by missing animals. The model goes to 64% on the full test set and to 58% (SVM) or 52% (MLP) on the 120 images in block 10, with false-alarm rates around 50%. A turned non-animal looks like an animal to C2 more often than it looks like a non-animal to a person.

Confidence is the other split. People rate correct trials higher than errors by 15 to 25 points, and both of them turn their ratings down under rotation. The MLP in particular stays near 0.9 when it is wrong. PCA, on the clean images, shows that 236 components carry almost the same decision as the full 1,000, so the failure under noise and rotation is not a matter of a few extra unused features. The prototypes and both classifiers were learned on upright, clean training images, and that is the view they still answer with.
