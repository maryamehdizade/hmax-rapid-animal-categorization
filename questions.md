# Answers to the homework questions

These answers use the two finished sessions (`402100526` and `s3`) and the saved SVM and MLP. Human means give each person equal weight. Where a human number is set next to a model number, both use the pictures that person saw. The classifier tables on noise and rotation also score all 600 test images.

## 4.3 Questions

### Why is the stimulus only 20 ms?

The point of this task is the fast animal-or-not decision, the kind of judgment people can make from a glimpse. The program requests 20 ms. That request is long enough for the picture to land on the retina and too short for the person to scan it, look around the object, or talk themselves into an answer. If the picture stayed up, accuracy would mix that fast recognition with slower checking, and the comparison with HMAX would be about a different task. The short flash is also why the mask comes right after it. Together they keep the person from working on a lasting afterimage.

The same hold is used for the picture, the gray gap, and the mask. It asks for 20 ms, 30 ms, and 80 ms, and it always leaves each of those screens up for about one extra refresh, because the next screen replaces it only on the following flip. At 60 Hz that is about 33 ms, 50 ms, and 100 ms. The pictures and masks are prepared before the trial starts, and the sequence is just screen flips, so the flash is not stretched by loading a file in the middle of the trial.

### What does the ISI do?

The program requests a gray screen of 30 ms between the picture and the mask. That gap is the interstimulus interval. It sets how long the picture is on its own before the mask arrives. The requested times add to 20 + 30 = 50 ms from the start of the picture to the start of the mask. With the one-frame overshoot on both screens, those two intervals are about 33 ms and 50 ms, so the mask starts about 83 ms after the picture.

A shorter gap would let the mask cut the picture off even harder. A longer gap would leave more time for the image to be processed before the mask. The gray screen is that controlled pause. It is empty on purpose: nothing new is shown, so the only thing that changes is the time until the mask.

### What does the mask do?

The mask is the same picture with its pixels shuffled. The program requests 80 ms, which is about 100 ms at 60 Hz once the extra refresh is included. The colors are still there and the shape is gone. Its job is to stop the person from keeping a usable afterimage once the flash is over. Without it, a short picture can seem to last longer than it was on the screen, and people can read details from that persistence. The scrambled mask writes over that leftover activity. Because it is made from the picture that was just shown, it matches that trial, including a noisy or rotated one.

### What was hard about building the task and collecting the data, and what did we do about it?

The timing was the hard part. The program requests a 20 ms picture, a 30 ms gap, and an 80 ms mask, and those stay near the request only if nothing else happens on those frames. Running the trial inside a notebook added delay between flips. The task therefore runs as its own fullscreen program. Both textures are uploaded before the fixation cross, and the timed part is only drawing. The hold still keeps each of those three screens up for about one extra refresh, so at 60 Hz they land near 33 ms, 50 ms, and 100 ms.

The sessions are long: 1,200 trials, with a rest after every block of 120. Escape saves what has been collected, and the same id continues at the next unfinished trial. That only works if a resumed trial still gets the mask it would have gotten in one sitting. The mask uses one random stream for the whole session, so on resume that stream is advanced past the trials that were already shown.

One log started before the condition name was settled. Early trials for `s3` say `clean`. Those are the unedited pictures. The summary reads `clean` as `original`, so those trials stay in the right condition and are not dropped or double-counted.

### How did we keep the confidence scale consistent?

Both people got the same instruction (the rating is certainty that the choice is correct, 0 means not sure at all and 100 means completely sure). The rating is a separate response from the animal / non-animal key, and it is stored on every trial, right or wrong. We did not fill it in later from accuracy or from the decision time.

The same words and the same typed scale are as far as the procedure goes. The numbers show that the two people still used it differently. `s3` sits near 90 on clean trials and `402100526` sits near 82, even though their accuracies are close (86.4% and 89.7%). So both people saw the same sentence, and they still anchored the scale in different places. That is worth keeping in mind when the ratings are averaged.

### Bonus: what did noise and rotation do to accuracy, decision time, and confidence? Did confidence follow accuracy?

People saw one block of noise and one block of rotation, 120 images each. The five test blocks cannot hold two noise blocks and two rotation blocks without dropping the clean test or running another session. The classifiers were still scored on all 600 images in both conditions. The human numbers below are that one block per person.

On those test blocks, mean accuracy was 88.1% on the original images, 86.7% with noise, and 80.8% with rotation. Both people hit the same noise score and the same rotation score.

Mean decision time was 619 ms original, 602 ms with noise, and 689 ms with rotation. Noise did not slow the average. Rotation did. Almost all of that slowdown is `s3`, who went from 537 ms to 660 ms. `402100526` was already near 700 ms and stayed there. These times start at the choice screen, after the mask, so they are not the classic reaction time from the picture itself.

Mean confidence was 85.9, 85.0, and 79.2. It did not follow accuracy in a simple way.

Noise took about one point of accuracy and about one point of mean confidence. Inside that average the two people moved in opposite directions: `402100526` dropped from 81.7 to 77.0, and `s3` rose from 90.2 to 93.1. Accuracy barely changed, and confidence did not tell one shared story.

Rotation took about seven points of accuracy and about seven points of confidence, and both people moved down. On that condition, confidence and accuracy fell together.

They still knew when a single trial had gone badly. On original images the mean rating was about 89 when the choice was right and about 62 when it was wrong. The gap shrinks under noise (about 87 versus 70) and under rotation (about 82 versus 66), but it does not disappear.

## 5.4 Task

### 1. SVM and MLP on the test set

Both models were scored once on the 600 clean test images. The positive class for the AUC is animal.

| Metric | SVM | MLP |
| --- | ---: | ---: |
| Accuracy | 81.7% | 81.5% |
| AUC | 0.901 | 0.904 |

The SVM was an RBF kernel with C = 10, then Platt scaling fit on the validation rows only. The MLP had one hidden layer of 128 units. Settings were chosen on the validation split, not on the test set.

### 2. Which one is better?

On accuracy they are the same for any practical purpose: 81.7% and 81.5%, one image apart out of 600. The MLP has a slightly higher AUC (0.904 against 0.901), so it ranks animal above non-animal a little more cleanly if you move the decision threshold. The SVM is a little more accurate at the usual threshold, and it is less overconfident (mean Cmodel 0.842 against 0.913). Neither one wins on every measure.

### 3. Accuracy by category

Each category has 150 test images, 75 animal and 75 non-animal.

| Category | SVM | MLP |
| --- | ---: | ---: |
| Head | 80.7% | 85.3% |
| Near-body | 88.0% | 84.7% |
| Middle-body | 86.7% | 84.0% |
| Far-body | 71.3% | 72.0% |

Far-body is the hard set for both. The SVM is best on near-body. The MLP is best on heads.

### 4. The category plot

The bar chart is `results/figures/category_accuracy.png`. It shows the four numbers above for each classifier. The shape is the same story as the table: three categories in the low-to-mid 80s, and far-body down near 70%.

### 5. What happened when the hyperparameters changed?

On the validation set, before any test score was looked at, the SVM grid was linear and RBF at C = 0.1, 1, and 10. The three linear settings all sat at 68.3% accuracy. RBF at C = 0.1 was 72.5%. RBF at C = 1 was 80.0%. RBF at C = 10 was 84.2%, with AUC 0.926, and that is the one we kept. Kernel shape mattered more than the penalty: moving from linear to RBF gained more than moving C around inside the linear kernel.

The MLP grid was a hidden layer of 100, a hidden layer of 128, and two layers of 64 and 32. Validation accuracy was 81.7%, 82.5%, and 80.0%. The 100-unit net had the best validation AUC (0.898) and lost on accuracy, so 128 units was selected. The architecture changed the result by a couple of points, not by the size of gap we saw between linear and RBF.

### 6. What does the ROC curve show?

The ROC curve shows how well the model separates animals from non-animals when you move the decision cutoff, not only at the one cutoff used for accuracy.

Accuracy uses a single rule: if P(animal) is above 0.5, call it an animal. That gives one hit rate and one false-alarm rate. The ROC keeps the same P(animal) scores and slides that rule. At a strict cutoff the model says “animal” only when it is very sure, so it catches few animals and almost never calls a non-animal an animal. At a loose cutoff it says “animal” often, so it catches most animals and also makes many false alarms. Each cutoff is one point. The curve is those points joined together.

### 7. Advantages and disadvantages

The SVM, with an RBF kernel, handles the 1,000 C2 features on 480 fitting images without needing a deep net. The margin criterion is simple, and the validation search was stable: one setting was clearly best. The disadvantage is that the SVM does not give probabilities by itself. We had to fit Platt scaling on the validation rows, and that calibration can be over-confident once the pictures are noisy. It also does not build new intermediate features. It only combines the C2 units it was given.

The MLP can mix the C2 features in a hidden layer, and it already speaks in probabilities. It edged the AUC and, after PCA, the accuracy. The disadvantage is that the result depends on the hidden-layer size, the optimizer, and the random seed, and the probabilities came out sharper than the SVM’s. A mean confidence of 0.91 with accuracy of 81.5% means a lot of answers are stated more firmly than the hit rate supports. On noisy images that gap gets much worse.

### Bonus

The same classifiers, still trained on clean upright images, were run on all 600 test images with Gaussian noise (pixel σ = 30) and with a random rotation. People saw only one block of each, 120 images. The model scores below use all 600, and the paired scores use those 120.

Noise dropped accuracy from 81.7% and 81.5% to 53.7% (SVM) and 54.0% (MLP). AUC fell from 0.901 and 0.904 to 0.671 and 0.707. Rotation left accuracy at 64.0% and 63.3%, with AUC 0.713 and 0.685. The two drops are different mistakes. Under noise the SVM calls 566 of 600 images non-animal, and the MLP calls 558 of 600 non-animal, so the near-chance score is a bias. Under rotation both models catch most of the animals and false-alarm on close to half of the non-animals. Mean Cmodel does not follow the drop: noise raises it a little (0.842 to 0.855, 0.913 to 0.932), and rotation lowers it only a little (to 0.804 and 0.893). The comparison with the two people, who stayed at 86.7% on noise and 80.8% on rotation, is in `report.md`.

### Which classifier is more robust to noise and rotation, and why?

Neither classifier is robust. Noise puts both near 54%, and both answer non-animal. On rotation the SVM is slightly higher: 64.0% against 63.3% on all 600 images, and 58.3% against 51.7% on the 120 images people saw. That gap is small next to the drop from the clean test. Both models use the same clean, upright C2 features, so the noise and the turn hit the representation before either classifier has much room to differ.

### How could HMAX handle noisy or rotated images better?

Train or sample the prototypes on noisy and rotated images, or pool in a way that does not depend on the upright pixel layout. Compressing C2 with PCA does not address it. PCA was fit on the clean features, and throwing away directions in that clean vector does not put back the structure that noise and rotation remove.

## 5.5.3 Questions

### 1. Did PCA help or hurt?

PCA kept 236 of the 1,000 C2 features, 95.03% of the variance, fit on the scaled fitting rows only.

|  | SVM, full C2 | SVM, PCA | MLP, full C2 | MLP, PCA |
| --- | ---: | ---: | ---: | ---: |
| Accuracy | 81.7% | 81.3% | 81.5% | 82.2% |
| AUC | 0.901 | 0.900 | 0.904 | 0.897 |

The SVM lost 0.4 points of accuracy and 0.001 of AUC. That is noise. The MLP gained 0.7 points of accuracy and lost 0.007 of AUC. The hidden layer chosen after PCA was also different (100 units, where the full features had preferred 128). So PCA did not unlock a better representation. It left a classifier that was already about as good as it was going to be on these features, and it moved the scores by less than a percentage point.

### 2. What happened to the amount of computation?

Each vector went from 1,000 numbers to 236, so the classifiers multiply and store about a quarter as much per image. For the MLP the first weight matrix shrinks by that same factor. For the RBF SVM every kernel comparison is a shorter dot product. We did not time the two fits against each other, so I am not going to quote a speedup.

The expensive piece is unchanged. Building C2 still runs the Gabor bank, C1, and 1,000 prototypes on every image. PCA happens after that, on a 480 × 1,000 matrix. Saving classifier time does not save the feature extraction.

### 3. What is good and bad about PCA here?

The useful part is that 95% of the C2 variance sits in 236 directions, and throwing the rest away did not break the animal decision. That is evidence the two classes were not hiding in the tiny components. It also makes the later classifier smaller, and the PCA was fit on the fitting rows only, so the test set did not get to shape the axes.

The cost is that PCA does not know which variance is about animals. A direction with a lot of variance can be lighting or background, and a small direction can be the one that separates the classes. We were lucky that the split survived. PCA also made the features harder to point at: component 37 is not a prototype you can draw. And it did not help the failure we actually care about. Noise and rotation were scored with the full C2 vector. Compressing the clean features would not put back the structure that noise wipes out.

## 6.5 Questions

Model confidence is Cmodel, the probability of the class the model chose. It runs from 0.5 to 1. A human rating is divided by 100 when the two have to sit on one axis.

### 1. Does the more confident classifier also score higher?

On the clean test set, no.

|  | Accuracy | Mean Cmodel | SD of Cmodel |
| --- | ---: | ---: | ---: |
| SVM | 81.7% | 0.842 | 0.148 |
| MLP | 81.5% | 0.913 | 0.129 |

The MLP is clearly more confident and is not more accurate. After PCA the MLP mean confidence falls to 0.894 and its accuracy rises to 82.2%, so the more confident net is again not the more accurate one in a clean way: it got a bit better while sounding a bit less sure. The SVM barely moved (accuracy 81.3%, confidence 0.841).

Higher mean confidence, on these models, means the winning probability is closer to 1. It does not mean more of the answers are right.

### 2. How does confidence differ on correct and incorrect predictions?

On the 360 clean test images that people saw, so the counts match the human comparison:

|  | Correct | n | Incorrect | n |
| --- | ---: | ---: | ---: | ---: |
| SVM | 0.865 | 285 | 0.724 | 75 |
| MLP | 0.932 | 283 | 0.813 | 77 |

Both models are more confident when they are right. The SVM drops by about 0.14. The MLP drops by about 0.12, and a wrong MLP answer is still at 0.81, which is a strong probability for a mistake.

On the 120 noisy images the gap nearly closes. SVM: 0.875 on 65 correct answers, 0.798 on 55 errors. MLP: 0.941 on 68 correct answers, 0.914 on 52 errors. The noisy MLP is about as sure when it is wrong as the clean SVM is when it is right.

On the 120 rotated images the gap is small too. SVM: 0.816 versus 0.771 (70 correct, 50 wrong). MLP: 0.900 versus 0.856 (62 correct, 58 wrong).

### 3. How do noise, rotation, and PCA affect confidence?

Mean Cmodel and its sample standard deviation on all 600 test images. The clean overall SDs are the same 0.148 and 0.129 as in the table above. Category means and SDs are in `report.md`. Accuracy and mean Cmodel by category, for original, noise, and rotation, are in `results/figures/model_confidence_by_category.png`. That figure uses all 600 images. PCA stays in the table, because it was fit on the clean features only.

|  | SVM mean | SVM SD | MLP mean | MLP SD |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.842 | 0.148 | 0.913 | 0.129 |
| Noise | 0.855 | 0.136 | 0.932 | 0.120 |
| Rotation | 0.804 | 0.141 | 0.893 | 0.145 |
| Original, after PCA | 0.841 | 0.145 | 0.894 | 0.140 |

Noise lowered accuracy by almost 30 points and raised mean confidence a little. The models became slightly more sure while they collapsed onto the answer “non-animal.” The SD did not grow. It went from 0.148 to 0.136 for the SVM and from 0.129 to 0.120 for the MLP. Rotation lowered accuracy into the mid-60s and lowered confidence only a little, by about 0.04 for the SVM and 0.02 for the MLP, with SDs 0.141 and 0.145. PCA left SVM confidence where it was (SD 0.145) and pulled MLP confidence down by about 0.02 (SD 0.140), alongside a tiny accuracy gain. None of these confidence shifts is on the scale of the accuracy shifts.

Human confidence is a different number, and PCA does not apply to it. Mean rating, 0–100: 85.9 original, 85.0 noise, 79.2 rotation. People got a little less sure under rotation, in step with a real accuracy drop from 88.1% to 80.8%. Noise did not produce a shared drop. One person went down, one went up, and the average held still while their accuracy held still too.

### 4. Do human ratings track human accuracy?

Across conditions, only partly. Original accuracy 88.1% with rating 85.9, noise 86.7% with rating 85.0, rotation 80.8% with rating 79.2. The condition means move together. The trial-level and category-level pictures are less tidy, and the two people are not interchangeable.

On clean images the category order matches. Mean accuracy and mean rating: head 93.9% and 91.5, near-body 90.0% and 86.6, middle-body 88.9% and 84.3, far-body 79.4% and 81.4. Harder pictures were rated a bit lower.

Within a condition, correct trials are rated higher than errors for both people. On original images, `402100526` rated correct trials 83.8 and errors 63.1. `s3` rated them 94.7 and 61.8. So each person does turn the number down after a miss. `s3`’s correct-trial ratings are much higher, which is why that person’s average looks more confident at the same accuracy.

Two places where the rating does not follow the score:

- Under noise, `s3` was 86.7% correct, the same as `402100526`, and rated those trials 93.1 against 77.0. Same accuracy, very different confidence.
- Under rotation, far-body had the lowest mean accuracy (73.3%) and the highest mean rating of the four categories (82.8). Head was more accurate (83.3%) and rated lower (79.3).

The ratings track “was this trial a hit?” better than they track “how hard is this condition?” And they track each person’s habit of using the scale at least as strongly as they track the percent correct. The sample standard deviations of those ratings, by subject, condition, and category, are in `report.md` and in `results/behavioral/confidence_sd.csv`. On the clean test the two overall SDs are 28.3 and 23.0.

Category means of confidence against accuracy, for all three conditions, are in `results/figures/confidence_vs_accuracy.png`. Human points are the equal-weight means. Model points are the images those people saw: 360 clean, 120 noisy, and 120 rotated.

### 5. Are the model probabilities calibrated? (optional)

A calibrated probability says what it is. Among images with P(animal) near 0.8, about 80% should be animals. Cmodel is a different cut of the same probabilities: among choices made with Cmodel near 0.8, about 80% of those choices should be correct. Brier score is the mean squared error of P(animal) against the true animal/non-animal bit. Lower is better.

On the clean test set the SVM is roughly calibrated and the MLP is overconfident. Those bins are plotted, with the diagonal, in `results/figures/reliability_diagram.png`.

SVM, clean, bins of P(animal):

| Bin | n | Mean P(animal) | Fraction that are animals |
| --- | ---: | ---: | ---: |
| 0.0–0.2 | 179 | 0.063 | 0.067 |
| 0.2–0.4 | 72 | 0.303 | 0.319 |
| 0.4–0.6 | 61 | 0.502 | 0.459 |
| 0.6–0.8 | 56 | 0.689 | 0.571 |
| 0.8–1.0 | 232 | 0.929 | 0.884 |

The low end matches. The high end is a bit too sure: 0.93 predicted, 0.88 actual.

MLP, clean:

| Bin | n | Mean P(animal) | Fraction that are animals |
| --- | ---: | ---: | ---: |
| 0.0–0.2 | 245 | 0.031 | 0.131 |
| 0.2–0.4 | 36 | 0.301 | 0.333 |
| 0.4–0.6 | 26 | 0.499 | 0.538 |
| 0.6–0.8 | 43 | 0.704 | 0.558 |
| 0.8–1.0 | 250 | 0.963 | 0.872 |

When the MLP says “almost certainly not an animal” (mean probability 0.03), 13% of those images are animals. When it says 0.70, only 56% are. Most of its mass sits in the top bin, 250 images with mean probability 0.96 and an actual animal rate of 0.87.

Read as confidence in the chosen label, the clean SVM’s 0.8–0.9 bin has mean Cmodel 0.855 and accuracy 79.6%, which is the “near 0.8 means about 80% correct” check. The MLP’s 0.8–0.9 bin has mean Cmodel 0.856 and accuracy 68.7%. Above 0.9 the MLP has 428 of its 600 predictions, mean Cmodel 0.984, accuracy 90.0%. It is closest to calibrated only when it is nearly certain, and it is nearly certain a lot.

Brier score on the clean test set: SVM 0.129, MLP 0.137. PCA is almost the same, 0.131 and 0.138. Noise breaks it: SVM 0.348, MLP 0.399. In the noisy 0.9–1.0 Cmodel bin the SVM is 96% sure and 60% correct (303 images). The MLP is 98% sure and 57% correct (478 images). Rotation is in between, Brier 0.247 and 0.303. A high probability after noise is not a calibrated probability. It is a firm answer from a model that has lost the animal.

### 6. What are the limits of comparing a person’s rating with a classifier probability?

They are both called confidence, and they are not the same measurement.

The model number is a function of the weights and the features. Cmodel cannot go below 0.5, because it is the probability of whichever class won. A person can type 0. The model’s 0.80 means “my winning class has probability 0.80.” The person’s 80 is the number they typed after the same instruction, which did not define the ends of the scale and did not say the rating was certainty that the choice was correct. There were no practice trials of known difficulty to pin those ends down. `s3` and `402100526` already differ by about 10 points at the same accuracy, so an average human confidence is partly an average of two habits.

The model was fit to labels. Nothing in the training asked it to match a person’s feeling. Platt scaling makes the SVM output look like a probability of the class, not like a rating a person would have given. Putting the rating on 0–1 by dividing by 100 lines the axes up. It does not make the two quantities estimates of one thing.

a person can be unsure and right, or sure and wrong, and we can see that in the correct-versus-incorrect split. The model can do the same, and on noisy trials it mostly does the second. A higher bar on one plot is not evidence that the model “felt” more sure, or that the person computed a probability.

There is also a potential source of error in human responses: participants may  accidentally press the wrong button when entering their responses, leading to incorrect category selections or confidence scores.
