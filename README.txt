How to reproduce the split, the task, and the notebooks

Run these from the project root, with the packages in requirements.txt
installed. The virtualenv used for the saved results is .venv.

1. Write the shared split once.

     python code/make_split.py

   This writes results/model/split.csv. The seed is 42. Each of the eight
   class-by-category folders contributes 75 training images and 75 test
   images. Both notebooks only read this file. Do not draw a new split
   inside either notebook. If the file is already the one used for the
   saved sessions, leave it. A new run with the same seed rewrites the
   same partition.

2. Run the fullscreen task.

     python code/run_task.py
     python code/run_task.py --practice 10

   A finished session is results/behavioral/<id>_trials.csv. The practice
   file is results/behavioral/practice_trials.csv. Practice is not part of
   the graded summary. Escape saves the trials collected so far, and the
   same id continues at the next unfinished trial.

3. Model notebook.

   Open code/model.ipynb and run it from the top, or:

     jupyter nbconvert --to notebook --execute code/model.ipynb --inplace

   It reads results/model/split.csv. It fits HMAX prototypes and the
   classifiers, then writes the prediction files and the model figures.

4. Behavioral notebook.

   Open code/behavioral.ipynb and run it from the top after the trial
   files exist. It reads those files and the same split. It does not
   start the task and it does not draw a new split.

The test set is not used to choose a model. The training rows are split
again into a fitting set and a validation set. The SVM grid, the MLP
grid, Platt scaling, and PCA are fit on those rows only. Each chosen
classifier is scored once on the held-out test set.

Where the files are

results/model/split.csv
    The one train/test partition.

results/model/predictions.csv
    Clean-test label, both class probabilities, Cmodel, and margin, for
    the SVM and the MLP, and again after PCA.

results/model/robustness_predictions.csv
    The same clean classifiers on the noisy and rotated test images.

results/model/model_results.csv
    Accuracy, AUC, and mean confidence by category and condition.

results/model/c2_modified.npz
    C2 features of the noisy and rotated test images.

results/behavioral/<id>_trials.csv
    One row per trial. The column list is
    results/behavioral/data_dictionary.txt.

results/behavioral/subject_summary.csv
    Per-person accuracy, decision time, and mean confidence on the test
    blocks. This file does not contain the confidence standard deviation.

results/behavioral/confidence_sd.csv
    Sample standard deviation of the typed rating, by subject, condition,
    and category. A later run of the behavioral notebook does not write
    this file.

results/behavioral/human_model_comparison.csv
results/behavioral/confidence_by_outcome.csv
    Clean-image comparison of the two people with the two classifiers.

results/figures/
    The plots cited in report.md and questions.md.

report/final_report.pdf
    The write-up and the answers to the homework questions.

video/psychophysics_task_demo.mp4
    Recorded separately. 
