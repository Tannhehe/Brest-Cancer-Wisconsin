I created a project folder, set up a virtual environment, and installed pandas, scikit-learn, matplotlib, seaborn and joblib.
I downloaded the Breast Cancer Wisconsin dataset from Kaggle and saved the CSV as data.csv in the project folder.
I loaded the CSV into a DataFrame and removed the id and Unnamed: 32 columns.
I converted the target labels so M became 1 (malignant) and B became 0 (benign).
I split the data into features X and target y, then used train_test_split with test_size=0.2, random_state=42 and stratify=y.
I fit a StandardScaler on the training features and transformed both training and test sets.
I trained a LogisticRegression model on the scaled training data.
I generated predictions and probabilities on the test set, then evaluated the model with a confusion matrix, precision, recall and ROC-AUC. The test results were: confusion matrix [[71 1] [ 3 39]], precision 0.97, recall 0.93, ROC-AUC 1.00.
I plotted the ROC curve and a sigmoid curve to visualize probability mapping, and I experimented with the decision threshold (for example 0.4) to compare how the confusion matrix changes.
I saved the trained model and scaler using joblib.dump so the model can be reused, and added the code, plots and this README to the repository.
