import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(derivate, fold):
    """
    Load training, validation, and testing data for a given derivative and fold.
    Also loads phenotypic data and concatenates it with features.
    Returns scaled X_train, X_test, and corresponding labels.
    """
    # Load features
    X_train = np.load(f'./data/pso/{derivate}_whole_{fold}_X_train.npy')
    y_train = np.load(f'./data/pso/{derivate}_whole_{fold}_Y_train.npy')
    X_test = np.load(f'./data/pso/{derivate}_whole_{fold}_X_test.npy')
    y_test = np.load(f'./data/pso/{derivate}_whole_{fold}_Y_test.npy')

    # Load phenotypic data
    pheno_base_path = f"./data/data/{derivate}_whole_{fold}"
    train_pheno = np.load(f"{pheno_base_path}_train_pheno.npy")
    valid_pheno = np.load(f"{pheno_base_path}_valid_pheno.npy")
    test_pheno = np.load(f"{pheno_base_path}_test_pheno.npy")

    # Combine phenotypes with features
    combined_pheno = np.vstack((train_pheno, valid_pheno))
    X_train = np.hstack((X_train, combined_pheno))
    X_test = np.hstack((X_test, test_pheno))

    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_test, y_test


def train_and_predict(X_train, y_train, X_test):
    """
    Train SVM with RBF kernel and predict probabilities and labels on test data.
    """
    svm_model = SVC(kernel='rbf', probability=True, random_state=2)
    svm_model.fit(X_train, y_train)
    y_pred = svm_model.predict(X_test).astype(int)
    prob_pred = svm_model.predict_proba(X_test)
    return y_pred, prob_pred


def svm_ensemble_voting():
    """
    Perform SVM training with soft voting ensemble across multiple derivatives and folds.
    Prints per-fold and overall accuracy.
    """
    accuracies = []
    weights = [2, 4, 3]

    for fold in range(10):
        print(f"\n----- Fold {fold + 1} -----")

        y_tests = []
        y_preds_per_deriv = []
        prob_per_deriv = []

        for derivate in ["aal", "cc200", "ez"]:
            # Load and preprocess data
            X_train, y_train, X_test, y_test = load_and_preprocess_data(derivate, fold)

            # Train and predict
            y_pred, prob_pred = train_and_predict(X_train, y_train, X_test)

            acc = accuracy_score(y_test, y_pred)
            print(f"{derivate} Fold {fold} Accuracy: {acc * 100:.2f}%")

            y_tests.append(y_test)
            y_preds_per_deriv.append(y_pred)
            prob_per_deriv.append(prob_pred)

        # Ensure consistent test labels across derivatives
        if not all(np.array_equal(y_tests[0], y) for y in y_tests):
            raise ValueError("Test labels are not consistent across derivatives.")

        # Soft voting: weighted average of probabilities
        combined_probs = np.average(prob_per_deriv, axis=0, weights=weights)
        final_predictions = np.argmax(combined_probs, axis=1)

        fold_acc = accuracy_score(y_tests[0], final_predictions)
        print(f"Soft Voting Accuracy (Fold {fold + 1}): {fold_acc * 100:.2f}%")
        accuracies.append(fold_acc)

    mean_acc = np.mean(accuracies) * 100
    print(f"\nAverage Soft Voting Accuracy across 10 folds: {mean_acc:.2f}%")


if __name__ == "__main__":
    svm_ensemble_voting()