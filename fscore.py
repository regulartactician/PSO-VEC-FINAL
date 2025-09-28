import os
import numpy as np
import tensorflow.compat.v1 as tf
from sklearn.feature_selection import SelectKBest, f_classif

from utils import (load_phenotypes, format_config, hdf5_handler, load_fold)

def select_features_using_f_score(X_train, y_train, X_valid, y_valid, X_test, y_test):
    """
    Selects top-K features from combined dataset using ANOVA F-score.
    Returns the transformed X_train, X_valid, X_test.
    """

    X_all = np.vstack((X_train, X_valid, X_test))
    y_all = np.concatenate((np.array(y_train), np.array(y_valid), np.array(y_test)), axis=0)
    print("Combined feature shape (before phenotype removal):", X_all.shape)

    X_all = X_all[:, :-2] 
    print("Combined labels shape:", y_all.shape)

    # Number of features to retain
    ks = 1000 if X_all.shape[1] < 10000 else 3000

    # Apply SelectKBest using ANOVA F-Score
    X_new = SelectKBest(f_classif, k=ks).fit_transform(X_all, y_all)
    print("Selected features shape:", X_new.shape)

    # Split back into train/valid/test
    train = X_train.shape[0]
    valid = X_valid.shape[0]
    test = X_test.shape[0]

    return X_new[:train], X_new[train:train + valid], X_new[train + valid:]

def save_data(experiment_cv, X_train, y_train, X_valid, y_valid, X_test, y_test,
              train_pheno, valid_pheno, test_pheno):
    """
    Saves features, labels, and phenotype data to disk for a given experiment configuration.
    """
    np.save(f"./data/data/{experiment_cv}_train_pheno.npy", train_pheno)
    np.save(f"./data/data/{experiment_cv}_valid_pheno.npy", valid_pheno)
    np.save(f"./data/data/{experiment_cv}_test_pheno.npy", test_pheno)

    print(f"Phenotype data saved for experiment: {experiment_cv}")

    np.savetxt(f'./data/data/X_{experiment_cv}_train.1D', X_train)
    np.savetxt(f'./data/data/X_{experiment_cv}_valid.1D', X_valid)
    np.savetxt(f'./data/data/X_{experiment_cv}_test.1D', X_test)

    np.savetxt(f'./data/data/Y_{experiment_cv}_train.1D', y_train)
    np.savetxt(f'./data/data/Y_{experiment_cv}_valid.1D', y_valid)
    np.savetxt(f'./data/data/Y_{experiment_cv}_test.1D', y_test)

def main():
    # Load phenotypic data
    pheno_path = "./data/phenotypes/Phenotypic_V1_0b_preprocessed1.csv"
    pheno = load_phenotypes(pheno_path)
    hdf5 = hdf5_handler(bytes("./data/abide.hdf5", encoding="utf8"), 'a')

    derivatives = ["cc200", "aal", "ez"]
    experiments = [format_config("{derivative}_whole", {"derivative": d}) for d in derivatives]
    experiments = sorted(experiments)

    for experiment in experiments:
        print("Running feature selection for:", experiment)
        exp_storage = hdf5["experiments"][experiment]

        for fold in exp_storage:
            experiment_cv = format_config("{experiment}_{fold}", {
                "experiment": experiment,
                "fold": fold,
            })

            # Load data
            X_train, y_train, X_valid, y_valid, X_test, y_test = load_fold(hdf5["patients"], exp_storage, fold)

            # Extract phenotype data
            train_pheno = X_train[:, -2:]
            valid_pheno = X_valid[:, -2:]
            test_pheno = X_test[:, -2:]

            # Perform feature selection
            X_train_fs, X_valid_fs, X_test_fs = select_features_using_f_score(
                X_train, y_train, X_valid, y_valid, X_test, y_test
            )

            # Save data using helper
            save_data(experiment_cv, X_train_fs, y_train, X_valid_fs, y_valid, X_test_fs, y_test,
                      train_pheno, valid_pheno, test_pheno)

if __name__ == "__main__":
    main()