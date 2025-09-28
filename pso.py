import os
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.feature_selection import f_classif

from utils import (load_phenotypes, format_config, hdf5_handler)
from MetaHeuristicsFS import ParticleSwarmOptimizationFS


def feature_selection_using_pso(X_train_combined, Y_train_combined, X_test_selected,Y_test, train_selected_feature_names):
    """
    Performs PSO-based feature selection on already loaded and combined training data.
    Returns the best selected features for both training and test sets.
    """
    data_dict = {
        0: {
            'x_train': pd.DataFrame(X_train_combined, columns=train_selected_feature_names),
            'y_train': pd.DataFrame(Y_train_combined),
            'x_test': pd.DataFrame(X_test_selected, columns=train_selected_feature_names),
            'y_test': pd.DataFrame(Y_test)  # Optional for PSO
        }
    }
    #print(data_dict[0]['y_test'])
    train_selected_feature_names.extend(train_selected_feature_names)
    

    # PSO feature selector
    pso_fs = ParticleSwarmOptimizationFS(
        columns_list=train_selected_feature_names,
        data_dict=data_dict,
        model=SVC(kernel='rbf', C=1.0, probability=True),
        cost_function=f_classif,
        cost_function_improvement='increase',
        average=None,
        iterations=25,
        swarmSize=30,
        run_time=180,
        use_validation_data=False
    )

    best_features = pso_fs.GetBestFeatures()
    best_features = best_features[:500] 
    print("Best features selected by PSO:", best_features)

    # Extract indices
    selected_indices = [train_selected_feature_names.index(f) for f in best_features]
    return selected_indices


def save_selected_features(experiment_cv, X_combined, Y_combined, X_test, Y_test, selected_indices):
    """
    Saves the selected features and corresponding labels for train and test sets.
    """
    X_train_final = X_combined[:, selected_indices]
    X_test_final = X_test[:, selected_indices]

    np.save(f'./data/pso/{experiment_cv}_X_train.npy', X_train_final)
    np.save(f'./data/pso/{experiment_cv}_Y_train.npy', Y_combined)
    np.save(f'./data/pso/{experiment_cv}_X_test.npy', X_test_final)
    np.save(f'./data/pso/{experiment_cv}_Y_test.npy', Y_test)


if __name__ == "__main__":
    pheno_path = "./data/phenotypes/Phenotypic_V1_0b_preprocessed1.csv"
    pheno = load_phenotypes(pheno_path)
    hdf5 = hdf5_handler(bytes("./data/abide.hdf5", encoding="utf8"), 'a')

    derivatives = ["aal", "ez", "cc200"]
    experiments = sorted([format_config("{derivative}_whole", {"derivative": d}) for d in derivatives])

    for experiment in experiments:
        print(f"Processing experiment: {experiment}")
        exp_storage = hdf5["experiments"][experiment]

        for fold in exp_storage:
            experiment_cv = format_config("{experiment}_{fold}", {
                "experiment": experiment,
                "fold": fold,
            })

            # Load and combine data
            X_train = np.loadtxt(f'./data/data/X_{experiment_cv}_train.1D')
            X_valid = np.loadtxt(f'./data/data/X_{experiment_cv}_valid.1D')
            X_test = np.loadtxt(f'./data/data/X_{experiment_cv}_test.1D')
            Y_train = np.loadtxt(f'./data/data/Y_{experiment_cv}_train.1D')
            Y_valid = np.loadtxt(f'./data/data/Y_{experiment_cv}_valid.1D')
            Y_test = np.loadtxt(f'./data/data/Y_{experiment_cv}_test.1D')

            X_combined = np.concatenate((X_train, X_valid), axis=0)
            Y_combined = np.concatenate((Y_train, Y_valid), axis=0)
            feature_names = [f'feature_{i}' for i in range(X_combined.shape[1])]

            # Select features using PSO
            selected_indices = feature_selection_using_pso(X_combined, Y_combined, X_test,Y_test, feature_names)

            # Save selected features
            save_selected_features(experiment_cv, X_combined, Y_combined, X_test, Y_test, selected_indices)