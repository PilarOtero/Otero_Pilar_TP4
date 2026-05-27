import numpy as np

def standarize(X_train:np.ndarray, X_test:np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Standarization of the data using the mean and standard deviation computed from the training set - > X_norm = (X - μ) / σ

        Entry parameters:
            X_train(np.ndarray): training feature matrix of shape (n_samples, n_samples)
            X_test(np.ndarray): test feature matrix of shape (n_samples, n_samples)

        Output parameters:
            X_train_norm(np.ndarray): standarized training feature matrix of shape
            X_test_norm(np.ndarray): standarized test feature matrix of shape
            mean(np.ndarray): mean per feature computed from the training set
            std(np.ndarray): standard deviation per feature computed from the training set
    """
    
    mean = X_train.mean(axis = 0)
    
    std = X_train.std(axis = 0)
    #Replace the values where the std = 0 to avoid dividing by 0
    std[std == 0] = 1

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    return X_train_norm, X_test_norm, mean, std

def pca(X_train: np.ndarray, n_principal_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Performs Principal Component Analysis (PCA) on the input matrix - X_train - using SVD

        Entry parameters:
            X_train(np.ndarray): input feature matrix of shape (n_samples, n_samples)
            n_principal_components(int): number of principal components to be kept

        Output parameters:
            components(np.ndarray): principal components, shape (n_components, n_features)
            explained_variance(np.ndarray): explained variance per component
            X_train_reduced(np.ndarray): projected data matrix, shape (n_samples, n_components)
    """
    U, S, Vt = np.linalg.svd(X_train, full_matrices = False)
    components = Vt[:n_principal_components]

    #Compute the percentage of info from the original dataset that each component keeps
    explained_variance = (S[:n_principal_components] ** 2) / np.sum(S ** 2)
    
    X_train_reduced = X_train @ components.T

    return components, explained_variance, X_train_reduced

def apply_pca(X:np.ndarray, components:np.ndarray) -> np.ndarray:
    """
    Applies a previously learned PCA transformation to new data
        
        Entry parameters:
            X(np.ndarray): input feature matrix of shape (n_samples, n_samples)
            components(np.ndarray): principal components, shape (n_components, n_features)

        Output parameters:
            (np.ndarray): the reduced matrix obtained by the application of the transformation
    """
    return X @ components.T