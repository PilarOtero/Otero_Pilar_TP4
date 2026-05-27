def inverse_pca(X_reduced, components, mean, std):
    X_reconstructed = X_reduced @ components
    
    #'Destandarize'
    return (X_reconstructed * std) + mean
