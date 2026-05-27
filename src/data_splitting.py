import numpy as np

def stratified_split(X:np.ndarray, y:np.ndarray, test_size:float = 0.2, random_state:int = 42) -> dict[str:np.ndarray]:
  """
  Splits the dataset into train, validation and test sets using stratified sampling, ensuring each class is proportionally represented in all three sets.

    Entry parameters:
      X(np.ndarray): input features matrix of shape (n_samples, n_features)
      y(np.ndarray): class labels, array of shape (n_samples, )
      test_size(float): fraction of samples to use for test
      random_state(int): random seed for reproducibility

    Output parameters:
      splits(dict of str: np.ndarray): dictionary containing the name of the split and the array with its components:
                                       'X_train', 'y_train': training set
                                       'X_val', 'y_val': validation set
                                       'X_test', 'y_test': test set
  """
  np.random.seed(random_state)
  train_set, test_set = [], []
  classes = np.unique(y)
  
  for class_ in classes:
    c_idx = np.where(class_ == y)[0]
    n = len(c_idx)
    np.random.shuffle(c_idx)
    
    n_test = int(np.floor(n * test_size))
    
    #Add the corresponding samples to each set
    train_set.extend(c_idx[n_test:])
    test_set.extend(c_idx[:n_test])
  
  splits = {
      "X_train": X[train_set], "y_train": y[train_set],
      "X_test": X[test_set], "y_test": y[test_set],
  }
  
  print(f"TRAIN -> {splits['X_train'].shape[0]} samples")
  print(f"TEST -> {splits['X_test'].shape[0]} samples")
  
  return splits