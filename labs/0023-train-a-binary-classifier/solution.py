# --- cell 1 ---
import numpy as np 

def train(X_train, y_train, X_val, y_val):
    
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1 / ( 1 + np.exp(-z))
        
    n_samples, n_features = X_train.shape
    
    #parameters 
    weights = np.zeros(n_features)
    bias = 0.0
    
    #hyperparameters
    learning_rate = 0.1
    n_iterations = 1000
    reg = 1.0
    
    #gradient descent loop
    for _ in range(n_iterations):
        linear_model = np.dot(X_train, weights) + bias
        y_pred = sigmoid(linear_model)
        
        error = y_pred - y_train
        dw = (1.0 / n_samples) * np.dot(X_train.T, error)
        db = (1.0 / n_samples) * np.sum(error)
        
        weights -= learning_rate * dw
        bias -= learning_rate * db
        
    def predict(X):
        probs = sigmoid(np.dot(X, weights) + bias)
        return (probs >= 0.5).astype(int)
            
        
    return predict