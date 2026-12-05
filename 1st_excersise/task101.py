#create map estimate
import numpy as np

class rigid_map:
    def __init__(self,alpha:float=1.0):
        self.alpha=alpha
        self.coef_=None #the underscores are scikit leearn convention
        self.intercept_=None

    def fit(self, X: np.ndarray,y:np.ndarray):
        X=np.asarray(X,dtype=np.float64) #convert to array
        y=np.asarray(y,dtype=np.float64)# "
        n_samples,n_features=X.shape

        X_b=np.hstack([np.ones((n_samples,1)),X])

        reg_matrix=np.eye(n_features+1)
        reg_matrix[0,0]=0.0
        #change the first element to 0.0

        A=X_b.T @ X_b +  self.alpha*reg_matrix
        b=X_b.T @ y

        weights=np.linalg.solve(A,b)

        self.intercept_=weights[0]
        self.coef_=weights[1:]
        # returns the current stus of the obj + enables chaining multiple fns
        return self
    def predict(self,X:np.ndarray)->np.ndarray:
        X=np.asarray(X,dtype=np.float64)
        return X @ self.coef_ +self.intercept_
    def rmse(self,X: np.ndarray,y: np.ndarray)->float:
        preds=self.predict(X)
        return float(np.sqrt(np.mean((y-preds)**2)))


# comparison

if __name__=="__main__":
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import Ridge

    X,y=load_diabetes(return_X_y=True)

    scratch=rigid_map(alpha=1.0).fit(X,y)
    sk_ridge=Ridge(alpha=1.0,solver="cholesky").fit(X,y)
    print("Max coef diff:     ", np.max(np.abs(scratch.coef_ - sk_ridge.coef_)))
    print("Intercept diff:    ", abs(scratch.intercept_ - sk_ridge.intercept_))
    print("Scratch Train RMSE:", round(scratch.rmse(X, y), 4))
