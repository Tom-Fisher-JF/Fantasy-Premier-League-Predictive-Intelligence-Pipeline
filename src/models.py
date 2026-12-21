import pandas as pd 
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
#from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

class FPLExperiment:
    def __init__(self, name: str, model, params: dict, preprocessor=None):
        self.name = name
        self.model_class = model
        self.params = params
        self.preprocessor=preprocessor
        self.model = None
        self.metrics = {}

    def build_model(self):
        """Instantiates the model (and pipeline if preprocessor is provided)."""
        # 1. Instantiate the base model with its parameters
        base_model = self.model_class(**self.params)
        
        # 2. If a preprocessor is provided, wrap both into a Pipeline
        if self.preprocessor is not None:
            self.model = Pipeline(steps=[
                ('preprocessor', self.preprocessor),
                ('regressor', base_model)
            ])
        else:
            # Otherwise, just use the model raw
            self.model = base_model

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Trains the model."""
        if self.model is None:
            self.build_model()
        self.model.fit(X_train, y_train)
        return self

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Evaluates model performance using FPL-relevant metrics."""
        preds = self.model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        
        self.metrics = {
            'Model': self.name,
            'Params': str(self.params),
            'RMSE': round(rmse, 4),
            'MAE': round(mae, 4)
        }
        return self.metrics

def run_linear_comparison(data_split) -> pd.DataFrame:
    """
    Runs linear models using a ColumnTransformer pipeline (Scaling + One-Hot Encoding).
    """
    X_train, y_train, X_val, y_val = data_split

    categorical_cols = ['was_home', 'position', 'team', 'opponent_team']
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]

    linear_preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ],
        remainder='drop'
    )

    linear_experiments = [
        FPLExperiment(name="Ridge_Alpha_1.0",
                      model=Ridge, params={'alpha': 1.0},
                      preprocessor=linear_preprocessor),

        FPLExperiment(name="Ridge_Alpha_10.0",
                      model=Ridge,
                      params={'alpha': 10.0},
                      preprocessor=linear_preprocessor),

        FPLExperiment(name="Ridge_Alpha_100.0",
                      model=Ridge,
                      params={'alpha': 100.0},
                      preprocessor=linear_preprocessor),
                      
        FPLExperiment(name="ElasticNet_Balanced",
                      model=ElasticNet,
                      params={'alpha': 0.1, 'l1_ratio': 0.5, 'max_iter': 2000, 'random_state': 42},
                      preprocessor=linear_preprocessor
                      ),

        # Nonlinear models but handle NaN values poorly so are applied to the same data as linear models
        FPLExperiment(name="MLP_Tabular_Small",
                      model=MLPRegressor,
                      params={'hidden_layer_sizes': (64, 32), 'activation': 'relu', 'alpha': 1.0, 'learning_rate_init': 0.001, 'early_stopping': True, 'validation_fraction': 0.1, 'max_iter': 300, 'random_state': 42},
                      preprocessor=linear_preprocessor),

        FPLExperiment(name="ExtraTrees_LinearDF",
                      model=ExtraTreesRegressor,
                      params={'n_estimators': 300, 'max_depth': 10, 'min_samples_leaf': 20, 'max_features': 0.7, 'random_state': 42, 'n_jobs': -1},
                      preprocessor=linear_preprocessor),

        FPLExperiment(name="XGB_LinearDF",
                      model=XGBRegressor,
                      params={'n_estimators': 500, 'learning_rate': 0.03, 'max_depth': 4, 'min_child_weight': 20, 'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_alpha': 1.0, 'reg_lambda': 5.0, 'random_state': 42, 'n_jobs': -1},
                      preprocessor=linear_preprocessor),
    ]
    
    results = []
    print("Running Linear Model Comparison Suite...")
    for exp in linear_experiments:
        print(f" -> Training {exp.name}...")
        exp.fit(X_train, y_train)
        score_dict = exp.evaluate(X_val, y_val)
        results.append(score_dict)

    return pd.DataFrame(results).sort_values(by='RMSE').reset_index(drop=True)

def run_tree_comparison(data_split) -> pd.DataFrame:
    """
    Runs tree-based models using a ColumnTransformer pipeline (Passthrough numbers + One-Hot Encoding).
    """

    X_train, y_train, X_val, y_val = data_split

    categorical_cols = ['was_home', 'position', 'team', 'opponent_team']
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]
    
    tree_preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ],
        remainder='drop'
    )

    tree_experiments = [
        FPLExperiment(name="LGBM_Shallow",
                      model=LGBMRegressor,
                      params={'max_depth': 3, 'learning_rate': 0.05, 'random_state': 42},
                      preprocessor=tree_preprocessor),

        FPLExperiment(name="LGBM_Deep",
                      model=LGBMRegressor,
                      params={'max_depth': 6, 'learning_rate': 0.05, 'random_state': 42},
                      preprocessor=tree_preprocessor),

        FPLExperiment(name="XGB_TreeDF",
                      model=XGBRegressor,
                      params={'n_estimators': 500, 'learning_rate': 0.03, 'max_depth': 4, 'min_child_weight': 20, 'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_lambda': 5.0, 'enable_categorical': True, 'random_state': 42, 'n_jobs': -1},
                      preprocessor=tree_preprocessor),
    ]
    
    results = []
    print("Running Tree Model Comparison Suite...")
    for exp in tree_experiments:
        print(f" -> Training {exp.name}...")
        exp.fit(X_train, y_train)
        score_dict = exp.evaluate(X_val, y_val)
        results.append(score_dict)

    return pd.DataFrame(results).sort_values(by='RMSE').reset_index(drop=True)
