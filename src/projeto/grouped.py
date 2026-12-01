import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from projeto.data import CLASSES

GROUPED_RECIPE = "grouped_xgboost_v1"
GROUPED_DROP_COLUMNS = ["PID", "HHID", "COUNTRY", "PROXY"]
NUMERIC_COLUMNS = [
    "IN2", "IN3", "IN4", "HHNBPERS_COD", "HHNBPERS_0_13_COD",
    "HO12_COD", "HO34_COD", "AM3", "AM5", "PA1", "IN24",
    "BM1", "BM2", "PE2", "PE4", "PE6", "PE8", "IN29",
    "DH2", "DH4", "SK2", "IN45", "IN47", "IN55", "IN56", "IN57", "IN59",
]


class GroupedXGBoostClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=90, max_depth=3, learning_rate=0.12,
                 max_bin=64, random_state=42, n_jobs=4):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_bin = max_bin
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _prepare(self, X):
        frame = X.drop(columns=GROUPED_DROP_COLUMNS, errors="ignore")

        # guardo respostas como "sem resposta" à parte antes de passar os valores para números
        for col in NUMERIC_COLUMNS:
            number = pd.to_numeric(frame[col], errors="coerce")
            frame[col + "_response"] = frame[col].where(number.isna(), "numeric")
            frame[col] = number

        # calculo o imc depois de passar a altura de centímetros para metros
        frame["BMI"] = frame["BM2"] / (frame["BM1"] / 100) ** 2
        return frame.drop(columns=self.drop_columns_)

    def _encode(self, frame):
        # uso só as categorias do treino e trato as respostas novas como valores em falta
        for col, answers in self.categories_.items():
            known = frame[col].where(frame[col].isin(answers))
            frame[col] = pd.Categorical(known, categories=answers)
        return frame

    def fit(self, X, y):
        age_bands = np.asarray(y)
        classes = np.asarray(CLASSES)
        if not np.array_equal(np.unique(age_bands), classes):
            raise ValueError("Grouped XGBoost needs training examples from all 16 age bands.")

        # retiro as colunas em que pelo menos 98% dos valores de treino são iguais
        self.drop_columns_ = []
        for col in X.columns:
            if col not in GROUPED_DROP_COLUMNS:
                shares = X[col].value_counts(normalize=True, dropna=False)
                if shares.iloc[0] >= 0.98:
                    self.drop_columns_.append(col)

        train = self._prepare(X)
        self.categories_ = {
            col: sorted(train[col].dropna().unique())
            for col in train.select_dtypes(exclude="number").columns
        }
        train = self._encode(train)
        base_model = XGBClassifier(
            enable_categorical=True, tree_method="hist", **self.get_params()
        )

        # treino um modelo de sim ou não para cada limite de idade
        self.cutoff_models_ = []
        for cutoff in (4, 8, 12):
            labels = (age_bands >= cutoff).astype(int)
            model = clone(base_model).set_params(objective="binary:logistic")
            self.cutoff_models_.append(model.fit(train, labels))

        self.specialists_ = []
        for group in range(4):
            in_group = age_bands // 4 == group
            # cada especialista treina só com pessoas do seu grupo e usa escalões de 0 a 3
            specialist = clone(base_model)
            specialist.fit(train.iloc[in_group], age_bands[in_group] - 4 * group)
            self.specialists_.append(specialist)

        self.classes_ = classes
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "classes_")
        val = self._encode(self._prepare(X))
        p4, p8, p12 = [model.predict_proba(val)[:, 1] for model in self.cutoff_models_]
        # a probabilidade de chegar a um escalão mais alto não pode ser maior
        p8 = np.minimum(p8, p4)
        p12 = np.minimum(p12, p8)

        group_probs = np.column_stack([1 - p4, p4 - p8, p8 - p12, p12])
        band_probs = np.zeros((len(val), len(self.classes_)))
        for group, specialist in enumerate(self.specialists_):
            first_band = 4 * group
            # multiplico a probabilidade do grupo pela do escalão dentro desse grupo
            band_probs[:, first_band:first_band + 4] = (
                group_probs[:, group:group + 1] * specialist.predict_proba(val)
            )

        assert np.allclose(band_probs.sum(axis=1), 1)
        return band_probs

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def predict_grouped_xgboost(X_train, y_train, X_val):
    return GroupedXGBoostClassifier().fit(X_train, y_train).predict(X_val)
