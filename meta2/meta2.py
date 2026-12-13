from pathlib import Path

p1=Path(__file__).parent.parent / "meta1" / "smoking_clean.csv"
p2=Path(__file__).parent.parent / "meta1" / "final" / "pipeline_preprocessamento.joblib"
if not p1.exists():
    print(f"Arquivo {p1} não encontrado")
if not p2.exists():
    print(f"Arquivo {p2} não encontrado")

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy.stats import ttest_rel, kstest

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, RepeatedStratifiedKFold,
    cross_validate, GridSearchCV
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, ConfusionMatrixDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, AdaBoostClassifier,
    HistGradientBoostingClassifier, VotingClassifier
)
from sklearn.neural_network import MLPClassifier

print("meta2.py: Início da execução")
df_clean = pd.read_csv(p1)

X = df_clean.drop(columns=["smoking"])
y = df_clean["smoking"]
X_train_cv, X_test_final, y_train_cv, y_test_final = train_test_split(
    X, y, test_size=0.2, random_state=1, stratify=y
)
preprocessing_original = joblib.load(
    p2
)

# Criar uma cópia não ajustada da pipeline
preprocessing = clone(preprocessing_original)

# print("Treino:", X_train_cv.shape, "| Teste:", X_test_final.shape)
# print("\nDistribuição das classes no treino:")
# print(y_train_cv.value_counts(normalize=True).round(3))

def make_pipe(classifier):
    # Pré-processamento da Meta 1 + classificador (ajustados em conjunto, só com o treino de cada fold)
    return Pipeline([
        ("preprocessing", clone(preprocessing)),
        ("classifier", classifier)
    ])


models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=1),
    "Linear SVM": SVC(kernel="linear"),
    "RBF SVM": SVC(kernel="rbf"),
    "KNN": KNeighborsClassifier(),
    "Nearest Centroid": NearestCentroid(),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=1),
    "Random Forest": RandomForestClassifier(random_state=1),
    "AdaBoost": AdaBoostClassifier(random_state=1),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=1),
    "MLP": MLPClassifier(max_iter=500, early_stopping=True, random_state=1),
}

# Hard Voting (não exige probabilidades, ao contrário do soft voting)
models["Hard Voting"] = VotingClassifier(
    estimators=[("lr", models["Logistic Regression"]),
                ("rf", models["Random Forest"]),
                ("svm", models["RBF SVM"])],
    voting="hard"
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

# # (O Hard Voting e o Nearest Centroid não têm scores contínuos, por isso o ROC-AUC só entra na fase de afinação)
# scoring = {
#     "accuracy": "accuracy",
#     "balanced_accuracy": "balanced_accuracy",
#     "precision": "precision",
#     "recall": "recall",
#     "f1": "f1"
# }

# results = []
# for name, classifier in models.items():
#     t0 = time.time() #TODO: retirar o tempo antes de entregar
#     scores = cross_validate(make_pipe(classifier), X_train_cv, y_train_cv,
#                             cv=cv, scoring=scoring, n_jobs=-1)
#     print(f"{name}: concluído em {time.time() - t0:.1f}s")

#     results.append({
#         "Modelo": name,
#         "Tempo (s)": round(time.time() - t0, 1),
#         "Accuracy": scores["test_accuracy"].mean(),
#         "Balanced Accuracy": scores["test_balanced_accuracy"].mean(),
#         "Precision": scores["test_precision"].mean(),
#         "Recall": scores["test_recall"].mean(),
#         "F1-score": scores["test_f1"].mean(),
#         "F1 (desvio)": scores["test_f1"].std()
#     })

# results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
# results_df.round(4)
# results_df.to_csv(Path(__file__).parent.parent / "meta2" / "results_df.csv", index=False)

# param_grids = {
#     # "Logistic Regression": {
#     #     "classifier__C": [0.01, 0.1, 1, 10, 100]
#     # # },
#     "RBF SVM": {
#         "classifier__C": [1, 3, 10, 30, 100],
#         "classifier__gamma": [0.003, 0.01, 0.03, 0.1]
#     }
#     # "Gradient Boosting": {
#     #     "classifier__learning_rate": [0.03, 0.05, 0.1, 0.2],
#     #     "classifier__max_depth": [3, 5, 8, None],
#     #     "classifier__max_iter": [100, 200, 300]
#     # },
#     # "MLP": {
#     #     "classifier__hidden_layer_sizes": [(50,), (100,), (100, 50)],
#     #     "classifier__alpha": [0.00001, 0.0001, 0.001, 0.01],
#     #     "classifier__learning_rate_init": [0.001, 0.003]
#     # },
#     # "Random Forest": {
#     #     "classifier__n_estimators": [100, 200, 300],
#     #     "classifier__max_depth": [5, 8, 10, 15, None],
#     #     "classifier__min_samples_leaf": [1, 5, 10]
#     # }
# }


# best_models = {}
# tuning_results = []

# for name, grid in param_grids.items():
#     t0 = time.time()

#     search = GridSearchCV(
#         make_pipe(clone(models[name])), grid,
#         scoring={"f1": "f1", "roc_auc": "roc_auc"}, refit="f1",
#         cv=cv, n_jobs=-1, return_train_score=True, verbose=2
#     )
#     search.fit(X_train_cv, y_train_cv)

#     i = search.best_index_
#     best_models[name] = search.best_estimator_
#     tuning_results.append({
#         "Modelo": name,
#         "F1 (CV)": search.cv_results_["mean_test_f1"][i],
#         "F1 (treino)": search.cv_results_["mean_train_f1"][i],
#         "ROC-AUC (CV)": search.cv_results_["mean_test_roc_auc"][i],
#         "Melhores parâmetros": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
#     })
#     print(f"{name}: concluído em {time.time() - t0:.0f}s")

#     # Aviso se o melhor valor estiver no limite da grelha
#     for p, valores in grid.items():
#         if len(valores) > 2 and search.best_params_[p] in (valores[0], valores[-1]):
#             print(f"   Aviso: {p.replace('classifier__', '')} = {search.best_params_[p]} está no limite da grelha")

# tuning_df = pd.DataFrame(tuning_results).sort_values("F1 (CV)", ascending=False)
# tuning_df["Gap treino − CV"] = tuning_df["F1 (treino)"] - tuning_df["F1 (CV)"]
# pd.set_option("display.max_colwidth", None)
# tuning_df.round(4)

# print(tuning_df)
# tuning_df.to_csv(Path(__file__).parent.parent / "meta2" / "tuning_results2.csv", index=False)

# print("\nMelhores parâmetros encontrados:")

# melhores = {
#     "RBF SVM": {"C": 30, "gamma": 0.003},
#     "Gradient Boosting": {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200},
#     "MLP": {"alpha": 1e-05, "hidden_layer_sizes": (50,), "learning_rate_init": 0.003},
#     "Random Forest": {"max_depth": 15, "min_samples_leaf": 5, "n_estimators": 200},
#     "Logistic Regression": {"C": 10},
# }

# best_models = {}
# for name, params in melhores.items():
#     pipe = make_pipe(clone(models[name]))
#     pipe.set_params(**{f"classifier__{k}": v for k, v in params.items()})
#     best_models[name] = pipe

# from IPython.display import display
# from scipy.stats import  ttest_rel, wilcoxon, kstest, friedmanchisquare, t

# print(" a começar testes estatísticos...")

# ALPHA = 0.05
# n_rep=6
# n_folds=5 * n_rep
# cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=1)

# scoring_cmp = {
#     "f1": "f1", "roc_auc": "roc_auc", "precision": "precision",
#     "recall": "recall", "balanced_accuracy": "balanced_accuracy"
# }

# # 1) Validação cruzada 5x6 (mesmas partições para todos os modelos -> amostras emparelhadas)
# f1_folds, comparacao = {}, []
# for name, model in best_models.items():
#     t0 = time.time()
#     sc = cross_validate(model, X_train_cv, y_train_cv, cv=cv_rep, scoring=scoring_cmp, n_jobs=-1, verbose=2)
#     f1_folds[name] = sc["test_f1"]
#     comparacao.append({
#         "Modelo": name,
#         "F1 (média)": sc["test_f1"].mean(),
#         "F1 (desvio)": sc["test_f1"].std(),
#         "ROC-AUC": sc["test_roc_auc"].mean(),
#         "Precision": sc["test_precision"].mean(),
#         "Recall": sc["test_recall"].mean(),
#         "Balanced Accuracy": sc["test_balanced_accuracy"].mean(),
#         "Tempo de CV (s)": round(time.time() - t0)
#     })

# comparacao_df = pd.DataFrame(comparacao).sort_values("F1 (média)", ascending=False).reset_index(drop=True)

# melhor_cv = comparacao_df.loc[0, "Modelo"]
# melhor_folds = f1_folds[melhor_cv]

# # 2) Friedman (slide 114: 3 ou mais grupos emparelhados, não paramétrico)
# #    H0: não há diferença de F1 entre os modelos
# stat_f, p_friedman = friedmanchisquare(*[f1_folds[m] for m in f1_folds])



# # 3) Melhor modelo vs cada um dos outros (2 grupos emparelhados, slide 114)
# #    a) KS às diferenças (slide 111) -> H0: as diferenças seguem uma distribuição normal
# #    b) se normal  -> paired samples t test (paramétrico, mais poder, slide 107)
# #       se não     -> Wilcoxon signed-rank (não paramétrico)
# #    c) IC 95% da diferença média (slide 98)
# def teste_emparelhado(a, b, alpha=ALPHA):
#     a, b = np.asarray(a), np.asarray(b)
#     d = a - b
#     if np.allclose(d, 0):
#         return "—", 1.0, np.nan, (0.0, 0.0)
#     p_ks = kstest((d - d.mean()) / d.std(ddof=1), "norm").pvalue
#     if p_ks >= alpha:
#         teste, p = "Paired t-test", ttest_rel(a, b).pvalue
#     else:
#         teste, p = "Wilcoxon signed-rank", wilcoxon(a, b).pvalue
#     n = len(d)
#     margem = t.ppf(1 - alpha / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
#     return teste, p, p_ks, (d.mean() - margem, d.mean() + margem)



# teste_usado, p_valores, p_normal, ics, vitorias = {}, {}, {}, {}, {}
# for modelo, folds in f1_folds.items():
#     if modelo != melhor_cv:
#         teste_usado[modelo], p_valores[modelo], p_normal[modelo], (lo, hi) = teste_emparelhado(melhor_folds, folds)
#         ics[modelo] = f"[{lo:+.8f}, {hi:+.8f}]"
#         vitorias[modelo] = int((melhor_folds > folds).sum())

# comparacao_df[f"Folds ganhos pelo melhor (/{n_folds})"] = comparacao_df["Modelo"].map(vitorias)
# comparacao_df["p-valor KS (normalidade)"] = comparacao_df["Modelo"].map(p_normal)
# comparacao_df["Teste usado"] = comparacao_df["Modelo"].map(teste_usado)
# comparacao_df["p-valor vs melhor"] = comparacao_df["Modelo"].map(p_valores)
# comparacao_df["IC 95% da diferença (melhor − modelo)"] = comparacao_df["Modelo"].map(ics)

# sem_evidencia = comparacao_df.loc[comparacao_df["p-valor vs melhor"] >= ALPHA, "Modelo"].tolist()

# print(f"Melhor F1 médio em validação cruzada ({n_folds} valores por modelo): {melhor_cv}")
# print(f"Friedman: p = {p_friedman:.8f} ->",
#       "rejeita H0: há diferenças entre os modelos" if p_friedman < ALPHA
#       else "não rejeita H0: sem evidência de diferenças entre os modelos")
# print("Sem evidência de diferença face ao melhor (p >= 0,05):", sem_evidencia if sem_evidencia else "nenhum")
# comparacao_df.to_csv(Path(__file__).parent.parent / "meta2" / "comparacao_df2.csv", index=False)
# display(comparacao_df)

# # 4) Distribuição do F1 nos folds
# plt.figure(figsize=(9, 4))
# sns.boxplot(data=pd.DataFrame(f1_folds)[comparacao_df["Modelo"]], orient="h")
# plt.xlabel(f"F1-score (validação cruzada repetida, {n_folds} folds)")
# plt.title("Comparação dos modelos otimizados")
# plt.tight_layout()
# plt.show()


# from sklearn.metrics import classification_report

# # Modelo escolhido: RBF SVM (melhor F1 em validação cruzada)
# # modelo_final = melhor_cv
modelo_final = make_pipe(clone(models["RBF SVM"]))
modelo_final.set_params(classifier__C=30, classifier__gamma=0.003)
# modelo_final.fit(X_train_cv, y_train_cv)     # treino com todo o conjunto de treino (demora uns minutos)

# # Previsões no conjunto de teste (usado uma única vez)
# y_pred = modelo_final.predict(X_test_final)
# y_score = modelo_final.decision_function(X_test_final)   # o SVC não tem predict_proba por defeito

# report_dict = classification_report(y_test_final, y_pred, output_dict=True)
# print(report_dict)
# report_df = pd.DataFrame(report_dict)
# report_df.to_csv(Path(__file__).parent.parent / "meta2" / "classification_report.csv", index=True, header=True)

# print("F1 (teste):", round(f1_score(y_test_final, y_pred), 4))
# print("ROC-AUC (teste):", round(roc_auc_score(y_test_final, y_score), 4))
# print("Balanced accuracy (teste):", round(balanced_accuracy_score(y_test_final, y_pred), 4))
# print("Precision (teste):", round(precision_score(y_test_final, y_pred), 4))
# print("Recall (teste):", round(recall_score(y_test_final, y_pred), 4))

# ConfusionMatrixDisplay.from_predictions(y_test_final, y_pred,display_labels=["Não fumador", "Fumador"], cmap="Blues",
#         values_format="d", colorbar=False)
# plt.savefig(Path(__file__).parent.parent / "meta2" / "confusion_matrix.png", dpi=300, bbox_inches="tight")
# plt.show()

from sklearn.cluster import KMeans
from scipy import sparse

# # Recuperar o melhor classificador da fase anterior
# print("Melhor classificador:", melhor_cv)

# best_classifier = clone(
#     best_models[melhor_cv].named_steps["classifier"]
# )

# print("a começar clusters...")

# Recuperar o melhor classificador e os seus parâmetros
best_classifier = SVC(
    kernel="rbf",
    C=30,
    gamma=0.003
)

# # Criar pipeline com pré-processamento + K-Means + classificador
# cluster_pipeline = Pipeline([
#     ("preprocessing", clone(preprocessing)),

#     ("kmeans", KMeans(
#         random_state=1,
#         n_init=10
#     )),

#     ("classifier", best_classifier)
# ])

# # Testar diferentes números de clusters
# param_grid_cluster = {
#     "kmeans__n_clusters": range(2, 100)
# }

# # GridSearchCV
# cluster_search = GridSearchCV(
#     cluster_pipeline,
#     param_grid_cluster,
#     scoring="f1",
#     cv=cv,
#     n_jobs=-1,
#     return_train_score=True,
#     verbose=2
# )

# # Executar a pesquisa
# cluster_search.fit(X_train_cv, y_train_cv)

# # Apresentar resultados
# print("\nMelhor número de clusters:",
#       cluster_search.best_params_)

# print("\nMelhor F1-score (CV):",
#       round(cluster_search.best_score_, 4))



# cluster_results_df = pd.DataFrame(
#     cluster_search.cv_results_
# )

# cluster_results_df = cluster_results_df[
#     [
#         "param_kmeans__n_clusters",
#         "mean_test_score",
#         "std_test_score",
#         "mean_train_score"
#     ]
# ]

# cluster_results_df.columns = [
#     "Número de clusters",
#     "F1 (CV)",
#     "F1 (desvio)",
#     "F1 (treino)"
# ]
# cluster_results_df.to_csv(Path(__file__).parent.parent / "meta2" / "cluster_results_df.csv", index=False)
# print(cluster_results_df.round(4))

# plt.figure(figsize=(8, 4))

# plt.plot(
#     cluster_results_df["Número de clusters"],
#     cluster_results_df["F1 (CV)"],
#     marker="o"
# )

# plt.xlabel("Número de clusters (K)")
# plt.ylabel("F1-score")
# plt.title("Desempenho do K-Means para diferentes valores de K")
# plt.grid(True)
# plt.savefig(Path(__file__).parent.parent / "meta2" / "cluster_performance.png", dpi=300, bbox_inches="tight")
# plt.show()



# # Recuperar a melhor pipeline encontrada
# best_cluster_model = cluster_search.best_estimator_

# # Avaliar no conjunto de teste
# y_pred_cluster = best_cluster_model.predict(X_test_final)

# y_score_cluster = best_cluster_model.decision_function(X_test_final)

# print("\nF1-score:", f1_score(y_test_final, y_pred_cluster))
# print("\nROC-AUC:", roc_auc_score(y_test_final, y_score_cluster))
# print("\nAccuracy:", accuracy_score(y_test_final, y_pred_cluster))
# print("\nBalanced Accuracy:", balanced_accuracy_score(y_test_final, y_pred_cluster))



# # Classificador original (RBF SVM)
# original_model = clone(modelo_final)

# original_model.fit(X_train_cv, y_train_cv)

# y_pred_original = original_model.predict(X_test_final)

# y_score_original = original_model.decision_function(X_test_final)



# comparison = pd.DataFrame([
#     {
#         "Modelo": "RBF SVM original",
#         "F1-score": f1_score(y_test_final, y_pred_original),
#         "ROC-AUC": roc_auc_score(y_test_final, y_score_original),
#         "Accuracy": accuracy_score(y_test_final, y_pred_original)
#     },
#     {
#         "Modelo": "RBF SVM + K-Means",
#         "F1-score": f1_score(y_test_final, y_pred_cluster),
#         "ROC-AUC": roc_auc_score(y_test_final, y_score_cluster),
#         "Accuracy": accuracy_score(y_test_final, y_pred_cluster)
#     }
# ])

# comparison.to_csv(Path(__file__).parent.parent / "meta2" / "comparison_results_w_vs_wo_cluster.csv", index=False)
# print(comparison.round(4))

from sklearn.cluster import Birch

birch_pipeline = Pipeline([
    ("preprocessing", clone(preprocessing)),

    ("birch", Birch(
        branching_factor=50
    )),

    ("classifier", clone(best_classifier))
])

param_grid_birch = {
    "birch__threshold": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
}


search_birch = GridSearchCV( birch_pipeline,param_grid_birch, scoring="f1", cv=cv, n_jobs=-1, return_train_score=True, verbose=2)

search_birch.fit(X_train_cv, y_train_cv)



print("Melhor parâmetros:", search_birch.best_params_)

print("Melhor F1-score (CV):",search_birch.best_score_)

birch_results_df = pd.DataFrame(
    search_birch.cv_results_
)

birch_results_df = birch_results_df[
    [
        "param_birch__threshold",
        "mean_test_score",
        "std_test_score",
        "mean_train_score"
    ]
]

birch_results_df.columns = [
    "Threshold",
    "F1 (CV)",
    "F1 (desvio)",
    "F1 (treino)"
]

print(birch_results_df.round(4))
birch_results_df.to_csv(Path(__file__).parent.parent / "meta2" / "birch_results.csv", index=False)

plt.figure(figsize=(8, 4))

plt.plot(
    birch_results_df["Threshold"],
    birch_results_df["F1 (CV)"],
    marker="o",
    label="F1 (CV)"
)

plt.xlabel("Threshold")
plt.ylabel("F1-score")
plt.title("Desempenho do BIRCH para diferentes valores de Threshold")
plt.grid(True)
plt.legend()
plt.savefig(Path(__file__).parent.parent / "meta2" / "birch_performance.png", dpi=300, bbox_inches="tight")
plt.show()


best_threshold = search_birch.best_params_["birch__threshold"]
best_f1 = search_birch.best_score_

plt.figure(figsize=(8, 4))

plt.plot(
    birch_results_df["Threshold"],
    birch_results_df["F1 (CV)"],
    marker="o",
    label="F1 (CV)"
)

plt.scatter(
    best_threshold,
    best_f1,
    color="red",
    s=100,
    label=f"Melhor Threshold = {best_threshold}"
)

plt.xlabel("Threshold")
plt.ylabel("F1-score")
plt.title("Desempenho do BIRCH para diferentes valores de Threshold")
plt.grid(True)
plt.legend()
plt.savefig(Path(__file__).parent.parent / "meta2" / "birch_performance_best.png", dpi=300, bbox_inches="tight")
plt.show()