| Reprezentacja      | Klasyfikator       | Strojenie     |   CV-F1 |   Accuracy |     F1 | Najlepsze parametry                                 |
|:-------------------|:-------------------|:--------------|--------:|-----------:|-------:|:----------------------------------------------------|
| BoW                | Naive Bayes        | random search |  0.7522 |     0.7600 | 0.7585 | alpha=0.847                                         |
| BoW                | Naive Bayes        | grid search   |  0.7510 |     0.7590 | 0.7573 | alpha=1                                             |
| BoW                | Naive Bayes        | Optuna (TPE)  |  0.7522 |     0.7600 | 0.7585 | alpha=0.847                                         |
| BoW                | LogisticRegression | random search |  0.7430 |     0.7539 | 0.7534 | C=0.421, l1_ratio=0                                 |
| BoW                | LogisticRegression | grid search   |  0.7415 |     0.7557 | 0.7564 | C=0.3, l1_ratio=0                                   |
| BoW                | LogisticRegression | Optuna (TPE)  |  0.7432 |     0.7534 | 0.7535 | C=0.397, l1_ratio=0                                 |
| BoW                | LinearSVC          | random search |  0.7387 |     0.7534 | 0.7547 | C=0.0216, loss=squared_hinge                        |
| BoW                | LinearSVC          | grid search   |  0.7415 |     0.7557 | 0.7562 | C=0.03, loss=squared_hinge                          |
| BoW                | LinearSVC          | Optuna (TPE)  |  0.7419 |     0.7553 | 0.7558 | C=0.0412, loss=squared_hinge                        |
| BoW                | RidgeClassifier    | random search |  0.7426 |     0.7562 | 0.7568 | alpha=10.1                                          |
| BoW                | RidgeClassifier    | grid search   |  0.7424 |     0.7562 | 0.7568 | alpha=10                                            |
| BoW                | RidgeClassifier    | Optuna (TPE)  |  0.7426 |     0.7529 | 0.7532 | alpha=7.8                                           |
| BoW                | KNN                | random search |  0.6512 |     0.6765 | 0.6480 | metric=cosine, n_neighbors=42, weights=distance     |
| BoW                | KNN                | grid search   |  0.6489 |     0.6728 | 0.6431 | metric=cosine, n_neighbors=35, weights=distance     |
| BoW                | KNN                | Optuna (TPE)  |  0.6523 |     0.6817 | 0.6541 | n_neighbors=36, weights=distance, metric=cosine     |
| BoW                | Perceptron         | random search |  0.7006 |     0.7089 | 0.7105 | alpha=9.98e-06, eta0=0.0138, penalty=l1             |
| BoW                | Perceptron         | grid search   |  0.7043 |     0.7131 | 0.7121 | alpha=1e-06, eta0=1, penalty=None                   |
| BoW                | Perceptron         | Optuna (TPE)  |  0.7065 |     0.7192 | 0.7149 | penalty=None, alpha=0.0084, eta0=0.011              |
| BoW                | SGDClassifier      | random search |  0.7356 |     0.7525 | 0.7540 | alpha=0.000179, loss=log_loss, penalty=elasticnet   |
| BoW                | SGDClassifier      | grid search   |  0.7373 |     0.7534 | 0.7535 | alpha=0.001, loss=log_loss, penalty=l2              |
| BoW                | SGDClassifier      | Optuna (TPE)  |  0.7433 |     0.7557 | 0.7544 | loss=modified_huber, alpha=0.00425, penalty=l2      |
| TF-IDF słowny      | Naive Bayes        | random search |  0.7587 |     0.7623 | 0.7630 | alpha=0.68                                          |
| TF-IDF słowny      | Naive Bayes        | grid search   |  0.7581 |     0.7628 | 0.7631 | alpha=0.3                                           |
| TF-IDF słowny      | Naive Bayes        | Optuna (TPE)  |  0.7593 |     0.7600 | 0.7605 | alpha=0.615                                         |
| TF-IDF słowny      | LogisticRegression | random search |  0.7508 |     0.7679 | 0.7690 | C=1.14, l1_ratio=0                                  |
| TF-IDF słowny      | LogisticRegression | grid search   |  0.7526 |     0.7679 | 0.7666 | C=3, l1_ratio=0                                     |
| TF-IDF słowny      | LogisticRegression | Optuna (TPE)  |  0.7537 |     0.7675 | 0.7671 | C=2.55, l1_ratio=0                                  |
| TF-IDF słowny      | LinearSVC          | random search |  0.7529 |     0.7675 | 0.7660 | C=0.298, loss=squared_hinge                         |
| TF-IDF słowny      | LinearSVC          | grid search   |  0.7524 |     0.7675 | 0.7660 | C=0.3, loss=squared_hinge                           |
| TF-IDF słowny      | LinearSVC          | Optuna (TPE)  |  0.7529 |     0.7618 | 0.7592 | C=0.493, loss=squared_hinge                         |
| TF-IDF słowny      | RidgeClassifier    | random search |  0.7535 |     0.7679 | 0.7662 | alpha=1.44                                          |
| TF-IDF słowny      | RidgeClassifier    | grid search   |  0.7525 |     0.7647 | 0.7630 | alpha=1                                             |
| TF-IDF słowny      | RidgeClassifier    | Optuna (TPE)  |  0.7535 |     0.7679 | 0.7681 | alpha=2.26                                          |
| TF-IDF słowny      | KNN                | random search |  0.7326 |     0.7482 | 0.7482 | metric=cosine, n_neighbors=42, weights=distance     |
| TF-IDF słowny      | KNN                | grid search   |  0.7297 |     0.7450 | 0.7470 | metric=cosine, n_neighbors=75, weights=distance     |
| TF-IDF słowny      | KNN                | Optuna (TPE)  |  0.7335 |     0.7417 | 0.7422 | n_neighbors=68, weights=distance, metric=cosine     |
| TF-IDF słowny      | Perceptron         | random search |  0.7201 |     0.7332 | 0.7317 | alpha=1.92e-07, eta0=1.47, penalty=l2               |
| TF-IDF słowny      | Perceptron         | grid search   |  0.7175 |     0.7281 | 0.7182 | alpha=1e-05, eta0=0.1, penalty=l2                   |
| TF-IDF słowny      | Perceptron         | Optuna (TPE)  |  0.7224 |     0.7234 | 0.7248 | penalty=l1, alpha=1.56e-07, eta0=0.0325             |
| TF-IDF słowny      | SGDClassifier      | random search |  0.7530 |     0.7665 | 0.7675 | alpha=8.45e-05, loss=log_loss, penalty=l2           |
| TF-IDF słowny      | SGDClassifier      | grid search   |  0.7537 |     0.7693 | 0.7705 | alpha=0.001, loss=modified_huber, penalty=l2        |
| TF-IDF słowny      | SGDClassifier      | Optuna (TPE)  |  0.7533 |     0.7647 | 0.7654 | loss=log_loss, alpha=6.86e-05, penalty=l2           |
| TF-IDF znakowy     | Naive Bayes        | random search |  0.7564 |     0.7539 | 0.7543 | alpha=0.847                                         |
| TF-IDF znakowy     | Naive Bayes        | grid search   |  0.7559 |     0.7534 | 0.7544 | alpha=1                                             |
| TF-IDF znakowy     | Naive Bayes        | Optuna (TPE)  |  0.7564 |     0.7567 | 0.7569 | alpha=0.541                                         |
| TF-IDF znakowy     | LogisticRegression | random search |  0.7488 |     0.7567 | 0.7541 | C=1.14, l1_ratio=0                                  |
| TF-IDF znakowy     | LogisticRegression | grid search   |  0.7492 |     0.7647 | 0.7634 | C=3, l1_ratio=0                                     |
| TF-IDF znakowy     | LogisticRegression | Optuna (TPE)  |  0.7518 |     0.7665 | 0.7644 | C=1.81, l1_ratio=0                                  |
| TF-IDF znakowy     | LinearSVC          | random search |  0.7505 |     0.7618 | 0.7595 | C=0.298, loss=squared_hinge                         |
| TF-IDF znakowy     | LinearSVC          | grid search   |  0.7506 |     0.7618 | 0.7595 | C=0.3, loss=squared_hinge                           |
| TF-IDF znakowy     | LinearSVC          | Optuna (TPE)  |  0.7508 |     0.7647 | 0.7628 | C=0.203, loss=squared_hinge                         |
| TF-IDF znakowy     | RidgeClassifier    | random search |  0.7514 |     0.7632 | 0.7608 | alpha=1.44                                          |
| TF-IDF znakowy     | RidgeClassifier    | grid search   |  0.7487 |     0.7623 | 0.7616 | alpha=1                                             |
| TF-IDF znakowy     | RidgeClassifier    | Optuna (TPE)  |  0.7509 |     0.7647 | 0.7623 | alpha=1.82                                          |
| TF-IDF znakowy     | KNN                | random search |  0.7268 |     0.7478 | 0.7491 | metric=cosine, n_neighbors=62, weights=distance     |
| TF-IDF znakowy     | KNN                | grid search   |  0.7236 |     0.7276 | 0.7316 | metric=euclidean, n_neighbors=35, weights=distance  |
| TF-IDF znakowy     | KNN                | Optuna (TPE)  |  0.7259 |     0.7478 | 0.7491 | n_neighbors=50, weights=distance, metric=cosine     |
| TF-IDF znakowy     | Perceptron         | random search |  0.7161 |     0.7192 | 0.7160 | alpha=6.03e-07, eta0=0.0149, penalty=None           |
| TF-IDF znakowy     | Perceptron         | grid search   |  0.7186 |     0.7182 | 0.7203 | alpha=1e-06, eta0=0.1, penalty=None                 |
| TF-IDF znakowy     | Perceptron         | Optuna (TPE)  |  0.7201 |     0.7234 | 0.7308 | penalty=None, alpha=0.000848, eta0=0.0793           |
| TF-IDF znakowy     | SGDClassifier      | random search |  0.7496 |     0.7595 | 0.7572 | alpha=8.45e-05, loss=log_loss, penalty=l2           |
| TF-IDF znakowy     | SGDClassifier      | grid search   |  0.7513 |     0.7562 | 0.7536 | alpha=0.0001, loss=log_loss, penalty=l2             |
| TF-IDF znakowy     | SGDClassifier      | Optuna (TPE)  |  0.7516 |     0.7562 | 0.7538 | loss=log_loss, alpha=0.000106, penalty=l2           |
| Word2Vec + średnia | Naive Bayes        | random search |  0.6551 |     0.6882 | 0.6657 | var_smoothing=1.32e-08                              |
| Word2Vec + średnia | Naive Bayes        | grid search   |  0.6551 |     0.6882 | 0.6657 | var_smoothing=0                                     |
| Word2Vec + średnia | Naive Bayes        | Optuna (TPE)  |  0.6551 |     0.6882 | 0.6657 | var_smoothing=1.32e-08                              |
| Word2Vec + średnia | LogisticRegression | random search |  0.6939 |     0.7103 | 0.7035 | C=0.0466, l1_ratio=1                                |
| Word2Vec + średnia | LogisticRegression | grid search   |  0.6939 |     0.7084 | 0.7004 | C=0.1, l1_ratio=1                                   |
| Word2Vec + średnia | LogisticRegression | Optuna (TPE)  |  0.6943 |     0.7107 | 0.7038 | C=0.048, l1_ratio=1                                 |
| Word2Vec + średnia | LinearSVC          | random search |  0.6935 |     0.7046 | 0.6971 | C=0.00168, loss=squared_hinge                       |
| Word2Vec + średnia | LinearSVC          | grid search   |  0.6923 |     0.7126 | 0.7023 | C=0.001, loss=hinge                                 |
| Word2Vec + średnia | LinearSVC          | Optuna (TPE)  |  0.6926 |     0.7150 | 0.7051 | C=0.00117, loss=hinge                               |
| Word2Vec + średnia | RidgeClassifier    | random search |  0.6933 |     0.7098 | 0.7017 | alpha=214                                           |
| Word2Vec + średnia | RidgeClassifier    | grid search   |  0.6924 |     0.7135 | 0.7055 | alpha=1e+03                                         |
| Word2Vec + średnia | RidgeClassifier    | Optuna (TPE)  |  0.6933 |     0.7098 | 0.7017 | alpha=214                                           |
| Word2Vec + średnia | KNN                | random search |  0.6716 |     0.6845 | 0.6809 | metric=cosine, n_neighbors=75, weights=uniform      |
| Word2Vec + średnia | KNN                | grid search   |  0.6716 |     0.6845 | 0.6809 | metric=cosine, n_neighbors=75, weights=uniform      |
| Word2Vec + średnia | KNN                | Optuna (TPE)  |  0.6709 |     0.6821 | 0.6744 | n_neighbors=51, weights=distance, metric=cosine     |
| Word2Vec + średnia | Perceptron         | random search |  0.6464 |     0.6076 | 0.6009 | alpha=1.44e-05, eta0=0.0748, penalty=l1             |
| Word2Vec + średnia | Perceptron         | grid search   |  0.6448 |     0.6273 | 0.6124 | alpha=0.0001, eta0=0.1, penalty=l1                  |
| Word2Vec + średnia | Perceptron         | Optuna (TPE)  |  0.6464 |     0.6076 | 0.6009 | penalty=l1, alpha=1.44e-05, eta0=0.0748             |
| Word2Vec + średnia | SGDClassifier      | random search |  0.6940 |     0.7121 | 0.7028 | alpha=0.00457, loss=hinge, penalty=l2               |
| Word2Vec + średnia | SGDClassifier      | grid search   |  0.6954 |     0.7032 | 0.6955 | alpha=0.01, loss=modified_huber, penalty=elasticnet |
| Word2Vec + średnia | SGDClassifier      | Optuna (TPE)  |  0.6953 |     0.7075 | 0.7009 | loss=log_loss, alpha=0.00308, penalty=elasticnet    |
| Doc2Vec            | Naive Bayes        | random search |  0.6541 |     0.7079 | 0.6896 | var_smoothing=1.32e-08                              |
| Doc2Vec            | Naive Bayes        | grid search   |  0.6541 |     0.7079 | 0.6896 | var_smoothing=0                                     |
| Doc2Vec            | Naive Bayes        | Optuna (TPE)  |  0.6541 |     0.7079 | 0.6896 | var_smoothing=1.32e-08                              |
| Doc2Vec            | LogisticRegression | random search |  0.6837 |     0.7229 | 0.7132 | C=0.0466, l1_ratio=1                                |
| Doc2Vec            | LogisticRegression | grid search   |  0.6853 |     0.7182 | 0.7078 | C=0.1, l1_ratio=1                                   |
| Doc2Vec            | LogisticRegression | Optuna (TPE)  |  0.6853 |     0.7178 | 0.7072 | C=0.104, l1_ratio=1                                 |
| Doc2Vec            | LinearSVC          | random search |  0.6816 |     0.7168 | 0.7057 | C=0.00171, loss=squared_hinge                       |
| Doc2Vec            | LinearSVC          | grid search   |  0.6813 |     0.7159 | 0.7044 | C=0.003, loss=squared_hinge                         |
| Doc2Vec            | LinearSVC          | Optuna (TPE)  |  0.6819 |     0.7178 | 0.7061 | C=0.00114, loss=squared_hinge                       |
| Doc2Vec            | RidgeClassifier    | random search |  0.6796 |     0.7178 | 0.7055 | alpha=567                                           |
| Doc2Vec            | RidgeClassifier    | grid search   |  0.6802 |     0.7182 | 0.7067 | alpha=1e+03                                         |
| Doc2Vec            | RidgeClassifier    | Optuna (TPE)  |  0.6806 |     0.7173 | 0.7057 | alpha=870                                           |
| Doc2Vec            | KNN                | random search |  0.6941 |     0.7046 | 0.6939 | metric=cosine, n_neighbors=42, weights=distance     |
| Doc2Vec            | KNN                | grid search   |  0.6879 |     0.7192 | 0.7105 | metric=cosine, n_neighbors=75, weights=distance     |
| Doc2Vec            | KNN                | Optuna (TPE)  |  0.6940 |     0.7065 | 0.6946 | n_neighbors=48, weights=distance, metric=cosine     |
| Doc2Vec            | Perceptron         | random search |  0.6242 |     0.6203 | 0.6072 | alpha=0.000101, eta0=1.33, penalty=l2               |
| Doc2Vec            | Perceptron         | grid search   |  0.6224 |     0.6385 | 0.6399 | alpha=1e-05, eta0=1, penalty=l1                     |
| Doc2Vec            | Perceptron         | Optuna (TPE)  |  0.6320 |     0.6634 | 0.6410 | penalty=l1, alpha=0.000477, eta0=0.0975             |
| Doc2Vec            | SGDClassifier      | random search |  0.6809 |     0.7154 | 0.7052 | alpha=0.0514, loss=log_loss, penalty=elasticnet     |
| Doc2Vec            | SGDClassifier      | grid search   |  0.6852 |     0.7196 | 0.7111 | alpha=0.01, loss=log_loss, penalty=elasticnet       |
| Doc2Vec            | SGDClassifier      | Optuna (TPE)  |  0.6864 |     0.7206 | 0.7110 | loss=log_loss, alpha=0.009, penalty=elasticnet      |
| GloVe + średnia    | Naive Bayes        | random search |  0.6784 |     0.6939 | 0.6936 | var_smoothing=0.0467                                |
| GloVe + średnia    | Naive Bayes        | grid search   |  0.6782 |     0.6939 | 0.6936 | var_smoothing=0.01                                  |
| GloVe + średnia    | Naive Bayes        | Optuna (TPE)  |  0.6784 |     0.6939 | 0.6936 | var_smoothing=0.0472                                |
| GloVe + średnia    | LogisticRegression | random search |  0.7165 |     0.7290 | 0.7289 | C=0.373, l1_ratio=1                                 |
| GloVe + średnia    | LogisticRegression | grid search   |  0.7169 |     0.7346 | 0.7338 | C=0.1, l1_ratio=1                                   |
| GloVe + średnia    | LogisticRegression | Optuna (TPE)  |  0.7170 |     0.7342 | 0.7339 | C=0.0804, l1_ratio=1                                |
| GloVe + średnia    | LinearSVC          | random search |  0.7151 |     0.7300 | 0.7301 | C=0.00361, loss=squared_hinge                       |
| GloVe + średnia    | LinearSVC          | grid search   |  0.7154 |     0.7295 | 0.7295 | C=0.01, loss=squared_hinge                          |
| GloVe + średnia    | LinearSVC          | Optuna (TPE)  |  0.7155 |     0.7295 | 0.7295 | C=0.00906, loss=squared_hinge                       |
| GloVe + średnia    | RidgeClassifier    | random search |  0.7150 |     0.7304 | 0.7294 | alpha=707                                           |
| GloVe + średnia    | RidgeClassifier    | grid search   |  0.7157 |     0.7295 | 0.7287 | alpha=1e+03                                         |
| GloVe + średnia    | RidgeClassifier    | Optuna (TPE)  |  0.7161 |     0.7309 | 0.7298 | alpha=798                                           |
| GloVe + średnia    | KNN                | random search |  0.6855 |     0.7154 | 0.7080 | metric=cosine, n_neighbors=62, weights=distance     |
| GloVe + średnia    | KNN                | grid search   |  0.6850 |     0.7173 | 0.7094 | metric=cosine, n_neighbors=75, weights=distance     |
| GloVe + średnia    | KNN                | Optuna (TPE)  |  0.6880 |     0.7182 | 0.7120 | n_neighbors=59, weights=distance, metric=cosine     |
| GloVe + średnia    | Perceptron         | random search |  0.6621 |     0.6315 | 0.5990 | alpha=1.44e-05, eta0=0.0748, penalty=l1             |
| GloVe + średnia    | Perceptron         | grid search   |  0.6538 |     0.6306 | 0.6408 | alpha=1e-06, eta0=0.1, penalty=l1                   |
| GloVe + średnia    | Perceptron         | Optuna (TPE)  |  0.6655 |     0.6071 | 0.6259 | penalty=l1, alpha=2.11e-07, eta0=0.285              |
| GloVe + średnia    | SGDClassifier      | random search |  0.7176 |     0.7243 | 0.7239 | alpha=0.0199, loss=modified_huber, penalty=l2       |
| GloVe + średnia    | SGDClassifier      | grid search   |  0.7185 |     0.7318 | 0.7330 | alpha=0.01, loss=log_loss, penalty=elasticnet       |
| GloVe + średnia    | SGDClassifier      | Optuna (TPE)  |  0.7193 |     0.7304 | 0.7299 | loss=log_loss, alpha=0.00347, penalty=elasticnet    |