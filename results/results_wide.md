| Reprezentacja      | Klasyfikator       |   Acc random |   F1 random |   Acc grid |   F1 grid |   Acc optuna |   F1 optuna |
|:-------------------|:-------------------|-------------:|------------:|-----------:|----------:|-------------:|------------:|
| BoW                | Naive Bayes        |       0.7600 |      0.7585 |     0.7590 |    0.7573 |       0.7600 |      0.7585 |
| BoW                | LogisticRegression |       0.7539 |      0.7534 |     0.7557 |    0.7564 |       0.7534 |      0.7535 |
| BoW                | LinearSVC          |       0.7534 |      0.7547 |     0.7557 |    0.7562 |       0.7553 |      0.7558 |
| BoW                | RidgeClassifier    |       0.7562 |      0.7568 |     0.7562 |    0.7568 |       0.7529 |      0.7532 |
| BoW                | KNN                |       0.6765 |      0.6480 |     0.6728 |    0.6431 |       0.6817 |      0.6541 |
| BoW                | Perceptron         |       0.7089 |      0.7105 |     0.7131 |    0.7121 |       0.7192 |      0.7149 |
| BoW                | SGDClassifier      |       0.7525 |      0.7540 |     0.7534 |    0.7535 |       0.7557 |      0.7544 |
| TF-IDF słowny      | Naive Bayes        |       0.7623 |      0.7630 |     0.7628 |    0.7631 |       0.7600 |      0.7605 |
| TF-IDF słowny      | LogisticRegression |       0.7679 |      0.7690 |     0.7679 |    0.7666 |       0.7675 |      0.7671 |
| TF-IDF słowny      | LinearSVC          |       0.7675 |      0.7660 |     0.7675 |    0.7660 |       0.7618 |      0.7592 |
| TF-IDF słowny      | RidgeClassifier    |       0.7679 |      0.7662 |     0.7647 |    0.7630 |       0.7679 |      0.7681 |
| TF-IDF słowny      | KNN                |       0.7482 |      0.7482 |     0.7450 |    0.7470 |       0.7417 |      0.7422 |
| TF-IDF słowny      | Perceptron         |       0.7332 |      0.7317 |     0.7281 |    0.7182 |       0.7234 |      0.7248 |
| TF-IDF słowny      | SGDClassifier      |       0.7665 |      0.7675 |     0.7693 |    0.7705 |       0.7647 |      0.7654 |
| TF-IDF znakowy     | Naive Bayes        |       0.7539 |      0.7543 |     0.7534 |    0.7544 |       0.7567 |      0.7569 |
| TF-IDF znakowy     | LogisticRegression |       0.7567 |      0.7541 |     0.7647 |    0.7634 |       0.7665 |      0.7644 |
| TF-IDF znakowy     | LinearSVC          |       0.7618 |      0.7595 |     0.7618 |    0.7595 |       0.7647 |      0.7628 |
| TF-IDF znakowy     | RidgeClassifier    |       0.7632 |      0.7608 |     0.7623 |    0.7616 |       0.7647 |      0.7623 |
| TF-IDF znakowy     | KNN                |       0.7478 |      0.7491 |     0.7276 |    0.7316 |       0.7478 |      0.7491 |
| TF-IDF znakowy     | Perceptron         |       0.7192 |      0.7160 |     0.7182 |    0.7203 |       0.7234 |      0.7308 |
| TF-IDF znakowy     | SGDClassifier      |       0.7595 |      0.7572 |     0.7562 |    0.7536 |       0.7562 |      0.7538 |
| Word2Vec + średnia | Naive Bayes        |       0.6882 |      0.6657 |     0.6882 |    0.6657 |       0.6882 |      0.6657 |
| Word2Vec + średnia | LogisticRegression |       0.7103 |      0.7035 |     0.7084 |    0.7004 |       0.7107 |      0.7038 |
| Word2Vec + średnia | LinearSVC          |       0.7046 |      0.6971 |     0.7126 |    0.7023 |       0.7150 |      0.7051 |
| Word2Vec + średnia | RidgeClassifier    |       0.7098 |      0.7017 |     0.7135 |    0.7055 |       0.7098 |      0.7017 |
| Word2Vec + średnia | KNN                |       0.6845 |      0.6809 |     0.6845 |    0.6809 |       0.6821 |      0.6744 |
| Word2Vec + średnia | Perceptron         |       0.6076 |      0.6009 |     0.6273 |    0.6124 |       0.6076 |      0.6009 |
| Word2Vec + średnia | SGDClassifier      |       0.7121 |      0.7028 |     0.7032 |    0.6955 |       0.7075 |      0.7009 |
| Doc2Vec            | Naive Bayes        |       0.7079 |      0.6896 |     0.7079 |    0.6896 |       0.7079 |      0.6896 |
| Doc2Vec            | LogisticRegression |       0.7229 |      0.7132 |     0.7182 |    0.7078 |       0.7178 |      0.7072 |
| Doc2Vec            | LinearSVC          |       0.7168 |      0.7057 |     0.7159 |    0.7044 |       0.7178 |      0.7061 |
| Doc2Vec            | RidgeClassifier    |       0.7178 |      0.7055 |     0.7182 |    0.7067 |       0.7173 |      0.7057 |
| Doc2Vec            | KNN                |       0.7046 |      0.6939 |     0.7192 |    0.7105 |       0.7065 |      0.6946 |
| Doc2Vec            | Perceptron         |       0.6203 |      0.6072 |     0.6385 |    0.6399 |       0.6634 |      0.6410 |
| Doc2Vec            | SGDClassifier      |       0.7154 |      0.7052 |     0.7196 |    0.7111 |       0.7206 |      0.7110 |
| GloVe + średnia    | Naive Bayes        |       0.6939 |      0.6936 |     0.6939 |    0.6936 |       0.6939 |      0.6936 |
| GloVe + średnia    | LogisticRegression |       0.7290 |      0.7289 |     0.7346 |    0.7338 |       0.7342 |      0.7339 |
| GloVe + średnia    | LinearSVC          |       0.7300 |      0.7301 |     0.7295 |    0.7295 |       0.7295 |      0.7295 |
| GloVe + średnia    | RidgeClassifier    |       0.7304 |      0.7294 |     0.7295 |    0.7287 |       0.7309 |      0.7298 |
| GloVe + średnia    | KNN                |       0.7154 |      0.7080 |     0.7173 |    0.7094 |       0.7182 |      0.7120 |
| GloVe + średnia    | Perceptron         |       0.6315 |      0.5990 |     0.6306 |    0.6408 |       0.6071 |      0.6259 |
| GloVe + średnia    | SGDClassifier      |       0.7243 |      0.7239 |     0.7318 |    0.7330 |       0.7304 |      0.7299 |