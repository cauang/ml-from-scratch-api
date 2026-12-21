# ML From Scratch API

[![CI](https://github.com/cauang/ml-from-scratch-api/actions/workflows/ci.yml/badge.svg)](https://github.com/cauang/ml-from-scratch-api/actions/workflows/ci.yml)

API em FastAPI que serve modelos de Machine Learning escritos do zero em NumPy: kNN, Bayes ingênuo, Perceptron, regressão linear e uma rede neural (MLP) com retropropagação. O scikit-learn aparece apenas como dependência de desenvolvimento, para conferir se as implementações estão corretas e para comparar os resultados.

O projeto nasceu de um estudo de Inteligência Artificial Computacional com dois datasets públicos do OpenML: classificação de risco de crédito e regressão da nota de qualidade de vinhos.

## Modelos

Todos em [`src/ml/models.py`](src/ml/models.py).

| Classe | Uso na API | Detalhes |
|---|---|---|
| `KNNClassifier`, `KNNRegressor` | crédito (`knn`), vinho (`knn`) | distâncias euclidiana e Manhattan |
| `MixedNaiveBayes` | crédito (`bayes`) | gaussiana nas colunas numéricas, Bernoulli com suavização de Laplace nas colunas one-hot |
| `Perceptron` | crédito (`perceptron`) | regra de Rosenblatt online, com semente fixa |
| `LinearRegression` | vinho (`linear_regression`) | mínimos quadrados por pseudo-inversa |
| `MLPRegressor` | vinho (`mlp`) | mini-lotes, ReLU/Tanh/Sigmoide, momentum, L2, inicialização He/Xavier |

## As implementações estão corretas?

Os testes em [`tests/test_parity_sklearn.py`](tests/test_parity_sklearn.py) e [`tests/test_models.py`](tests/test_models.py) comparam cada modelo com o scikit-learn nos próprios datasets do projeto:

| Modelo | Verificação |
|---|---|
| kNN | mesmas distâncias (erro absoluto de até 1e-6) e mesmas previsões |
| Regressão linear | mesmos coeficientes (erro relativo de até 1e-9), inclusive com colunas quase colineares |
| Bayes | mesma log-verossimilhança conjunta de `GaussianNB` + `BernoulliNB` (erro relativo de até 1e-9) |
| Perceptron | mesmos pesos após 20 épocas, partindo de zero e na mesma ordem; convergência em dados separáveis |
| MLP | gradiente conferido por diferenças finitas em todos os parâmetros; mesmos pesos do scikit-learn após 50 passos com lote completo |

Algumas definições diferem e os testes as tratam de forma explícita:

- **Empates de distância no kNN.** Se o k-ésimo e o (k+1)-ésimo vizinhos estão à mesma distância, qualquer um é válido. Aqui vence a linha que aparece primeiro no treino. O teste remove as linhas repetidas do treino, que são a fonte desses empates.
- **Perceptron com saída exatamente zero.** Este projeto prevê a classe 1; o scikit-learn prevê a classe 0 e sempre atualiza os pesos. Só importa na primeira amostra, quando os pesos ainda são nulos.
- **Função de perda do MLP.** O scikit-learn usa metade do erro quadrático, então a mesma trajetória exige o dobro da taxa de aprendizado.

## Resultados

Reproduza com `python -m benchmarks.run`. O script grava os CSVs, as figuras e imprime as tabelas abaixo. As linhas `numpy` são os modelos deste repositório, as linhas `scikit-learn` são os equivalentes com os mesmos hiperparâmetros, e `baseline` é a previsão trivial. O codificador e a padronização são ajustados somente no fold de treino.

### Crédito (1000 clientes)

Validação cruzada estratificada de 5 folds, repetida 10 vezes (média ± desvio).

| Modelo | Implementação | Acurácia | Acurácia balanceada | F1 macro | Recall de mau pagador |
|---|---|---:|---:|---:|---:|
| kNN (Euclidiana) | numpy | 0.741 ± 0.018 | 0.621 ± 0.026 | 0.628 ± 0.031 | 0.321 ± 0.057 |
| kNN (Manhattan) | numpy | 0.743 ± 0.019 | 0.626 ± 0.024 | 0.635 ± 0.029 | 0.333 ± 0.048 |
| Bayesiano (Univariado) | numpy | 0.740 ± 0.027 | 0.689 ± 0.032 | 0.690 ± 0.031 | 0.562 ± 0.059 |
| Perceptron | numpy | 0.689 ± 0.052 | 0.614 ± 0.048 | 0.600 ± 0.056 | 0.425 ± 0.213 |
| kNN (Euclidiana) | scikit-learn | 0.741 ± 0.018 | 0.621 ± 0.026 | 0.628 ± 0.031 | 0.321 ± 0.057 |
| kNN (Manhattan) | scikit-learn | 0.743 ± 0.019 | 0.626 ± 0.024 | 0.635 ± 0.029 | 0.333 ± 0.048 |
| Bayes (GaussianNB + BernoulliNB) | scikit-learn | 0.740 ± 0.027 | 0.689 ± 0.032 | 0.690 ± 0.031 | 0.562 ± 0.059 |
| Bayes (GaussianNB + CategoricalNB) | scikit-learn | 0.748 ± 0.024 | 0.675 ± 0.030 | 0.683 ± 0.031 | 0.493 ± 0.057 |
| Perceptron | scikit-learn | 0.692 ± 0.039 | 0.636 ± 0.052 | 0.621 ± 0.048 | 0.496 ± 0.213 |
| Classe majoritária | baseline | 0.700 ± 0.000 | 0.500 ± 0.000 | 0.412 ± 0.000 | 0.000 ± 0.000 |

![Acurácia e acurácia balanceada por modelo de crédito](docs/figures/classificacao_metricas.svg)

- **As classes são desbalanceadas (70% bons, 30% maus pagadores).** Responder sempre "bom" já acerta 70% e não identifica nenhum mau pagador. Os ganhos de acurácia sobre essa referência são de cerca de 4 pontos, por isso a acurácia balanceada e o recall de maus pagadores são mais informativos.
- O kNN empata com o Bayes em acurácia, mas encontra só um terço dos maus pagadores. O Bayes encontra pouco mais da metade e tem a melhor acurácia balanceada, e por isso é o modelo padrão da API.
- **O Perceptron fica abaixo da classe majoritária em acurácia** e varia muito entre folds. Os dados não são linearmente separáveis, então a regra nunca converge e o resultado depende da última amostra vista. A versão do scikit-learn se comporta da mesma forma.
- A linha `GaussianNB + CategoricalNB` mostra a alternativa de tratar cada atributo categórico como uma única variável. Ela acerta um pouco mais no total, com menos recall de maus pagadores.

### Vinho (6497 amostras, notas de 3 a 9)

Validação cruzada de 5 folds. As linhas repetidas ficam sempre no mesmo fold, exceto na última coluna.

| Modelo | Implementação | R² | RMSE | MAE | R² (k-fold simples) |
|---|---|---:|---:|---:|---:|
| kNN (Euclidiana) | numpy | 0.323 ± 0.016 | 0.718 ± 0.017 | 0.553 ± 0.019 | 0.365 ± 0.014 |
| kNN (Manhattan) | numpy | 0.319 ± 0.025 | 0.720 ± 0.020 | 0.554 ± 0.017 | 0.363 ± 0.027 |
| Regressão Linear Múltipla | numpy | 0.288 ± 0.023 | 0.736 ± 0.022 | 0.570 ± 0.014 | 0.288 ± 0.018 |
| MLP (64-32 (Tanh)) | numpy | 0.329 ± 0.013 | 0.715 ± 0.016 | 0.556 ± 0.010 | 0.367 ± 0.018 |
| kNN (Euclidiana) | scikit-learn | 0.323 ± 0.016 | 0.718 ± 0.017 | 0.553 ± 0.019 | 0.365 ± 0.014 |
| kNN (Manhattan) | scikit-learn | 0.319 ± 0.025 | 0.720 ± 0.020 | 0.554 ± 0.017 | 0.363 ± 0.027 |
| Regressão Linear Múltipla | scikit-learn | 0.288 ± 0.023 | 0.736 ± 0.022 | 0.570 ± 0.014 | 0.288 ± 0.018 |
| MLP (64-32 (Tanh)) | scikit-learn | 0.348 ± 0.026 | 0.704 ± 0.018 | 0.548 ± 0.010 | 0.352 ± 0.034 |
| Média do treino | baseline | -0.001 ± 0.001 | 0.873 ± 0.019 | 0.686 ± 0.010 | -0.001 ± 0.000 |

![R² por modelo de vinho, com e sem vazamento de linhas repetidas](docs/figures/regressao_r2.svg)

- **R² próximo de 0,33 é baixo, mas não é defeito da implementação.** A média do treino fica em zero e o scikit-learn chega a valores equivalentes. O erro médio cai de 0,69 para cerca de 0,55 ponto na nota. As notas são inteiras, subjetivas e concentradas em 5 e 6, e as medidas físico-químicas explicam só parte delas.
- **Linhas repetidas inflavam o resultado.** 1179 das 6497 linhas são cópias exatas de uma linha anterior. Em um k-fold simples, de 27% a 29% do teste já estava no treino, e o kNN subia de 0,32 para 0,36.
- A diferença entre os dois MLPs vem da inicialização e do embaralhamento, que não são os mesmos. Ela é da ordem do desvio entre folds.

![R² de treino e teste por configuração do MLP](docs/figures/regressao_mlp_arquiteturas.svg)

Nas redes ReLU, aumentar o número de neurônios melhora o treino e piora o teste; mais épocas ou uma taxa maior têm o mesmo efeito. As varreduras de hiperparâmetros do MLP e do Perceptron são geradas com `python -m benchmarks.run --sweeps`, que leva alguns minutos.

## Como rodar

Requer Python 3.12 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.main:app --reload
```

A documentação interativa fica em `http://127.0.0.1:8000/docs`. Na primeira execução os modelos são treinados em poucos segundos e salvos em `artifacts/`. Para treinar antes, use `python -m src.ml.trainer`.

Com Docker:

```bash
docker compose up --build
```

## Endpoints

| Método e rota | Descrição |
|---|---|
| `GET /health` | estado do serviço e modelos carregados |
| `GET /api/v1/models/metrics` | resultados dos benchmarks em JSON |
| `POST /api/v1/predict/credit` | risco de crédito: `bayes` (padrão), `knn` ou `perceptron` |
| `POST /api/v1/predict/wine` | nota do vinho: `mlp` (padrão), `knn` ou `linear_regression` |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict/wine \
  -H "Content-Type: application/json" \
  -d '{"model": "mlp", "fixed_acidity": 7.3, "volatile_acidity": 0.3, "alcohol": 11.8}'
```

```json
{
  "model_used": "mlp",
  "predicted_quality": 6.2837,
  "clamped_score_0_10": 6.28,
  "defaulted_fields": [
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates"
  ]
}
```

Regras de validação:

- Atributos omitidos recebem um valor padrão fixo, e a resposta os lista em `defaulted_fields`. Quanto mais longa a lista, menos a previsão diz sobre o caso real.
- Uma requisição sem nenhum atributo, com categoria desconhecida, com nome de campo errado ou com valor não finito recebe `422`. As categorias aceitas estão no Swagger.

## Desenvolvimento

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
mypy
pytest --cov
```

```
src/api/         rotas e esquemas de entrada e saída
src/ml/          modelos, pré-processamento, treino e persistência
benchmarks/      script de avaliação e CSVs gerados
data/            datasets em ARFF
tests/           testes unitários, de API e de paridade com o scikit-learn
```

## Decisões de projeto

- **Pseudo-inversa da matriz de dados, não das equações normais.** `pinv(XᵀX)` eleva ao quadrado o número de condição e perdia precisão com colunas quase colineares.
- **A API serve o que o benchmark mede.** As duas partes constroem os modelos pelas mesmas funções, em `src/ml/trainer.py`.
- **Cache de modelos com impressão digital.** O arquivo salvo guarda um hash do código, dos dados, da versão do NumPy e do número de épocas. Se algo mudar ou o arquivo estiver corrompido, os modelos são treinados de novo.
- **Pickle como formato.** É simples, mas executa código ao ser lido. Só carregue arquivos gerados pelo próprio projeto.

## Limitações

- É um projeto de estudo. Os modelos de crédito não devem apoiar decisões reais: o dataset é pequeno e contém atributos sensíveis, como idade, sexo com estado civil e condição de estrangeiro.
- Os hiperparâmetros foram escolhidos nos mesmos dados usados na avaliação, sem validação cruzada aninhada, então os resultados podem ser levemente otimistas.
- O Bayes trata cada coluna one-hot como independente. Um atributo com duas categorias vira duas colunas redundantes e pesa em dobro.
- O kNN compara cada consulta com todo o treino. No benchmark, ele foi cerca de 10 vezes mais lento que o do scikit-learn na previsão.
- Não há autenticação nem limite de requisições.

## Licença e dados

O código está sob a [licença MIT](LICENSE). Ela não cobre os datasets em `data/`, que pertencem aos seus autores. As licenças abaixo são as declaradas nas páginas do OpenML em dezembro de 2026; confira a fonte antes de redistribuir.

- **Crédito:** [Credit_Approval_Classification, OpenML 46365](https://www.openml.org/d/46365), declarado como CC BY 4.0. A página não identifica o autor original.
- **Vinho:** [wine_quality, OpenML 287](https://www.openml.org/d/287), declarado como "Public". P. Cortez, A. Cerdeira, F. Almeida, T. Matos e J. Reis. *Modeling wine preferences by data mining from physicochemical properties*. Decision Support Systems, 47(4):547-553, 2009. [doi:10.1016/j.dss.2009.05.016](https://doi.org/10.1016/j.dss.2009.05.016)
