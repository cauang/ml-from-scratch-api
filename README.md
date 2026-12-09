# ML From Scratch API (NumPy + FastAPI)

API REST em FastAPI para inferencia e consulta de benchmarks de modelos de Machine Learning e Redes Neurais **implementados do zero em NumPy**, sem depender de frameworks de alto nivel para os algoritmos de treino e predicao.

O projeto nasceu de um estudo experimental de Inteligencia Artificial Computacional comparando algoritmos classicos e redes neurais em dois datasets publicos do OpenML, e foi evoluido para um servico HTTP conteinerizado com validacao Pydantic, persistencia de artefatos e testes automatizados.

## Modelos implementados do zero (`src/ml/modelos.py`)

**Classificacao de Credito (OpenML #46365):**
- `KNNClassificador` (distancias Euclidiana e Manhattan)
- `BayesUnivariado` (gaussiana para variaveis continuas + suavizacao de Laplace para categoricas)
- `Perceptron` (regra de Rosenblatt online com semente fixa)

**Regressao de Qualidade de Vinhos (OpenML #287):**
- `MLPRegressor` (Multi-Layer Perceptron com backpropagation em mini-lotes, ativacoes ReLU/Tanh/Sigmoid, momentum, regularizacao L2 e inicializacao He/Xavier)
- `KNNRegressor`
- `RegressaoLinearMultipla` (equacoes normais via pseudo-inversa)

## Benchmarks (Validacao Cruzada)

### Classificacao de Credito
| Modelo | Acuracia | Precisao | Recall | F1-Score |
|---|---:|---:|---:|---:|
| kNN (Euclidiana) | 0.7550 | 0.7173 | 0.6488 | 0.6610 |
| Bayesiano (Univariado) | 0.7440 | 0.6969 | 0.6962 | **0.6956** |
| kNN (Manhattan) | 0.7420 | 0.6947 | 0.6338 | 0.6439 |

![Metricas de Classificacao](docs/figures/classificacao_metricas.svg)

### Regressao de Qualidade de Vinhos
| Modelo | R2 | RMSE | MAE |
|---|---:|---:|---:|
| **MLP (64-32, Tanh)** | **0.3685** | **0.6936** | 0.5362 |
| kNN (Manhattan) | 0.3588 | 0.6988 | 0.5217 |
| kNN (Euclidiana) | 0.3584 | 0.6990 | 0.5261 |
| Regressao Linear Multipla | 0.2889 | 0.7360 | 0.5696 |

![Comparativo R2](docs/figures/regressao_r2.svg)
![Curva de Perda MLP](docs/figures/regressao_mlp_perda.svg)

## Como rodar

### Localmente
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Opcional: pre-treinar e salvar os modelos em artifacts/model_bundle.pkl
python -m src.ml.trainer

uvicorn src.main:app --reload
```

Swagger UI disponivel em `http://127.0.0.1:8000/docs`.

### Com Docker
```bash
docker compose up --build
```

## Endpoints

- `GET /health` - status da API e modelos carregados
- `GET /api/v1/models/metrics` - benchmarks de validacao cruzada em JSON
- `POST /api/v1/predict/credit` - classificacao de risco de credito (`knn`, `bayes`, `perceptron`)
- `POST /api/v1/predict/wine` - predicao de nota de qualidade de vinho (`mlp`, `knn`, `linear_regression`)

Exemplo de chamada:
```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict/wine \
  -H "Content-Type: application/json" \
  -d '{"model": "mlp", "fixed_acidity": 7.3, "volatile_acidity": 0.3, "alcohol": 11.8}'
```

## Testes e Lint

```bash
ruff check src tests
pytest -v
```
