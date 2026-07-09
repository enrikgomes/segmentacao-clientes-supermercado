# 🛒 Segmentação de Clientes de um Supermercado

Segmentação não supervisionada de clientes de um supermercado fictício, usando **K-Means** e **PCA**, com um dashboard interativo em **Streamlit** para explorar os dados e os resultados.

## 📌 Sobre o projeto

Um supermercado registra, via cartão de fidelidade, alguns dados básicos sobre seus clientes — idade, gênero, renda anual e uma pontuação de gastos atribuída com base no comportamento de compra. Sem rótulos pré-definidos de "tipo de cliente", o objetivo é usar **clusterização** para encontrar grupos de clientes com perfis parecidos, que possam apoiar estratégias de marketing direcionadas por segmento.

Além do resultado em si, o projeto investiga duas perguntas práticas de modelagem:
- **k=5 é realmente a melhor escolha?** (validado com Elbow Method e Silhouette Score)
- **Vale a pena reduzir a dimensionalidade com PCA antes de clusterizar?** (comparado via Adjusted Rand Index e Silhouette Score)

## 📊 Dataset

Base pública **[Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-mall-customers)** (Kaggle, Vijay Choudhary) — 200 clientes, sem valores nulos.

| Coluna | Descrição |
|---|---|
| `CustomerID` | Identificador único do cliente |
| `Gender` | Gênero (`Male` / `Female`) |
| `Age` | Idade, em anos |
| `Annual Income (k$)` | Renda anual, em milhares de dólares |
| `Spending Score (1-100)` | Pontuação de gastos atribuída pelo mercado |

## 🗂️ Estrutura do repositório

```
segmentacao-clientes-supermercado/
├── README.md
├── LICENSE
├── .gitignore
├── ambiente.yml                 # Ambiente conda (completo: app + notebooks)
├── requirements.txt             # Alternativa via pip
├── home.py                      # Dashboard Streamlit
├── dados/
│   ├── Mall_Customers.csv
│   ├── Mall_Customers_no_CustomerID.csv
│   └── Mall_Customers_no_CustomerID_scaled.csv
├── notebooks/
│   ├── 01-eg-eda.ipynb                   # Análise exploratória
│   ├── 02-eg-pipeline-clustering.ipynb   # Pré-processamento + K-Means (sem PCA)
│   ├── 03-eg-pipeline-pca.ipynb          # Mesmo pipeline + PCA, para comparação
│   └── funcoes_auxiliares.py             # Funções de apoio (Elbow/Silhouette, viz 3D)
├── modelos/                      # Pipelines treinados (.pkl), gerados localmente
└── reports/                      # Relatório de profiling (ydata-profiling), gerado localmente
```

> `modelos/` e `reports/` são gerados ao rodar os notebooks e não ficam versionados (ver `.gitignore`) — eles podem ser grandes ou específicos do ambiente local.

## 🧠 Metodologia

1. **Pré-processamento** — `ColumnTransformer` com `StandardScaler` nas variáveis numéricas (Idade, Renda, Gasto) e `OneHotEncoder` no Gênero.
2. **Escolha de k** — Elbow Method e Silhouette Score testados para k de 2 a 10.
3. **Clusterização** — `KMeans(n_clusters=5, random_state=42)`.
4. **PCA** — o mesmo pipeline, com `PCA(n_components=3)` aplicado antes do K-Means, para comparar resultado e geometria dos clusters.

## 📈 Principais resultados

**5 personas encontradas** (clusterização sem PCA):

| Cluster | Clientes | Idade média | Renda média | Gasto médio | Perfil |
|---|---|---|---|---|---|
| 0 | 39 | 33 anos | 86.5k$ | 82 | Jovens, renda alta, gasto alto — *clientes-alvo* |
| 1 | 58 | 56 anos | 48.5k$ | 42 | Mais velhos, renda e gasto moderados — *conservadores* |
| 2 | 22 | 25 anos | 25.7k$ | 79 | Jovens, renda baixa, gasto alto — *impulsivos* |
| 3 | 34 | 41 anos | 88.5k$ | 17 | Renda alta, gasto baixo — *cautelosos* |
| 4 | 47 | 28 anos | 50k$ | 45 | Jovens, renda e gasto moderados — *padrão* |

**Duas descobertas que vão além do resultado "pronto":**

- **PCA não muda a segmentação** — o Adjusted Rand Index entre clusterizar com e sem PCA é **1.0**: são exatamente os mesmos grupos, só com rótulos numéricos diferentes. A Silhouette sobe de ~0.32 (sem PCA) para ~0.41 (com PCA), mas isso reflete a compressão de dimensões pouco informativas (como o one-hot de gênero), não uma segmentação melhor de fato.
- **k=5 não é o ponto ótimo formal** — Elbow e Silhouette, no intervalo testado, apontam um ajuste levemente melhor em k=4. k=5 foi mantido por gerar personas mais granulares e de tamanho equilibrado — uma escolha de interpretabilidade, não puramente estatística.

## 🖥️ Dashboard interativo

O `home.py` reúne, em 5 abas, a visão geral da base, a análise exploratória, o pipeline de clusterização (com Elbow/Silhouette e visualização 3D interativa em Plotly), a comparação com PCA e as conclusões — tudo recalculado a partir dos dados em `dados/`, sem depender de notebooks já executados.

## ⚙️ Como executar

```bash
git clone https://github.com/enrikgomes/segmentacao-clientes-supermercado.git
cd segmentacao-clientes-supermercado

conda env create -f ambiente.yml
conda activate segmentacao-clientes

streamlit run home.py
```

## 🛠️ Tecnologias

`Python` · `pandas` · `scikit-learn` · `Plotly` · `Streamlit` · `Jupyter` · `ydata-profiling`

## ⚠️ Limitações

- Poucas variáveis e correlações fracas entre elas (todas abaixo de 0.33 em módulo), o que limita a estrutura de cluster disponível — refletido em Silhouette Scores moderados (~0.3).
- A `Spending Score` já é, em si, derivada de regras internas do mercado (não documentadas), o que limita a interpretação causal dos grupos.
- Base pequena (200 clientes) — segmentos não foram validados com técnicas de estabilidade (ex: bootstrap).

## 👤 Autor

**Enrik Gomes** — [github.com/enrikgomes](https://github.com/enrikgomes)

## 📄 Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE) para mais detalhes.
