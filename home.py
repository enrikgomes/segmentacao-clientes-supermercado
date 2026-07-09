"""
Segmentação de Clientes de um Supermercado
--------------------------------------------
Dashboard de overview do projeto de clusterização (K-Means + PCA)
aplicado à base Mall Customers.

Autor: Enrik Gomes
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Configuração da página
# ----------------------------------------------------------------------------

st.set_page_config(
    page_title="Segmentação de Clientes • Supermercado",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "dados", "Mall_Customers.csv")

COL_AGE = "Age"
COL_INCOME = "Annual Income (k$)"
COL_SPEND = "Spending Score (1-100)"
COL_GENDER = "Gender"

RANDOM_STATE = 42
K_FINAL = 5

# ----------------------------------------------------------------------------
# Paleta / Design tokens
# ----------------------------------------------------------------------------

TEAL = "#008080"
TEAL_LIGHT = "#2DD4BF"
CORAL = "#FF6F59"
CORAL_LIGHT = "#FF8F7E"
AMBER = "#FFB454"
INDIGO = "#7C83FD"

BG = "#0B1014"
BG_PANEL = "#11171C"
BG_CARD = "#1A2329"
BORDER = "#26323A"
TEXT = "#EDF1F4"
TEXT_MUTED = "#90A0AA"

CLUSTER_PALETTE = [TEAL, TEAL_LIGHT, AMBER, CORAL, INDIGO]
GENDER_PALETTE = {"Female": CORAL_LIGHT, "Male": TEAL_LIGHT}

PLOTLY_LAYOUT = dict(
    paper_bgcolor=BG_PANEL,
    plot_bgcolor=BG_PANEL,
    font=dict(color=TEXT, family="Inter, sans-serif"),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)


def style_fig(fig, height=380):
    fig.update_layout(**PLOTLY_LAYOUT, height=height)
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER)
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER)
    return fig


# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------

st.markdown(
    f"""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
        }}
        .stApp {{
            background-color: {BG};
            color: {TEXT};
        }}
        h1, h2, h3, h4 {{
            font-family: 'Sora', sans-serif !important;
            color: {TEXT} !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BG_PANEL};
        }}

        /* Hero */
        .hero {{
            padding: 2.2rem 2.4rem;
            border-radius: 18px;
            background: linear-gradient(135deg, #0F2E2E 0%, {BG_PANEL} 60%);
            border: 1px solid {BORDER};
            margin-bottom: 1.6rem;
        }}
        .hero-eyebrow {{
            color: {TEAL_LIGHT};
            font-weight: 600;
            letter-spacing: .08em;
            text-transform: uppercase;
            font-size: 0.78rem;
            margin-bottom: .5rem;
        }}
        .hero-title {{
            font-family: 'Sora', sans-serif;
            font-size: 2.0rem;
            font-weight: 700;
            color: {TEXT};
            margin: 0 0 .6rem 0;
        }}
        .hero-desc {{
            color: {TEXT_MUTED};
            font-size: 1.0rem;
            max-width: 760px;
            line-height: 1.55;
        }}

        /* KPI cards */
        .kpi-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 14px;
            padding: 1rem 1.2rem;
            height: 100%;
        }}
        .kpi-label {{
            color: {TEXT_MUTED};
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: .05em;
            margin-bottom: .3rem;
        }}
        .kpi-value {{
            font-family: 'Sora', sans-serif;
            font-size: 1.6rem;
            font-weight: 700;
            color: {TEAL_LIGHT};
        }}
        .kpi-sub {{
            color: {TEXT_MUTED};
            font-size: 0.8rem;
            margin-top: .2rem;
        }}

        /* Persona cards */
        .persona-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-left: 5px solid var(--accent, {TEAL});
            border-radius: 12px;
            padding: 1.1rem 1.3rem;
            margin-bottom: .9rem;
        }}
        .persona-title {{
            font-family: 'Sora', sans-serif;
            font-weight: 600;
            font-size: 1.05rem;
            color: {TEXT};
            margin-bottom: .35rem;
        }}
        .persona-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: .15rem .55rem;
            border-radius: 999px;
            margin-right: .4rem;
            margin-bottom: .3rem;
            background-color: rgba(255,255,255,0.06);
            color: {TEXT_MUTED};
        }}
        .persona-desc {{
            color: {TEXT_MUTED};
            font-size: 0.88rem;
            line-height: 1.45;
        }}

        /* Callout boxes */
        .callout {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-left: 4px solid {CORAL};
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            font-size: 0.92rem;
            color: {TEXT_MUTED};
            line-height: 1.5;
            margin: 0.8rem 0 1.2rem 0;
        }}
        .callout b {{ color: {TEXT}; }}

        .section-note {{
            color: {TEXT_MUTED};
            font-size: 0.92rem;
            line-height: 1.55;
            margin-bottom: .8rem;
        }}

        [data-testid="stMetric"] {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: .8rem 1rem;
        }}

        footer {{visibility: hidden;}}
        #MainMenu {{visibility: hidden;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Carregamento e preparação dos dados
# ----------------------------------------------------------------------------

@st.cache_data
def carregar_dados():
    df = pd.read_csv(DATA_PATH)
    df_analise = df.drop(columns=["CustomerID"])
    return df, df_analise


def construir_preprocessamento():
    return ColumnTransformer(
        [
            ("standard", StandardScaler(), [COL_AGE, COL_INCOME, COL_SPEND]),
            ("onehot", OneHotEncoder(), [COL_GENDER]),
        ]
    )


@st.cache_data
def calcular_elbow_silhouette(df_analise, k_min=2, k_max=10):
    """Roda KMeans para um intervalo de k e retorna inércia e silhouette,
    no espaço pré-processado (sem PCA)."""
    preprocessing = construir_preprocessamento()
    X = preprocessing.fit_transform(df_analise)

    resultados = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        sil = silhouette_score(X, km.labels_)
        resultados.append({"k": k, "inercia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(resultados)


@st.cache_data
def ajustar_clusterizacao(df_analise, k=K_FINAL, usar_pca=False):
    """Ajusta o pipeline de clusterização (com ou sem PCA) e retorna
    o dataframe com os rótulos de cluster e os centróides no espaço
    original (Age, Income, Spending) para interpretação."""
    preprocessing = construir_preprocessamento()

    if usar_pca:
        pipeline = Pipeline(
            [
                ("preprocessing", preprocessing),
                ("pca", PCA(n_components=3, random_state=RANDOM_STATE)),
                ("clustering", KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)),
            ]
        )
    else:
        pipeline = Pipeline(
            [
                ("preprocessing", preprocessing),
                ("clustering", KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)),
            ]
        )

    pipeline.fit(df_analise)
    labels = pipeline["clustering"].labels_

    df_clusterizado = df_analise.copy()
    df_clusterizado["cluster"] = labels

    # Centróides no espaço original (Age, Income, Spending) para facilitar
    # a leitura das personas, independentemente de ter usado PCA ou não.
    centroides_originais = (
        df_clusterizado.groupby("cluster")[[COL_AGE, COL_INCOME, COL_SPEND]]
        .mean()
        .reset_index()
    )

    return df_clusterizado, centroides_originais, labels


def gerar_persona(linha, medias_gerais):
    """Classifica Age/Income/Spending de um centróide como Baixa/Moderada/Alta
    relativamente à média geral da base, para montar a descrição da persona."""

    def classificar(valor, media, desvio, label_baixo, label_alto):
        diff = (valor - media) / desvio
        if diff > 0.35:
            return label_alto
        if diff < -0.35:
            return label_baixo
        return "Moderada"

    idade = classificar(
        linha[COL_AGE], medias_gerais[COL_AGE]["mean"], medias_gerais[COL_AGE]["std"],
        "Jovem", "Madura",
    )
    renda = classificar(
        linha[COL_INCOME], medias_gerais[COL_INCOME]["mean"], medias_gerais[COL_INCOME]["std"],
        "Baixa", "Alta",
    )
    gasto = classificar(
        linha[COL_SPEND], medias_gerais[COL_SPEND]["mean"], medias_gerais[COL_SPEND]["std"],
        "Baixa", "Alta",
    )
    return idade, renda, gasto


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------

df, df_analise = carregar_dados()
n_clientes = len(df_analise)
pct_feminino = (df_analise[COL_GENDER] == "Female").mean() * 100

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-eyebrow">Aprendizado não supervisionado · K-Means · PCA</div>
        <div class="hero-title">Segmentação de Clientes de um Supermercado</div>
        <div class="hero-desc">
            Um supermercado registra, via cartão de fidelidade, dados básicos dos seus
            clientes — idade, gênero, renda anual e uma pontuação de gastos atribuída
            com base no comportamento de compra. O objetivo aqui é usar clusterização
            para segmentar esses clientes e apoiar estratégias de marketing direcionadas
            por grupo, sem depender de rótulos pré-definidos.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi_cols = st.columns(5)
kpis = [
    ("Clientes na base", f"{n_clientes}", "Mall Customers Dataset"),
    ("Idade média", f"{df_analise[COL_AGE].mean():.0f} anos", f"{df_analise[COL_AGE].min()}–{df_analise[COL_AGE].max()} anos"),
    ("Renda anual média", f"{df_analise[COL_INCOME].mean():.0f}k$", f"{df_analise[COL_INCOME].min()}k–{df_analise[COL_INCOME].max()}k"),
    ("Pontuação de gastos média", f"{df_analise[COL_SPEND].mean():.0f}/100", "Atribuída pelo mercado"),
    ("Distribuição de gênero", f"{pct_feminino:.0f}% F / {100 - pct_feminino:.0f}% M", "200 clientes"),
]
for col, (label, value, sub) in zip(kpi_cols, kpis):
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

tab_overview, tab_eda, tab_cluster, tab_pca, tab_conclusao = st.tabs(
    [
        "📋 Visão Geral",
        "🔍 Análise Exploratória",
        "🧩 Pipeline & Clusterização",
        "🧮 PCA: vale a pena?",
        "📝 Conclusões",
    ]
)

# ----------------------------------------------------------------------------
# Tab 1 — Visão Geral
# ----------------------------------------------------------------------------

with tab_overview:
    col_a, col_b = st.columns([1.3, 1])

    with col_a:
        st.subheader("Sobre a base de dados")
        st.markdown(
            """
            <div class="section-note">
            A base <b>Mall Customers</b> é intencionalmente simples: 200 clientes,
            4 variáveis após remover o identificador (<code>CustomerID</code>), sem
            valores nulos. Não há histórico de compras nem categorias de produto —
            apenas atributos demográficos e uma única pontuação de gastos. Essa
            simplicidade é proposital, já que o foco do projeto é o pipeline de
            clusterização em si (pré-processamento → PCA → K-Means), não a
            complexidade dos dados.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Amostra dos dados**")
        st.dataframe(df.head(8), use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("Estrutura")
        info_df = pd.DataFrame(
            {
                "Coluna": df.columns,
                "Tipo": [str(t) for t in df.dtypes],
                "Nulos": df.isnull().sum().values,
            }
        )
        st.dataframe(info_df, use_container_width=True, hide_index=True)

        st.markdown(
            f"""
            <div class="callout">
            <b>Pipeline aplicado:</b> Padronização (<code>StandardScaler</code>) das
            variáveis numéricas + codificação (<code>OneHotEncoder</code>) do gênero,
            seguidos de <b>K-Means (k={K_FINAL})</b> — com e sem redução de
            dimensionalidade via <b>PCA</b> para comparação.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Estatísticas descritivas")
    st.dataframe(
        df_analise.describe().T.style.format("{:.2f}"),
        use_container_width=True,
    )

# ----------------------------------------------------------------------------
# Tab 2 — Análise Exploratória
# ----------------------------------------------------------------------------

with tab_eda:
    st.subheader("Distribuição das variáveis numéricas")
    st.markdown(
        """
        <div class="section-note">
        Idade e renda têm distribuições relativamente espalhadas; a pontuação de
        gastos se concentra mais ao centro da escala, mas com presença em toda a
        faixa de 1 a 100. Use o seletor de gênero para comparar os grupos.
        </div>
        """,
        unsafe_allow_html=True,
    )

    filtro_genero = st.radio(
        "Comparar por gênero", ["Todos", "Female", "Male"], horizontal=True, key="hist_gender"
    )
    df_filtrado = df_analise if filtro_genero == "Todos" else df_analise[df_analise[COL_GENDER] == filtro_genero]

    hist_cols = st.columns(3)
    for col, (coluna, titulo) in zip(
        hist_cols, [(COL_AGE, "Idade"), (COL_INCOME, "Renda anual (k$)"), (COL_SPEND, "Pontuação de gastos")]
    ):
        fig = px.histogram(
            df_filtrado, x=coluna, nbins=20, color_discrete_sequence=[TEAL_LIGHT],
        )
        fig.update_traces(marker_line_width=0)
        fig.update_layout(title=titulo, bargap=0.05)
        col.plotly_chart(style_fig(fig, height=300), use_container_width=True)

    st.subheader("Distribuição por gênero")
    box_cols = st.columns(3)
    for col, (coluna, titulo) in zip(
        box_cols, [(COL_AGE, "Idade"), (COL_INCOME, "Renda anual (k$)"), (COL_SPEND, "Pontuação de gastos")]
    ):
        fig = px.box(
            df_analise, x=COL_GENDER, y=coluna, color=COL_GENDER,
            color_discrete_map=GENDER_PALETTE,
        )
        fig.update_layout(title=titulo, showlegend=False)
        col.plotly_chart(style_fig(fig, height=320), use_container_width=True)

    col_corr, col_scatter = st.columns([1, 1.4])

    with col_corr:
        st.subheader("Correlação entre variáveis")
        corr = df_analise[[COL_AGE, COL_INCOME, COL_SPEND]].corr()
        fig_corr = px.imshow(
            corr, text_auto=".2f", zmin=-1, zmax=1,
            color_continuous_scale=[[0, CORAL], [0.5, BG_CARD], [1, TEAL_LIGHT]],
        )
        fig_corr.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_fig(fig_corr, height=340), use_container_width=True)
        st.markdown(
            """
            <div class="callout">
            As correlações entre as três variáveis numéricas são <b>fracas</b>
            (todas abaixo de 0.33 em módulo). Isso é relevante: significa que não
            existe uma relação linear forte entre idade, renda e gasto — o que já
            sinaliza que a estrutura de cluster encontrada tende a ser mais sutil
            do que em bases com features fortemente correlacionadas.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_scatter:
        st.subheader("Renda vs. Pontuação de gastos")
        fig_scatter = px.scatter(
            df_analise, x=COL_INCOME, y=COL_SPEND, color=COL_GENDER,
            size=COL_AGE, color_discrete_map=GENDER_PALETTE,
            hover_data=[COL_AGE],
        )
        st.plotly_chart(style_fig(fig_scatter, height=340), use_container_width=True)
        st.markdown(
            """
            <div class="section-note">
            Mesmo sem uma correlação linear global, é possível notar visualmente
            alguns agrupamentos — clientes de renda baixa e alto gasto, renda alta
            e baixo gasto, etc. É exatamente esse padrão que o K-Means tenta
            capturar de forma mais formal na próxima aba.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# Tab 3 — Pipeline & Clusterização
# ----------------------------------------------------------------------------

with tab_cluster:
    st.subheader("O pipeline de pré-processamento")
    st.markdown(
        f"""
        <div class="section-note">
        Antes de clusterizar, as variáveis precisam estar na mesma escala — caso
        contrário, a <code>Renda Anual</code> (que varia de 15 a 137) dominaria o
        cálculo de distância do K-Means frente à <code>Pontuação de Gastos</code>
        (1 a 100) e à <code>Idade</code> (18 a 70). O pipeline usa um
        <code>ColumnTransformer</code> para aplicar, em paralelo:
        <br><br>
        • <b>StandardScaler</b> nas variáveis numéricas (Idade, Renda, Gastos) —
        centraliza em 0 e normaliza pelo desvio padrão.<br>
        • <b>OneHotEncoder</b> na variável categórica (Gênero) — transforma em
        duas colunas binárias.
        <br><br>
        O resultado é um espaço de 5 dimensões, pronto para o K-Means.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Escolha de k: Elbow & Silhouette")
    elbow_df = calcular_elbow_silhouette(df_analise)

    col_elbow, col_sil = st.columns(2)
    with col_elbow:
        fig_elbow = go.Figure()
        fig_elbow.add_trace(
            go.Scatter(x=elbow_df["k"], y=elbow_df["inercia"], mode="lines+markers", line=dict(color=TEAL_LIGHT, width=3))
        )
        fig_elbow.add_vline(x=K_FINAL, line_dash="dash", line_color=CORAL)
        fig_elbow.update_layout(title="Método Elbow (Inércia)", xaxis_title="k", yaxis_title="Inércia")
        st.plotly_chart(style_fig(fig_elbow, height=320), use_container_width=True)

    with col_sil:
        fig_sil = go.Figure()
        fig_sil.add_trace(
            go.Scatter(x=elbow_df["k"], y=elbow_df["silhouette"], mode="lines+markers", line=dict(color=CORAL_LIGHT, width=3))
        )
        fig_sil.add_vline(x=K_FINAL, line_dash="dash", line_color=CORAL)
        fig_sil.update_layout(title="Método Silhouette", xaxis_title="k", yaxis_title="Silhouette Score")
        st.plotly_chart(style_fig(fig_sil, height=320), use_container_width=True)

    k4_sil = elbow_df.loc[elbow_df["k"] == 4, "silhouette"].values[0]
    k5_sil = elbow_df.loc[elbow_df["k"] == K_FINAL, "silhouette"].values[0]
    st.markdown(
        f"""
        <div class="callout">
        <b>Leitura honesta dos gráficos:</b> a linha tracejada marca k=5, o valor
        usado no projeto original. O "cotovelo" da inércia é, na verdade, um
        pouco mais nítido em k=4, e a silhouette em k=5 ({k5_sil:.3f}) é
        levemente <b>menor</b> do que em k=4 ({k4_sil:.3f}) — e bem abaixo dos
        valores observados em k≥9. Scores de silhouette girando em torno de
        0.28–0.36 indicam clusters com alguma sobreposição, não grupos
        fortemente isolados. Isso ajuda a explicar por que os resultados deste
        projeto não foram tão expressivos: a base tem poucas variáveis e
        correlações fracas entre elas, então não há uma estrutura de cluster
        muito "natural" para o algoritmo encontrar. k=5 segue sendo uma escolha
        razoável — produz personas interpretáveis e de tamanho equilibrado —
        mas não é o ponto formalmente ótimo entre k=2 e k=10.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader(f"Resultado da clusterização (k={K_FINAL}, sem PCA)")

    df_clusterizado, centroides, labels = ajustar_clusterizacao(df_analise, k=K_FINAL, usar_pca=False)
    medias_gerais = df_analise[[COL_AGE, COL_INCOME, COL_SPEND]].agg(["mean", "std"])

    tamanhos = df_clusterizado["cluster"].value_counts().sort_index()

    col_sizes, col_gender = st.columns(2)
    with col_sizes:
        fig_sizes = px.bar(
            x=tamanhos.index.astype(str), y=tamanhos.values,
            color=tamanhos.index.astype(str), color_discrete_sequence=CLUSTER_PALETTE,
            labels={"x": "Cluster", "y": "Nº de clientes"},
        )
        fig_sizes.update_layout(title="Tamanho de cada cluster", showlegend=False)
        st.plotly_chart(style_fig(fig_sizes, height=320), use_container_width=True)

    with col_gender:
        gender_ct = df_clusterizado.groupby(["cluster", COL_GENDER]).size().reset_index(name="qtd")
        fig_gender = px.bar(
            gender_ct, x="cluster", y="qtd", color=COL_GENDER, barmode="group",
            color_discrete_map=GENDER_PALETTE,
        )
        fig_gender.update_layout(title="Distribuição de gênero por cluster", xaxis=dict(dtick=1))
        st.plotly_chart(style_fig(fig_gender, height=320), use_container_width=True)

    st.markdown("**Personas geradas**")
    persona_cols = st.columns(len(centroides))
    for i, row in centroides.iterrows():
        idade, renda, gasto = gerar_persona(row, medias_gerais)
        cor = CLUSTER_PALETTE[int(row["cluster"]) % len(CLUSTER_PALETTE)]
        n = tamanhos.get(int(row["cluster"]), 0)
        persona_cols[i].markdown(
            f"""
            <div class="persona-card" style="--accent: {cor};">
                <div class="persona-title">Cluster {int(row['cluster'])} · {n} clientes</div>
                <span class="persona-tag">Idade: {idade}</span>
                <span class="persona-tag">Renda: {renda}</span>
                <span class="persona-tag">Gasto: {gasto}</span>
                <div class="persona-desc">
                    Idade média {row[COL_AGE]:.0f} anos · Renda média {row[COL_INCOME]:.0f}k$ ·
                    Gasto médio {row[COL_SPEND]:.0f}/100
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("**Visualização 3D dos clusters**")
    fig_3d = px.scatter_3d(
        df_clusterizado, x=COL_AGE, y=COL_INCOME, z=COL_SPEND,
        color=df_clusterizado["cluster"].astype(str),
        color_discrete_sequence=CLUSTER_PALETTE,
        opacity=0.75,
    )
    fig_3d.add_trace(
        go.Scatter3d(
            x=centroides[COL_AGE], y=centroides[COL_INCOME], z=centroides[COL_SPEND],
            mode="markers", marker=dict(size=10, color="white", symbol="diamond", line=dict(color="black", width=1)),
            name="Centróides",
        )
    )
    fig_3d.update_layout(legend_title_text="Cluster")
    st.plotly_chart(style_fig(fig_3d, height=560), use_container_width=True)

    st.markdown("**Distribuição das variáveis por cluster**")
    box_cluster_cols = st.columns(3)
    for col, (coluna, titulo) in zip(
        box_cluster_cols, [(COL_AGE, "Idade"), (COL_INCOME, "Renda anual (k$)"), (COL_SPEND, "Pontuação de gastos")]
    ):
        fig = px.box(
            df_clusterizado, x="cluster", y=coluna,
            color=df_clusterizado["cluster"].astype(str), color_discrete_sequence=CLUSTER_PALETTE,
        )
        fig.update_layout(title=titulo, showlegend=False, xaxis=dict(dtick=1))
        col.plotly_chart(style_fig(fig, height=300), use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 4 — PCA: vale a pena?
# ----------------------------------------------------------------------------

with tab_pca:
    st.subheader("O que o PCA faz aqui")
    st.markdown(
        """
        <div class="section-note">
        O <b>PCA (Principal Component Analysis)</b> projeta as 5 dimensões do
        espaço pré-processado (3 numéricas + 2 do one-hot de gênero) em um número
        menor de componentes — aqui, 3 — combinando linearmente as variáveis
        originais de forma a preservar o máximo de variância possível. Na
        prática, isso é útil quando há muitas features correlacionadas (reduz
        ruído e custo computacional) ou quando se quer visualizar dados de alta
        dimensão em 2D/3D. A pergunta deste projeto: nesta base pequena e de
        baixa correlação, o PCA realmente muda a segmentação encontrada?
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_pca_clusterizado, centroides_pca, labels_pca = ajustar_clusterizacao(df_analise, k=K_FINAL, usar_pca=True)

    ari = adjusted_rand_score(labels, labels_pca)

    preprocessing_tmp = construir_preprocessamento()
    X_sem_pca = preprocessing_tmp.fit_transform(df_analise)
    sil_sem_pca = silhouette_score(X_sem_pca, labels)
    X_com_pca = PCA(n_components=3, random_state=RANDOM_STATE).fit_transform(X_sem_pca)
    sil_com_pca = silhouette_score(X_com_pca, labels_pca)

    m1, m2, m3 = st.columns(3)
    m1.metric("Adjusted Rand Index (sem PCA vs. com PCA)", f"{ari:.2f}")
    m2.metric("Silhouette — sem PCA", f"{sil_sem_pca:.3f}")
    m3.metric("Silhouette — com PCA", f"{sil_com_pca:.3f}")

    st.markdown(
        f"""
        <div class="callout">
        <b>Resultado:</b> o ARI de {ari:.2f} mostra que a clusterização com e sem
        PCA chega <b>exatamente à mesma partição dos clientes</b> — os clusters
        só recebem números/rótulos diferentes internamente, mas agrupam as
        mesmas pessoas. Isso faz sentido: com apenas 5 dimensões (3 numéricas +
        2 do one-hot) e baixa correlação entre elas, reduzir para 3 componentes
        praticamente não descarta informação relevante.
        <br><br>
        A silhouette, por outro lado, <b>sobe</b> de {sil_sem_pca:.3f} para
        {sil_com_pca:.3f} no espaço do PCA. Isso não significa que os clusters
        ficaram "melhores" de fato — a métrica é calculada sobre as distâncias
        no novo espaço, e o PCA tende a inflar a silhouette ao comprimir
        dimensões pouco informativas (como as colunas do one-hot de gênero).
        Ou seja: aqui o PCA funciona mais como uma ferramenta de
        <b>visualização e simplificação</b> do que como uma etapa que de fato
        melhora a segmentação.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Comparando visualmente: clusters no espaço original vs. componentes do PCA**")
    col_orig, col_pca = st.columns(2)

    with col_orig:
        fig_o = px.scatter_3d(
            df_clusterizado, x=COL_AGE, y=COL_INCOME, z=COL_SPEND,
            color=df_clusterizado["cluster"].astype(str), color_discrete_sequence=CLUSTER_PALETTE,
            opacity=0.75, title="Sem PCA (espaço original)",
        )
        fig_o.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_o, height=440), use_container_width=True)

    with col_pca:
        X_pca_df = pd.DataFrame(X_com_pca, columns=["pca0", "pca1", "pca2"])
        X_pca_df["cluster"] = labels_pca
        fig_p = px.scatter_3d(
            X_pca_df, x="pca0", y="pca1", z="pca2",
            color=X_pca_df["cluster"].astype(str), color_discrete_sequence=CLUSTER_PALETTE,
            opacity=0.75, title="Com PCA (3 componentes)",
        )
        fig_p.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_p, height=440), use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 5 — Conclusões
# ----------------------------------------------------------------------------

with tab_conclusao:
    st.subheader("Resumo das personas (k=5, sem PCA)")

    resumo = centroides.copy()
    resumo["clientes"] = resumo["cluster"].map(tamanhos)
    resumo = resumo.rename(
        columns={
            "cluster": "Cluster", COL_AGE: "Idade média", COL_INCOME: "Renda média (k$)",
            COL_SPEND: "Gasto médio", "clientes": "Nº de clientes",
        }
    )
    st.dataframe(
        resumo.style.format(
            {"Idade média": "{:.0f}", "Renda média (k$)": "{:.0f}", "Gasto médio": "{:.0f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    col_lim, col_prox = st.columns(2)

    with col_lim:
        st.subheader("Limitações")
        st.markdown(
            """
            <div class="section-note">
            • <b>Poucas variáveis, correlações fracas:</b> com apenas idade, renda
            e uma pontuação de gastos (e sem histórico real de compras ou
            categorias de produto), não há muita estrutura latente para o
            K-Means explorar — os scores de silhouette (~0.3) confirmam clusters
            com sobreposição considerável.<br><br>
            • <b>k=5 não é o ótimo formal:</b> os métodos Elbow e Silhouette
            apontam para k=4 como tecnicamente mais consistente nesse intervalo;
            k=5 foi mantido por gerar personas mais granulares e de tamanho
            equilibrado, mas essa é uma escolha de interpretabilidade, não uma
            escolha puramente estatística.<br><br>
            • <b>Pontuação de gastos é sintética:</b> o "Spending Score" já é, ele
            mesmo, derivado de regras do mercado (não documentadas), o que limita
            a interpretação causal dos clusters.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_prox:
        st.subheader("Próximos passos possíveis")
        st.markdown(
            """
            <div class="section-note">
            • Testar <b>features adicionais</b> (frequência de visitas, categorias
            de produto, ticket médio) para dar mais substância à segmentação.<br><br>
            • Comparar o K-Means com algoritmos como <b>Clusterização Hierárquica</b>
            ou <b>DBSCAN</b>, que lidam melhor com formatos de cluster não
            esféricos.<br><br>
            • Validar a estabilidade dos clusters com <b>bootstrap</b> ou
            re-amostragem, dado o tamanho pequeno da base (200 clientes).<br><br>
            • Conectar os clusters a uma ação de negócio concreta (ex: campanhas
            por segmento) para avaliar o ganho real de usar a segmentação.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "Dataset: Mall Customer Segmentation Data (Kaggle, Vijay Choudhary) · "
        "Projeto desenvolvido como parte da especialização em Data Science · "
        "github.com/enrikgomes"
    )
