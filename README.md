# Detecção de Dengue com Perceptron

Implementação manual de um **Perceptron binário** para classificação de casos de dengue a partir de parâmetros clínicos de exames de sangue. Projeto acadêmico desenvolvido 100% em Python puro — sem numpy, sem sklearn, sem frameworks de ML.

---

## Sumário

- [Sobre o Projeto](#sobre-o-projeto)
- [Dataset](#dataset)
- [Fundamentos Teóricos](#fundamentos-teóricos)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Como Executar](#como-executar)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Limitações](#limitações)

---

## Sobre o Projeto

O objetivo deste projeto é demonstrar o funcionamento de um **Perceptron de Rosenblatt** — o modelo de rede neural mais simples existente — aplicado a um problema real de diagnóstico médico.

Todo o pipeline foi implementado manualmente:

- Carregamento e limpeza dos dados com `pandas`
- Normalização Min-Max em Python puro (sem numpy)
- Implementação do Perceptron (soma ponderada, função degrau, regra de atualização de pesos)
- Avaliação de acurácia
- Visualizações com `matplotlib`

---

## Dataset

**Dengue Detection Dataset (Clinical Data)** — disponível no Kaggle.

Dataset sintético com parâmetros clínicos de exames de sangue para detecção de dengue.

| Coluna | Descrição |
|---|---|
| `age` | Idade do paciente |
| `gender` | Sexo (Male / Female / Child) |
| `hemoglobin_g_dl` | Nível de hemoglobina (g/dL) |
| `wbc_count` | Contagem de glóbulos brancos |
| `differential_count` | Contagem diferencial de glóbulos brancos |
| `rbc_count` | Contagem de glóbulos vermelhos |
| `platelet_count` | Contagem de plaquetas |
| `platelet_distribution_width` | Variação do tamanho das plaquetas (PDW) |
| `dengue_label` | **Alvo:** 0 = sem dengue, 1 = com dengue |

**Dimensões:** 949 linhas × 9 colunas (após remoção de nulos)

### Por que `wbc_count` e `platelet_count`?

Na dengue, o vírus ataca diretamente as células do sistema imunológico e a produção de plaquetas:

- **Plaquetas (`platelet_count`):** caem drasticamente — média de ~193.000 sem dengue vs ~71.000 com dengue (correlação: **-0.75**)
- **Glóbulos brancos (`wbc_count`):** também caem (leucopenia) — média de ~6.750 sem dengue vs ~3.050 com dengue (correlação: **-0.65**)

Essas duas features têm as maiores correlações com o label, tornando-as as melhores entradas para o Perceptron.

---

## Fundamentos Teóricos

### O que é um Perceptron?

O Perceptron é um classificador binário linear proposto por Frank Rosenblatt em 1958. Ele simula o comportamento de um neurônio biológico: recebe entradas, calcula uma soma ponderada e emite uma saída binária.

### Funcionamento matemático

**1. Soma ponderada (net):**

$$net = w_1 \cdot x_1 + w_2 \cdot x_2 + w_b \cdot 1$$

**2. Função de ativação degrau (Heaviside):**

$$\hat{y} = \begin{cases} 1 & \text{se } net \geq 0 \\ 0 & \text{caso contrário} \end{cases}$$

**3. Regra de atualização dos pesos (Regra de Rosenblatt):**

$$w_i \leftarrow w_i + \eta \cdot (y - \hat{y}) \cdot x_i$$

Onde:
- $x_i$ são as entradas normalizadas
- $w_i$ são os pesos (inicializados em 0)
- $\eta$ (eta) é a taxa de aprendizado
- $y$ é o valor real e $\hat{y}$ é a predição
- O bias é tratado como uma entrada fixa igual a 1

### Por que normalizar?

`platelet_count` varia de ~10.000 a ~500.000, enquanto `wbc_count` varia de ~2.000 a ~11.000. Sem normalização, a platelet dominaria completamente o cálculo da soma ponderada, impedindo a convergência dos pesos.

Usamos **normalização Min-Max**, que transforma todos os valores para o intervalo [0, 1]:

$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

---

## Estrutura do Projeto

```
DengueDetection-Perceptron/
├── data/
│   └── Dengue_diseases_dataset_modified__1_.csv   # Dataset original
└── notebooks/
    ├── perceptron_dengue.ipynb                    # Notebook principal
    ├── graficos_exploratorios.png                 # Análise exploratória
    ├── curva_aprendizado.png                      # Erro por época
    └── fronteira_decisao.png                      # Fronteira de decisão
```

---

## Como Executar

### Pré-requisitos

- Python 3.8+
- Jupyter Notebook ou JupyterLab
- Bibliotecas: `pandas` e `matplotlib`

### Instalação

```bash
# Clone o repositório
git clone https://github.com/cksalmeida/DengueDetection-Perceptron.git
cd DengueDetection-Perceptron

# Crie e ative um ambiente virtual
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

# Instale as dependências
pip install -r requirements.txt
```

### Execução

```bash
# Inicie o Jupyter
jupyter notebook notebooks/perceptron_dengue.ipynb
```

Execute as células em ordem. O notebook é autocontido e guiado — cada seção inclui explicações teóricas antes do código.

---

## Metodologia

O notebook está organizado em 8 seções:

| # | Seção | Descrição |
|---|---|---|
| 1 | Importações e Carregamento | Leitura do CSV e limpeza de nulos |
| 2 | Sobre o Dataset | Descrição das colunas e justificativa das features |
| 3 | Visualização Exploratória | Distribuição de classes, histogramas e scatter plot |
| 4 | Preparação dos Dados | Normalização Min-Max e divisão treino/teste (80/20) |
| 5 | Implementação do Perceptron | Código das funções `degrau`, `soma_ponderada`, `prever`, `treinar_perceptron`, `avaliar` |
| 6 | Treinamento | Execução do treino com taxa de aprendizado 0.01, máximo de 100 épocas |
| 7 | Resultados e Exemplos | Acurácia no teste, exemplos individuais e fronteira de decisão |
| 8 | Conclusão | Análise dos resultados e limitações do modelo |

### Hiperparâmetros utilizados

| Parâmetro | Valor | Justificativa |
|---|---|---|
| Taxa de aprendizado ($\eta$) | 0.01 | Pequena o suficiente para não ultrapassar o ponto ótimo, grande o suficiente para convergir |
| Máximo de épocas | 100 | O modelo converge antes disso na prática |
| Divisão treino/teste | 80% / 20% | Padrão para datasets de tamanho médio |
| Inicialização dos pesos | 0.0 | Padrão para Perceptron simples |

---

## Resultados

### Visualizações geradas

**Análise Exploratória**

![Gráficos Exploratórios](notebooks/graficos_exploratorios.png)

**Curva de Aprendizado**

![Curva de Aprendizado](notebooks/curva_aprendizado.png)

**Fronteira de Decisão**

![Fronteira de Decisão](notebooks/fronteira_decisao.png)

### Pesos aprendidos

Após o treinamento, os pesos negativos para ambas as features confirmam a relação clínica: valores altos de WBC e plaquetas indicam ausência de dengue.

---

## Limitações

O Perceptron é um classificador **linearmente separável** — só consegue traçar uma reta como fronteira de decisão. Isso significa que:

- Padrões com fronteiras não-lineares não podem ser aprendidos
- Para problemas mais complexos, seriam necessárias redes com múltiplas camadas (MLP / Deep Learning)

Para este dataset, as features escolhidas apresentam boa separabilidade linear, o que torna o Perceptron adequado.

---

## Tecnologias

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat&logo=jupyter&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat&logo=python&logoColor=white)
