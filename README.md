# Documentação - Sistema de Previsão de Rotatividade de Funcionários

## Sumário
1. [Visão Geral](#visão-geral)
2. [Notebook 1: Treinamento do Modelo](#notebook-1-treinamento-do-modelo)
3. [Notebook 2: Previsões com Novos Dados](#notebook-2-previsões-com-novos-dados)
4. [Requisitos](#requisitos)
5. [Estrutura de Dados](#estrutura-de-dados)
6. [Fluxo de Trabalho](#fluxo-de-trabalho)
7. [Considerações Importantes](#considerações-importantes)

---

## Visão Geral

Este projeto implementa um sistema de Machine Learning para **prever a rotatividade de funcionários** (attrition) em empresas. O sistema é composto por dois notebooks principais:

- **RotatividadeFuncionarios.ipynb**: Responsável pela análise exploratória, engenharia de features, treinamento e validação do modelo
- **NovosDados.ipynb**: Responsável por aplicar o modelo treinado em novos dados (simulação de ambiente de produção)

### Objetivo de Negócio
Prever se um funcionário poderá pedir demissão da empresa onde trabalha, permitindo que a organização tome ações preventivas.

### Fonte de Dados
Dataset: [Employee Attrition Dataset - Kaggle](https://www.kaggle.com/datasets/stealthtechnologies/employee-attrition-dataset)

---

## Notebook 1: Treinamento do Modelo
**Arquivo:** `RotatividadeFuncionarios.ipynb`

### 1.1 Estrutura do Notebook

#### Fase 1: Definição do Problema
- **Objetivo**: Prever se um funcionário sairá da empresa (variável binária: 0 = permaneceu, 1 = saiu)
- **Tipo de problema**: Classificação binária

#### Fase 2: Coleta de Dados e Importação de Pacotes

**Pacotes utilizados:**
```python
# Manipulação de dados
pandas
numpy

# Visualização
matplotlib
seaborn

# Machine Learning
scikit-learn
  - RandomForestClassifier
  - SVC (Support Vector Machine)
  - KNeighborsClassifier
  - GridSearchCV
  - train_test_split

# Pré-processamento
category_encoders (OrdinalEncoder)
sklearn.preprocessing (OneHotEncoder, MinMaxScaler)

# Balanceamento de classes
imblearn
  - SMOTE
  - RandomUnderSampler

# Persistência
joblib
```

**Arquivo de entrada:** `dados_historicos.csv`

#### Fase 3: Análise Exploratória de Dados (EDA)

O notebook realiza análises sobre as seguintes variáveis:

**Variáveis Demográficas:**
- Employee ID
- Age (Idade: 18-60 anos)
- Gender (Gênero)
- Marital Status (Estado Civil)
- Number of Dependents (Número de Dependentes)

**Variáveis Profissionais:**
- Years at Company (Anos na Empresa)
- Job Role (Função/Departamento)
- Job Level (Nível do Cargo)
- Company Tenure (Anos Totais de Trabalho)

**Variáveis Financeiras:**
- Monthly Income (Salário Mensal em dólares)

**Variáveis de Satisfação e Desempenho:**
- Work-Life Balance (Equilíbrio Vida-Trabalho)
- Job Satisfaction (Satisfação com o Trabalho)
- Performance Rating (Avaliação de Desempenho)
- Employee Recognition (Reconhecimento do Funcionário)

**Variáveis de Desenvolvimento:**
- Number of Promotions (Número de Promoções)
- Leadership Opportunities (Oportunidades de Liderança)
- Innovation Opportunities (Oportunidades de Inovação)

**Variáveis Organizacionais:**
- Company Size (Tamanho da Empresa)
- Company Reputation (Reputação da Empresa)
- Education Level (Nível de Escolaridade)

**Variáveis de Trabalho:**
- Overtime (Hora Extra)
- Distance from Home (Distância de Casa)
- Remote Work (Trabalho Remoto)

**Variável Alvo:**
- Attrition (Rotatividade: 0 = permaneceu, 1 = saiu)

#### Fase 4: Pré-processamento de Dados

##### 4.1 Tratamento de Variáveis

**Remoção de variável:**
- `Employee ID` - removido por ser apenas um identificador único

**Feature Engineering - Faixa Salarial:**
```python
valores = [-100, 5000, 10000, 20000]
rotulos = ['Até $5.000', 'De $5.001 até $10.000', 'Acima de $10.000']
df['Faixa_Salarial'] = pd.cut(df['Salario_Mensal'], bins=valores, labels=rotulos)
```
- Criação de categorias salariais
- Remoção da variável original `Salario_Mensal`

**Tratamento de inconsistências:**
```python
# Correção de Anos_Empresa para funcionários muito jovens
df.loc[(df['Idade'] - df['Anos_Empresa'] < 18), 'Anos_Empresa'] = 1
```
- Remove valores impossíveis onde a idade inicial de trabalho seria menor que 18 anos

**Remoção de variável redundante:**
- `Qtd_Anos_Trabalho` (Company Tenure) - removida por possível redundância

##### 4.2 Encoding de Variáveis Categóricas

**Ordinal Encoding:**
Variáveis com ordem natural (usando `OrdinalEncoder`):
- Faixa_Salarial
- Equilibrio_Vida
- Satisfacao
- Desempenho
- Escolaridade
- Cargo
- Tamanho_Empresa
- Reputacao_Empresa
- Reconhecimento

**One-Hot Encoding:**
Variáveis categóricas nominais (usando `OneHotEncoder`):
- Genero (Female, Male)
- Funcao (Education, Finance, Healthcare, Media, Technology)
- Hora_Extra (No, Yes)
- Estado_Civil (Divorced, Married, Single)
- Trabalho_Remoto (No, Yes)
- Oportunidade_Lideranca (No, Yes)
- Oportunidade_Inovacao (No, Yes)

##### 4.3 Divisão dos Dados

```python
X_treino, X_teste, Y_treino, Y_teste = train_test_split(
    PREDITORAS, 
    ALVO, 
    test_size=0.30, 
    stratify=ALVO
)
```
- 70% treino, 30% teste
- Estratificação mantém proporção da variável alvo

##### 4.4 Balanceamento de Classes

**SMOTE (Synthetic Minority Over-sampling Technique):**
```python
sm = SMOTE(random_state=42)
X_treino_balanceados, Y_treino_balanceados = sm.fit_resample(X_treino, Y_treino)
```
- Gera exemplos sintéticos da classe minoritária
- Equilibra a distribuição entre funcionários que saíram e permaneceram

**Random Under Sampling (alternativa testada):**
```python
rus = RandomUnderSampler(random_state=42)
X_treino_balanceados, Y_treino_balanceados = rus.fit_resample(X_treino, Y_treino)
```

##### 4.5 Normalização

```python
Normalizador = MinMaxScaler()
X_treino_normalizados = Normalizador.fit_transform(X_treino_balanceados)
X_teste_normalizados = Normalizador.transform(X_teste)
```
- MinMaxScaler: escala valores para intervalo [0, 1]
- `fit_transform` no treino, apenas `transform` no teste

#### Fase 5: Treinamento de Modelos

##### 5.1 Random Forest Classifier

**Configuração do GridSearchCV:**
```python
grid_parametros = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [10, 20, None],
    'max_features': ['sqrt', 'log2'],
    'min_samples_leaf': [2, 4, 6],
    'min_samples_split': [2, 5],
    'n_estimators': [100, 200, 300]
}
```

**Resultado:**
- Acurácia em Treinamento: 74.03%
- Hiperparâmetros Ideais:
  - criterion: 'entropy'
  - max_depth: 20
  - max_features: 'log2'
  - min_samples_leaf: 2
  - min_samples_split: 2
  - n_estimators: 300
- Tempo de Treinamento: ~11 minutos
- Total de combinações testadas: 216

##### 5.2 K-Nearest Neighbors (KNN)

**Configuração do GridSearchCV:**
```python
grid_parametros = {
    'metric': ['euclidean', 'manhattan'],
    'n_neighbors': [3, 5, 7, 11],
    'weights': ['uniform', 'distance']
}
```

**Resultado:**
- Acurácia em Treinamento: 70.10%
- Hiperparâmetros Ideais:
  - metric: 'manhattan'
  - n_neighbors: 11
  - weights: 'uniform'
- Tempo de Treinamento: ~3 minutos
- Total de combinações testadas: 16

##### 5.3 Support Vector Machine (SVM)

**Configuração do GridSearchCV:**
```python
grid_parametros = {
    'C': [0.1, 1.0, 5.0],
    'coef0': [0.5, 1]
}
```

**Resultado:**
- Acurácia em Treinamento: 72.36%
- Hiperparâmetros Ideais:
  - C: 5.0
  - coef0: 0.5
- Tempo de Treinamento: ~17 minutos
- Total de combinações testadas: 6

#### Fase 6: Modelo Final

**Modelo Selecionado:** Random Forest Classifier (melhor performance)

**Configuração Final:**
```python
clf = RandomForestClassifier(
    criterion="entropy",
    max_depth=20,
    max_features="log2",
    min_samples_leaf=2,
    min_samples_split=2,
    n_estimators=300
)
```

**Performance:**
- Acurácia em Treino: 97.18%
- Acurácia em Teste: 74.40%

**Salvamento do Modelo:**
```python
joblib.dump(clf, 'modelo_treinado_desligamento_funcionarios.pk')
```

---

## Notebook 2: Previsões com Novos Dados
**Arquivo:** `NovosDados.ipynb`

### 2.1 Objetivo
Simular um ambiente de produção aplicando o modelo treinado em novos dados de funcionários.

### 2.2 Estrutura do Notebook

#### Etapa 1: Carregamento de Pacotes

```python
import warnings
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from category_encoders.one_hot import OrdinalEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, accuracy_score
```

#### Etapa 2: Carregamento de Dados

```python
df = pd.read_csv('novos_dados.csv')
```
- **Arquivo de entrada:** `novos_dados.csv`
- **Quantidade de registros:** 14.900 funcionários

#### Etapa 3: Renomeação de Colunas

As colunas são renomeadas para português:
```python
df.columns = [
    'ID_Funcionario', 'Idade', 'Genero', 'Anos_Empresa', 'Funcao', 
    'Salario_Mensal', 'Equilibrio_Vida', 'Satisfacao', 'Desempenho',
    'Qtd_Promocoes', 'Hora_Extra', 'Distancia_Casa', 'Escolaridade',
    'Estado_Civil', 'Qtd_Dependentes', 'Cargo', 'Tamanho_Empresa',
    'Qtd_Anos_Trabalho', 'Trabalho_Remoto', 'Oportunidade_Lideranca',
    'Oportunidade_Inovacao', 'Reputacao_Empresa', 'Reconhecimento'
]
```

#### Etapa 4: Pré-processamento (Replicação)

**IMPORTANTE:** Todo tratamento aplicado nos dados de treinamento deve ser replicado nos novos dados.

##### 4.1 Tratamentos Aplicados:

```python
# Remoção de ID
novos_dados = novos_dados.drop(columns=['ID_Funcionario'])

# Criação de Faixa Salarial
valores = [-100, 5000, 10000, 20000]
rotulos = ['Até $5.000', 'De $5.001 até $10.000 ', 'Acima de $10.000']
novos_dados['Faixa_Salarial'] = pd.cut(novos_dados['Salario_Mensal'], bins=valores, labels=rotulos)
novos_dados = novos_dados.drop(columns=['Salario_Mensal'])

# Remoção de variável redundante
novos_dados = novos_dados.drop(columns=['Qtd_Anos_Trabalho'])

# Correção de inconsistências
novos_dados.loc[(novos_dados['Idade'] - novos_dados['Anos_Empresa'] < 18), 'Anos_Empresa'] = 1
```

##### 4.2 Encoding:

**Ordinal Encoding:**
```python
variaveis_categoricas_ordinais = [
    'Faixa_Salarial', 'Equilibrio_Vida', 'Satisfacao', 'Desempenho',
    'Escolaridade', 'Cargo', 'Tamanho_Empresa', 'Reputacao_Empresa',
    'Reconhecimento'
]

encoder = OrdinalEncoder()
for var in variaveis_categoricas_ordinais:
    novos_dados[var] = encoder.fit_transform(novos_dados[var])
```

**One-Hot Encoding:**
```python
variaveis_categoricas_nominais = [
    'Genero', 'Funcao', 'Hora_Extra', 'Estado_Civil', 
    'Trabalho_Remoto', 'Oportunidade_Lideranca', 'Oportunidade_Inovacao'
]

encoder = OneHotEncoder(sparse_output=False)
one_hot_encoded = encoder.fit_transform(novos_dados[variaveis_categoricas_nominais])
one_hot_df = pd.DataFrame(
    one_hot_encoded, 
    columns=encoder.get_feature_names_out(variaveis_categoricas_nominais)
)
novos_dados = pd.concat([novos_dados, one_hot_df], axis=1)
novos_dados = novos_dados.drop(variaveis_categoricas_nominais, axis=1)
```

##### 4.3 Estrutura Final dos Dados:

- **Total de features:** 32
- **Tipos de dados:**
  - 14 features numéricas (int64)
  - 18 features derivadas do One-Hot Encoding (float64)
- **Total de registros:** 14.900

#### Etapa 5: Geração de Previsões

```python
# Normalização
Normalizador = MinMaxScaler()
dados_normalizados = Normalizador.fit_transform(PREDITORAS)

# Carregamento do modelo
clf = joblib.load('modelo_treinado_desligamento_funcionarios.pk')

# Geração de previsões
previsoes = clf.predict(dados_normalizados)
probabilidades = clf.predict_proba(dados_normalizados)

# Adição das previsões ao DataFrame original
df['PREVISOES'] = previsoes
df['PROBABILIDADES'] = probabilidades[:, 1]

# Exportação dos resultados
df.to_excel('previsoes_desligamentos.xlsx')
print("Previsoes Geradas com Sucesso!")
```

**Outputs:**
- `PREVISOES`: Classificação binária (0 ou 1)
  - 0 = Funcionário tende a permanecer
  - 1 = Funcionário tende a sair
- `PROBABILIDADES`: Probabilidade de saída (0.0 a 1.0)
  - Valores próximos a 1.0 indicam alta probabilidade de saída

**Arquivo de saída:** `previsoes_desligamentos.xlsx`

---

## Requisitos

### Bibliotecas Python

```txt
pandas>=1.0.5
numpy>=1.14.0
matplotlib
seaborn
scikit-learn>=1.6.0
category_encoders>=2.9.0
imbalanced-learn
joblib
openpyxl (para exportação Excel)
```

### Instalação

```bash
pip install pandas numpy matplotlib seaborn scikit-learn category_encoders imbalanced-learn joblib openpyxl
```

### Versão Python
- Python 3.13.9 (testado)
- Compatível com Python 3.8+

---

## Estrutura de Dados

### Entrada - Dados Históricos (`dados_historicos.csv`)

| Coluna Original | Tipo | Descrição |
|-----------------|------|-----------|
| Employee ID | int | Identificador único |
| Age | int | Idade (18-60) |
| Gender | str | Gênero (Male/Female) |
| Years at Company | int | Anos na empresa |
| Job Role | str | Função/Departamento |
| Monthly Income | float | Salário mensal ($) |
| Work-Life Balance | str | Equilíbrio vida-trabalho |
| Job Satisfaction | str | Satisfação no trabalho |
| Performance Rating | str | Avaliação de desempenho |
| Number of Promotions | int | Número de promoções |
| Overtime | str | Hora extra (Yes/No) |
| Distance from Home | int | Distância casa-trabalho |
| Education Level | str | Nível de escolaridade |
| Marital Status | str | Estado civil |
| Number of Dependents | int | Número de dependentes |
| Job Level | str | Nível do cargo |
| Company Size | str | Tamanho da empresa |
| Company Tenure | int | Anos totais de trabalho |
| Remote Work | str | Trabalho remoto (Yes/No) |
| Leadership Opportunities | str | Oportunidades liderança |
| Innovation Opportunities | str | Oportunidades inovação |
| Company Reputation | str | Reputação da empresa |
| Employee Recognition | str | Reconhecimento |
| Attrition | int | **Target** (0/1) |

### Entrada - Novos Dados (`novos_dados.csv`)

Mesma estrutura dos dados históricos, **sem** a coluna `Attrition`.

### Saída - Previsões (`previsoes_desligamentos.xlsx`)

Todas as colunas originais dos novos dados, mais:

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| PREVISOES | int | Predição (0=permanece, 1=sai) |
| PROBABILIDADES | float | Probabilidade de saída (0.0-1.0) |

### Estrutura Processada (32 features)

**Features Numéricas (14):**
1. Idade
2. Anos_Empresa
3. Equilibrio_Vida (encoded)
4. Satisfacao (encoded)
5. Desempenho (encoded)
6. Qtd_Promocoes
7. Distancia_Casa
8. Escolaridade (encoded)
9. Qtd_Dependentes
10. Cargo (encoded)
11. Tamanho_Empresa (encoded)
12. Reputacao_Empresa (encoded)
13. Reconhecimento (encoded)
14. Faixa_Salarial (encoded)

**Features One-Hot Encoded (18):**
15-16. Genero (Female, Male)
17-21. Funcao (Education, Finance, Healthcare, Media, Technology)
22-23. Hora_Extra (No, Yes)
24-26. Estado_Civil (Divorced, Married, Single)
27-28. Trabalho_Remoto (No, Yes)
29-30. Oportunidade_Lideranca (No, Yes)
31-32. Oportunidade_Inovacao (No, Yes)

---

## Fluxo de Trabalho

### Fase de Desenvolvimento (Notebook 1)

```
1. Carregamento de dados históricos
   ↓
2. Análise exploratória
   ↓
3. Pré-processamento
   - Remoção de ID
   - Feature Engineering (Faixa Salarial)
   - Tratamento de inconsistências
   - Encoding (Ordinal + One-Hot)
   ↓
4. Divisão treino/teste (70/30)
   ↓
5. Balanceamento de classes (SMOTE)
   ↓
6. Normalização (MinMaxScaler)
   ↓
7. Treinamento de modelos
   - Random Forest (vencedor)
   - KNN
   - SVM
   ↓
8. Validação e seleção do melhor modelo
   ↓
9. Salvamento do modelo (.pk)
```

### Fase de Produção (Notebook 2)

```
1. Carregamento de novos dados
   ↓
2. Aplicação dos mesmos pré-processamentos
   - Mesmas transformações
   - Mesmo encoding
   - Mesma normalização
   ↓
3. Carregamento do modelo treinado
   ↓
4. Geração de previsões + probabilidades
   ↓
5. Exportação dos resultados (Excel)
```

---

## Considerações Importantes

### 1. Consistência no Pré-processamento

⚠️ **CRÍTICO**: Todos os tratamentos aplicados nos dados de treinamento **devem** ser replicados exatamente nos novos dados:

- Mesmas variáveis removidas
- Mesma criação de features
- Mesmo encoding
- Mesma ordem das features

### 2. Limitações do Notebook de Produção

🔍 **Observação**: O notebook de produção aplica `fit_transform` nos encoders e normalizador, quando o ideal seria:
- Salvar os encoders e normalizador junto com o modelo
- Aplicar apenas `transform` nos novos dados

**Recomendação para melhoria:**
```python
# No notebook de treino
joblib.dump(Normalizador, 'normalizador.pk')
joblib.dump(encoder_ordinal, 'encoder_ordinal.pk')
joblib.dump(encoder_onehot, 'encoder_onehot.pk')

# No notebook de produção
Normalizador = joblib.load('normalizador.pk')
dados_normalizados = Normalizador.transform(PREDITORAS)
```

### 3. Interpretação das Probabilidades

- **0.0 - 0.3**: Baixa probabilidade de saída
- **0.3 - 0.7**: Probabilidade moderada (zona de atenção)
- **0.7 - 1.0**: Alta probabilidade de saída (ação recomendada)

### 4. Performance do Modelo

**Métricas:**
- Acurácia Teste: 74.40%
- Acurácia Treino: 97.18%

**Observação sobre Overfitting:**
A diferença entre treino e teste sugere algum overfitting, embora a acurácia de teste ainda seja razoável para produção.

### 5. Balanceamento de Classes

O uso de SMOTE é essencial pois provavelmente há desbalanceamento entre funcionários que saem vs. permanecem.

### 6. Features Mais Importantes

Embora não explicitamente mostrado nos notebooks, o Random Forest permite análise de importância de features. Recomenda-se adicionar:

```python
importancias = clf.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': PREDITORAS.columns,
    'importance': importancias
}).sort_values('importance', ascending=False)
```

### 7. Ações Sugeridas com Base nas Previsões

Para funcionários com alta probabilidade de saída:
- Revisar compensação e benefícios
- Oferecer oportunidades de desenvolvimento
- Melhorar equilíbrio vida-trabalho
- Reconhecimento e feedback
- Planos de carreira personalizados

### 8. Manutenção do Modelo

Recomenda-se:
- Retreinar o modelo periodicamente (ex: trimestralmente)
- Monitorar drift nos dados
- Avaliar performance em dados reais
- Ajustar hiperparâmetros conforme necessário

---

## Arquivos do Projeto

```
projeto/
│
├── RotatividadeFuncionarios.ipynb          # Notebook de treinamento
├── NovosDados.ipynb                        # Notebook de produção
│
├── dados_historicos.csv                    # Dados para treinamento
├── novos_dados.csv                         # Dados para previsão
│
├── modelo_treinado_desligamento_funcionarios.pk  # Modelo salvo
│
└── previsoes_desligamentos.xlsx            # Resultados das previsões
```

---

## Conclusão

Este sistema fornece uma solução end-to-end para previsão de rotatividade de funcionários, desde a análise exploratória até a geração de previsões em ambiente de produção simulado. A documentação completa permite que novos desenvolvedores compreendam e mantenham o sistema, além de facilitar melhorias futuras.

**Próximos Passos Sugeridos:**
1. Implementar pipeline de MLOps
2. Criar API REST para inferência
3. Desenvolver dashboard de monitoramento
4. Adicionar análise de features mais importantes
5. Implementar versionamento de modelos
6. Criar testes automatizados
7. Adicionar logging e monitoramento de performance

---

**Documentação criada em:** 28 de Janeiro de 2026  
**Versão:** 1.0  
**Autor:** Sistema de ML - Previsão de Rotatividade
