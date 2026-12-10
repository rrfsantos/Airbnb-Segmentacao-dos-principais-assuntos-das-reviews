## Airbnb Rio de Janeiro: segmentação dos principais assuntos das reviews com Latent Dirichlet Allocation (LDA)

Modelagem de tópicos não supervisionada sobre as avaliações de hóspedes de acomodações do Airbnb no Rio de Janeiro, para identificar os principais assuntos tratados nas reviews.

### 1. Dados

- **Fonte:** [Inside Airbnb](http://insideairbnb.com/get-the-data.html), arquivo `reviews.csv` do Rio de Janeiro, coleta de dezembro de 2021.
- **Base completa:** 356.118 reviews, de 07/06/2010 a 25/12/2021.
- **Amostra:** 25% das reviews (`frac=0.25`, semente 0), ou seja, 89.030 reviews; após retirar 28 sem texto, restam **89.002**.

Os dados não estão no repositório. Para rodar os notebooks, coloque `reviews.csv` (notebook 1) e `clean_reviews_en_30.csv` (notebook 2) na pasta `data/`. O Inside Airbnb deixa para download direto apenas as coletas mais recentes, então a de dezembro de 2021 pode não estar mais disponível no site.

> O arquivo pré-processado se chama `clean_reviews_en_30.csv`, mas contém a amostra de **25%**. O nome foi mantido para não quebrar os caminhos já usados.

### 2. Notebooks

**[Notebook 1: limpeza e pré-processamento do texto](1_Airbnb_pre_processamento.ipynb)**

- Seleção da amostra de 25% e remoção de reviews sem texto
- Remoção de quebras de linha e caracteres especiais; conversão para minúsculas
- Tradução de todas as reviews para o inglês (`googletrans`)
- Tokenização, remoção de stop words, lematização e stemming

**[Notebook 2: LDA e WordCloud](2_Airbnb_LDA_WorldCloud.ipynb)**

- Vetorização das palavras (`CountVectorizer`, tokens com 3 ou mais caracteres)
- Busca de hiperparâmetros com `GridSearchCV` (validação cruzada de 5 partes): número de tópicos (3, 5, 10, 15) e `learning_decay` (0,3; 0,5; 0,7; 0,9)
- Avaliação pela log-verossimilhança e pela perplexidade
- Visualização dos tópicos com o pyLDAvis ([`lda.html`](lda.html)) e nuvens de palavras

### 3. Resultados

O melhor modelo tem **3 tópicos** (`learning_decay` = 0,7), log-verossimilhança média de −2.599.977 na validação cruzada e perplexidade de 739,3.

| Tópico | Reviews em que é dominante | Termos mais relevantes (após stemming) | Leitura |
|---|---|---|---|
| 0 | 25,7% | stay, place, beach, apart, great, locat, nice, host, walk, recommend, restaur, view, ipanema | Experiência da estadia e entorno: praia, bairro, restaurantes, vista |
| 1 | 10,3% | apart, bed, room, kitchen, work, bathroom, condit, air, problem, small, shower | Instalações do imóvel e problemas: quarto, cama, cozinha, banheiro, ar-condicionado |
| 2 | 64,0% | locat, apart, great, excel, everyth, recommend, super, clean, attent, close, host, comfort | Avaliação geral positiva: localização, limpeza, conforto e atenção do anfitrião |

![Nuvens de palavras dos três tópicos](wordcloud_topicos.png)

A numeração do pyLDAvis é diferente (ele ordena os tópicos pelo tamanho): o tópico 1 do pyLDAvis é o tópico 2 acima.

**Limitações**

- Os tópicos 0 e 2 compartilham muitos termos (location, apartment, host, recommend), o que indica sobreposição entre eles.
- A log-verossimilhança caiu à medida que o número de tópicos aumentou, em todos os valores de `learning_decay`; esse critério tende a favorecer modelos com poucos tópicos. Uma métrica de coerência dos tópicos seria uma alternativa para a escolha.
- A tradução automática não é reproduzível: o Google Tradutor pode devolver textos diferentes a cada execução. 205 reviews ficaram sem texto após o pré-processamento.
- O stemming deixa os termos truncados (locat, excel, apart), o que dificulta a leitura dos tópicos.

**Próximos passos**

- Testar n-gramas, TF-IDF, a biblioteca Gensim e métricas de coerência na escolha do número de tópicos
- Rotular as reviews com os tópicos para treinar um modelo de classificação supervisionado
- Usar similaridade para identificar o tópico de novas reviews

### 4. Como executar

```bash
pip install -r requirements.txt
```

Coloque os arquivos de dados em `data/` e execute os notebooks em ordem. No Google Colab, os notebooks montam o Google Drive e leem os dados da pasta `My Drive/Airbnb/`.

A tradução do notebook 1 usa `googletrans==3.1.0a0`, que fixa versões antigas de outras bibliotecas; instale-a à parte, só se for refazer essa etapa.

### 5. Histórico

**Dezembro de 2026: revisão e reexecução**

- O notebook 2 foi reexecutado com `learning_method='online'` e `random_state=0`. Na versão original, o LDA usava o modo `batch` (padrão do scikit-learn), em que o `learning_decay` não tem efeito; metade da busca de hiperparâmetros não alterava o modelo, e o resultado mudava a cada execução.
- O código foi atualizado para as versões atuais das bibliotecas (`pyLDAvis.lda_model`, `get_feature_names_out`).
- O notebook 1 foi reexecutado até a remoção de caracteres especiais. Uma célula de verificação confirma que a amostra e a limpeza reproduzem exatamente o arquivo usado no LDA (as mesmas 89.002 reviews, com 100% dos textos idênticos). A tradução e as etapas seguintes não foram reexecutadas.
- A documentação passou a informar a amostra correta (25%, e não 30%).

**Março de 2022: versão original**

O modelo original também escolheu 3 tópicos (`learning_decay` = 0,9, perplexidade de 742,5), descritos como: impressões gerais sobre a acomodação; impressões sobre a estadia e a hospitalidade; e instalações da acomodação.
