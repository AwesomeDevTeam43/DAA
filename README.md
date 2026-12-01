# Previsão de escalões etários num inquérito de saúde

Projeto de Dados e Aprendizagem Automática, Universidade do Minho, 2026/2027.

**Grupo** · Gonçalo Oliveira Araújo (63968), João Manuel Freitas Ribeiro (63980) e Tiago Miguel Dias Miranda (64034).

O projeto usa o inquérito português de saúde de 2019 para prever o escalão etário de cada respondente a partir de respostas sobre saúde, estilos de vida e condições socioeconómicas. O [enunciado](material/Enunciado.pdf) pede dois resultados. Na competição do Kaggle, o objetivo é maximizar o **Macro F1** nos 16 escalões. Na componente de análise, o objetivo é caracterizar os escalões e explicar casos em que o perfil do respondente sugere um escalão bastante diferente do declarado.

## O que encontrámos e o que mudámos

O inquérito tem **10 962 respostas rotuladas para treino** e **3 655 para teste**. Há 16 escalões etários e alguns são pouco representados. O escalão 1, por exemplo, tem apenas 172 respostas. Na exploração, distinguimos campos vazios, respostas «Sem resposta» e perguntas «Não aplicável». Uma pergunta pode ficar por responder porque o próprio inquérito determina que a pessoa deve saltá-la. [Notebook de exploração](notebooks/01_exploring_data.ipynb)

### Campos que retirámos

- **Identificadores e constantes.** Retirámos `PID` e `HHID` dos dois modelos porque identificam o respondente e o agregado. Retirámos também `COUNTRY` e `PROXY`, que apresentam o mesmo valor em todas as respostas rotuladas.
- **Data de referência.** A árvore v4 exclui `REFYEAR` e `REFMONTH`. A hierarquia mantém o mês e exclui o ano pela regra de frequência abaixo.
- **Respostas quase sempre iguais.** Na hierarquia, excluímos colunas com pelo menos 98% das respostas iguais na partição de treino. Foi o caso de `CD1L`, `AC1A` e `IN61`, em que predominava «Não», e de `IN62` e `IN13`, em que predominava «Não aplicável». A árvore também exclui `AC1A` e `IN13`. Nesta última, só 7 das 10 962 respostas rotuladas escapavam ao estado «Não aplicável».

### Campos que transformámos

- **Altura e peso.** Convertemos `BM1` (altura em centímetros) e `BM2` (peso em quilogramas) para valores numéricos. Na hierarquia, usámos os dois campos para calcular o IMC, dividindo o peso pela altura em metros ao quadrado.
- **Durações.** Na árvore, convertemos `PE7` (atividade física semanal) e `PE9` (tempo sentado por dia) do formato horas e minutos para minutos. Por exemplo, `0130` passa a 90. Quando `PE6` indica zero dias e `PE7` diz «Não aplicável», registamos zero minutos de atividade. Nos restantes casos, uma resposta sem duração fica como valor em falta. A hierarquia conserva `PE7` e `PE9` como categorias.
- **Contagens e outras respostas numéricas.** Na hierarquia, convertemos os valores que podem ser lidos como números e guardamos o estado da resposta num campo adicional. Por exemplo, `IN2`, `IN3` e `IN4` misturam valores numéricos com «Não aplicável» em mais de 86% dos registos de cada pergunta. Assim, o modelo pode usar a grandeza numérica quando existe e distinguir a estado «Não aplicável». Aplicámos o mesmo tratamento a `HHNBPERS_COD`, `HHNBPERS_0_13_COD`, `HO12_COD`, `HO34_COD`, `AM3`, `AM5`, `IN24`, `PE2`, `PE4`, `PE6`, `PE8`, `IN29`, `DH2`, `DH4`, `SK2`, `IN45`, `IN47`, `IN55`, `IN56`, `IN57` e `IN59`.
- **Datas e respostas como «Nunca».** A hierarquia aplica também essa conversão a `PA1`. Uma resposta como `201910` entra como número e «Nunca» fica registado como estado de resposta. A conversão para meses decorridos desde a data é uma alternativa a testar.

As decisões de conversão e exclusão seguem os temas de preparação de dados e engenharia de variáveis das práticas. [PL3, preparação, pp. 14–19](material/DAA-PL3.pdf#page=14) · [PL5, engenharia de variáveis, pp. 4–8](material/DAA-PL5.pdf#page=4)

## Como evoluíram os modelos

1. **Árvore de decisão.** Começámos com uma referência que permite inspecionar as regras aprendidas. Nas primeiras experiências, a árvore sem limite atingiu Macro F1 de 1,0000 no treino e 0,3325 na validação, um sinal de sobreajuste. Limitámos a profundidade e testámos 12 combinações de profundidade máxima e tamanho mínimo das folhas, com cinco partições internas. A pesquisa escolheu profundidade 9 e folha mínima de 1. Na validação separada, a referência de profundidade 7 ficou ligeiramente à frente.
2. **XGBoost com classificação direta.** Testámos se o *boosting* melhorava a previsão com 16 classes. Experimentámos diferentes tratamentos das categorias, conversões numéricas, IMC e remoção de colunas quase constantes. Os resultados exploratórios constam do [plano de experiências](EXPERIMENT_PLAN.md). Algumas receitas ainda precisam de ser comparadas nas mesmas partições para medir o efeito de cada alteração.
3. **XGBoost hierárquico.** Como os escalões têm uma ordem, agrupámos classes adjacentes em quatro blocos (0–3, 4–7, 8–11 e 12–15). Três modelos binários estimam a probabilidade de ultrapassar cada fronteira. Um modelo especializado por bloco estima o escalão dentro desse bloco. A probabilidade final de cada escalão combina a probabilidade do bloco com a probabilidade condicional do escalão. A avaliação continua a usar as 16 classes originais.

A progressão da árvore para o *boosting* segue a comparação entre modelos individuais e *ensembles* estudada na [PL6](material/DAA-PL6.pdf). A [comparação entre modelos](notebooks/03_comparing.ipynb) inclui matrizes de confusão e um exemplo de análise dos falsos positivos do escalão 1. A [experiência hierárquica](notebooks/04_xgboost.ipynb) detalha esse modelo.

## Como treinámos e avaliámos

1. **Separar a validação antes de aprender com os dados.** A divisão estratificada manteve a representação dos escalões em 8 769 linhas de treino e 2 193 de validação. As categorias, medianas e exclusões aprendidas foram determinadas na partição de treino. Fixámos a semente em 42 para comparar previsões sobre os mesmos respondentes. [PL2, validação *holdout*, p. 9](material/DAA-PL2.pdf#page=9)
2. **Preparar as entradas da árvore.** Imputámos a mediana nas colunas numéricas e acrescentámos indicadores de ausência quando aplicável. Nas categóricas, representámos valores vazios com uma categoria própria e fizemos *one-hot encoding*. Assim, valores nominais como regiões podem ser distinguidos sem lhes atribuir uma ordem. Categorias novas são ignoradas pelo codificador. A árvore direta de referência tem profundidade 7. Para escolher os parâmetros da árvore, combinámos profundidades 7, 9 e 11 com folhas mínimas de 1, 5, 10 e 20. A pesquisa escolheu a maior média de Macro F1 nas cinco partições internas (0,3955) e avaliou a configuração escolhida na validação externa. [PL3, preparação, pp. 14–19](material/DAA-PL3.pdf#page=14) · [PL2, validação cruzada, pp. 42–44](material/DAA-PL2.pdf#page=42)
3. **Treinar o modelo hierárquico.** Cada um dos sete modelos XGBoost usa 90 iterações, profundidade máxima 3, taxa de aprendizagem 0,12 e até 64 intervalos na construção dos histogramas. Os três modelos de fronteira veem toda a partição de treino. Cada especialista aprende apenas com os exemplos do seu bloco. Na previsão, limitamos as probabilidades das fronteiras mais altas às das anteriores. As diferenças entre probabilidades acumuladas dão a probabilidade de cada bloco. Multiplicamos pelo resultado do especialista e escolhemos o escalão com maior probabilidade final. Usámos árvores pouco profundas para limitar a complexidade de cada uma. Ainda falta comparar sistematicamente outros valores e outras fronteiras. [PL6, *boosting*, pp. 18–19](material/DAA-PL6.pdf#page=18)
4. **Avaliar nas 16 classes.** Guardámos Macro F1, erro absoluto médio em escalões, precisão e cobertura por classe, matrizes de confusão e probabilidades da validação. O Macro F1 dá peso igual a cada classe. O erro em escalões quantifica a distância ordinal. Na submissão, voltamos a ajustar a preparação e o modelo com todas as linhas rotuladas. [PL2, F1, pp. 26–27](material/DAA-PL2.pdf#page=26)

### Alternativas e critérios de escolha

| Alternativa | Vantagem e limite observados ou esperados |
| --- | --- |
| Árvore de decisão | A profundidade 7 deu uma referência simples e superou a árvore ajustada nesta validação. A árvore sem limite mostrou sobreajuste. |
| Regressão logística equilibrada | Referência linear que dá mais peso às classes raras. A experiência inicial obteve Macro F1 de 0,3860 com a receita original. |
| XGBoost direto | Prevê as 16 classes num único modelo. É a comparação mais próxima da hierarquia, mas as preparações também variaram. Falta comparar ambas as estruturas com a mesma preparação para isolar o efeito da hierarquia. |
| XGBoost como regressão e arredondamento | Aproveita a ordem dos escalões. Na experiência registada, o erro médio baixou para 0,7642 e o Macro F1 ficou em 0,3722. O resultado motivou procurar uma abordagem que aproveitasse a ordem e preservasse o desempenho por classe. |
| XGBoost hierárquico | Obteve o melhor Macro F1 e a menor distância média na comparação local guardada. Um erro nas fronteiras pode baixar a probabilidade de todos os escalões do bloco correto e os especialistas dispõem de menos exemplos. A escolha para continuar a avaliação assenta no resultado observado neste *holdout*. |
| Random Forest, MLP e SVM | São comparações por realizar. Uma Random Forest permitiria comparar *bagging* com *boosting*. Um MLP oferece outra forma de modelar interações e exige testar a escala das entradas e a regularização. Uma SVM linear é uma referência para entradas *one-hot*. |
| Agrupamento e autoencoders | Podem complementar a análise de perfis ao procurar combinações invulgares de respostas. A comparação proposta é entre essas pontuações e as discrepâncias de idade fora da amostra. |

Os resultados históricos e as preparações correspondentes estão no [plano de experiências](EXPERIMENT_PLAN.md#first-submission-and-exploratory-results). Os métodos por experimentar são abordados na [PL6 sobre ensembles](material/DAA-PL6.pdf), na [PL8 sobre MLP](material/DAA-PL8.pdf#page=18), na [PL9 sobre clustering e autoencoders](material/DAA-PL9.pdf#page=44) e na [PL10a sobre SVM](material/DAA-PL10a.pdf#page=29).

## Resultados de validação

As experiências abaixo usam uma divisão estratificada de **80% para treino e 20% para validação**, com semente 42. A pesquisa de hiperparâmetros usa apenas os dados da partição de treino. Os valores da tabela vêm dos resultados guardados e do registo de experiências no repositório.

| Modelo | Macro F1 | Erro absoluto médio em escalões |
| --- | ---: | ---: |
| Árvore v4, profundidade 7 | 0,4175 | 0,9207 |
| Árvore v4, ajustada por pesquisa em grelha | 0,4150 | — |
| XGBoost direto com preparação v4 | 0,4255 | 0,8117 |
| XGBoost direto com preparação revista | 0,4296 | 0,8194 |
| XGBoost hierárquico | **0,4583** | **0,7528** |

O modelo hierárquico obteve o melhor valor nas duas métricas nesta divisão. A versão direta com preparação revista melhorou o Macro F1 face à versão direta anterior, com um pequeno aumento da distância média dos erros. Como os resultados se baseiam numa só divisão, falta verificar se as diferenças se mantêm em várias partições.

O grupo registou um **Macro F1 de cerca de 0,37 no Kaggle** para uma versão da árvore v4. Os valores da tabela são locais. O repositório contém um CSV da versão hierárquica, cujo resultado no Kaggle carece de confirmação. Na preparação de cada submissão, o modelo é treinado com todos os dados rotulados e o CSV conserva a ordem dos `RowId` do ficheiro de exemplo. [CSVs de submissão](submission/)

## Como interpretar as discrepâncias etárias

A análise exploratória encontrou um efeito do encaminhamento do inquérito. A pergunta `PC1A` está marcada como «Não aplicável» para todos os respondentes rotulados dos escalões 0–8 e para nenhum dos escalões 9–15. Numa experiência exploratória, retirar vários blocos de perguntas com esse padrão baixou o Macro F1 de 0,4104 para 0,3811. Este resultado mostra quanto o modelo pode beneficiar de pistas sobre quem recebeu cada pergunta. [Registo da experiência](EXPERIMENT_PLAN.md#profile-anomalies-and-survey-routing)

Para investigar perfis discrepantes, falta avaliar um conjunto de variáveis de saúde e estilo de vida com o encaminhamento auditado. O plano é produzir uma previsão fora da amostra para cada respondente rotulado, medir a dimensão e a direção da discrepância e considerar a incerteza antes de escolher casos. A importância por permutação pode ajudar a identificar os fatores mais relevantes para o modelo, e SHAP pode ajudar a explicar previsões individuais. As discrepâncias devem ser interpretadas como perfis invulgares face aos padrões observados neste inquérito. [PL7, importância por permutação, p. 31](material/DAA-PL7.pdf#page=31) · [PL7, SHAP, pp. 34–36](material/DAA-PL7.pdf#page=34)

Falta completar a caracterização dos 16 escalões, com contagens e denominadores adequados a cada pergunta, e a análise dos casos individuais. A validação em cinco partições comuns e as experiências com redes neuronais, SVM, agrupamento e autoencoders constam do plano de trabalho. O relatório final deve reunir metodologia, resultados, análise crítica e instruções de reprodução em até 20 páginas. [Plano de implementação](IMPLEMENTATION_PLAN.md) · [Enunciado](material/Enunciado.pdf)

## Estado atual para o checkpoint

- A exploração dos dados está organizada no notebook 01.
- A árvore de decisão tem treino, pesquisa de hiperparâmetros, avaliação
  e geração de submissões disponíveis em scripts Python.
- O notebook 02 analisa os resultados guardados da árvore v4 ajustada.
- Os notebooks 03 e 04 documentam experiências com XGBoost e ainda
  contêm código de treino. A hierarquia também está implementada
  em `src/projeto/grouped.py`.
- O melhor resultado público apresentado no Kaggle é **0,47**.
- Falta avaliar os modelos em várias partições comuns, completar
  a caracterização dos escalões e investigar os perfis discrepantes.