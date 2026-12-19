# Regressão de PGA com perfis espectrais de estação

Este contexto estuda a previsão de PGA em registros de terremotos e o uso de representações espectrais das estações como atributos dos modelos.

## Linguagem

**Evento**:
Sismo identificado independentemente da estação que o observou e do pacote em que seus arquivos foram distribuídos. Um Evento pode produzir vários Registros de acelerograma.
_Avoid_: evento por estação, pasta de dados

**Identificador sísmico**:
Identidade de um Evento atribuída pelo acervo de origem. É distinta de uma data e hora reconstruídas pelo consumidor e do sufixo de um pacote de distribuição.
_Avoid_: horário como identidade, nome completo do pacote

**Registro de acelerograma**:
Observação instrumental de um Evento em uma estação, identificada pelo arquivo que contém o acelerograma. Arquivos distintos da mesma estação e Evento continuam sendo Registros distintos.
_Avoid_: par estação–Evento como identidade, canal

**Chave da estação**:
Identificador da estação que associa seus Registros de acelerograma ao longo dos Eventos.
_Avoid_: nome da estação, identificador de Registro

**PGA reportada**:
Pico de aceleração do solo fornecido pela fonte para um Registro de acelerograma. É a grandeza cuja previsão é avaliada neste contexto.
_Avoid_: PSA, aceleração prevista como valor observado

**Série PSA**:
Espectro de pseudoaceleração de um componente de um Registro de acelerograma ao longo de uma grade de períodos.
_Avoid_: perfil da estação, Registro

**Papel do componente**:
Classificação de um componente como vertical ou um dos dois horizontais de uma tríade. Os dois papéis horizontais não implicam orientação obrigatória para leste–oeste e norte–sul.
_Avoid_: orientação cardinal presumida

**Faixa de períodos válida**:
Conjunto de períodos nos quais uma Série PSA atende aos critérios de disponibilidade e validade declarados por sua fonte.
_Avoid_: todos os períodos calculados, lacuna a preencher

**Magnitude original**:
Magnitude declarada na fonte local, acompanhada de sua escala quando conhecida. Uma declaração de escala não especificada permanece distinta de uma magnitude de momento confirmada.
_Avoid_: Mw presumida, magnitude convertida

**Mw GCMT**:
Magnitude de momento de uma solução Global CMT associada a um Evento por pesquisa curada. É uma estimativa externa, distinta da Magnitude original.
_Avoid_: magnitude original corrigida, conversão automática de escala

**Magnitude da análise**:
Magnitude de momento GCMT confirmada usada para representar o tamanho de um Evento na análise preditiva. Sua disponibilidade é distinta da existência de uma Magnitude original na fonte local.
_Avoid_: mistura de escalas, magnitude original presumida como Mw

**Estrato de magnitude**:
Grupo de Eventos cuja Magnitude da análise pertence a uma mesma faixa, junto com seus Registros de acelerograma.
_Avoid_: cluster de magnitude

**Perfil espectral de estação**:
Representação de uma estação ao longo de uma faixa de períodos construída exclusivamente com Eventos de treino, expressa pela razão espectral logarítmica H/V ou por médias de Resíduos espectrais de sítio por Papel do componente. É distinto do espectro de um único Registro de acelerograma.
_Avoid_: espectro de Evento, classificação geotécnica, média aritmética bruta de PSA

**Resíduo espectral de sítio**:
Desvio de uma Série PSA em escala logarítmica em determinado período após descontar o efeito médio de fonte e trajetória do Evento no treino, isolando a amplificação local da estação sem consultar a PGA reportada.
_Avoid_: resíduo de PGA, PSA bruta, fator de amplificação medido em campo

**Suporte de uma média espectral**:
Conjunto de Registros que contribuem para a média de uma estação em determinado período, com os três componentes simultaneamente válidos. Esse conjunto pode variar entre períodos do mesmo Perfil espectral de estação.
_Avoid_: quantidade fixa de Eventos por período, lacuna preenchida

**Estação conhecida**:
Estação representada por Registros de Eventos de treino, cujo histórico permite construir seu Perfil espectral de estação. Sua presença no teste corresponde a observar novos Eventos em uma estação com histórico disponível.
_Avoid_: estação geograficamente próxima, estação nova com PSA de teste

**Cluster de estação**:
Grupo atribuído a uma estação a partir de seu Perfil espectral de estação construído com Eventos de treino. O rótulo é uma característica da estação dentro do experimento e se mantém ao avaliar seus Registros de Eventos reservados.
_Avoid_: cluster do Evento, rótulo recalculado com PSA de teste

**Codificação espectral de estação**:
Representação numérica ou categórica derivada do Perfil espectral de estação no treino pré-LOF usada como atributo de entrada na regressão de PGA — abrangendo tanto o rótulo discreto de Cluster de estação quanto vetores contínuos (como distâncias aos centróides do K-Means ou componentes principais ponderados).
_Avoid_: feature de cluster (para representações contínuas), embedding de Evento, perfil recalculado no teste

**Classe de solo reportada**:
Categoria qualitativa de sítio atribuída a uma estação a partir das descrições textuais de solo declaradas nos cabeçalhos dos acelerogramas, usada como referência comparativa tradicional frente às Codificações espectrais de estação. É distinta de classificação geotécnica medida em campo ($V_{S30}$ ou ensaio de solo) e de Perfil espectral de estação.
_Avoid_: classificação geotécnica medida, classe $V_{S30}$, classe NEHRP/EC8, Cluster de estação
