# Decisões de dados

| Tema | Decisão | Por quê |
|---|---|---|
| `duration` | Fora do modelo. Só entra num experimento à parte. | A duração só existe depois da ligação. |
| `campaign` | Fora do modelo. Usada só no cenário de custo com tentativas reais. | Inclui o último contato e traz o total final de tentativas, desconhecido ao montar a lista. |
| `month`, `day_of_week`, `contact` | Conhecidos antes de ligar, pois o banco escolhe quando e por qual canal. `month` foi testado e ficou fora: a melhor combinação na validação não o usa. | O treino só vê maio a dezembro de 2008. Março, abril e setembro nunca aparecem nele. |
| Indicadores econômicos | Testados com e sem. A melhor combinação na validação os inclui. | Os valores de 2009 e 2010 ficam fora da faixa do treino e podem indicar só a época. |
| `pdays = 999` | Vira ausente e ganha um indicador próprio. Nunca entra como o número 999. | É um código. Em 4.110 linhas há 999 e também contato anterior (`previous` > 0), então 999 não significa sempre "nunca contatado". |
| `unknown` | Mantido como categoria. | Faltar pode ser informativo: em `default`, 26% do treino é "unknown", com conversão de 4,3% contra 5,0% de "no". |
| Duplicatas | Removidas só as 12 repetições exatas em todas as 21 colunas originais. | Sem ID de cliente. Ignorando `duration`, 1.784 linhas se repetem, mas podem ser pessoas diferentes. |
| Ano | Reconstruído pela ordem das linhas. | A base só traz o mês. O resultado vai de 2008-05 a 2010-11, como a UCI documenta. |
| Idade, estado civil, profissão | Mantidos: retirar custou 3,8% do lucro na validação, acima do limite de 2%. Risco descrito no `MODEL_CARD.md`. | Risco de tratamento desigual entre grupos. |

# Protocolo congelado antes de abrir o teste

Escrito depois da validação e antes de calcular qualquer resultado no teste.

1. **Resultado principal:** Random Forest (`max_depth=6`, `min_samples_leaf=20`), perfil + economia, calibrado por sigmoide na validação, com corte de 0,1338.
2. **Critério de escolha:** maior lucro na validação, entre 33 combinações. O PR-AUC só desempata.
3. **Idade, estado civil e profissão ficam.** A regra era retirar se a perda de lucro fosse de até 2%, e ela foi de 3,8%. Em reais, é quase todo o ganho sobre "ligar para todos" (R$ 1.170 de R$ 1.210).
4. **Comparação que decide:** lucro no teste contra "ligar para todos", com intervalo de 95% por bootstrap. Se o intervalo incluir zero, não há ganho comprovado.
5. **Resultado secundário:** retreino mensal com o mesmo algoritmo, sem calibração e com o corte teórico de 10%.
6. Depois de aberto, nada é reajustado com base no teste.

# Depois do teste

O modelo rendeu R$ 9.740 a menos que "ligar para todos" (IC 95%: -12.960 a -6.659). Nenhuma escolha mudou depois disso.
O código foi executado de novo para conferir a reprodução, arredondar probabilidades na 10ª casa e acrescentar análises descritivas (ROC-AUC dentro do mês e intervalo do cenário com tentativas reais). O resultado principal ficou idêntico.
