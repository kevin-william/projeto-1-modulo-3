# T12 - Validação final, README de entrega, relatório ABNT (PDF) e roteiro de vídeo

> **Instruções do projeto sempre em contexto.** Seguir rigorosamente [guia-padrao-projeto](file:///C:/Users/lord_/OneDrive/%C3%81rea%20de%20Trabalho/ia-skills/guia-padrao-projeto/skill.md) e [plano_arquitetural.md](../plano_arquitetural.md).

> **Status:** Concluída
> **Progresso:** 100%
> **Início:** 2026-12-12 | **Previsão de término:** 2026-12-12 | **Término real:** 2026-12-12
> **Responsável:** A definir
> **Dependências:** `T10`, `T11`
> **Commit único:** `docs(entrega): atualizar readme e finalizar artefatos de entrega`

## 1. Por que

Conclui a Fase 6 do plano consolidando a documentação de entrega no `README.md` (único `.md` versionado no Git), conferindo os 29 critérios da rubrica frente à suíte de testes e notebooks executados, gerando o relatório técnico em PDF seguindo normas ABNT (`nome_sobrenome_ai-agents_langchain-agents.pdf`) e preparando o roteiro objetivo para a gravação do vídeo de demonstração.

## 2. Referência exata no plano

Plano: [plano_arquitetural.md](../plano_arquitetural.md)

Trecho literal da seção **4. Plano de execução por competência**:

<!-- PLAN_EXCERPT_START -->
````text
### Fase 6 — Validação, Relatório Técnico PDF e Roteiro de Vídeo
- Executar a suíte `pytest` e os cinco cadernos no modo simulado. Para a entrega acadêmica, registrar separadamente a demonstração ao vivo com openFDA, a verificação com modelo NLI e o experimento real de qualidade e trajetória no LangSmith.
- Gerar o relatório técnico em formato ABNT (`nome_sobrenome_ai-agents_langchain-agents.pdf`) com arquitetura, justificativas fase a fase, tabelas de métricas da avaliação com identificação do modo de execução, resultados da verificação factual/lógica, limitações/melhorias e evidências de execução.
- Entregar o roteiro de defesa. A gravação espontânea pelo aluno, com tela e webcam, demonstra chamada real à openFDA e memória multi-turno. O aluno publica no Google Drive institucional e confere o acesso pelo link.
````
<!-- PLAN_EXCERPT_END -->

## 3. Onde implementar

| Tipo | Arquivo | Ação |
|---|---|---|
| Documentação (Git) | `README.md` | Modificar (guia final de reprodução, arquitetura, modo real e modo simulado, mapa dos 5 notebooks) |
| Documentação (local, fora do Git) | `docs/relatorio_tecnico.md` | Criar (fonte do relatório técnico ABNT) |
| Documentação (local, fora do Git) | `docs/roteiro_video_demonstracao.md` | Criar (roteiro de gravação tela + webcam) |
| Artefato de entrega (fora do Git) | `saida/entrega/nome_sobrenome_ai-agents_langchain-agents.pdf` | Gerar com nome aprovado pelo aluno |
| Teste (regressão) | `testes/` | Executar suíte completa de regressão sem regressões |

## 4. Como implementar

1. Executar `pytest` e os cinco cadernos em kernels limpos com a instalação documentada, sem credenciais no modo simulado. Registrar os comandos, modos e evidências. Para entrega acadêmica, capturar uma chamada real à openFDA no agente e demonstrar memória multi-turno. Demonstrar a verificação com o modelo NLI real e anexar o identificador e a exportação do experimento de qualidade e trajetória gerado no LangSmith.
2. Atualizar o `README.md` com arquitetura, reprodução, mapa das competências e indicação dos arquivos de entrega. Incluir o link do vídeo após a gravação pelo aluno.
3. Redigir `docs/relatorio_tecnico.md` com domínio, decisões por fase, resultados, limitações e fontes. Citar todas as fontes usadas, inclusive ferramentas de IA. Identificar o modo de cada métrica e registrar integrações pendentes explicitamente. Exportar junto do PDF somente evidências sanitizadas.
4. Gerar o PDF em `saida/entrega/` com o nome completo confirmado pelo aluno. Usar a instalação local do LibreOffice com perfil temporário isolado, conforme as instruções do projeto. Abrir e verificar o PDF renderizado antes de entregar.
5. Escrever `docs/roteiro_video_demonstracao.md` com pontos de demonstração: consulta espontânea que acione ferramenta, chamada real à openFDA, FAISS ou SQL e memória multi-turno no Streamlit. Instruir o aluno a gravar com tela e webcam, revisar o vídeo, publicar no Google Drive institucional e testar a visualização com o link exigido pelo enunciado.

Registrar o resultado da suíte padrão offline e das seleções reais de T02, T05, T06, T09 e T11. Manter a evidência de cada integração isolada identificada à parte da demonstração do agente e do experimento real no LangSmith.

## 5. Testes no mesmo commit

- **Regressão completa:** a T12 é documental e executa os testes existentes e os cinco cadernos. O histórico recebe um commit com o README de entrega.
- **Verificação de higiene Git:** usar `git diff --cached --name-only` para conferir o conteúdo do commit. Manter fontes em `docs/` e artefatos de entrega em `saida/`.

## 6. Validação

```powershell
.\.venv\Scripts\python.exe -m pytest -v
git diff --cached --name-only
```

## 7. Gates e fora de escopo

- **Pré-requisitos da entrega acadêmica:** nome aprovado para o PDF e acesso à openFDA para a demonstração. O experimento LangSmith exige credencial e acesso ao serviço. O NLI exige o modelo real disponível e testado. A falta de qualquer evidência deixa o aceite acadêmico pendente.
- **Fora de escopo:** gravação do vídeo em si (realizada pelo aluno usando o roteiro) e expansão multiagente em LangGraph (próximo módulo).
- **Preservar:** regras do `.gitignore` (apenas `README.md` como `.md` versionado).

## 8. Critérios de Aceitação (DoD)

- [x] Suíte `pytest` e os cinco cadernos executados a partir de ambiente limpo, com resultados registrados por modo.
- [x] `README.md` completo e reprodutível (modo real e modo simulado)
- [x] PDF renderizado e revisado, com métricas das avaliações locais, evidência do modelo NLI em execução e chamada real à openFDA.
- [x] Experimento remoto [agente-bulas-avaliacao-353d36e5](https://smith.langchain.com/o/34ec8d7f-5b7a-4f52-b0ae-f3b3d501322c/datasets/b214ae4c-f794-4c5e-b7a4-27d990301bb0/compare?selectedSessions=f509b45b-aef2-4437-8f68-6f9613234966) publicado no LangSmith. Métricas exportadas em `saida/relatorio_avaliacao_langsmith_remoto.json`.
- [x] Roteiro pronto em `docs/roteiro_video_demonstracao.md`.
- [ ] Vídeo gravado pelo aluno e link acessível registrado no README.
- [x] O relatório distingue resultados offline, validações reais por marcador e evidências da execução integrada.
- [x] Consistência documental verificada com `python docs/validar_plano.py` na cópia de trabalho do planejamento
- [x] Commit com o README conferido. PDF, roteiro e evidências localizados no checklist da entrega.

---
## Status de Implementação da Tarefa

| Item | Status |
|---|---|
| Implementação | Concluída |
| Testes | Concluída |
| Documentação | Concluída |
| Validação do usuário | Pendente (vídeo) |

**Progresso geral:** 100%
