# Changelog

As versões deste projeto contam a evolução de um RAG didático, etapa
por etapa. Cada uma é uma tag do Git — para ver o código como ele era
naquela etapa: `git checkout v1.0.0` (volte com `git checkout main`).

## v3.1.0 — Documentação completa

- Docstrings em todos os métodos e classes, com parâmetros, retorno
  e exceções descritos em português
- README com a saída real do teste com Ollama (incluindo um tropeço
  do modelo pequeno e a lição dele), estrutura do repositório e como
  navegar pelas versões com `git checkout`

## v3.0.0 — Geração com LLM real

- `rag_llm.py`: a resposta extrativa sai de cena; o prompt com o
  contexto recuperado vai para um LLM de verdade, que responde citando
  as fontes `[1]`, `[2]`
- Cliente OpenAI-compatible só com `urllib` (sem SDK): funciona com
  OpenAI, Groq, OpenRouter, Gemini ou modelo local
- Atalho `--ollama` para rodar 100% local com Ollama
  (padrão: `llama3.2:3b`), sem chave e sem custo
- Sem trecho relevante acima do limiar, o LLM nem é chamado

## v2.0.0 — Embeddings reais

- `rag_embeddings.py`: indexação com embeddings multilíngues
  (`paraphrase-multilingual-MiniLM-L12-v2` via `fastembed`), vetores
  densos de 384 dimensões
- Busca por significado: perguntas com sinônimos encontram o documento
  mesmo sem nenhuma palavra em comum (TF-IDF dava score 0.00)
- Comparação lado a lado TF-IDF × embeddings nas mesmas perguntas
- Corte de relevância vira limiar (`0.25`) em vez de `score > 0`

## v1.0.0 — Mini LLM + RAG com TF-IDF

- `llm.py`: modelo de linguagem de bigramas — tokenização, treino por
  contagem, geração com temperatura. Só biblioteca padrão
- `rag.py`: RAG completo em miniatura — chunking, indexação TF-IDF,
  busca por cosseno e montagem do prompt; geração simulada de forma
  extrativa
