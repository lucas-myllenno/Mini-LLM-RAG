# mini-llm-rag

Um LLM e um RAG construídos do zero em Python, em etapas — da contagem
de palavras a embeddings reais e um LLM local com Ollama. Projeto
didático para entender como essas peças funcionam por dentro: cada
arquivo é curto, comentado e pode ser lido de cima a baixo.

| Versão | O que entra | Arquivo |
|---|---|---|
| **v1** | Mini LLM de bigramas + RAG com TF-IDF (só biblioteca padrão) | `llm.py`, `rag.py` |
| **v2** | Embeddings reais multilíngues (busca por significado) | `rag_embeddings.py` |
| **v3** | Geração com LLM de verdade via API ou Ollama local | `rag_llm.py` |

Histórico completo no [CHANGELOG](CHANGELOG.md); cada versão também é
uma tag do Git (`v1.0.0`, `v2.0.0`, `v3.0.0`).

Comece pela v1 — dois arquivos, sem nenhuma dependência:

```bash
python3 llm.py   # o mini modelo de linguagem
python3 rag.py   # a busca + resposta sobre documentos
```

## O que é um LLM?

Um **LLM** (Large Language Model) é, no fundo, uma máquina de prever a
próxima palavra: dado o texto até aqui, ele calcula a probabilidade de
cada palavra seguinte e escolhe uma. Repetindo isso, ele "escreve".

`llm.py` implementa a versão mais simples disso — um modelo de
**bigramas**, que só olha a palavra anterior e conta o que costuma vir
depois dela num corpus de treino. Um LLM de verdade troca a contagem por
uma rede neural **Transformer** com bilhões de parâmetros, treinada em
trilhões de palavras, e olha milhares de palavras de contexto de uma vez.
A ideia central é a mesma; a escala é que muda tudo.

Conceitos para observar no código:

- **Tokenização** — texto vira pedaços (aqui palavras; LLMs reais usam subpalavras)
- **Treinamento** — aprender probabilidades a partir de exemplos
- **Temperatura** — controla o quão aleatória é a escolha da próxima palavra

## O que é RAG?

**RAG** (Retrieval-Augmented Generation) resolve o limite do LLM: ele só
sabe o que viu no treinamento. No RAG, antes de responder, buscamos nos
**seus documentos** os trechos relevantes e os colocamos no prompt como
contexto. O LLM então responde baseado nesses trechos — e pode citar a fonte.

`rag.py` mostra as 4 etapas:

1. **Chunking** — quebrar documentos em pedaços pequenos
2. **Indexação** — transformar cada pedaço num vetor (aqui TF-IDF; em
   produção, *embeddings* de um modelo neural, que capturam significado,
   não só palavras iguais)
3. **Busca** — recuperar os pedaços mais parecidos com a pergunta
   (similaridade de cosseno)
4. **Geração** — montar o prompt `contexto + pergunta` e gerar a resposta

Como nosso MiniLLM é fraco demais para ler o contexto e responder, a
etapa 4 aqui é simulada de forma extrativa (devolve a frase mais
relevante). Rode `rag.py` e veja o prompt impresso no final: é exatamente
o texto que seria enviado a um LLM de verdade.

## Versão com embeddings reais (`rag_embeddings.py`)

```bash
pip install -r requirements.txt
python3 rag_embeddings.py   # na 1ª vez baixa o modelo (~120 MB)
```

Só muda a indexação/busca: em vez de contar palavras (TF-IDF), um modelo
neural multilíngue (`paraphrase-multilingual-MiniLM-L12-v2`, via
`fastembed`) transforma cada chunk num vetor de **384 números** que
captura o significado. A busca continua sendo similaridade de cosseno —
agora um produto escalar do NumPy contra todos os vetores de uma vez
(em produção, um banco vetorial como FAISS, Chroma ou pgvector faz isso
em escala).

O script roda as mesmas perguntas nos dois índices, lado a lado.
Perguntas com sinônimos — *"qual bicho de estimação é fiel ao dono?"*
para um documento que fala de *"cachorro"* e *"lealdade"* — dão score
**0.00 no TF-IDF** (nenhuma palavra em comum) e **0.37 nos embeddings**.
É essa a diferença prática: busca por significado, não por palavras.

Detalhe: como embeddings quase nunca dão score exatamente 0, o corte de
"nada relevante" vira um limiar (`limiar=0.25`) em vez de `score > 0`.

## RAG completo, com LLM real (`rag_llm.py`)

```bash
export LLM_API_KEY="sua-chave"   # nunca coloque a chave no código
python3 rag_llm.py
```

**Ou 100% local, com Ollama** (sem chave, sem custo, nada sai da máquina):

```bash
# 1. Instale o Ollama: https://ollama.com/download (Windows/Mac/Linux)
# 2. Baixe um modelo pequeno que fala português (~2 GB):
ollama pull llama3.2:3b
# 3. Rode o RAG apontando para ele:
python3 rag_llm.py --ollama            # ou --ollama qwen3:4b
```

Modelos locais pequenos são bem mais fracos que os de API — espere
respostas mais simples e, em CPU, alguns segundos por pergunta. Para
aprender e para documentos privados, é o caminho ideal.

A geração extrativa sai de cena: o prompt `contexto + pergunta` vai para
um LLM de verdade, que lê os trechos, junta informações e responde
citando as fontes `[1]`, `[2]`. O cliente usa o formato
**OpenAI-compatible** (`POST /chat/completions`, só com `urllib`), então
o mesmo código funciona com OpenAI, Groq, OpenRouter, Gemini ou um
modelo local via Ollama — mudam só `LLM_BASE_URL`, `LLM_MODEL` e
`LLM_API_KEY` (exemplos no topo do arquivo e em `.env.example`).

Dois cuidados de produção que já estão no código:

- **Sem trecho relevante, sem chamada**: se a busca não passa do limiar,
  respondemos "não encontrei" sem gastar API nem dar chance de o LLM inventar
- **Instrução de sistema** mandando responder só com base no contexto e
  citar as fontes — é a principal defesa contra alucinação num RAG

## Para experimentar

- Troque o corpus em `llm.py` por um texto seu e veja o que ele gera
- Adicione documentos em `rag.py` (ex.: suas anotações) e faça perguntas
- Mude `top_k` e observe como o contexto muda
- Próximo passo natural: ler documentos reais (PDFs, textos seus) e
  trocar o array do NumPy por um banco vetorial (FAISS, Chroma, pgvector)

## Saída real (v3, Ollama local com `llama3.2:3b`)

```text
P: Qual bicho de estimação é fiel ao dono e quanto tempo ele vive?
R: O cachorro. Ele vive de 10 a 13 anos, dependendo da raça e dos cuidados.

P: Quem criou o Python e em que ano?
R: Guido van Rossum criou o Python e ele foi lançado em 1991. [1]

P: Como faço um bolo de chocolate?
R: Não encontrei nada relevante nos documentos.
```

E um tropeço instrutivo: perguntado *"quem inventou a linguagem de
programação da cobra?"*, a busca recuperou o documento certo, mas o
modelo de 3B não ligou "cobra" a "Python" e respondeu "não sabe".
Lição clássica de RAG: **recuperação e geração falham de jeitos
diferentes** — vale depurar as duas etapas separadamente (o parâmetro
`mostrar_prompt=True` ajuda nisso).

## Estrutura do repositório

```text
llm.py             v1 · mini LLM de bigramas (só biblioteca padrão)
rag.py             v1 · RAG com TF-IDF e resposta extrativa
rag_embeddings.py  v2 · busca semântica com embeddings reais
rag_llm.py         v3 · geração com LLM via API ou Ollama local
requirements.txt   dependências da v2 em diante (fastembed, numpy)
.env.example       modelo de configuração da API (sem chave de verdade)
CHANGELOG.md       o que mudou em cada versão
```

Para ver o código como ele era em cada etapa:

```bash
git checkout v1.0.0   # ou v2.0.0, v3.0.0
git checkout main     # volta para a versão atual
```
