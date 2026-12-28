# Do bigrama ao RAG

Um LLM e um RAG construídos do zero em Python, em etapas. Projeto
didático para entender como essas peças funcionam por dentro.

Comece por aqui — dois arquivos, sem nenhuma dependência:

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
