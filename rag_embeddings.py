"""
RAG com embeddings reais — a evolução do rag.py.

O que muda em relação à versão TF-IDF: só a etapa de indexação/busca.

- TF-IDF:     vetor de contagem de palavras. Só encontra o documento se
              a pergunta usar as MESMAS palavras dele.
- Embeddings: um modelo neural transforma cada texto num vetor denso
              (aqui, 384 números) que captura o SIGNIFICADO. Textos com
              sentidos parecidos ficam próximos no espaço vetorial,
              mesmo sem nenhuma palavra em comum.

É assim que RAGs de produção funcionam (com um banco vetorial como
FAISS, Chroma ou pgvector no lugar do nosso array do NumPy).

Instalação:
    pip install fastembed numpy

Na primeira execução o modelo (~120 MB) é baixado e fica em cache.
Usamos um modelo multilíngue, então ele entende português.
"""

import re

import numpy as np
from fastembed import TextEmbedding

from rag import dividir_em_chunks, montar_prompt

MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def normalizar(vetores: np.ndarray) -> np.ndarray:
    """Vetores de comprimento 1: aí o cosseno vira um simples produto escalar."""
    normas = np.linalg.norm(vetores, axis=1, keepdims=True)
    return vetores / np.where(normas == 0, 1, normas)


class IndiceEmbeddings:
    """Mesma interface do IndiceTFIDF do rag.py: buscar(pergunta, top_k)."""

    def __init__(self, chunks: list[str], modelo: TextEmbedding | None = None):
        """
        Gera o embedding de cada chunk e guarda os vetores normalizados.

        Args:
            chunks: pedaços de texto a indexar.
            modelo: modelo de embeddings já carregado; se None, carrega
                o MODELO padrão (na 1ª vez, baixa ~120 MB e cacheia).
                Reaproveitar um modelo evita recarregá-lo à toa.
        """
        self.chunks = chunks
        self.modelo = modelo or TextEmbedding(model_name=MODELO)
        # Cada chunk vira um vetor de 384 dimensões.
        self.vetores = normalizar(np.array(list(self.modelo.embed(chunks))))

    def embed(self, textos: list[str]) -> np.ndarray:
        """
        Transforma textos em vetores normalizados de 384 dimensões.

        Returns:
            Array de shape (len(textos), 384), com cada linha de
            comprimento 1 (pronto para o cosseno via produto escalar).
        """
        return normalizar(np.array(list(self.modelo.embed(textos))))

    def buscar(self, pergunta: str, top_k: int = 2) -> list[tuple[float, str]]:
        """
        Recupera os chunks semanticamente mais próximos da pergunta.

        Mesma interface do IndiceTFIDF.buscar, mas o score aqui mede
        proximidade de significado: sinônimos pontuam alto mesmo sem
        nenhuma palavra em comum.

        Returns:
            Lista de (score, chunk), do mais ao menos relevante.
        """
        vetor_pergunta = self.embed([pergunta])[0]
        # Similaridade de cosseno com todos os chunks de uma vez.
        scores = self.vetores @ vetor_pergunta
        melhores = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.chunks[i]) for i in melhores]


class RAGEmbeddings:
    """
    RAG com busca semântica (embeddings) e resposta extrativa.

    É a evolução do RAGSimples: só muda a indexação/busca. A geração
    continua simulada; quem troca isso por um LLM real é o
    RAGCompleto, em rag_llm.py.
    """

    def __init__(self, documentos: list[str], limiar: float = 0.25):
        """
        Args:
            documentos: textos completos; são divididos em chunks e
                indexados na construção do objeto.
            limiar: score mínimo para um trecho contar como relevante.
                Embeddings quase nunca dão 0, então o corte do TF-IDF
                (score > 0) vira este limiar.
        """
        chunks = [c for doc in documentos for c in dividir_em_chunks(doc)]
        self.indice = IndiceEmbeddings(chunks)
        # Abaixo deste score, consideramos que nada relevante foi achado.
        # (No TF-IDF o corte era score > 0; embeddings quase nunca dão 0.)
        self.limiar = limiar

    def perguntar(self, pergunta: str, top_k: int = 2,
                  mostrar_prompt: bool = False) -> str:
        """
        Responde usando só os documentos, com busca por significado.

        Args:
            pergunta: a pergunta, em linguagem natural (sinônimos ok!).
            top_k: quantos trechos recuperar como contexto.
            mostrar_prompt: se True, imprime o prompt que um LLM real
                receberia.

        Returns:
            A frase semanticamente mais próxima da pergunta, ou um
            aviso se nenhum trecho passar do limiar.
        """
        resultados = self.indice.buscar(pergunta, top_k)
        trechos = [chunk for score, chunk in resultados if score >= self.limiar]
        if mostrar_prompt:
            print("----- PROMPT ENVIADO AO LLM -----")
            print(montar_prompt(pergunta, trechos))
            print("----------------------------------\n")
        if not trechos:
            return "Não encontrei nada relevante nos documentos."
        return self._responder_semantico(pergunta, trechos)

    def _responder_semantico(self, pergunta: str, trechos: list[str]) -> str:
        """
        Como no rag.py, simulamos a geração de forma extrativa — mas agora
        escolhemos a frase pelo significado (embedding), não por palavras
        em comum. Num RAG real, aqui entraria a chamada ao LLM com o
        prompt montado por montar_prompt().
        """
        frases = [f.strip() for t in trechos
                  for f in re.split(r"(?<=[.!?])\s+", t) if f.strip()]
        vetor_pergunta = self.indice.embed([pergunta])[0]
        scores = self.indice.embed(frases) @ vetor_pergunta
        return frases[int(np.argmax(scores))]


if __name__ == "__main__":
    from rag import IndiceTFIDF

    documentos = [
        "O cachorro é um animal doméstico conhecido pela lealdade ao seu "
        "tutor e pela capacidade de aprender comandos.",
        "A fotossíntese acontece nos cloroplastos das plantas, onde elas "
        "convertem luz solar, água e gás carbônico em glicose e oxigênio.",
        "Python é uma linguagem de programação criada por Guido van Rossum "
        "e lançada em 1991. É conhecida pela sintaxe simples e legível.",
        "A taxa de juros é o custo cobrado pelo banco quando você pega um "
        "empréstimo ou usa o cartão de crédito.",
    ]

    # Perguntas escritas com OUTRAS palavras de propósito: é aqui que o
    # TF-IDF tropeça e os embeddings brilham.
    perguntas = [
        "Qual bicho de estimação é fiel ao dono?",
        "Como as plantas produzem o próprio alimento usando a luz do sol?",
        "Quem inventou a linguagem de programação da cobra?",
        "Quanto custa pegar dinheiro emprestado?",
        "Como faço um bolo de chocolate?",  # não está nos documentos
    ]

    print("Carregando o modelo de embeddings (1ª vez baixa ~120 MB)...\n")
    rag = RAGEmbeddings(documentos)
    indice_tfidf = IndiceTFIDF(documentos)
    print(f"Cada chunk virou um vetor de {rag.indice.vetores.shape[1]} números.\n")

    for pergunta in perguntas:
        score_emb, trecho_emb = rag.indice.buscar(pergunta, top_k=1)[0]
        score_tfidf, trecho_tfidf = indice_tfidf.buscar(pergunta, top_k=1)[0]
        print(f"P: {pergunta}")
        print(f"  embeddings (score {score_emb:.2f}): {trecho_emb[:70]}...")
        print(f"  TF-IDF     (score {score_tfidf:.2f}): {trecho_tfidf[:70]}...")
        print(f"  Resposta: {rag.perguntar(pergunta)}\n")
