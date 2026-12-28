"""
Um RAG simples: Retrieval-Augmented Generation (geração aumentada por busca).

Problema que o RAG resolve: um LLM só sabe o que viu no treinamento.
Se a resposta está nos SEUS documentos, primeiro buscamos os trechos
relevantes e só depois pedimos ao LLM para responder usando esse contexto.

Pipeline (as 4 etapas clássicas):
1. Chunking   -> quebrar os documentos em pedaços pequenos
2. Indexação  -> transformar cada pedaço num vetor (aqui: TF-IDF;
                 em produção: embeddings de um modelo neural)
3. Busca      -> achar os pedaços mais parecidos com a pergunta
                 (similaridade de cosseno)
4. Geração    -> montar um prompt com contexto + pergunta e gerar a resposta

Sem dependências: só biblioteca padrão do Python.
"""

import math
import re
from collections import Counter

from llm import tokenizar

# Palavras tão comuns que não ajudam a distinguir documentos.
STOPWORDS = {
    "a", "o", "e", "de", "do", "da", "em", "no", "na", "um", "uma",
    "é", "que", "como", "qual", "quem", "onde", "quando", "foi", "ele",
    "ela", "seu", "sua", "por", "para", "com", "os", "as", "dos", "das",
    "ao", "aos", "pelo", "pela", "pelos", "pelas", "num", "numa",
}


def tokenizar_conteudo(texto: str) -> list[str]:
    """
    Tokeniza removendo stopwords e pontuação.

    Para busca, palavras como "de", "o" e "qual" aparecem em todo
    documento e só atrapalham: elas fariam qualquer pergunta "combinar"
    com qualquer texto. Ficamos só com as palavras de conteúdo.
    """
    return [t for t in tokenizar(texto) if t not in STOPWORDS and t not in ".!?"]


# ---------- 1. Chunking ----------
def dividir_em_chunks(texto: str, tamanho: int = 40) -> list[str]:
    """Quebra o texto em pedaços de ~`tamanho` palavras."""
    palavras = texto.split()
    return [
        " ".join(palavras[i:i + tamanho])
        for i in range(0, len(palavras), tamanho)
    ]


# ---------- 2. Indexação (TF-IDF) ----------
class IndiceTFIDF:
    """
    TF-IDF dá peso alto a palavras frequentes num chunk mas raras no
    conjunto todo (ex.: "fotossíntese"), e peso baixo a palavras comuns
    (ex.: "de", "o"). Cada chunk vira um vetor esparso {palavra: peso}.
    """

    def __init__(self, chunks: list[str]):
        """
        Indexa os chunks: calcula o IDF de cada palavra e o vetor
        TF-IDF de cada chunk.

        Args:
            chunks: pedaços de texto a indexar (veja dividir_em_chunks).
        """
        self.chunks = chunks
        documentos = [Counter(tokenizar_conteudo(c)) for c in chunks]

        # IDF: em quantos chunks cada palavra aparece
        n = len(chunks)
        df = Counter()
        for doc in documentos:
            df.update(doc.keys())
        self.idf = {p: math.log((n + 1) / (qtd + 1)) + 1 for p, qtd in df.items()}

        self.vetores = [self._vetorizar(doc) for doc in documentos]

    def _vetorizar(self, contagens: Counter) -> dict[str, float]:
        """
        Converte contagens de palavras num vetor TF-IDF esparso.

        TF (frequência no texto) x IDF (raridade no conjunto): palavras
        frequentes aqui, mas raras nos outros chunks, ganham peso alto.
        """
        total = sum(contagens.values()) or 1
        return {
            palavra: (qtd / total) * self.idf.get(palavra, 1.0)
            for palavra, qtd in contagens.items()
        }

    # ---------- 3. Busca (similaridade de cosseno) ----------
    def buscar(self, pergunta: str, top_k: int = 2) -> list[tuple[float, str]]:
        """
        Recupera os chunks mais parecidos com a pergunta.

        Args:
            pergunta: texto da pergunta, em linguagem natural.
            top_k: quantos chunks devolver, do mais ao menos relevante.

        Returns:
            Lista de (score, chunk), com score de cosseno entre 0 e 1.
            Score 0 significa: nenhuma palavra em comum.
        """
        vetor_pergunta = self._vetorizar(Counter(tokenizar_conteudo(pergunta)))

        def cosseno(a: dict, b: dict) -> float:
            """Similaridade de cosseno entre dois vetores esparsos (0 a 1)."""
            comuns = set(a) & set(b)
            produto = sum(a[p] * b[p] for p in comuns)
            norma_a = math.sqrt(sum(v * v for v in a.values()))
            norma_b = math.sqrt(sum(v * v for v in b.values()))
            return produto / (norma_a * norma_b) if norma_a and norma_b else 0.0

        pontuados = [
            (cosseno(vetor_pergunta, vetor), chunk)
            for vetor, chunk in zip(self.vetores, self.chunks)
        ]
        return sorted(pontuados, reverse=True)[:top_k]


# ---------- 4. Geração ----------
def montar_prompt(pergunta: str, trechos: list[str]) -> str:
    """É isto que seria enviado a um LLM de verdade."""
    contexto = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(trechos))
    return (
        "Responda à pergunta usando apenas o contexto abaixo. "
        "Se a resposta não estiver no contexto, diga que não sabe.\n\n"
        f"Contexto:\n{contexto}\n\nPergunta: {pergunta}\nResposta:"
    )


def responder_extrativo(pergunta: str, trechos: list[str]) -> str:
    """
    Nosso MiniLLM é fraco demais para 'ler e responder', então aqui
    simulamos a etapa de geração devolvendo a frase do contexto mais
    parecida com a pergunta. Num RAG real, esta função seria uma
    chamada de API, ex.:

        resposta = cliente_llm.gerar(montar_prompt(pergunta, trechos))
    """
    palavras_pergunta = set(tokenizar_conteudo(pergunta))
    frases = [f.strip() for t in trechos for f in re.split(r"(?<=[.!?])\s+", t) if f.strip()]
    if not frases:
        return "Não encontrei nada relevante nos documentos."
    melhor = max(frases, key=lambda f: len(palavras_pergunta & set(tokenizar_conteudo(f))))
    return melhor


class RAGSimples:
    """
    RAG didático com TF-IDF: busca os trechos relevantes e responde
    de forma extrativa (veja responder_extrativo).

    Uso:
        rag = RAGSimples(["documento 1...", "documento 2..."])
        print(rag.perguntar("o que dizem os documentos sobre X?"))
    """

    def __init__(self, documentos: list[str]):
        """
        Args:
            documentos: textos completos; são divididos em chunks e
                indexados na construção do objeto.
        """
        chunks = [c for doc in documentos for c in dividir_em_chunks(doc)]
        self.indice = IndiceTFIDF(chunks)

    def perguntar(self, pergunta: str, top_k: int = 2, mostrar_prompt: bool = False) -> str:
        """
        Responde a uma pergunta usando só os documentos indexados.

        Args:
            pergunta: a pergunta, em linguagem natural.
            top_k: quantos trechos recuperar como contexto.
            mostrar_prompt: se True, imprime o prompt que seria enviado
                a um LLM de verdade (ótimo para estudar o pipeline).

        Returns:
            A frase mais relevante dos documentos, ou um aviso de que
            nada relevante foi encontrado.
        """
        resultados = self.indice.buscar(pergunta, top_k)
        trechos = [chunk for score, chunk in resultados if score > 0]
        if mostrar_prompt:
            print("----- PROMPT ENVIADO AO LLM -----")
            print(montar_prompt(pergunta, trechos))
            print("----------------------------------\n")
        if not trechos:
            return "Não encontrei nada relevante nos documentos."
        return responder_extrativo(pergunta, trechos)


if __name__ == "__main__":
    documentos = [
        "A fotossíntese acontece nos cloroplastos das plantas, onde elas convertem "
        "luz solar, água e gás carbônico em glicose e oxigênio.",
        "O Brasil é o maior país da América do Sul e sua capital é Brasília, "
        "inaugurada em 1960. O idioma oficial do Brasil é o português.",
        "Python é uma linguagem de programação criada por Guido van Rossum e "
        "lançada em 1991. É conhecida pela sintaxe simples e legível.",
    ]
    rag = RAGSimples(documentos)

    for pergunta in [
        "Quem criou o Python e quando ele foi lançado?",
        "Onde acontece a fotossíntese?",
        "Qual é a capital do Brasil?",
        "Como faço um bolo de chocolate?",  # não está nos documentos
    ]:
        print(f"P: {pergunta}")
        print(f"R: {rag.perguntar(pergunta)}\n")

    print("Exemplo do prompt que um LLM real receberia:\n")
    rag.perguntar("Quem criou o Python?", mostrar_prompt=True)
