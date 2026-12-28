"""
Um "mini LLM" didático: um modelo de linguagem de bigramas.

Um LLM de verdade (GPT, Llama, Muse...) é uma rede neural Transformer
treinada em bilhões de textos. A ideia central, porém, é a mesma deste
arquivo:

    dado o texto até aqui, qual é a probabilidade da próxima palavra?

Aqui aprendemos isso contando pares de palavras (bigramas) num corpus
pequeno. É simples o bastante para você ler inteiro, e mostra os três
ingredientes de qualquer LLM:

1. Tokenização  -> quebrar o texto em pedaços (aqui: palavras)
2. Treinamento  -> aprender probabilidades a partir de exemplos
3. Geração      -> amostrar a próxima palavra, uma de cada vez
"""

import random
import re
from collections import Counter, defaultdict


def tokenizar(texto: str) -> list[str]:
    """Quebra o texto em palavras minúsculas. LLMs reais usam subpalavras."""
    return re.findall(r"[a-zà-ÿ0-9]+|[.!?]", texto.lower())


class MiniLLM:
    """
    Modelo de linguagem de bigramas: prevê a próxima palavra olhando
    apenas a palavra atual.

    É a versão mínima da ideia por trás de um LLM. Um Transformer real
    olha milhares de tokens de contexto e aprende padrões muito mais
    ricos, mas o ciclo treinar -> probabilidades -> amostrar é o mesmo.

    Atributos:
        contagens: contagens[atual][próxima] = nº de vezes que o par
            apareceu no corpus de treino.
        vocabulario: conjunto de todos os tokens já vistos.
    """

    def __init__(self):
        """Cria um modelo vazio; chame treinar() antes de gerar texto."""
        # contagens[palavra_atual][próxima_palavra] = quantas vezes vimos o par
        self.contagens: dict[str, Counter] = defaultdict(Counter)
        self.vocabulario: set[str] = set()

    # ---------- 2. Treinamento ----------
    def treinar(self, corpus: str) -> None:
        """
        Aprende com um texto contando os pares de palavras vizinhas.

        Args:
            corpus: texto de treino. Quanto maior e mais variado, mais
                "fluente" (dentro do possível) fica a geração.
        """
        tokens = tokenizar(corpus)
        self.vocabulario.update(tokens)
        for atual, proxima in zip(tokens, tokens[1:]):
            self.contagens[atual][proxima] += 1

    # ---------- Probabilidades ----------
    def probabilidades(self, palavra: str, temperatura: float = 1.0) -> dict[str, float]:
        """
        P(próxima | palavra), com suavização de Laplace (soma 1 a tudo,
        para nunca dar probabilidade zero ao que não foi visto).

        temperatura < 1: mais previsível | > 1: mais criativo/aleatório
        """
        contagens = self.contagens.get(palavra, Counter())
        total = sum(contagens.values()) + len(self.vocabulario)
        probs = {
            candidata: (contagens.get(candidata, 0) + 1) / total
            for candidata in self.vocabulario
        }
        if temperatura != 1.0:
            ajustadas = {p: prob ** (1 / temperatura) for p, prob in probs.items()}
            soma = sum(ajustadas.values())
            probs = {p: prob / soma for p, prob in ajustadas.items()}
        return probs

    # ---------- 3. Geração ----------
    def gerar(self, inicio: str, max_palavras: int = 30,
              temperatura: float = 0.8, seed: int | None = 42) -> str:
        """
        Gera texto palavra por palavra, amostrando das probabilidades.

        Args:
            inicio: começo do texto (o "prompt"). Se vazio, começa de
                uma palavra aleatória do vocabulário.
            max_palavras: limite de palavras geradas; para antes se
                sortear uma pontuação final (. ! ?).
            temperatura: < 1 deixa a escolha mais previsível;
                > 1, mais aleatória. É o mesmo parâmetro das APIs de LLM.
            seed: semente do sorteio, para resultados reproduzíveis.
                Use None para variar a cada chamada.

        Returns:
            O texto gerado, incluindo o início, com a primeira letra
            maiúscula.
        """
        rng = random.Random(seed)
        tokens = tokenizar(inicio)
        if not tokens:
            tokens = [rng.choice(sorted(self.vocabulario))]

        for _ in range(max_palavras):
            probs = self.probabilidades(tokens[-1], temperatura)
            palavras, pesos = zip(*probs.items())
            proxima = rng.choices(palavras, weights=pesos)[0]
            tokens.append(proxima)
            if proxima in ".!?":
                break

        texto = " ".join(tokens)
        return re.sub(r" ([.!?])", r"\1", texto).capitalize()


if __name__ == "__main__":
    corpus = """
    o gato dorme no sofá. o gato acorda e come ração. o cachorro corre
    no parque. o cachorro dorme na cama. o gato corre no parque e o
    cachorro come ração. o gato dorme na cama. o cachorro acorda e corre.
    """
    llm = MiniLLM()
    llm.treinar(corpus)

    print("Probabilidades depois de 'o gato':")
    for palavra, prob in sorted(
        llm.probabilidades("gato").items(), key=lambda x: -x[1]
    )[:5]:
        print(f"  {palavra!r}: {prob:.1%}")

    print("\nTexto gerado:")
    for temperatura in (0.3, 1.0, 1.8):
        print(f"  temp={temperatura}: {llm.gerar('o gato', temperatura=temperatura)}")
