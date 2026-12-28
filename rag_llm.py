"""
RAG completo: embeddings reais (rag_embeddings.py) + LLM real via API.

Agora as 4 etapas são as de um sistema de produção:
1. Chunking    -> dividir_em_chunks()          (rag.py)
2. Indexação   -> embeddings multilíngues      (rag_embeddings.py)
3. Busca       -> similaridade de cosseno      (rag_embeddings.py)
4. Geração     -> LLM lendo o contexto no prompt  <-- NOVO, este arquivo

O cliente usa o formato "OpenAI-compatible" (POST /chat/completions),
que virou o padrão de fato: funciona com OpenAI, Groq, OpenRouter,
Gemini (endpoint compatível), Ollama e LM Studio locais, etc.
Só mudam as variáveis de ambiente — nenhum SDK necessário, só urllib.

Configuração (variáveis de ambiente, nunca a chave no código!):

    # OpenAI (padrão)
    export LLM_API_KEY="sk-..."
    export LLM_MODEL="gpt-6-luna"            # opcional, este é o padrão

    # Groq (exemplo)
    export LLM_API_KEY="gsk_..."
    export LLM_BASE_URL="https://api.groq.com/openai/v1"
    export LLM_MODEL="llama-3.3-70b-versatile"

    # Ollama local (sem chave, sem custo) — ou simplesmente:
    python3 rag_llm.py --ollama                 # usa llama3.2:3b
    python3 rag_llm.py --ollama qwen3:4b        # outro modelo local

Uso:
    pip install -r requirements.txt
    python3 rag_llm.py
"""

import argparse
import json
import os
import urllib.error
import urllib.request

from rag import montar_prompt
from rag_embeddings import RAGEmbeddings


class ClienteLLM:
    """Cliente mínimo para qualquer API compatível com a da OpenAI."""

    def __init__(self, api_key: str | None = None,
                 base_url: str | None = None, modelo: str | None = None,
                 timeout: float | None = None):
        """
        Configura o cliente. Qualquer parâmetro omitido vem da variável
        de ambiente correspondente (LLM_API_KEY, LLM_BASE_URL,
        LLM_MODEL, LLM_TIMEOUT).

        Args:
            api_key: chave da API. Nunca escreva a chave no código;
                prefira a variável de ambiente. Pode ser "" para um
                servidor local sem autenticação (Ollama, LM Studio).
            base_url: endereço base da API compatível com a OpenAI,
                ex.: "https://api.openai.com/v1" ou
                "http://localhost:11434/v1" (Ollama).
            modelo: nome do modelo, ex.: "gpt-6-luna" ou "llama3.2:3b".
            timeout: segundos de espera por resposta. O padrão é 300 s
                para localhost (modelo local em CPU é lento) e 60 s
                para APIs remotas.
        """
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY")
        self.base_url = (base_url or os.environ.get(
            "LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.modelo = modelo or os.environ.get("LLM_MODEL", "gpt-6-luna")
        # Modelo local em CPU pode demorar: 5 min de paciência por padrão
        # no localhost, 60 s numa API remota.
        eh_local = "localhost" in self.base_url or "127.0.0.1" in self.base_url
        self.timeout = timeout or float(os.environ.get(
            "LLM_TIMEOUT", "300" if eh_local else "60"))

    def gerar(self, prompt: str) -> str:
        """
        Envia o prompt ao LLM e devolve o texto da resposta.

        A instrução de sistema manda responder só com base no contexto
        e citar as fontes — a principal defesa contra alucinação num RAG.

        Args:
            prompt: texto completo, já com contexto e pergunta
                (veja montar_prompt em rag.py).

        Returns:
            O texto gerado pelo modelo, sem espaços nas pontas.

        Raises:
            RuntimeError: se a API responder com erro (chave, modelo ou
                base_url errados) ou estiver inalcançável (ex.: Ollama
                desligado).
        """
        corpo = json.dumps({
            "model": self.modelo,
            "messages": [
                {"role": "system",
                 "content": "Você responde perguntas usando apenas o contexto "
                            "fornecido, em português, citando as fontes como "
                            "[1], [2]. Se o contexto não tiver a resposta, "
                            "diga que não sabe."},
                {"role": "user", "content": prompt},
            ],
            # Sem "temperature": modelos de raciocínio atuais rejeitam
            # valores diferentes do padrão. Payload mínimo = mais compatível.
        }).encode()

        requisicao = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=corpo,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"}
                   if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(requisicao, timeout=self.timeout) as resposta:
                dados = json.load(resposta)
        except urllib.error.HTTPError as erro:
            detalhe = erro.read().decode(errors="replace")[:300]
            raise RuntimeError(
                f"A API respondeu {erro.code}. Verifique chave, modelo "
                f"({self.modelo}) e base_url ({self.base_url}).\n{detalhe}"
            ) from erro
        except urllib.error.URLError as erro:
            raise RuntimeError(
                f"Não consegui alcançar {self.base_url}: {erro.reason}. "
                "Se for Ollama/LM Studio, ele está rodando?"
            ) from erro

        return dados["choices"][0]["message"]["content"].strip()


class RAGCompleto(RAGEmbeddings):
    """O RAGEmbeddings, mas a geração é um LLM de verdade."""

    def __init__(self, documentos: list[str], cliente: ClienteLLM | None = None,
                 **kwargs):
        """
        Args:
            documentos: textos completos a indexar.
            cliente: cliente do LLM já configurado; se None, cria um
                ClienteLLM a partir das variáveis de ambiente.
            **kwargs: repassados ao RAGEmbeddings (ex.: limiar).
        """
        super().__init__(documentos, **kwargs)
        self.cliente = cliente or ClienteLLM()

    def perguntar(self, pergunta: str, top_k: int = 3,
                  mostrar_prompt: bool = False) -> str:
        """
        Responde com um LLM de verdade, baseado nos documentos.

        Pipeline: busca semântica -> monta o prompt com os trechos ->
        LLM gera a resposta citando as fontes. Se nenhum trecho passar
        do limiar, o LLM nem é chamado (economiza custo e evita
        invenção sem base).

        Args:
            pergunta: a pergunta, em linguagem natural.
            top_k: quantos trechos entram no contexto do prompt.
            mostrar_prompt: se True, imprime o prompt enviado ao LLM.

        Returns:
            A resposta do modelo seguida das fontes utilizadas, ou um
            aviso de que nada relevante foi encontrado.
        """
        resultados = self.indice.buscar(pergunta, top_k)
        trechos = [chunk for score, chunk in resultados if score >= self.limiar]

        # Sem trecho relevante, nem chamamos o LLM: economiza custo e
        # evita que ele invente uma resposta sem base nos documentos.
        if not trechos:
            return "Não encontrei nada relevante nos documentos."

        prompt = montar_prompt(pergunta, trechos)
        if mostrar_prompt:
            print("----- PROMPT ENVIADO AO LLM -----")
            print(prompt)
            print("----------------------------------\n")

        resposta = self.cliente.gerar(prompt)
        fontes = "\n".join(f"[{i + 1}] {t[:80]}..." for i, t in enumerate(trechos))
        return f"{resposta}\n\nFontes:\n{fontes}"


if __name__ == "__main__":
    documentos = [
        "O cachorro é um animal doméstico conhecido pela lealdade ao seu "
        "tutor e pela capacidade de aprender comandos. Em média, vive de "
        "10 a 13 anos, dependendo da raça e dos cuidados.",
        "A fotossíntese acontece nos cloroplastos das plantas, onde elas "
        "convertem luz solar, água e gás carbônico em glicose e oxigênio.",
        "Python é uma linguagem de programação criada por Guido van Rossum "
        "e lançada em 1991. É conhecida pela sintaxe simples e legível.",
        "A taxa de juros é o custo cobrado pelo banco quando você pega um "
        "empréstimo ou usa o cartão de crédito.",
    ]

    parser = argparse.ArgumentParser(description="RAG com LLM real")
    parser.add_argument(
        "--ollama", nargs="?", const="llama3.2:3b", metavar="MODELO",
        help="usa um modelo local via Ollama (padrão: llama3.2:3b)")
    args = parser.parse_args()

    if args.ollama:
        cliente = ClienteLLM(api_key="", base_url="http://localhost:11434/v1",
                             modelo=args.ollama)
    else:
        cliente = ClienteLLM()
    eh_local = "localhost" in cliente.base_url or "127.0.0.1" in cliente.base_url
    if not cliente.api_key and not eh_local:
        raise SystemExit(
            "Falta a chave da API. Configure e rode de novo:\n\n"
            '  export LLM_API_KEY="sua-chave"\n'
            "  python3 rag_llm.py\n\n"
            "Sem chave? Use um modelo local com Ollama:\n"
            "  ollama pull llama3.2:3b\n"
            "  python3 rag_llm.py --ollama"
        )

    print(f"Modelo: {cliente.modelo} em {cliente.base_url}\n")
    rag = RAGCompleto(documentos, cliente=cliente)

    for pergunta in [
        # Exige juntar duas informações do mesmo documento:
        "Qual bicho de estimação é fiel ao dono e quanto tempo ele vive?",
        "Quem inventou a linguagem de programação da cobra?",
        "Como faço um bolo de chocolate?",  # fora dos documentos
    ]:
        print(f"P: {pergunta}")
        print(f"R: {rag.perguntar(pergunta)}\n")
