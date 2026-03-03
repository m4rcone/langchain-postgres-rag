"""Chat interface for RAG system."""

import sys
from typing import Optional

from search import search_prompt
from config import validate_environment

EXIT_COMMANDS = {"sair", "exit", "quit"}


def _get_response(question: str) -> Optional[str]:
    try:
        response = search_prompt(question)
        return response.content

    except ValueError as e:
        print(f"Erro ao processar a pergunta: {e}\n")
        return None
    except Exception as e:
        print(f"Erro ao processar a pergunta. Tente novamente.\n")
        return None


def _print_welcome() -> None:
    print("\n" + "=" * 60)
    print("Bem-vindo ao Chat RAG com PostgreSQL!")
    print("=" * 60)
    print("• Você pode fazer perguntas sobre o conteúdo do PDF ingerido.")
    print("• Digite 'sair' para encerrar.\n")


def main() -> None:
    try:
        validate_environment()
    except ValueError as e:
        print(f"❌ Erro de configuração: {e}")
        sys.exit(1)

    _print_welcome()

    while True:
        try:
            user_question = input("Pergunta: ").strip()

            if user_question.lower() in EXIT_COMMANDS:
                print("\nEncerrando o chat. Até mais!")
                break

            response = _get_response(user_question)
            if response:
                print(f"Resposta: {response}\n")

        except KeyboardInterrupt:
            print("\n\nEncerrando o chat. Até mais!")
            break
        except Exception as e:
            print("Erro inesperado. Tente novamente.\n")


if __name__ == "__main__":
    main()
