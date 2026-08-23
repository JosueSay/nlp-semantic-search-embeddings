"""
CC3103 - Procesamiento de Lenguaje Natural
Laboratorio 2: Motor de Busqueda Semantica

GUIA PARA ESTUDIANTES

Objetivos:
- Generar embeddings de oraciones usando un modelo local de Hugging Face.
- Calcular similitud coseno entre una consulta y un corpus.
- Devolver resultados top-k.
- Comparar busqueda semantica contra busqueda por palabras clave.

Instalacion requerida:
    pip install sentence-transformers numpy scikit-learn

Ejecutar:
    python laboratorio_2_busqueda_semantica_guia.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import re

import numpy as np


MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

try:
    RAIZ_PROYECTO = Path(__file__).resolve().parent
except NameError:
    RAIZ_PROYECTO = Path.cwd()

# Carpeta local donde se guardan los pesos descargados de Hugging Face.
DIRECTORIO_MODELOS = RAIZ_PROYECTO / "models"


# -----------------------------------------------------------------------------
# 1. Corpus De Prueba
# -----------------------------------------------------------------------------

# Dominio: servicios bancarios (atencion al cliente).
CORPUS = [
    # Tarjetas
    "Mi tarjeta de crédito fue rechazada al pagar en el supermercado.",
    "No recuerdo el NIP de mi tarjeta de débito.",
    "Necesito reportar el robo de mi tarjeta y bloquearla de inmediato.",
    "Solicito un aumento del límite de crédito de mi tarjeta.",
    "La tarjeta se quedó atrapada dentro del cajero automático.",

    # Acceso y seguridad
    "No puedo ingresar a la banca en línea desde mi computadora.",
    "El sistema me obliga a restablecer mi clave de acceso cada mes.",
    "Recibí un correo sospechoso que solicita mis datos bancarios.",
    "Deseo activar la autenticación de dos factores en mi cuenta.",
    "Alguien realizó compras que yo no autoricé con mi cuenta.",

    # Transferencias y pagos
    "La transferencia a otro banco aparece como pendiente desde ayer.",
    "Necesito enviar dinero a una cuenta en el extranjero.",
    "Quiero programar el pago automático de la factura de electricidad.",
    "Me cobraron dos veces la misma compra en línea.",
    "El cajero no entregó el efectivo pero el monto fue debitado de mi cuenta.",

    # Cuentas
    "Quiero abrir una cuenta de ahorro para mi hijo menor de edad.",
    "Solicito el estado de cuenta de los últimos tres meses.",
    "¿Cuál es el saldo disponible en mi cuenta monetaria?",
    "Deseo cerrar mi cuenta y retirar el saldo restante.",
    "Necesito actualizar mi número de teléfono en los registros del banco.",

    # Prestamos
    "Quiero conocer la tasa de interés de un préstamo personal.",
    "¿Cuánto debo pagar este mes por mi crédito hipotecario?",
    "Solicito refinanciar la deuda de mi préstamo vehicular.",

    # Inversiones
    "Me interesa colocar mis fondos en un depósito a plazo fijo.",
    "¿Cuál es el rendimiento anual de los fondos de inversión?",

    # Canales de atencion
    "La aplicación móvil del banco se cierra al abrir el menú principal.",
    "¿Qué agencias bancarias atienden los sábados por la mañana?",

    # Distractores fuera de dominio
    "La cafetería del edificio corporativo cambió su horario de atención.",
    "El clima estará lluvioso durante toda la tarde.",
]


# Consultas de prueba.
CONSULTAS = [
    "olvidé la clave secreta de mi plástico",
    "me robaron la billetera con todo adentro",
    "el aparato no me dio el dinero pero sí me lo descontaron",
    "quiero que mis ahorros generen ganancias",
    "intento de estafa que llegó a mi bandeja de entrada",
    "cuánto me falta por pagar de la casa",
    "estado de cuenta de los últimos meses",
    "aumento de límite de crédito",
]


# -----------------------------------------------------------------------------
# 2. Utilidades De Instalacion
# -----------------------------------------------------------------------------

def cargar_modelo(nombre_modelo: str, directorio_cache: Path = DIRECTORIO_MODELOS):
    """Carga un modelo de sentence-transformers.

    Los pesos se descargan en directorio_cache (por defecto models/) en lugar
    de la cache global del usuario, para que el modelo viva junto al proyecto
    y se pueda borrar sin afectar otros entornos.

    La descarga solo ocurre la primera vez; despues el modelo se lee del disco.

    Si la dependencia no esta instalada, muestra una instruccion clara.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        mensaje = (
            "No se encontro la libreria 'sentence-transformers'.\n"
            "Instale las dependencias con:\n\n"
            "    pip install sentence-transformers numpy scikit-learn\n\n"
            "Si usa Google Colab:\n\n"
            "    !pip install sentence-transformers numpy scikit-learn\n"
        )
        raise SystemExit(mensaje) from exc

    directorio_cache.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(nombre_modelo, cache_folder=str(directorio_cache))


# -----------------------------------------------------------------------------
# 3. Embeddings
# -----------------------------------------------------------------------------

def generar_embeddings(modelo, textos: list[str]) -> np.ndarray:
    """Genera embeddings para una lista de textos.

    normalize_embeddings=True permite que el producto punto sea equivalente
    a similitud coseno para muchos usos practicos.
    """
    embeddings = modelo.encode(textos, normalize_embeddings=True)
    return np.asarray(embeddings)


# -----------------------------------------------------------------------------
# 4. Similitud Coseno Y Ranking
# -----------------------------------------------------------------------------

def similitud_coseno(embedding_consulta: np.ndarray, embeddings_corpus: np.ndarray) -> np.ndarray:
    """Calcula similitud coseno entre una consulta y todos los documentos.

    Como los embeddings estan normalizados, el producto punto equivale a la
    similitud coseno.
    """
    return embeddings_corpus @ embedding_consulta


def buscar_semanticamente(
    consulta: str,
    corpus: list[str],
    embeddings_corpus: np.ndarray,
    modelo,
    top_k: int = 3,
) -> list[dict]:
    """Devuelve los top-k textos semanticamente mas similares a la consulta."""
    embedding_consulta = generar_embeddings(modelo, [consulta])[0]
    puntajes = similitud_coseno(embedding_consulta, embeddings_corpus)

    indices_ordenados = np.argsort(puntajes)[::-1][:top_k]

    resultados = []
    for posicion, indice in enumerate(indices_ordenados, start=1):
        resultados.append({
            "rank": posicion,
            "indice": int(indice),
            "texto": corpus[indice],
            "score": float(puntajes[indice]),
        })

    return resultados


# -----------------------------------------------------------------------------
# 5. Busqueda Por Palabras Clave
# -----------------------------------------------------------------------------

def tokenizar_simple(texto: str) -> set[str]:
    """Tokeniza texto para una busqueda por palabras clave simple."""
    return set(re.findall(r"\b\w+\b", texto.lower()))


def buscar_por_palabras_clave(consulta: str, corpus: list[str], top_k: int = 3) -> list[dict]:
    """Busca textos por cantidad de palabras compartidas con la consulta.

    Esta implementacion es intencionalmente simple para compararla contra
    busqueda semantica.
    """
    tokens_consulta = tokenizar_simple(consulta)
    resultados = []

    for indice, texto in enumerate(corpus):
        tokens_texto = tokenizar_simple(texto)
        coincidencias = tokens_consulta.intersection(tokens_texto)
        score = len(coincidencias)

        resultados.append({
            "indice": indice,
            "texto": texto,
            "score": score,
            "coincidencias": sorted(coincidencias),
        })

    resultados.sort(key=lambda item: item["score"], reverse=True)
    return resultados[:top_k]


# -----------------------------------------------------------------------------
# 6. Impresion De Resultados
# -----------------------------------------------------------------------------

def imprimir_resultados_semanticos(consulta: str, resultados: Iterable[dict]) -> None:
    print("\nBusqueda semantica")
    print(f"Consulta: {consulta}")

    for resultado in resultados:
        print(
            f"  {resultado['rank']}. "
            f"score={resultado['score']:.4f} | "
            f"{resultado['texto']}"
        )


def imprimir_resultados_keyword(consulta: str, resultados: Iterable[dict]) -> None:
    print("\nBusqueda por palabras clave")
    print(f"Consulta: {consulta}")

    for posicion, resultado in enumerate(resultados, start=1):
        coincidencias = ", ".join(resultado["coincidencias"]) or "sin coincidencias"
        print(
            f"  {posicion}. "
            f"score={resultado['score']} | "
            f"coincidencias={coincidencias} | "
            f"{resultado['texto']}"
        )


def comparar_busquedas(
    consulta: str,
    corpus: list[str],
    embeddings_corpus: np.ndarray,
    modelo,
    top_k: int = 3,
) -> None:
    """Imprime busqueda semantica y keyword search para una consulta."""
    print("=" * 100)
    print(f"CONSULTA: {consulta}")
    print("=" * 100)

    resultados_semanticos = buscar_semanticamente(
        consulta=consulta,
        corpus=corpus,
        embeddings_corpus=embeddings_corpus,
        modelo=modelo,
        top_k=top_k,
    )
    resultados_keyword = buscar_por_palabras_clave(consulta, corpus, top_k=top_k)

    imprimir_resultados_semanticos(consulta, resultados_semanticos)
    imprimir_resultados_keyword(consulta, resultados_keyword)
    print()

# -----------------------------------------------------------------------------
# 7. Programa Principal
# -----------------------------------------------------------------------------

def main() -> None:
    print("Cargando modelo de embeddings...")
    print(f"Cache local del modelo: {DIRECTORIO_MODELOS}")
    modelo = cargar_modelo(MODELO_EMBEDDINGS)

    print("Generando embeddings del corpus...")
    embeddings_corpus = generar_embeddings(modelo, CORPUS)

    print(f"Corpus: {len(CORPUS)} oraciones")
    print(f"Dimension de embeddings: {embeddings_corpus.shape[1]}")

    for consulta in CONSULTAS:
        comparar_busquedas(
            consulta=consulta,
            corpus=CORPUS,
            embeddings_corpus=embeddings_corpus,
            modelo=modelo,
            top_k=3,
        )


if __name__ == "__main__":
    main()
