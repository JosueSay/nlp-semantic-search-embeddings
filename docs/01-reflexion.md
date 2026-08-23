# Reflexión Laboratorio 2

- [Enlace a repositorio](https://github.com/JosueSay/nlp-semantic-search-embeddings)

El corpus se escribió primero sin tildes y luego se volvió a ejecutar con la ortografía completa, dejando el resto del código igual. Las comparaciones "antes" y "después" que aparecen abajo se refieren a esas dos corridas.

## Preguntas

**¿En qué consulta funcionó mejor la búsqueda semántica?**

**Respuesta:**

En "el aparato no me dio el dinero pero sí me lo descontaron", que recuperó "El cajero no entregó el efectivo pero el monto fue debitado de mi cuenta" con 0.7375 sin compartir palabras de contenido: resolvió aparato→cajero, dinero→efectivo y descontaron→debitado. El baseline acertó lo mismo apoyándose en "el", "no" y "pero": por casualidad.

**¿En qué consulta funcionó mejor la búsqueda por palabras clave?**

**Respuesta:**

En "estado de cuenta de los últimos meses", con score 6 frente a un segundo lugar de 2. Ante terminología literal el baseline iguala al semántico a costo cero y además justifica su decisión enumerando las coincidencias.

**¿Qué resultado fue inesperado?**

**Respuesta:**

Que acentuar el corpus cambiara el ranking. En "intento de estafa que llegó a mi bandeja de entrada" el correo sospechoso pasó de segundo (0.5460) a primero (0.6150), y el problema de acceso que ganaba salió del top-3. En la consulta del plástico, el NIP entró al top-3. Mismo modelo, solo ortografía.

**¿Qué limitaciones observó en el modelo de embeddings?**

**Respuesta:**

No se abstiene: en "olvidé la clave secreta de mi plástico" entrega un top-1 equivocado con 0.4678 en lugar de callar. Y se apoya en el solapamiento léxico: "ahorros" arrastró la cuenta de ahorro de un menor (0.6259) sobre el depósito a plazo fijo (0.5780), pese a ser otra intención.

**¿Cómo mejoraría el corpus o el método de recuperación?**

**Respuesta:**

Un umbral absoluto no sirve aquí: los top-1 equivocados puntúan entre 0.46 y 0.68. Usaría el margen entre top-1 y top-2, que bajo 0.05 marca las dos consultas fallidas a costa de una falsa alarma. Al corpus le insertaría el vocabulario coloquial ausente, plástico o billetera, dentro de oraciones existentes.
