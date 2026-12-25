# ShaderHub v2: plan

> Los 51 shaders públicos de la v1 ya se ejecutan en la v2. Lo siguiente: modelos 3D propios.
> La app actual está intacta en `legacy/`.
> Mockups: en `design/mockups/` (solo en local, fuera de git), y en un lienzo privado: https://claude.ai/artifact/4N9wccMVSaFgdt8yGwNN9C

## La idea

Un taller para ver cómo funciona un shader por dentro: escribirlo, inspeccionarlo, aplicarlo a un modelo y aprender por el camino. No competimos con nadie; una idea entra si mola.

---

## 1. Decisiones

Cerradas el 24-12-2026.

| # | Tema | Decisión |
|---|---|---|
| D1 | Lenguaje y build | TypeScript + Vite |
| D2 | UI | React + shadcn/ui (con Tailwind) siempre que se pueda. Sin LexGUI |
| D3 | Editor de código | CodeMirror 6 |
| D4 | Backends | Paridad WebGPU (WGSL) y WebGL2 (GLSL) en todo lo posible. Lo que WebGL no pueda hacer se avisa en la interfaz |
| D5 | Datos | Seguir en Appwrite, con un formato v2 que sepa leer el v1. Por ahora v2 **solo lee**; antes de escribir nada se habla |
| D6 | Publicación | v2 en [shaderhub-next.pages.dev](https://shaderhub-next.pages.dev), un proyecto de Cloudflare Pages aparte que compila `refactor`; `main` sigue sirviendo la v1 hasta el cambio |
| D7 | Idioma | Todo en inglés: web, lecciones, código, comentarios, README, docs y commits. Solo este documento va en castellano |
| D8 | Tema | Claro y oscuro desde el primer componente |
| D9 | Editor | Preview a la izquierda y código a la derecha, con un ajuste para invertirlo |
| D10 | Shader ajeno | Se abre en el mismo editor, con detalles y comentarios en pestañas |

**Por qué CodeMirror y no Monaco** (el que usa `unity-to-glsl`): las lecciones llevan varios editores en la misma página, pesa bastante menos, va mejor en móvil y permite incrustar marcas y valores entre las líneas, justo lo que pide el debug visual. A cambio hay que buscar o escribir el resaltado de WGSL.

### Lo que WebGL2 no puede hacer
- Pases Compute, y con ellos `#workgroup_count`, `#dispatch_once` y `#storage`
- Storage buffers y texturas de escritura

En un proyecto GLSL esas opciones aparecen desactivadas con el motivo. Image, Buffer, Common, Mesh, Volume, canales, uniforms propios y debug visual van en los dos.

### Por hacer
- [x] Publicar la v2 en `shaderhub-next.pages.dev`
- [ ] Subdominio propio para Appwrite antes del cambio: sin él, algunos navegadores bloquean la cookie de sesión y el SDK la guarda en `localStorage`
- [x] Dar de alta `shaderhub-next.pages.dev` como plataforma en Appwrite: Explore ya carga en la web publicada

---

## 2. Arquitectura

```
src/
  engine/    Pases, recursos, compilación y debug. No sabe nada de React.
    webgpu/  Backend WGSL
    webgl/   Backend GLSL
  format/    Formato de proyecto v2, lectura del v1 e importador de Unity.
  data/      Appwrite: cuentas, shaders, interacciones, archivos.
  editor/    Editor de código, uniforms, canales, inspector.
  components/ Componentes de shadcn/ui y propios.
  pages/     Home, explorar, editor, perfil, lecciones, embed.
  lessons/   Contenido de las lecciones, como datos.
  docs/      Guía y changelog.
  snippets/  Biblioteca de funciones: código, demos, panel y página.
  unity/     Diálogo para importar de Unity, y sus ejemplos.
```

- **El motor no depende de la UI.** Editor, previews, embeds y lecciones usan el mismo. Hoy el embed duplica su propio bucle.
- **Una interfaz común para los dos backends.** Cada uno declara lo que soporta, y la UI lo consulta para activar o desactivar opciones.
- **Todos los pases escriben en una textura**, y la pantalla solo muestra una de ellas. Así ver un buffer, inspeccionar un píxel o depurar una variable es el mismo mecanismo.
- **Los errores guardan su origen** (pase y línea), también los que vienen de Common.

---

## 3. Lo que ya existe y hay que rehacer

### Motor
- [x] Pases Image, Buffer (con feedback) y Common
- [x] Pase Compute (solo WGSL: WebGL no tiene)
- [x] Pase Volume: rellena una textura 3D de 32, 64 o 128 voxels por lado, que los demás leen con `texture_3d` o `sampler3D`. Con memoria, y si nada cambia se calcula una sola vez
- [ ] Más adelante: arrays de texturas (`texture_2d_array` y `sampler2DArray`)
- [ ] Más adelante: escribir en un volumen desde un pase Compute, para mover partículas dentro
- [x] Uniforms por defecto: `iTime`, `iTimeDelta`, `iFrame`, `iRefreshRate`, `iResolution`, `iDate`, `iMouse`
- [x] Uniforms propios: números, enteros con opciones, interruptores, vectores y color, con rango. Se declaran en el código, con su valor en el comentario, y el control sale en la propia línea
- [x] Preprocesador: `#define` (también multilínea), `#undef`, `#if / #ifdef / #ifndef / #elif / #elseif / #else / #endif`
- [x] Directivas de compute: `#workgroup_count`, `#dispatch_once`, `#storage`
- [x] Storage buffers, que los demás pases pueden leer, y textura de salida en compute
- [x] Samplers con nombre en WGSL, como en la v1
- [x] Tangentes en `VertexInput`, hasta 12 canales y 64 uniforms por pase, y texturas leídas como luz (sRGB)
- [x] Mipmaps, y filtro y wrap por canal en GLSL (en WGSL se elige el sampler en el código)
- [ ] Probar el modo de compatibilidad de WebGPU en un equipo sin `core` (escrito, sin probar)
- [x] Backend WebGL2, con el mismo resultado que WebGPU en todas las plantillas, menos la de compute
- [x] Antialiasing en los pases Mesh: 4 muestras por píxel, y el color del borde sale limpio para ponerlo sobre cualquier fondo. Se cambia en los ajustes
- [x] Aviso claro cuando algo no está disponible en WebGL
- [ ] Probar en Safari, en Firefox y en un móvil de verdad: hasta ahora solo en Chrome

### Canales
- [x] Texturas de la v1, y unas básicas propias: colores planos, rejilla, ruido, degradado y normal plana
- [ ] Imágenes propias. Ya se guardan en el navegador (IndexedDB) al importar de Unity; falta el botón para subirlas en *Channels*
- [x] Cubemaps, con mipmaps
- [x] Cubemaps por URL, declarados en el código: panorámica, cruz, tira, seis imágenes o `.zip`
- [ ] Más adelante: soportar HDR. Panorámicas `.hdr` (y quizá `.exr`) con su luz de verdad, en 16 bits, para que los reflejos brillen
- [ ] Panorámicas desde el ordenador: va con el botón de subir imágenes propias
- [x] Sonido y vídeo, con play, rebobinar y silenciar. También micrófono, webcam y URLs, con un aviso claro si el navegador los bloquea
- [ ] Probar el micrófono con uno de verdad (la webcam ya está probada)
- [x] Teclado y sus utilidades, en WGSL y GLSL
- [x] Otros pases como entrada, o el fotograma anterior del propio pase

### Editor
- [x] Pestañas por pase, compilar al escribir y errores marcados en su línea
- [ ] Lista completa de errores (ahora se ve el primero y cuántos más hay)
- [x] Autocompletado básico
- [x] Biblioteca de snippets en los dos lenguajes, con un dibujo vivo de cada uno. Al escribir el nombre de una función se añade con todo lo que necesita; también desde el panel del editor o en la página `/snippets`
- [x] Snippets propios: se guardan en el navegador al seleccionar código
- [ ] Valores al pasar el ratón
- [x] Plantillas de textura, texto, ratón, teclado, sonido, webcam, cubemap, voxels, nubes y compute. La de Animated de la v1 no vuelve: `iTime` ya sale en casi todas
- [x] Sitio reservado en New shader, bloqueado: modelos 3D e imágenes propias
- [x] Pausa, reinicio, pantalla completa y FPS
- [x] Ajustes en el engranaje de la cabecera, guardados en el navegador: tema, lado de la preview, antialiasing, resolución y previews de las tarjetas
- [x] Ajuste para poner el código a la izquierda y la preview a la derecha (D9)
- [x] Ver un pase concreto
- [x] Exportar a PNG (hasta 4K), GIF, MP4 y WebM, fotograma a fotograma o en directo con sonido
- [ ] Probar la exportación en Safari y en Firefox
- [ ] Explicar líneas con IA: hoy la clave de la API vive en `localStorage`; repensarlo o quitarlo

### Comunidad
Solo con lectura:
- [x] Perfil público: avatar, descripción, totales y sus shaders, en la misma dirección que en la v1 (`/user/:nombre`)
- [x] Ver los comentarios de un shader y sus respuestas, con enlaces, formato y menciones de la v1
- [x] Previews en vivo en las tarjetas, al pasar el ratón o llegar con el teclado
- [x] Docs en `/docs`: una página por secciones, con un índice a la derecha que sigue la lectura y se pliega
- [x] Changelog en `/docs/changelog`: una sola lista de versiones. De la 0.18.1 se pasa a la 1.0, que es lo que aquí llamamos v2
- [ ] Completar los docs: los capítulos marcados con "Soon" se escriben al implementar cada cosa
- [ ] Compartir por enlace e iframe (embed nuevo, sobre el motor común)
- [ ] Uso en móvil

Necesita escribir en Appwrite (hablarlo antes):
- [ ] Revisar los permisos de lectura y escritura de cada colección
- [ ] Crear cuentas, recuperar la contraseña y entrar con GitHub o Google
- [ ] Editar tu perfil, avatar y visibilidad
- [ ] Guardar, actualizar, borrar, remix y visibilidad de los shaders
- [ ] Dar likes, contar visitas, comentar y responder
- [ ] Colecciones y tags
- [ ] Compartir los snippets propios, que ahora solo están en el navegador

Hecho:
- [x] Entrar y salir con las cuentas de la v1, con el avatar arriba a la derecha
- [x] Home: portada, tus shaders de este navegador, destacados y primera lección
- [x] Destacados con shaders reales de la comunidad
- [x] Explorar con búsqueda, filtros y orden, leyendo de Appwrite
- [x] Abrir shaders de la v1: se copian al editarlos, y funcionan los enlaces antiguos `/view/:id`

### Shaders de la v1
- [x] Los 51 públicos se ejecutan

### Diferencias con la v1 al importar shaders
- Se ven siempre en 16:9, como en la v1; los shaders nuevos llenan el hueco.
- `fragCoord` ya no lleva medio píxel de más. En la v1 el primer píxel era 1.0; ahora es 0.5, como en Shadertoy.
- `iMouse` va en píxeles reales del canvas. La v1 mezclaba píxeles de CSS y del canvas, así que en pantallas retina no coincidían.
- Los cubemaps importados se ven del revés, como en la v1, porque sus shaders lo compensan. En los nuevos el cielo está arriba.
- Teclado: la fila 1 es la pulsación y la 2 el interruptor, como dicen los docs de la v1 y Shadertoy. El código de la v1 las tenía cambiadas.
- El storage de compute es uno solo. La v1 tenía dos y los alternaba en cada frame.

---

## 4. Lo nuevo

### Modelos 3D: pase Mesh
- [x] Formas básicas: esfera, cubo, toro, plano
- [x] Cámara orbital y profundidad
- [x] Vertex shader editable, con `Varyings` propios
- [x] Usar el resultado como canal de otro pase (postproceso)
- [ ] Cargar modelos propios (glTF primero)

### Debug visual
- [x] Ver en pantalla la variable bajo el cursor o la expresión seleccionada
- [x] Leer los valores numéricos de un píxel, y poder fijarlo
- [x] Modos de visualización: directo, con signo, `fract`, longitud
- [x] Atajos: `Alt` + clic, `Cmd/Ctrl + I` y `Esc`
- [x] Inspeccionar también los pases Volume, en la capa que se está viendo
- [ ] Más adelante: comparar dos variables
- [ ] Más adelante: avisar de NaN e infinito
- [ ] Más adelante: coste por pase
- [ ] Más adelante: elegir la vuelta de un bucle (ahora se ve la última)
- [ ] Más adelante: inspeccionar los pases Compute y su storage

Idea técnica: compilar una copia del shader que guarda la expresión en una variable aparte y la dibuja en otra textura. El shader original sigue igual, así que el feedback no se corrompe. Vale para WGSL y GLSL.

### Unity → ShaderHub
Hecho desde cero en `src/format/unity/`, sin reutilizar el código de `unity-to-glsl`:
- [x] Leer `.shadergraph` y `.shadersubgraph` de los dos formatos de Unity: hasta 2020.1, y desde 2020.2 hasta Unity 6
- [x] Traductor propio de HLSL, con tipos, a WGSL y a GLSL. Cada nodo se escribe una sola vez, y sirve también para las funciones propias (`.hlsl` o dentro del grafo)
- [x] Unos 200 nodos, subgrafos, keywords, dropdowns e interpoladores propios
- [x] Propiedades como uniforms y texturas como canales, con el nombre que tenían
- [x] Lit y Unlit de URP, HDRP y Built-in, con transparencia, recorte y dos caras. Los de pantalla completa y los que leen color o profundidad usan una escena de prueba
- [x] Soltar archivos, una carpeta o un `.unitypackage`; se avisa de lo que falta antes de abrir
- [x] Cuatro ejemplos en el diálogo (holograma, vértices, postprocesado y *Ripple*), de repos con licencia MIT y con su autor
- [x] Los postprocesados leen la escena de prueba en `_MainTex`, como la cámara en Unity
- [x] Probado con 2.355 grafos públicos distintos: todos compilan en Chrome, en WebGPU y en WebGL
- [ ] Repetir esa prueba: después cambiaron la lectura de `_MainTex`, el motor y las mezclas premultiplicada y multiplicada
- [ ] Comparar algunos con Unity delante: solo se han revisado a ojo, sin captura de referencia
- [ ] Texturas 3D y arrays de verdad (ahora ruido, y la primera capa). El motor ya tiene volúmenes: falta leer las `Texture3D` de Unity y meterlas en uno
- [ ] Cubemaps de verdad: el motor ya los tiene, pero el importador sigue pintando un cielo
- [ ] Imágenes TGA, PSD y EXR: el navegador no las abre
- [ ] Sombras y varias luces
- [ ] Decidir qué hacer con el repo `unity-to-glsl`: archivarlo, o que apunte aquí

### Lecciones
- [x] Bloques: teoría, shader editable, comparación y reto
- [x] Retos de "haz que se parezca a esto", con medida de parecido
- [x] Usar el debug visual dentro de las lecciones
- [x] Primera lección: de la normal a la luz
- [x] Segunda lección: de las UV a las rayas
- [x] Página *Learn* con la lista y el progreso de cada una
- [x] Formato nuevo, probado con *From normals to light*: teoría con fórmulas, figuras que se arrastran, pasos con la imagen a la vista y el valor de cada línea en un píxel, un fallo que arreglar y resumen para llevarse. La receta está en el README
- [x] Sin preguntas ni exámenes: las clases son para disfrutar aprendiendo
- **El estilo de todas las clases:** figuras planas que se arrastran, con sus números y su fórmula moviéndose a la vez. Si una idea puede ser una figura, que lo sea
- [x] La primera clase de todas, *From triangle to pixel*: el pipeline entero, solo con figuras y con un coche low poly como hilo
- [ ] Más clases de introducción solo con figuras. Propuestas, sin decidir: vectores (la siguiente) · ángulos, seno y coseno · color y luz · espacios y matrices
- [ ] Probar la clase piloto con alguien del equipo y ajustar el formato antes de escribir más
- [ ] Pasar *From UVs to stripes* al formato nuevo
- [ ] Llevar "sigue a este píxel" al editor normal
- [ ] Página *Learn* por niveles, cuando haya más clases
- [ ] El temario, unas 25 clases de cero a PRO. Para compañeros que trabajan con gráficos y casi no tienen experiencia:
  - Desde cero: del triángulo al píxel (hecha) · primer píxel · formas con distancias · movimiento · patrones
  - Superficies: UVs · normales y luz (hecha) · mover vértices · espacios y matrices · texturas y mipmaps · normal maps · Fresnel y reflejos · PBR
  - Efectos: ruido · disolver · toon · holograma · blur y bloom · gamma, HDR y tone mapping
  - Escenas sin modelos: SDF · ray marching · nubes
  - PRO: feedback y simulación · shadow maps · partículas con compute · rendimiento (falta medir el coste de cada pase)

### Por explorar
- [ ] Historial de versiones de un shader
- [ ] Paquetes con `#include`. De momento no: los snippets se copian en el shader, donde se pueden editar e inspeccionar
- [x] Texturas, sonidos y vídeos por URL, declarados en el código como los uniforms
- [ ] Un proxy para las webs que no dejan leer sus imágenes (CORS)
- [ ] Clic en cualquier número del código para moverlo con un slider

---

## 5. Orden de trabajo

1. ~~**Cerrar decisiones** (sección 1).~~
2. ~~**Mockups** de las vistas principales.~~
3. ~~**Prototipo**~~: motor con pases Image, Buffer, Common y Mesh, en WebGPU y WebGL2, editor mínimo y proyecto guardado en local. Sin cuentas. Publicado en `shaderhub-next.pages.dev`.
   *Listo cuando:* editas el shader de un toro, lo giras y lo postprocesas en Image, en WGSL y en GLSL.
4. ~~**Debug visual** sobre ese prototipo.~~
   *Listo cuando:* pones el cursor en `normal` y la ves sobre el modelo.
5. ~~**Pantalla de inicio y primeras lecciones**, para comprobar que motor y editor se pueden incrustar.~~
6. ~~**Paridad** al ejecutar shaders~~: los 51 públicos de la v1 funcionan.
7. **Comunidad.** Hecho: explorar, perfiles, comentarios (solo lectura) y previews en vivo. También entrar con las cuentas de la v1. También docs y changelog. Falta: crear cuentas y guardar.
8. **Unity** y modelos propios. Hecho: importar Shader Graph. Falta: modelos. **Es lo siguiente.**
9. **Cambio:** v2 sustituye a v1 y se retira `legacy/`.

Lo que ilusiona va primero, y además es lo que más condiciona el diseño del motor.
