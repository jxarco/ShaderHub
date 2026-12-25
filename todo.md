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
| D5 | Datos | Seguir en Appwrite, con un formato v2 que sepa leer el v1. v2 ya escribe las cuentas; el resto va por fases, en *Comunidad* |
| D6 | Publicación | v2 en [shaderhub-next.pages.dev](https://shaderhub-next.pages.dev), un proyecto de Cloudflare Pages aparte que compila `refactor`; `main` sigue sirviendo la v1 hasta el cambio |
| D7 | Idioma | Todo en inglés: web, lecciones, código, comentarios, README, docs y commits. Solo este documento va en castellano |
| D8 | Tema | Claro y oscuro desde el primer componente |
| D9 | Editor | Preview a la izquierda y código a la derecha, con un ajuste para invertirlo |
| D10 | Shader ajeno | Se abre en el mismo editor, con detalles y comentarios en pestañas |
| D11 | Versiones | De la 0.18.1 se pasa a la 1.0, que es lo que aquí llamamos v2 |
| D12 | Plantillas | La de Animated de la v1 no vuelve: `iTime` ya sale en casi todas |
| D13 | Explicar con IA | No vuelve |
| D14 | Enlaces de la v1 | Se mantienen `/view/…` y `/user/…`, que ya funcionan. `/create`, `/liked`, `/embed/` y las páginas sueltas de los docs no se redirigen |

**Por qué CodeMirror y no Monaco** (el que usa `unity-to-glsl`): las lecciones llevan varios editores en la misma página, pesa bastante menos, va mejor en móvil y permite incrustar marcas y valores entre las líneas, justo lo que pide el debug visual. A cambio hay que buscar o escribir el resaltado de WGSL.

### Lo que WebGL2 no puede hacer
- Pases Compute, y con ellos `#workgroup_count`, `#dispatch_once` y `#storage`
- Storage buffers y texturas de escritura

En un proyecto GLSL esas opciones aparecen desactivadas con el motivo. Image, Buffer, Common, Mesh, Volume, canales, uniforms propios y debug visual van en los dos.

### Por hacer
- [ ] Subdominio propio para Appwrite antes del cambio: sin él, algunos navegadores bloquean la cookie de sesión y el SDK la guarda en `localStorage`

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

## 3. Lo que falta en lo que ya existe

### Motor
- [ ] Más adelante: arrays de texturas (`texture_2d_array` y `sampler2DArray`)
- [ ] Más adelante: escribir en un volumen desde un pase Compute, para mover partículas dentro
- [ ] Probar el modo de compatibilidad de WebGPU en un equipo sin `core` (escrito, sin probar)
- [ ] Probar en Safari, en Firefox y en un móvil de verdad: hasta ahora solo en Chrome

### Canales
- [ ] Imágenes propias. Ya se guardan en el navegador (IndexedDB) al importar de Unity; falta el botón para subirlas en *Channels*
- [ ] Más adelante: soportar HDR. Panorámicas `.hdr` (y quizá `.exr`) con su luz de verdad, en 16 bits, para que los reflejos brillen
- [ ] Panorámicas desde el ordenador: va con el botón de subir imágenes propias
- [ ] Probar el micrófono con uno de verdad (la webcam ya está probada)

### Editor
- [ ] Lista completa de errores (ahora se ve el primero y cuántos más hay)
- [ ] Valores al pasar el ratón
- [ ] Probar la exportación en Safari y en Firefox

### Comunidad
Solo con lectura:
- [ ] Completar los docs: los capítulos marcados con "Soon" se escriben al implementar cada cosa
- [ ] Compartir por enlace e iframe (embed nuevo, sobre el motor común)
- [ ] Uso en móvil

Con escritura en Appwrite, por fases. Se trabaja directamente sobre el proyecto real, sin uno de pruebas: casi nadie usa la v1 ahora, así que no pasa nada si se rompe algo unos días.

**Fase 0. Permisos.** Hecha el 25-12-2026. Cada cosa solo la cambia su autor, y lo privado solo lo lee él. Las reglas están en `src/data/permissions.ts`, y la v2 usará las mismas al guardar. `npm run permissions` las comprueba y las repone. Desde entonces, en la v1:
- No funcionan los likes ni las visitas, y quien se registra se queda sin perfil
- Lo que se publica no lo ven los demás, y pasar algo a privado no lo cierra, hasta repetir el script

**Fase 1. Cuentas.** Escrita y probada con un Appwrite simulado: registro, confirmar el email, y recuperar y cambiar la contraseña
- [ ] Probarla con una cuenta y un correo de verdad
- [ ] Entrar con GitHub o Google (la v1 no lo tiene: no bloquea el cambio)

**Fase 2. Guardar shaders**
- [ ] Botón *Save*: sube el shader a tu cuenta, privado por defecto. El navegador sigue guardando solo, como borrador
- [ ] Editar los tuyos en su sitio, borrar, remix, tags, y cambiar entre público y privado (también en el archivo del código y en la imagen)
- [ ] Ver tus shaders privados: hoy solo se listan los públicos
- [ ] Subir con el shader las imágenes propias que usa, como las importadas de Unity
- [ ] Al actualizar, subir primero lo nuevo y borrar después lo viejo. La v1 lo hacía al revés, y un fallo perdía el código

**Fase 3. Interacción**
- [ ] Dar likes, comentar, responder, y borrar lo tuyo
- [ ] Decidir quién cuenta los likes y las visitas. El navegador no puede: necesitaría permiso para cambiar shaders ajenos. Propuesta: una función pequeña dentro de Appwrite, que también compruebe que quien firma es quien dice ser

**Fase 4. Perfil**
- [ ] Editar tu perfil, avatar y visibilidad
- [ ] Página de *Liked*. La lista sale de los likes, sin guardarla aparte
- [ ] Colecciones. En la v1 solo las ve quien las crea
- [ ] Compartir los snippets propios, que ahora solo están en el navegador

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
- [ ] Cargar modelos propios (glTF primero). En New shader ya tienen su sitio reservado, y las imágenes propias también

### Debug visual
- [ ] Más adelante: comparar dos variables
- [ ] Más adelante: avisar de NaN e infinito
- [ ] Más adelante: coste por pase
- [ ] Más adelante: elegir la vuelta de un bucle (ahora se ve la última)
- [ ] Más adelante: inspeccionar los pases Compute y su storage

Idea técnica: compilar una copia del shader que guarda la expresión en una variable aparte y la dibuja en otra textura. El shader original sigue igual, así que el feedback no se corrompe. Vale para WGSL y GLSL.

### Unity → ShaderHub
Hecho desde cero en `src/format/unity/`, sin reutilizar el código de `unity-to-glsl`. Falta:
- [ ] Repetir la prueba con los 2.355 grafos públicos, que compilaban todos en Chrome, en WebGPU y en WebGL: después cambiaron la lectura de `_MainTex`, el motor y las mezclas premultiplicada y multiplicada
- [ ] Comparar algunos con Unity delante: solo se han revisado a ojo, sin captura de referencia
- [ ] Texturas 3D y arrays de verdad (ahora ruido, y la primera capa). El motor ya tiene volúmenes: falta leer las `Texture3D` de Unity y meterlas en uno
- [ ] Cubemaps de verdad: el motor ya los tiene, pero el importador sigue pintando un cielo
- [ ] Imágenes TGA, PSD y EXR: el navegador no las abre
- [ ] Sombras y varias luces
- [ ] Decidir qué hacer con el repo `unity-to-glsl`: archivarlo, o que apunte aquí

### Lecciones
- **El estilo de todas las clases:** figuras planas que se arrastran, con sus números y su fórmula moviéndose a la vez. Si una idea puede ser una figura, que lo sea. Sin preguntas ni exámenes: son para disfrutar aprendiendo. La receta está en el README
- [ ] Probar la clase piloto con alguien del equipo y ajustar el formato antes de escribir más
- [ ] Llevar "sigue a este píxel" al editor normal
- [ ] Buscador por concepto en *Learn*, cuando haya unas 10 clases: escribes "z-fighting" y vas a la parte que lo explica. Los términos ya están marcados con `<Term>`. De ahí sale también un glosario

#### Temario
Unas 30 clases, de cero a PRO, para compañeros que trabajan con gráficos y casi no tienen experiencia. Cada bloque se apoya en el anterior.

**Basics.** Las cinco primeras son solo figuras, sin código. A partir de la sexta se escribe.

| # | Clase | Qué se aprende | Estado |
|---|---|---|---|
| 1 | From triangle to pixel | El mapa: qué pasa desde el modelo hasta el píxel | Hecha |
| 2 | Vectores | Punto y dirección, longitud, sumar y escalar, normalizar, producto escalar y vectorial | Hecha |
| 3 | Ángulos y ondas | Radianes, seno y coseno, girar en círculo, y el movimiento con el tiempo | Hecha |
| 4 | Transformaciones y sistemas de coordenadas | Mover, girar y escalar. Qué es una matriz, y por qué importa el orden. Objeto, mundo y cámara, jerarquías, y qué eje va hacia arriba en Unity, Unreal y Blender. Si sale muy larga, se separa en dos | La siguiente |
| 5 | La cámara 3D | Campo de visión, perspectiva y ortográfica, near y far, y el camino completo hasta la pantalla | |
| 6 | Primer shader | El fragment shader: coordenadas, color, uniforms y tiempo | |
| 7 | Las operaciones de un shader | `mix`, `step`, `smoothstep`, `clamp`, `fract`, `abs`, `pow` y remapear, vistas a la vez como curva y como imagen | |
| 8 | From UVs to stripes | UVs, y repetir y cortar un patrón con lo de la clase 7 | Hecha, en el formato antiguo |
| 9 | Texturas | Leer una imagen con las UVs, filtros, repetición, mipmaps y sRGB | |

**Los bloques siguientes,** con el orden por afinar:
- Surfaces: *From normals to light* (hecha, abre el bloque) · mover vértices · normal maps · Fresnel y reflejos · PBR
- Effects: formas con distancias · patrones · ruido · disolver · toon · holograma · blur y bloom · gamma, HDR y tone mapping
- Scenes, sin modelos: SDF · ray marching · nubes
- Pro: feedback y simulación · shadow maps · partículas con compute · rendimiento (falta medir el coste de cada pase)

**Por colocar.** Temas para tener en cuenta. Aún no está decidido si se hacen, ni dónde van:
- Sin sitio todavía: depth testing (a fondo) · stencil testing · blending · face culling · frustum culling · framebuffers · cubemaps · geometry shader · instancing · antialiasing · parallax mapping · deferred shading · SSAO
- Ya están en algún bloque: normal mapping y PBR (Surfaces) · bloom, gamma correction y HDR (Effects) · sombras en tiempo real (Pro)
- Vistos por encima en *From triangle to pixel*: depth testing, face culling, framebuffers y antialiasing
- El motor no deja practicar hoy stencil, blending, culling ni instancing: los pases Mesh dibujan un solo modelo opaco. Se pueden explicar con figuras, o ampliar el motor
- Los geometry shaders no existen en WebGL2 ni en WebGPU: solo teoría, y con qué se sustituyen (instancing o compute)

**Para que la web siga este orden:**
- [ ] Pasar *From UVs to stripes* al formato nuevo. En la web ya está en Basics

### Por explorar
- [ ] Historial de versiones de un shader
- [ ] Paquetes con `#include`. De momento no: los snippets se copian en el shader, donde se pueden editar e inspeccionar
- [ ] Un proxy para las webs que no dejan leer sus imágenes (CORS)
- [ ] Clic en cualquier número del código para moverlo con un slider

---

## 5. Orden de trabajo

1. **Comunidad.** Hecho: explorar, perfiles, comentarios (solo lectura) y previews en vivo. También entrar con las cuentas de la v1. También docs y changelog. Falta: crear cuentas y guardar.
2. **Unity** y modelos propios. Hecho: importar Shader Graph. Falta: modelos. **Es lo siguiente.**
3. **Cambio:** v2 sustituye a v1 y se retira `legacy/`. Se publica directamente en `shaderhub.dev` cuando esté todo. Para poder hacerlo:
   - [ ] Terminar Comunidad (sección 3), con el embed incluido
   - [ ] El subdominio de Appwrite (sección 1)
   - [ ] `robots.txt` y `sitemap.xml` con las páginas de la v2
   - Las dos webs comparten la base de datos, y la v1 no entenderá los shaders guardados con el formato de la v2: que pase poco tiempo entre empezar a guardar y hacer el cambio

Lo que ilusiona va primero, y además es lo que más condiciona el diseño del motor.
