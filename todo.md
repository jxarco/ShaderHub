# ShaderHub: tareas

Solo lo que queda por hacer, en orden. Lo hecho se borra de aquí. Las decisiones y las explicaciones están en el [README](README.md), y el uso de la web en sus docs (`src/docs/`).

**Lo siguiente: el embed.**

---

## 1. Antes de sustituir a la v1

### Comunidad
- [ ] **Embed:** compartir por enlace e iframe, sobre el motor común
- [ ] Probar con una cuenta de verdad: editar el perfil, avatares, colecciones y *Liked*
- [ ] Repasar el uso en móvil

### Modelos e imágenes propios
- [ ] Cargar modelos 3D propios en un pase Mesh (glTF primero)
- [ ] Botón en *Channels* para elegir imágenes propias, también panorámicas. No salen del navegador
- [ ] Activar las dos tarjetas en *New shader*, que ya tienen su sitio

### Probar
- [ ] Safari, Firefox y un móvil de verdad, también la exportación: hasta ahora solo en Chrome
- [ ] El micrófono con uno de verdad
- [ ] El modo de compatibilidad de WebGPU, en un equipo sin `core`
- [ ] Repetir la prueba del importador con los 2.355 grafos públicos de Unity, en WGSL y en GLSL: después cambiaron la lectura de `_MainTex`, el motor y dos mezclas

### El cambio
- [ ] Subdominio propio para Appwrite: sin él, algunos navegadores bloquean la cookie de sesión
- [ ] `robots.txt` y `sitemap.xml` con las páginas de la v2
- [ ] Escribir los capítulos de los docs marcados con "Soon"
- [ ] Publicar en `shaderhub.dev`
- [ ] Retirar `legacy/` y `npm run legacy`, y quitar del README lo que habla de la espera
- [ ] Borrar las copias `appwrite-permissions-*.json` de este ordenador

---

## 2. Lecciones

Van en paralelo a lo demás.

- [ ] Probar la clase piloto con alguien del equipo, y ajustar el formato antes de escribir más
- [ ] Pasar *From UVs to stripes* al formato nuevo
- [ ] Llevar "sigue a este píxel" al editor normal
- [ ] Buscador por concepto en *Learn*, cuando haya unas 10 clases: escribes "z-fighting" y vas a la parte que lo explica. Los términos ya están marcados con `<Term>`. De ahí sale también un glosario

### Clases por escribir

Unas 30 en total, de cero a PRO. Cada bloque se apoya en el anterior.

**Basics**
- [ ] **Transformaciones y sistemas de coordenadas** (la siguiente, solo figuras). Mover, girar y escalar. Qué es una matriz, y por qué importa el orden. Objeto, mundo y cámara, jerarquías, y qué eje va hacia arriba en Unity, Unreal y Blender. Si sale muy larga, se separa en dos
- [ ] **La cámara 3D** (solo figuras). Campo de visión, perspectiva y ortográfica, near y far, y el camino completo hasta la pantalla
- [ ] **Primer shader** (la primera con código). El fragment shader: coordenadas, color, uniforms y tiempo
- [ ] **Las operaciones de un shader.** `mix`, `step`, `smoothstep`, `clamp`, `fract`, `abs`, `pow` y remapear, vistas a la vez como curva y como imagen
- [ ] **Texturas** (después de *From UVs to stripes*). Leer una imagen con las UVs, filtros, repetición, mipmaps y sRGB

**Surfaces** (orden por afinar)
- [ ] Mover vértices
- [ ] Normal maps
- [ ] Fresnel y reflejos
- [ ] PBR

**Effects** (orden por afinar)
- [ ] Formas con distancias
- [ ] Patrones
- [ ] Ruido
- [ ] Disolver
- [ ] Toon
- [ ] Holograma
- [ ] Blur y bloom
- [ ] Gamma, HDR y tone mapping

**Scenes**, sin modelos (orden por afinar)
- [ ] SDF
- [ ] Ray marching
- [ ] Nubes

**Pro** (orden por afinar)
- [ ] Feedback y simulación
- [ ] Shadow maps
- [ ] Partículas con compute
- [ ] Rendimiento. Necesita antes medir el coste de cada pase

### Por decidir
- [ ] Si estos temas tienen clase, y en qué bloque: depth testing a fondo, stencil testing, blending, face culling, frustum culling, framebuffers, cubemaps, instancing, antialiasing, parallax mapping, deferred shading, SSAO y geometry shaders (estos solo en teoría: no existen ni en WebGL2 ni en WebGPU)
- [ ] Si se amplía el motor para practicar stencil, blending, culling e instancing, o se explican solo con figuras. Hoy un pase Mesh dibuja un solo modelo opaco

---

## 3. Después del cambio

### Comunidad
- [ ] Entrar con GitHub o Google. Necesita antes el subdominio de Appwrite
- [ ] Compartir los snippets propios con el código dentro del enlace, sin cuenta ni base de datos

### Editor y debug
- [ ] Lista completa de errores (ahora se ve el primero, y cuántos más hay)
- [ ] Valores al pasar el ratón
- [ ] Comparar dos variables
- [ ] Avisar de NaN e infinito
- [ ] Coste de cada pase
- [ ] Elegir la vuelta de un bucle (ahora se ve la última)
- [ ] Inspeccionar los pases Compute y su storage

### Motor
- [ ] Panorámicas HDR (`.hdr`, y quizá `.exr`) en 16 bits, para que los reflejos brillen
- [ ] Arrays de texturas (`texture_2d_array` y `sampler2DArray`)
- [ ] Escribir en un volumen desde un pase Compute, para mover partículas dentro

### Importador de Unity
- [ ] Comparar algunos grafos con Unity delante: solo se han revisado a ojo
- [ ] Texturas 3D y arrays de verdad (ahora ruido, y la primera capa). El motor ya tiene volúmenes: falta leer las `Texture3D`
- [ ] Cubemaps de verdad (ahora un cielo pintado, aunque el motor ya los tiene)
- [ ] Imágenes TGA, PSD y EXR: el navegador no las abre
- [ ] Sombras y varias luces
- [ ] Decidir qué hacer con el repo `unity-to-glsl`: archivarlo, o que apunte aquí

### Ideas
- [ ] Historial de versiones de un shader
- [ ] Clic en cualquier número del código para moverlo con un slider
- [ ] Un proxy para las webs que no dejan leer sus imágenes (CORS)
