# ShaderHub

A workshop for seeing how a shader works: write it, take it apart, put it on a 3D model, and learn along the way.

> This branch is the v2 rewrite, still a prototype. Try it at [shaderhub-next.pages.dev](https://shaderhub-next.pages.dev). The current site, [shaderhub.dev](https://shaderhub.dev/), runs the code in [`legacy/`](legacy/).

## What works today

- **WGSL on WebGPU** and **GLSL on WebGL 2**, with the same features and the same results.
- **Passes:** Image, Buffer (with feedback), Mesh, Volume, Compute (only in WGSL) and Common.
- **Mesh passes** with editable vertex and fragment code, four models and an orbit camera.
- **Volume passes** that fill a 3D texture for the others to read, with memory and up to 128 voxels on each side.
- **Unity Shader Graph:** import a `.shadergraph`, from Unity 2018 to Unity 6, or a whole `.unitypackage`. It becomes WGSL or GLSL to read and change, with its properties as controls.
- **Channels** that read any pass, the previous frame of the pass itself, a texture, a cubemap, a sound, a video, the keyboard, the microphone or the webcam.
- **Uniforms** declared in the code, whose comments give them a value, a range and a control on their own line.
- **Images from any address**, declared the same way.
- **Explore** the shaders of the first version, with search, filters and sorting. The 51 public ones run here.
- **Profiles** with the public shaders of each author, at the same address as in the first version (`/user/:name`).
- **Comments** and replies of the first version, next to the details of each shader.
- **Sign in** with an account of the first version. For now it only shows your avatar and your profile, even when it is private.
- **Docs** at `/docs`, with every sample in both languages and an index that follows what you read, and a changelog at `/docs/changelog`.
- **Live previews:** cards run their shader while the mouse rests on them, or when the keyboard reaches them. One at a time, and never when the system asks for less motion.
- **Inspecting:** see any variable or expression on the canvas, and read its real value at any pixel.
- **Lessons** with live code, a list at `/learn`, and a challenge in each one that measures how close you are.
- **Errors** marked on the exact line, including the ones that come from Common.
- Your shaders are saved in the browser. The database is only read, never written: opening someone else’s shader and changing it makes a copy of your own.

## Development

Requires Node 22.22 or later.

```bash
npm install
npm run dev
```

| Command | What it does |
|---|---|
| `npm run dev` | Development server |
| `npm test` | Unit tests |
| `npm run build` | Type-check and build to `dist/` |
| `npm run legacy` | Serve the v1 app |

## Layout

```
src/
  engine/      Passes, compiling and the frame loop. Knows nothing about React
    webgpu/    WGSL backend
    webgl/     GLSL backend
  format/      Project format and templates
    unity/     Unity Shader Graph importer, with its own HLSL translator in hlsl/
  unity/       The dialog to import a graph, and its examples
  data/        Where projects are stored
  editor/      Code editor, preview, passes and channels
  export/      Pictures, GIFs and videos of a shader
  lessons/     The lessons, as data, and the blocks that run them
  docs/        The guide and the changelog, by chapters, and their index
  pages/       One file per route
  components/  shadcn/ui components and shared pieces
legacy/        The v1 app
```

## Writing a pass

Image and Buffer passes define `mainImage`:

```wgsl
fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f
```

```glsl
vec4 mainImage(vec2 fragUV, vec2 fragCoord)
```

Mesh passes define `mainVertex` and `mainFragment`. Declare your own `struct Varyings` to send other values between them.

```wgsl
fn mainVertex(v : VertexInput) -> Varyings
fn mainFragment(in : Varyings) -> vec4f
```

Every pass can read `iTime`, `iTimeDelta`, `iFrame`, `iRefreshRate`, `iResolution`, `iDate`, `iMouse`, `iScene` and `iChannel0` to `iChannel3`. The origin is the bottom left corner, in both languages.

Volume passes define `mainVolume`, which runs for every voxel. The passes that read one get a `texture_3d<f32>`, or a `sampler3D` in GLSL, and `VOLUME_SIZE` is how many voxels it has on each side.

```wgsl
fn mainVolume(uvw : vec3f, voxel : vec3i) -> vec4f
```

Compute passes define `mainCompute`, or functions with `@compute`. They write in `screen`, and `#storage`, `#workgroup_count` and `#dispatch_once` do what they did in the first version.

```wgsl
fn mainCompute(id : vec3u)
```

### Uniforms

Declare them in the code. The comment has the value, the range and how to show it, and moving the control writes the new value there. The ones in Common reach every pass.

```wgsl
var<uniform> speed : f32;    // 1.0, [0.0, 5.0]
var<uniform> tint : vec3f;   // 1.0, 0.5, 0.2 color
var<uniform> mode : i32;     // 0 {off, wrap, mirror}
var photo : texture_2d<f32>; // https://example.com/photo.png
```

```glsl
uniform float speed;     // 1.0, [0.0, 5.0]
uniform vec3 tint;       // 1.0, 0.5, 0.2 color
uniform int mode;        // 0 {off, wrap, mirror}
uniform sampler2D photo; // https://example.com/photo.png [nearest clamp]
```

A `samplerCube`, or a `texture_cube<f32>`, takes the address of a panorama, of a cross or a row with the six faces, of a `.zip` with them, or six addresses in one: `https://example.com/{px,nx,py,ny,pz,nz}.jpg`. [`cubemap.ts`](src/engine/cubemap.ts) turns all of them into the same thing.

[`declarations.ts`](src/format/declarations.ts) reads and writes them, and [`declared.ts`](src/engine/declared.ts) turns them into the uniforms and channels that the engine knows.

### Textures

In GLSL, the filter and the wrap are options of the channel. In WGSL, choose a sampler in the code: `nearestSampler`, `bilinearSampler` or `trilinearSampler`, or the same with `Repeat`, such as `bilinearRepeatSampler`.

### Preprocessor

WGSL has none of its own, so ShaderHub adds `#define` without parameters, `#undef`, `#if`, `#ifdef`, `#ifndef`, `#elif`, `#else` and `#endif`. What Common defines reaches every pass.

## Inspecting

Press `Alt` and click a name, or press `Cmd/Ctrl + I` with the cursor on it. The canvas shows its value instead of the result.

- Move the cursor to another name, or select an expression such as `normal * 0.5 + 0.5`, to see that instead.
- Move the pointer over the canvas to read the value at a pixel. Click to pin that pixel, and again to release it.
- **Direct** shows the value as a color, **Signed** maps -1 to 1, **Fract** keeps the fractional part and **Length** shows the size of a vector.
- A checkerboard marks the pixels where that code did not run.
- Inside a loop you see the last time around. Matrices and textures have no value to show.

`Esc` goes back to the result. The shader itself never changes: inspecting runs a copy of the pass that writes to its own texture.

## Adding a snippet

The functions are in [`src/snippets/code/`](src/snippets/code/), once in each language, with the same names and parameters. The comment above each one is its description. WGSL cannot have two functions with the same name, so the ones for 2D end in 2 and the ones for 3D in 3.

- What a function needs is found by reading its code. There is no list to maintain.
- A card in [`snippets.ts`](src/snippets/snippets.ts) puts functions together, with a demo of a few lines that is written once and works in both languages.
- Its picture is `src/snippets/pictures/<id>.webp`, 320 by 180.
- Only add code whose license allows it. The ones that need a notice are in [`LICENSES.md`](src/snippets/LICENSES.md).

## Adding a lesson

A lesson is a `Lesson` object: see [`src/lessons/normals-to-light.tsx`](src/lessons/normals-to-light.tsx). Add yours to the list in `src/lessons/index.ts` and it shows up at `/learn`, with its own page at `/learn/<slug>`.

- Every piece of code comes in WGSL and in GLSL. Write only `mainFragment`: the vertex code is added for you.
- `images` are four small pictures for the list, one per step and one for the challenge.
- In the text, `<Look>normal</Look>` makes a name or an expression clickable, to see its value on the model. It has to appear in the code exactly like that.
- The match of a challenge goes from 0%, the starting code, to 100%, the target. It counts as solved from 95%.

## Adding a chapter to the docs

The guide is a list of sections, each with its chapters: see [`src/docs/guide-start.tsx`](src/docs/guide-start.tsx). A new chapter shows up in the index on its own.

- `<Code>` takes the sample in WGSL and in GLSL. With `run`, it gets a button that opens it in the editor.
- `soon` marks a chapter about something that does not work yet. Remove it, and write the chapter, when it does.
- Add what changes to `src/docs/releases.ts`.

## Adding a node to the Unity importer

Each node is one entry in [`src/format/unity/nodes.ts`](src/format/unity/nodes.ts), written once in HLSL. The translator turns it into both languages.

- `$0` is the value of the slot with id 0, already with the type that the slot needs. `$D` is the size of the vectors, and `$s` a value shared by several outputs.
- Longer code goes in [`library.ts`](src/format/unity/library.ts) as a function. Only what a graph uses ends up in its code.
- A node that is not there lets its value through, and the import dialog says so.

The examples of the dialog are in [`src/unity/examples/`](src/unity/examples/index.ts). Only add graphs whose license allows it, and copy it to [`LICENSES.md`](src/unity/examples/LICENSES.md).

## License

[MIT](LICENSE)
