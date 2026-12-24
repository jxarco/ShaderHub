# ShaderHub

A workshop for seeing how a shader works: write it, take it apart, put it on a 3D model, and learn along the way.

> This branch is the v2 rewrite, still a prototype. The current site, [shaderhub.dev](https://shaderhub.dev/), runs the code in [`legacy/`](legacy/).

## What works today

- **WGSL on WebGPU** and **GLSL on WebGL 2**, with the same features and the same results.
- **Passes:** Image, Buffer (with feedback), Mesh and Common.
- **Mesh passes** with editable vertex and fragment code, four models and an orbit camera.
- **Channels** that read any pass, or the previous frame of the pass itself.
- **Errors** marked on the exact line, including the ones that come from Common.
- Shaders are saved in the browser. Nothing is sent to a server.

## Development

Requires Node 22.12 or later.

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
  data/        Where projects are stored
  editor/      Code editor, preview, passes and channels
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

## License

[MIT](LICENSE)
