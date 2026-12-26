# ShaderHub

A workshop for seeing how a shader works: write it, take it apart, put it on a 3D model, and learn along the way. It runs in the browser, in WGSL on WebGPU and in GLSL on WebGL 2.

It does not compete with other shader sites. An idea goes in when it is fun, or when it helps someone to go from almost zero to working with graphics.

**Try it at [shaderhub.dev](https://shaderhub.dev/).** The code of the first version is still in [`legacy/`](legacy/), for a few days.

- [What it has](#what-it-has)
- [Getting started](#getting-started)
- [How it is built](#how-it-is-built)
- [The community and Appwrite](#the-community-and-appwrite)
- [Decisions](#decisions)
- [What changed since the first version](#what-changed-since-the-first-version)
- [Adding things](#adding-things)

**Where to look for what:** this file explains the project and why it is like this. [The docs of the site](https://shaderhub.dev/docs), in [`src/docs/`](src/docs/), explain how to use ShaderHub and how to write a shader in it.

## What it has

**To write shaders**

- **Passes:** Image, Buffer (with feedback), Mesh, Volume, Compute (only in WGSL) and Common.
- **Mesh passes** with editable vertex and fragment code, four models and an orbit camera. **Volume passes** fill a 3D texture of up to 128 voxels on each side.
- **Channels** that read a pass, its previous frame, a texture, a cubemap, a sound, a video, the keyboard, the microphone or the webcam.
- **Uniforms and images declared in the code**, whose comments give them a value, a range and a control, or an address.
- **Inspecting:** see any variable or expression on the canvas, and read its real value at any pixel.
- **Errors** on their exact line, also the ones that come from Common.
- **Snippets:** a library of functions in both languages, and your own.
- **Unity Shader Graph:** a `.shadergraph` or a whole `.unitypackage`, from Unity 2018 to Unity 6, becomes code to read and change.
- **Exporting** to PNG, GIF, MP4 and WebM.

**To learn**

- **Lessons** that read like a graphics book that you can touch, at `/learn`. There are eight, which fill the first of five blocks, and one more that is hidden until its block has company.
- **Docs** with every sample in both languages, at `/docs`, and a changelog at `/docs/changelog`.
- **Search** with `⌘K` or `Ctrl K`, in the whole site. Lessons are found by the concepts that they explain.

**To share**

- **Accounts**, the same ones as in the first version, and shaders saved in them, private or public. Without an account, they stay in the browser.
- **Explore**, with search, filters, sorting and live previews.
- **Profiles**, **collections**, **likes**, **comments** and **copies** of the shaders of others.
- **Embedding** any public shader in another page, with an iframe.

## Getting started

Requires Node 22.22 or later.

```bash
npm install
npm run dev
```

It uses the real community, so there is nothing else to set up. There is no separate project for tests: what you save in an account while developing is real.

| Command | What it does |
|---|---|
| `npm run dev` | Development server |
| `npm test` | Unit tests |
| `npm run build` | Type-check and build to `dist/` |
| `npm run legacy` | Serve the first version |
| `npm run function` | Upload `functions/community` to Appwrite. Needed every time it changes, or what it uses from `src/`: it writes again each project that is saved, and leaves out what it does not know |
| `npm run permissions` | Check who can read what is saved in Appwrite, and fix it |

The last two are only for who runs the site. They ask for an Appwrite API key, which is never saved, and say what the key has to be able to do.

**Publishing.** Cloudflare Pages builds the `refactor` branch, and every push to it goes straight to shaderhub.dev. `main` still has the first version, and will take its place soon.

## How it is built

TypeScript, Vite, React, Tailwind with [shadcn/ui](https://ui.shadcn.com/), and CodeMirror 6.

```
src/
  engine/      Passes, compiling, inputs, inspecting and the frame loop
    webgpu/    WGSL backend
    webgl/     GLSL backend
  format/      The format of a project, its templates, and the reader of the first version
    unity/     Unity Shader Graph importer, with its own HLSL translator in hlsl/
  data/        What is saved: in Appwrite, and in the browser
  editor/      Code editor, preview, passes, channels, comments and details
  export/      Pictures, GIFs and videos of a shader
  embed/       A shader inside of another page, without the rest of the site
  snippets/    The library of functions, with its panel and its page
  unity/       The dialog to import a graph, and its examples
  lessons/     The lessons, and the blocks they are made of
  docs/        The guide and the changelog
  search/      The search of the whole site: what can be found, how, and its dialog
  pages/       One file per route
  components/  shadcn/ui components and shared pieces
  hooks/ lib/  Small shared pieces
functions/
  community/   The function that saves everything of the community
scripts/       The two commands for Appwrite
legacy/        The first version, as it was
```

- **The engine knows nothing about React.** The editor, the previews of the cards and the lessons run the same one.
- **Both backends have the same interface,** and the same shader gives the same pixels in both.
- **Every pass draws to a texture of its own,** with 16 bits for each component, and the canvas only shows one of them. Seeing a buffer, reading a pixel and inspecting a variable are all the same mechanism.
- **Inspecting runs a copy of the pass,** which keeps the expression and writes it to another texture. The original does not change, so feedback is not affected.
- **Errors keep where they come from:** the pass and the line, also when the code was in Common.
- **The code is where uniforms live.** [`declarations.ts`](src/format/declarations.ts) reads and writes them, and [`declared.ts`](src/engine/declared.ts) turns them into the uniforms and channels that the engine knows.
- **WGSL has no preprocessor,** so [`preprocess.ts`](src/engine/webgpu/preprocess.ts) adds one.
- **All the kinds of cubemap** end up as the same six faces, in [`cubemap.ts`](src/engine/cubemap.ts).

## The community and Appwrite

Accounts, shaders, pictures, likes, comments and collections are in [Appwrite](https://appwrite.io). The ids in [`appwrite.ts`](src/data/appwrite.ts) are public: what each one can do depends on the permissions.

**Browsers only read,** what is public and what is theirs. **Only one function writes,** [`functions/community`](functions/community/), which runs inside Appwrite. It knows who is calling, applies the limits, and keeps things together: when a shader is deleted or hidden, so is what others said about it.

- The rules about who can read each thing are in [`permissions.ts`](src/data/permissions.ts), and both the function and `npm run permissions` use them.
- `author_id` says who owns something, also in a copy. Whether a collection is public is only in its permissions: there is no column for it.
- The function runs only when someone calls it. After a while without calls, the first one takes about 2.3 seconds, and the next ones 0.2.
- Its tests run the real code over [`fake-appwrite.ts`](functions/community/fake-appwrite.ts), in memory.

| What | Limit for each account |
|---|---|
| Shaders | 200, and 10 new ones in an hour. 128 KB of code and a picture of 1 MB in each one |
| Collections | 30, with 100 shaders in each one |
| Comments | 10 in 10 minutes, with up to 1,000 characters |
| Likes | 60 in an hour |

Commenting, and making a shader or a collection public, need a confirmed email. A view counts once an hour for each shader and browser.

## Decisions

| Decision | Why, or what it means |
|---|---|
| **WebGPU and WebGL 2 at the same level** | Everything works in both when it is possible. When it is not, the interface says so instead of hiding it |
| **Compute only in WGSL** | WebGL 2 has no compute passes, storage buffers or textures to write in |
| **React with shadcn/ui** | Common pieces that are accessible, and whose code is ours to change |
| **CodeMirror, not Monaco** | Lessons have several editors in a page. It is much lighter, works better on phones, and can put controls and values between the lines, which inspecting needs. The price was writing our own highlighting for WGSL |
| **Keep Appwrite** | The accounts and the shaders of the first version are there. The new format also reads the old one |
| **A single function for all writing** | The free plan has two. It is also one place for the rules and the limits |
| **Images of your own are not uploaded** | Storage is limited. They stay in the browser, and saving a shader that uses them says so. An image with an address works for everyone |
| **The importer of Unity is new** | It does not use the code of `unity-to-glsl`. Each node is written once in HLSL, and a translator turns it into both languages |
| **The search runs in the browser** | The lists it needs are small, so it answers at once, keeps working for lessons and docs without Appwrite, and uses none of the limits of the free plan. With thousands of shaders, it would have to change |
| **An embedded shader is a page apart**, [`embed/index.html`](embed/index.html) | Whoever visits a blog should not download the whole site. It has no router, no editor and no accounts. Its views do not count, because a page with many visits would use up the limits of the free plan |
| **The aspect of a shader is in its file**, not in the database | It is part of the shader, like its passes. It works without an account, in copies and inside of other pages, and nothing has to be asked for apart |
| **Snippets are copied into the shader** | There they can be changed and inspected, which a package with `#include` would not allow |
| **Lessons have no quizzes** | They are to enjoy learning, not to feel examined |
| **Preview on the left, code on the right** | Phones have the preview on top. A setting swaps the sides |
| **The shader of someone else opens in the same editor** | With its details and comments next to it. The first change makes a copy |
| **Light and dark from the start** | Every component is made for both |
| **From 0.18.1 to 1.0** | It is a new application, not one more version |
| **Everything in English** | The site, the lessons, the code, the comments and the commits |

Some things of the first version do not come back: the Animated template, because almost every template already uses `iTime`, and explaining a shader with AI.

## What changed since the first version

Its links `/view/…` and `/user/…` still work, and so do the shaders that were embedded in other pages, with `/embed/?shader=…`. `/create`, `/liked` and the separate pages of its docs do not.

Its shaders open here, with these differences:

- They start in 16:9, as they were, because their code can count on it. New ones fill the space they have, and any of them can choose an aspect.
- `fragCoord` starts at 0.5, as in Shadertoy. It used to start at 1.
- `iMouse` uses the real pixels of the canvas. It used to mix them with the ones of CSS, which are different on screens with a high density.
- Their cubemaps are upside down, because their code makes up for it. In new shaders, the sky is up.
- In the keyboard, row 1 is the press and row 2 the switch, as its docs said. Its code had them the other way round.
- A compute pass has one storage. There used to be two, which took turns in each frame.

## Adding things

### Adding a snippet

The functions are in [`src/snippets/code/`](src/snippets/code/), once in each language, with the same names and parameters. The comment above each one is its description. WGSL cannot have two functions with the same name, so the ones for 2D end in 2 and the ones for 3D in 3.

- What a function needs is found by reading its code. There is no list to maintain.
- A card in [`snippets.ts`](src/snippets/snippets.ts) puts functions together, with a demo of a few lines that is written once and works in both languages.
- Its picture is `src/snippets/pictures/<id>.webp`, 320 by 180.
- Only add code whose license allows it. The ones that need a notice are in [`LICENSES.md`](src/snippets/LICENSES.md).

### Adding a lesson

A lesson is a chapter of a graphics book that you can touch. [`src/lessons/normals-to-light/`](src/lessons/normals-to-light/index.tsx) is the model for the rest. It teaches one idea, and takes it from zero to what engines do.

It is here to be enjoyed. There are no questions to answer, no marks, and nothing has to be done to go on.

What carries it are its figures: flat drawings with something to drag, the numbers next to it, and the formula they come from, all moving at the same time. When an idea can be a figure, make it one. A lesson that introduces a subject, such as vectors or color, can be made only of text and figures, without any shader. Then it only has parts 1, 2 and 6, and `withoutCode` in the list. [`src/lessons/triangle-to-pixel/`](src/lessons/triangle-to-pixel/index.tsx) is the model for those: its figures run a small rasterizer, so what they show is calculated and not drawn by hand.

Explain each concept with its real name, and give it a comparison with something from outside of a computer: the assembly line of a factory, a stencil over graph paper, a crowd that holds up cards. First the comparison, then the term, then the formula.

These are the parts of a lesson, in this order:

1. **What you will build.** The final result, big and alive, with switches to take away what the lesson teaches.
2. **The theory**, in as many parts as it needs. Each one explains a concept with its real name and its formula, has a figure to play with that shows exactly that, and ends with one key idea. What is only for the curious goes in a `Deeper`.
3. **Build it.** Three to five steps, with a few new lines each and something to try, that notices by itself when it is done. The text points to the numbers of the figures and the formulas.
4. **Fix it.** A shader with the mistake that everyone makes.
5. **Your turn.** A picture to match, with hints that go from a nudge to the solution.
6. **Take it with you.** What to remember, code to copy, when to use it, what it costs, what it is called in other engines, what usually goes wrong, and where to read more.

The list of lessons is in [`src/lessons/index.ts`](src/lessons/index.ts), in the order of the page and with the block of each one. The last of its pictures is its cover. The lesson itself loads apart. Its address also goes in [`sitemap.xml`](public/sitemap.xml), and the words marked with `Term` in the `terms` of their part, so the search finds them. The tests say when one is missing. With `hidden`, a lesson is not in any list nor in the sitemap, and only opens with its address.

The pieces to write it are in [`src/lessons/book/`](src/lessons/book/):

- `Figure`, `Formula` and `Table` have a number or a title, so the text can come back to them. Formulas are LaTeX, where `\N`, `\L` and `\V` are the normal, the light and the view, with the same color as in the figures. `\va`, `\vb` and `\vc` are three vectors without a job. On a phone, what `\qquad` keeps apart goes one below the other.
- `Handle` is what can be dragged in a drawing, also with the keyboard. It calls for attention until someone moves it, and the `hint` of the `Figure` says it in words. `OnOff` takes away a part of a figure. `Plane` is a grid with numbers, with its arrows and its points to drag, and `useClock` is for what moves, always with a `PlayButton`. `Choice` is a few buttons where only one is on. `LiveFigure` is a shader in a figure, and `OpenFigure` takes it to the editor.
- `BuildSteps` keeps the picture in sight and writes what each line gives at one pixel. The task of a step looks at those values, or at the picture.
- In its text, `<Look>normal</Look>` shows the value of a name or an expression, and `<Scrub name="ambient" />` moves a number of the code. Both have to be in the code exactly like that.
- `Exercise` is for what has to match a picture, and both *Fix it* and *Your turn* use it. It goes from 0%, the starting code, to 100%, the target, and counts as solved from 95%.

Code runs on a model, or fills the whole picture if `BuildSteps` and `Exercise` do not get a `model`. `channels` are the images that it reads: the basic ones, or the ones of the library by their id.

For figures in 3D there is a small rasterizer in [`src/lessons/car/raster.ts`](src/lessons/car/raster.ts), and [`src/lessons/space/`](src/lessons/space/) has what goes around it: matrices, cameras, models, a `drawStage` that draws several of them, and arrows over the picture.

Every piece of code comes in WGSL and in GLSL, with the same names and on the same lines.

### Adding a chapter to the docs

The guide is a list of sections, each with its chapters: see [`src/docs/guide-start.tsx`](src/docs/guide-start.tsx). A new chapter shows up in the index on its own.

- `<Code>` takes the sample in WGSL and in GLSL. With `run`, it gets a button that opens it in the editor.
- `keywords` are other words that people look for, and the names from the code that it explains.
- `soon` marks a chapter about something that does not work yet. Remove it, and write the chapter, when it does.
- Add what changes to `src/docs/releases.ts`.

### Adding a node to the Unity importer

Each node is one entry in [`src/format/unity/nodes.ts`](src/format/unity/nodes.ts), written once in HLSL. The translator turns it into both languages.

- `$0` is the value of the slot with id 0, already with the type that the slot needs. `$D` is the size of the vectors, and `$s` a value shared by several outputs.
- Longer code goes in [`library.ts`](src/format/unity/library.ts) as a function. Only what a graph uses ends up in its code.
- A node that is not there lets its value through, and the import dialog says so.

The examples of the dialog are in [`src/unity/examples/`](src/unity/examples/index.ts). Only add graphs whose license allows it, and copy it to [`LICENSES.md`](src/unity/examples/LICENSES.md).

## License

[MIT](LICENSE). Some snippets and the example graphs of Unity are by other people: see the licenses of the [snippets](src/snippets/LICENSES.md) and of the [examples](src/unity/examples/LICENSES.md).
