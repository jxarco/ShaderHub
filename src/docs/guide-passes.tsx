import { C, Code, List, Note, Table, Term, useDocsLanguage } from './blocks';
import type { Section } from './contents';

export const PASSES: Section = {
    id: 'passes',
    title: 'Passes',
    chapters: [
        {
            id: 'how-passes-work',
            title: 'How passes work',
            Body: () => (
                <>
                    <p>A shader is a list of passes that run in order, every frame. Each one draws to a texture of its own, and the last one that draws is what you see.</p>
                    <Table
                        head={['Pass', 'How many', 'What it is for']}
                        rows={[
                            ['Image', 'One', 'The final result, over the whole canvas'],
                            ['Buffer', 'Any', 'A picture for other passes, or for its own next frame'],
                            ['Mesh', 'Any', 'A 3D model with its own vertex and fragment code'],
                            ['Compute', 'Any', 'Code that writes wherever it wants. Only in WGSL'],
                            ['Common', 'One', 'Code that every other pass can use']
                        ]}
                    />
                    <p>
                        The textures keep 16 bits for each component, so a pass can store values below 0 or above 1. While a pass is open, <Term>Only</Term> next to Preview shows that pass instead of the final result.
                    </p>
                </>
            )
        },
        {
            id: 'image-and-buffer',
            title: 'Image and Buffer',
            Body: () => (
                <>
                    <p>
                        Both define <C>mainImage</C> and run it for every pixel. The only difference is their place: a Buffer draws something for others to read, and Image is the end.
                    </p>
                    <Code>
                        {{
                            wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f`,
                            glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord)`
                        }}
                    </Code>
                    <p>
                        To read a Buffer, choose it in one of the channels of the pass that needs it. A Buffer can also read itself: see <a href="#channels" className="underline underline-offset-4 hover:no-underline">Channels</a>.
                    </p>
                </>
            )
        },
        { id: 'mesh', title: 'Mesh', Body: Mesh },
        {
            id: 'common',
            title: 'Common',
            Body: () => (
                <>
                    <p>What you write in Common is available in every pass: constants, functions, structs and defines. It draws nothing.</p>
                    <Code>
                        {{
                            wgsl: `const PI = 3.14159265;

fn rotate(p : vec2f, angle : f32) -> vec2f {
    let c = cos(angle);
    let s = sin(angle);
    return vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
}`,
                            glsl: `const float PI = 3.14159265;

vec2 rotate(vec2 p, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}`
                        }}
                    </Code>
                    <p>A mistake in Common is marked in Common, on its own line, even though it breaks the passes that use it.</p>
                </>
            )
        },
        { id: 'compute', title: 'Compute', Body: Compute }
    ]
};

function Compute() {
    return (
        <>
            <p>
                A compute pass runs code that is not tied to a pixel: particles, simulations, or anything that has to remember more than a picture. It only works in WGSL, because WebGL does not have it.
            </p>
            <p>
                <C>mainCompute</C> runs once for every pixel, and <C>textureStore</C> writes in <C>screen</C>, the picture of the pass. Other passes read it in a channel. Row 0 is the bottom, and what nobody writes stays empty.
            </p>
            <Code run={{ pass: 'compute', name: 'A compute pass' }}>
                {{
                    wgsl: `fn mainCompute(id : vec3u) {
    let size = textureDimensions(screen);
    if (id.x >= size.x || id.y >= size.y) { return; }

    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    textureStore(screen, id.xy, vec4f(uv, 0.5 + 0.5 * sin(iTime), 1.0));
}`
                }}
            </Code>
            <p>A pass can also have functions of its own with <C>@compute</C>, which run in the order they are written. These directives say how:</p>
            <Table
                head={['Directive', 'What it does']}
                rows={[
                    [<C>{'#storage dots array<vec4f, 1024>'}</C>, 'Memory that stays from one frame to the next, and starts at 0. Any type works, also your own structs'],
                    [<C>#workgroup_count update 16 1 1</C>, 'How many groups of that function to run. Without it, enough to cover the canvas'],
                    [<C>#dispatch_once start</C>, 'Runs that function only in the first frame']
                ]}
            />
            <List>
                <li>
                    <Term>Other passes can use the same storage.</Term> Write the same <C>#storage</C> line in them. Compute passes can change it, and the rest can only read it.
                </li>
                <li>
                    <C>SCREEN_WIDTH</C> and <C>SCREEN_HEIGHT</C> have the size of the canvas where WGSL needs a constant, such as the size of an array. When the canvas changes, the pass starts again.
                </li>
                <li>Restart, and any change in the code of the pass, run the functions with <C>#dispatch_once</C> again.</li>
            </List>
            <p>The Compute template moves 32,768 particles this way. Press the picture to pull them.</p>
        </>
    );
}

function Mesh() {
    const wgsl = useDocsLanguage() === 'wgsl';
    const [vec2, vec3, vec4] = wgsl ? ['vec2f', 'vec3f', 'vec4f'] : ['vec2', 'vec3', 'vec4'];
    return (
        <>
            <p>
                Draws a torus, a sphere, a cube or a plane. <C>mainVertex</C> places each vertex, and <C>mainFragment</C> colors each pixel of the model. Drag the canvas to turn it and use the wheel to get closer.
            </p>
            <Code run={{ pass: 'mesh', name: 'Normals of a torus' }}>
                {{
                    wgsl: `fn mainVertex(v : VertexInput) -> Varyings {
    var out : Varyings;
    out.worldPos = (iScene.model * vec4f(v.position, 1.0)).xyz;
    out.position = iScene.viewProjection * vec4f(out.worldPos, 1.0);
    out.normal   = (iScene.model * vec4f(v.normal, 0.0)).xyz;
    out.texcoord = v.uv;
    return out;
}

fn mainFragment(in : Varyings) -> vec4f {
    return vec4f(normalize(in.normal) * 0.5 + 0.5, 1.0);
}`,
                    glsl: `Varyings mainVertex(VertexInput v) {
    Varyings o;
    o.worldPos = (iScene.model * vec4(v.position, 1.0)).xyz;
    o.position = iScene.viewProjection * vec4(o.worldPos, 1.0);
    o.normal   = (iScene.model * vec4(v.normal, 0.0)).xyz;
    o.texcoord = v.uv;
    return o;
}

vec4 mainFragment(Varyings i) {
    return vec4(normalize(i.normal) * 0.5 + 0.5, 1.0);
}`
                }}
            </Code>
            <p>
                <C>VertexInput</C> has the data of the model, and <C>iScene</C> the camera:
            </p>
            <Table
                head={['Name', 'Type', 'What it is']}
                rows={[
                    [<C>v.position</C>, <C>{vec3}</C>, 'Position in the model'],
                    [<C>v.normal</C>, <C>{vec3}</C>, 'Direction the surface faces'],
                    [<C>v.uv</C>, <C>{vec2}</C>, 'Texture coordinates'],
                    [<C>v.tangent</C>, <C>{vec4}</C>, 'Direction in which u grows. With the normal, it places normal maps'],
                    [<C>iScene.model</C>, <C>{wgsl ? 'mat4x4f' : 'mat4'}</C>, 'From the model to the world'],
                    [<C>iScene.view</C>, <C>{wgsl ? 'mat4x4f' : 'mat4'}</C>, 'From the world to the camera'],
                    [<C>iScene.projection</C>, <C>{wgsl ? 'mat4x4f' : 'mat4'}</C>, 'From the camera to the screen'],
                    [<C>iScene.viewProjection</C>, <C>{wgsl ? 'mat4x4f' : 'mat4'}</C>, 'The last two together'],
                    [<C>iScene.cameraPos</C>, <C>{vec3}</C>, 'Where the camera is in the world']
                ]}
            />
            <p>
                <C>Varyings</C> carries values from one function to the other. Declare your own <C>struct Varyings</C> to send different ones:
            </p>
            <Code>
                {{
                    wgsl: `struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) normal : vec3f,
    @location(1) height : f32,
}`,
                    glsl: `struct Varyings {
    vec4 position;
    vec3 normal;
    float height;
};`
                }}
            </Code>
            <List>
                <li>
                    <C>position</C> is the only field that must be there, as a <C>{vec4}</C>.
                </li>
                <li>Where there is no model, the texture of the pass is empty and its alpha is 0. An Image pass can use that to draw a background.</li>
                <li>
                    The edges of the model are smooth. There, the color is the one of the model and the alpha says how much of the pixel it fills, so <C>mix(background, mesh.rgb, mesh.a)</C> is all it takes.
                </li>
            </List>
            <Note>
                Edges that your code draws, for example with <C>step</C> or <C>discard</C>, are not smoothed. For those, look at Antialiasing in the snippets.
            </Note>
        </>
    );
}
