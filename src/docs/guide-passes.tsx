import { C, Code, List, Note, Table, Term, useDocsLanguage } from './blocks';
import type { Section } from './contents';

export const PASSES: Section = {
    id: 'passes',
    title: 'Passes',
    chapters: [
        {
            id: 'how-passes-work',
            title: 'How passes work',
            keywords: 'multipass texture 16 bits',
            Body: () => (
                <>
                    <p>A shader is a list of passes that run in order, every frame. Each one draws to a texture of its own, and the last one that draws is what you see.</p>
                    <Table
                        head={['Pass', 'How many', 'What it is for']}
                        rows={[
                            ['Image', 'One', 'The final result, over the whole canvas'],
                            ['Buffer', 'Any', 'A picture for other passes, or for its own next frame'],
                            ['Mesh', 'Any', 'A 3D model with its own vertex and fragment code'],
                            ['Volume', 'Any', 'A 3D texture for other passes, or for its own next frame'],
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
            keywords: 'mainImage multipass',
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
        { id: 'mesh', title: 'Mesh', keywords: 'mainVertex mainFragment VertexInput Varyings iScene model view projection camera vertex 3D torus sphere cube plane', Body: Mesh },
        { id: 'volume', title: 'Volume', keywords: 'mainVolume VOLUME_SIZE voxel 3D texture texture_3d sampler3D clouds smoke iScene', Body: Volume },
        {
            id: 'common',
            title: 'Common',
            keywords: 'shared functions include',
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
        { id: 'compute', title: 'Compute', keywords: 'mainCompute screen #storage #workgroup_count #dispatch_once SCREEN_WIDTH SCREEN_HEIGHT textureStore particles simulation buffer', Body: Compute }
    ]
};

function Volume() {
    const wgsl = useDocsLanguage() === 'wgsl';
    return (
        <>
            <p>
                A volume is a texture in 3D: a cube with 32, 64 or 128 voxels on each side. <C>mainVolume</C> runs for every one of them and gives the four numbers to keep there, which can be a color, how much smoke there is, or anything else.
            </p>
            <Code run={{ pass: 'volume', name: 'A ball of voxels' }}>
                {{
                    wgsl: `fn mainVolume(uvw : vec3f, voxel : vec3i) -> vec4f {
    // uvw goes from 0 to 1, and voxel counts from 0
    let radius = 0.35 + 0.05 * sin(uvw.y * 20.0 + iTime * 3.0);
    let ball   = step(length(uvw - 0.5), radius);
    return vec4f(uvw * ball, ball);
}`,
                    glsl: `vec4 mainVolume(vec3 uvw, ivec3 voxel) {
    // uvw goes from 0 to 1, and voxel counts from 0
    float radius = 0.35 + 0.05 * sin(uvw.y * 20.0 + iTime * 3.0);
    float ball   = step(length(uvw - 0.5), radius);
    return vec4(uvw * ball, ball);
}`
                }}
            </Code>
            <p>
                On its own you see it one slice at a time, with a slider to go through them. To draw it in 3D, choose it in a channel of another pass. That <C>iChannel</C> becomes a <C>{wgsl ? 'texture_3d<f32>' : 'sampler3D'}</C>, and you read it with three coordinates:
            </p>
            <Code>
                {{
                    wgsl: `let between = textureSampleLevel(iChannel0, bilinearSampler, uvw, 0.0); // Between voxels
let exact   = textureLoad(iChannel0, voxel, 0);                         // Only one`,
                    glsl: `vec4 between = texture(iChannel0, uvw);         // Between voxels
vec4 exact   = texelFetch(iChannel0, voxel, 0); // Only one`
                }}
            </Code>
            <List>
                <li>
                    <Term>Memory.</Term> A volume that reads itself gets its previous frame, like a Buffer. That is enough for smoke, or for something that grows.
                </li>
                <li>
                    <Term>The camera.</Term> With a Volume pass you can drag the canvas and use the wheel, as with a Mesh. An Image pass finds its rays in <C>iScene</C>: the Voxels and Clouds templates start that way.
                </li>
                <li>
                    <Term>Only once.</Term> When the code uses no channels, and nothing that changes such as <C>iTime</C> or <C>iMouse</C>, the volume is filled once and not in every frame. Noise that takes long to calculate fits well here.
                </li>
                <li>
                    <C>VOLUME_SIZE</C> is how many voxels there are on each side, as a constant. It only exists in the code of the volume. Others can use <C>{wgsl ? 'textureDimensions(iChannel0)' : 'textureSize(iChannel0, 0)'}</C>.
                </li>
                {wgsl ? (
                    <li>
                        There are no pixels here, so <C>textureSample</C> does not work inside of a volume. Use <C>textureSampleLevel</C>.
                    </li>
                ) : (
                    <li>Its channel has a filter and a wrap, like the one of an image. With Repeat, noise can go on without end.</li>
                )}
            </List>
            <Note>With 128 voxels on each side there are two million, and they take 32 MB. Start with 64, and use more only if you miss the detail.</Note>
        </>
    );
}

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
