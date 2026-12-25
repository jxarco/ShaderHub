import { C, Code, List, Note, Table, Term, useDocsLanguage } from './blocks';
import type { Section } from './contents';

export const INPUTS: Section = {
    id: 'inputs',
    title: 'Inputs',
    chapters: [
        { id: 'built-in-uniforms', title: 'Built-in uniforms', keywords: 'iTime iTimeDelta iFrame iRefreshRate iResolution iDate fps', Body: BuiltIn },
        { id: 'mouse', title: 'Mouse', keywords: 'iMouse iMouse.pos iMouse.start iMouse.delta iMouse.press iMouse.click iMouse.scroll wheel touch pointer click', Body: Mouse },
        {
            id: 'your-uniforms',
            title: 'Your own uniforms',
            keywords: 'custom slider control color picker range parameters var<uniform>',
            Body: YourUniforms
        },
        {
            id: 'channels',
            title: 'Channels',
            keywords: 'iChannel0 iChannel1 iChannel2 iChannel3 feedback previous frame texture sampler2D',
            Body: () => (
                <>
                    <p>
                        A pass has four channels, from <C>iChannel0</C> to <C>iChannel3</C>. Each one can read another pass, a texture, a cubemap, a sound, a video or the keyboard. Imported shaders can have more, up to 12.
                    </p>
                    <Code>
                        {{
                            wgsl: `let color = textureSample(iChannel0, bilinearSampler, fragUV);`,
                            glsl: `vec4 color = texture(iChannel0, fragUV);`
                        }}
                    </Code>
                    <p>
                        <Term>Feedback.</Term> A pass that reads itself, or one that runs later, gets the picture of the previous frame. That is how trails, simulations and accumulation work. This Buffer reads itself in <C>iChannel0</C> and fades a little every second:
                    </p>
                    <Code>
                        {{
                            wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let previous = textureSample(iChannel0, bilinearSampler, fragUV).rgb;
    let spot     = smoothstep(30.0, 25.0, distance(fragCoord, iMouse.pos));

    // By time and not by frame, so it looks the same on every screen
    let fade = pow(0.4, iTimeDelta);
    return vec4f(max(previous * fade, vec3f(spot)), 1.0);
}`,
                            glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    vec3  previous = texture(iChannel0, fragUV).rgb;
    float spot     = smoothstep(30.0, 25.0, distance(fragCoord, iMouse.pos));

    // By time and not by frame, so it looks the same on every screen
    float fade = pow(0.4, iTimeDelta);
    return vec4(max(previous * fade, vec3(spot)), 1.0);
}`
                        }}
                    </Code>
                    <p>The Feedback template starts with this already connected.</p>
                </>
            )
        },
        { id: 'textures', title: 'Textures', keywords: 'nearestSampler bilinearSampler trilinearSampler nearestRepeatSampler bilinearRepeatSampler trilinearRepeatSampler filter wrap mipmap repeat clamp textureSample', Body: Textures },
        { id: 'images-by-address', title: 'Images from an address', keywords: 'url link picture photo png jpg CORS Wikimedia Imgur', Body: Images },
        { id: 'keyboard', title: 'Keyboard', keywords: 'keyDown keyPressed keyState keys arrows', Body: Keys },
        { id: 'sound-and-video', title: 'Sound and video', keywords: 'audio music microphone webcam camera spectrum fft mp3 mp4', Body: SoundAndVideo },
        { id: 'cubemaps', title: 'Cubemaps', keywords: 'panorama sky environment reflection texture_cube samplerCube skybox hdr', Body: Cubemaps }
    ]
};

function BuiltIn() {
    const wgsl = useDocsLanguage() === 'wgsl';
    const [float, int, vec2, vec4] = wgsl ? ['f32', 'i32', 'vec2f', 'vec4f'] : ['float', 'int', 'vec2', 'vec4'];
    return (
        <>
            <p>Every pass can read these, without declaring anything.</p>
            <Table
                head={['Name', 'Type', 'What it is']}
                rows={[
                    [<C>iTime</C>, <C>{float}</C>, 'Seconds since the start'],
                    [<C>iTimeDelta</C>, <C>{float}</C>, 'Seconds since the previous frame'],
                    [<C>iFrame</C>, <C>{int}</C>, 'Frames since the start'],
                    [<C>iRefreshRate</C>, <C>{int}</C>, 'Frames per second'],
                    [<C>iResolution</C>, <C>{vec2}</C>, 'Size of the canvas, in pixels'],
                    [<C>iDate</C>, <C>{vec4}</C>, 'Year, month from 0 to 11, day, and seconds since midnight'],
                    [<C>iMouse</C>, <C>MouseData</C>, 'See Mouse'],
                    [<C>iScene</C>, <C>SceneData</C>, 'The camera. See Mesh and Volume'],
                    [<C>iChannel0</C>, <C>{wgsl ? 'texture_2d<f32>' : 'sampler2D'}</C>, 'To iChannel3. See Channels']
                ]}
            />
        </>
    );
}

function YourUniforms() {
    const wgsl = useDocsLanguage() === 'wgsl';
    return (
        <>
            <p>
                Declare a uniform in the code and it gets a control, both next to its line and under the result. Its comment says where it starts and how far it goes. Moving the control writes the new value there, so it goes wherever the code goes.
            </p>
            <Code run={{ pass: 'image', name: 'Uniforms with controls' }}>
                {{
                    wgsl: `var<uniform> speed : f32;   // 1.0, [0.0, 5.0]
var<uniform> tint : vec3f;  // 1.0, 0.5, 0.2 color
var<uniform> shape : i32;   // 0 {stripes, rings}
var<uniform> invert : bool; // false

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let place = select(fragUV.x, distance(fragUV, vec2f(0.5)) * 2.0, shape == 1);
    var wave  = 0.5 + 0.5 * sin(place * 20.0 - iTime * speed);
    if (invert) { wave = 1.0 - wave; }
    return vec4f(tint * wave, 1.0);
}`,
                    glsl: `uniform float speed;  // 1.0, [0.0, 5.0]
uniform vec3 tint;    // 1.0, 0.5, 0.2 color
uniform int shape;    // 0 {stripes, rings}
uniform bool invert;  // false

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    float place = shape == 1 ? distance(fragUV, vec2(0.5)) * 2.0 : fragUV.x;
    float wave  = 0.5 + 0.5 * sin(place * 20.0 - iTime * speed);
    if (invert) wave = 1.0 - wave;
    return vec4(tint * wave, 1.0);
}`
                }}
            </Code>
            <Table
                head={['In the comment', 'What it does']}
                rows={[
                    [<C>1.0</C>, 'The value. Several numbers for a vector, and one is enough when all are the same'],
                    [<C>[0.0, 5.0]</C>, 'The lowest and the highest. A third number is the step'],
                    [<C>color</C>, 'A color picker, for three numbers'],
                    [<C>{'{stripes, rings}'}</C>, 'Names for the values of a whole number, from 0']
                ]}
            />
            <List>
                <li>
                    The types are {wgsl ? <><C>f32</C>, <C>i32</C>, <C>bool</C>, <C>vec2f</C>, <C>vec3f</C> and <C>vec4f</C></> : <><C>float</C>, <C>int</C>, <C>bool</C>, <C>vec2</C>, <C>vec3</C> and <C>vec4</C></>}. After all that, the comment can say anything else.
                </li>
                <li>The ones in Common reach every pass, with the same value.</li>
                <li>Add, under the result, writes the line for you. A pass can have 64.</li>
                <li>Changing a value does not compile anything, so it is instant.</li>
            </List>
        </>
    );
}

function Images() {
    const wgsl = useDocsLanguage() === 'wgsl';
    return (
        <>
            <p>Declare a texture with an address in its comment, and read it by its name. It does not take any of the four channels.</p>
            <Code>
                {{
                    wgsl: `var photo : texture_2d<f32>; // https://example.com/photo.png

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    return textureSample(photo, bilinearSampler, fragUV);
}`,
                    glsl: `uniform sampler2D photo; // https://example.com/photo.png [linear clamp]

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    return texture(photo, fragUV);
}`
                }}
            </Code>
            <List>
                {!wgsl && (
                    <li>
                        Between brackets go its filter, <C>nearest</C>, <C>linear</C> or <C>mipmap</C>, and its wrap, <C>clamp</C> or <C>repeat</C>. Without them it is <C>mipmap</C> and <C>repeat</C>.
                    </li>
                )}
                <li>
                    <Term>Not every site allows it.</Term> Browsers only let a page read an image when the site of that image agrees. Wikimedia, Imgur and the raw files of GitHub do. When one does not, its line says so.
                </li>
                <li>
                    A basic image works too, by its name: <C>white</C>, <C>grey</C>, <C>black</C>, <C>red</C>, <C>normal</C>, <C>noise</C>, <C>ramp</C> or <C>grid</C>.
                </li>
                <li>A pass can read 12 images and channels in total.</li>
            </List>
            <Note>Whoever opens the shader downloads the image from that address, so the shader needs it to stay there.</Note>
        </>
    );
}

function Keys() {
    const wgsl = useDocsLanguage() === 'wgsl';
    return (
        <>
            <p>
                Choose Keyboard in a channel, and ask for any key by its code. The answer is 1 or 0. Click the picture first: while you write code, the keys belong to the code.
            </p>
            <Table
                head={['Function', 'When it is 1']}
                rows={[
                    [<C>keyDown(iChannel0, 32)</C>, 'While the key is held down'],
                    [<C>keyPressed(iChannel0, 32)</C>, 'Only in the frame of each press'],
                    [<C>keyState(iChannel0, 32)</C>, 'It switches between 0 and 1 with each press']
                ]}
            />
            <List>
                <li>
                    Letters and digits have the code of their capital: A is 65, Z is 90, 0 is 48. Space is 32, Enter 13 and Shift 16. The arrows are 37 left, 38 up, 39 right and 40 down.
                </li>
                <li>
                    It is a texture with 256 columns, one for each key, and three rows, in the order of the table. <C>{wgsl ? 'textureLoad' : 'texelFetch'}</C> reads it too.
                </li>
                <li>
                    In the code, <C>{wgsl ? 'var keys : texture_2d<f32>; // keyboard' : 'uniform sampler2D keys; // keyboard'}</C> does the same without a channel.
                </li>
            </List>
            <p>The Keyboard template is a ball that moves with the arrows. A Buffer remembers where it is.</p>
        </>
    );
}

function SoundAndVideo() {
    const wgsl = useDocsLanguage() === 'wgsl';
    return (
        <>
            <p>
                <Term>A sound</Term> is a texture of 512 by 2. The first row is its spectrum, from low to high, and the second one its wave, which rests at 0.5.
            </p>
            <Code>
                {{
                    wgsl: `let bass = textureLoad(iChannel0, vec2i(4, 0), 0).x;
let wave = textureLoad(iChannel0, vec2i(i32(fragUV.x * 511.0), 1), 0).x;`,
                    glsl: `float bass = texelFetch(iChannel0, ivec2(4, 0), 0).x;
float wave = texelFetch(iChannel0, ivec2(int(fragUV.x * 511.0), 1), 0).x;`
                }}
            </Code>
            <p>
                <Term>A video</Term> is read like any other image. It starts without sound.
            </p>
            <List>
                <li>Under the channel you can play it, start it again and mute it. Muting does not change what the shader gets.</li>
                <li>Pausing the shader pauses its sounds and its videos, and Restart takes them back to the start.</li>
                <li>
                    The library has some of each, and in the code you can use any address: {wgsl ? <C>{'var song : texture_2d<f32>; // https://example.com/song.mp3'}</C> : <C>uniform sampler2D song; // https://example.com/song.mp3</C>}. The end of the address says what it is.
                </li>
                <li>
                    Your microphone and your webcam are there as well, or as <C>microphone</C> and <C>webcam</C> in the code. The browser asks first, and nothing leaves it. The Webcam template draws you with neon lights.
                </li>
            </List>
            <Note>Browsers do not play sounds in a page until you click it. When that happens, the picture has a button to start.</Note>
        </>
    );
}

function Cubemaps() {
    return (
        <>
            <p>A cubemap is a picture in every direction. Read it with a direction instead of a position: the view ray for the sky, or its reflection for something that shines.</p>
            <Code>
                {{
                    wgsl: `let sky     = textureSample(iChannel0, trilinearSampler, ray).rgb;
let shine   = textureSample(iChannel0, trilinearSampler, reflect(ray, normal)).rgb;
let blurred = textureSampleLevel(iChannel0, trilinearSampler, reflect(ray, normal), 5.0).rgb;`,
                    glsl: `vec3 sky     = texture(iChannel0, ray).rgb;
vec3 shine   = texture(iChannel0, reflect(ray, normal)).rgb;
vec3 blurred = textureLod(iChannel0, reflect(ray, normal), 5.0).rgb;`
                }}
            </Code>
            <p>Its small mipmaps are blurred, which is an easy way to get a rough surface. The Cubemap template has a sky and a model that reflects it.</p>
            <p>
                The library has some in the list of a channel. You can also declare one from any address, like an image. In the panel, it is <Term>Add</Term>, <Term>Cubemap from an address</Term>.
            </p>
            <Code>
                {{
                    wgsl: `var sky : texture_cube<f32>; // https://example.com/panorama.jpg`,
                    glsl: `uniform samplerCube sky; // https://example.com/panorama.jpg`
                }}
            </Code>
            <Table
                head={['What it can be', 'How it is known']}
                rows={[
                    ['A panorama', 'Twice as wide as high'],
                    ['Six faces in a cross', '4 by 3, or 3 by 4'],
                    ['Six faces in a row or a column', 'Right, left, top, bottom, front and back'],
                    ['Six images', <C>{'https://example.com/{px,nx,py,ny,pz,nz}.jpg'}</C>],
                    [<>A <C>.zip</C></>, <>With <C>px</C>, <C>nx</C>, <C>py</C>, <C>ny</C>, <C>pz</C> and <C>nz</C> as images</>]
                ]}
            />
            <List>
                <li>The names between braces can be any six, always in that order: right, left, top, bottom, front and back.</li>
                <li>The middle of the panorama, or the front face, is where the camera looks at first: towards -z.</li>
                <li>
                    HDR files, such as <C>.hdr</C> and <C>.exr</C>, do not work yet.
                </li>
            </List>
            <Note>Shaders from the first version see their cubemaps upside down, because that is how they were written.</Note>
        </>
    );
}

function Mouse() {
    const wgsl = useDocsLanguage() === 'wgsl';
    const [float, vec2] = wgsl ? ['f32', 'vec2f'] : ['float', 'vec2'];
    return (
        <>
            <p>The position follows the pointer while you hold a button or a finger on the canvas. Until the first press, it is in the center.</p>
            <Table
                head={['Name', 'Type', 'What it is']}
                rows={[
                    [<C>iMouse.pos</C>, <C>{vec2}</C>, 'Position, in pixels'],
                    [<C>iMouse.start</C>, <C>{vec2}</C>, 'Where the last press started'],
                    [<C>iMouse.delta</C>, <C>{vec2}</C>, 'From the position back to the start'],
                    [<C>iMouse.press</C>, <C>{float}</C>, 'Button held down: 0 left, 1 middle, 2 right, or -1 for none'],
                    [<C>iMouse.click</C>, <C>{float}</C>, 'The same, but only in the frame of the press'],
                    [<C>iMouse.scroll</C>, <C>{float}</C>, 'How far the wheel has moved. Up is positive']
                ]}
            />
            <Code run={{ pass: 'image', name: 'Follow the mouse' }}>
                {{
                    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let dist   = distance(fragCoord, iMouse.pos) / iResolution.y;
    let circle = smoothstep(0.2, 0.19, dist);
    return vec4f(vec3f(circle), 1.0);
}`,
                    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    float dist   = distance(fragCoord, iMouse.pos) / iResolution.y;
    float circle = smoothstep(0.2, 0.19, dist);
    return vec4(vec3(circle), 1.0);
}`
                }}
            </Code>
            <p>The Mouse template is a grid of eyes that look where you press. The wheel shows more of them.</p>
        </>
    );
}

function Textures() {
    const wgsl = useDocsLanguage() === 'wgsl';
    return (
        <>
            <p>Channels can also read the images of the library, and a few basic ones: plain colors, a grid, noise and a flat normal map. All of them have mipmaps, so they stay clean when they get small.</p>
            {wgsl ? (
                <>
                    <p>In WGSL the code chooses how to read a texture, with one of these samplers:</p>
                    <Table
                        head={['Sampler', 'What it does']}
                        rows={[
                            [<C>nearestSampler</C>, 'The closest pixel, for hard edges'],
                            [<C>bilinearSampler</C>, 'A mix of the closest four'],
                            [<C>trilinearSampler</C>, 'The same, using the mipmaps'],
                            [<C>nearestRepeatSampler</C>, 'The first one, repeating the image'],
                            [<C>bilinearRepeatSampler</C>, 'The second one, repeating the image'],
                            [<C>trilinearRepeatSampler</C>, 'The third one, repeating the image']
                        ]}
                    />
                </>
            ) : (
                <p>
                    In GLSL the filter and the wrap are options of the channel: linear, nearest or mipmap, and clamp or repeat. Read the texture with <C>texture</C>, or <C>textureLod</C> to choose the mipmap.
                </p>
            )}
            <p>The Texture template bends a picture behind ribbed glass. The Text template writes with a font of the library, which also has the distance to the edge of each letter in its alpha, for outlines and glows.</p>
            <Note>
                To use a picture of your own, put it somewhere with an address: see <a href="#images-by-address" className="underline underline-offset-4 hover:no-underline">Images from an address</a>.
            </Note>
        </>
    );
}
