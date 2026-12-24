import { C, Code, List, NotYet, Note, Table, Term, useDocsLanguage } from './blocks';
import type { Section } from './contents';

export const INPUTS: Section = {
    id: 'inputs',
    title: 'Inputs',
    chapters: [
        { id: 'built-in-uniforms', title: 'Built-in uniforms', Body: BuiltIn },
        { id: 'mouse', title: 'Mouse', Body: Mouse },
        {
            id: 'your-uniforms',
            title: 'Your own uniforms',
            Body: () => (
                <>
                    <p>
                        Add a uniform under the result to get a slider or a color picker, and use its name in the code of that pass. Changing the value does not compile anything, so it is instant.
                    </p>
                    <List>
                        <li>The types are a number, two, three or four numbers, and a color.</li>
                        <li>Each one has its own lowest and highest value, and its step.</li>
                        <li>A pass can have 64. They belong to that pass only.</li>
                    </List>
                </>
            )
        },
        {
            id: 'channels',
            title: 'Channels',
            Body: () => (
                <>
                    <p>
                        A pass has four channels, from <C>iChannel0</C> to <C>iChannel3</C>. Each one can read another pass or a texture. Imported shaders can have more, up to 12.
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
        { id: 'textures', title: 'Textures', Body: Textures },
        {
            id: 'keyboard',
            title: 'Keyboard',
            soon: true,
            Body: () => (
                <NotYet>A channel with the state of every key: held down, just pressed, and switched on or off with each press.</NotYet>
            )
        },
        {
            id: 'sound-and-video',
            title: 'Sound and video',
            soon: true,
            Body: () => <NotYet>A channel with the spectrum and the wave of a sound, and another with the current frame of a video. Both with play, rewind and mute.</NotYet>
        },
        {
            id: 'cubemaps',
            title: 'Cubemaps',
            soon: true,
            Body: () => <NotYet>A channel with a picture in every direction, for skies and reflections.</NotYet>
        }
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
                    [<C>iScene</C>, <C>SceneData</C>, 'The camera. See Mesh'],
                    [<C>iChannel0</C>, <C>{wgsl ? 'texture_2d<f32>' : 'sampler2D'}</C>, 'To iChannel3. See Channels']
                ]}
            />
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
            <Note>For now your own images only come with a Unity graph.</Note>
        </>
    );
}
