import { Link } from 'react-router';
import { C, Code, Key, List, Note, Term } from './blocks';
import type { Section } from './contents';

const LINK = 'underline underline-offset-4 hover:no-underline';

export const START: Section = {
    id: 'start',
    title: 'Start here',
    chapters: [
        {
            id: 'first-shader',
            title: 'Your first shader',
            keywords: 'mainImage fragUV fragCoord hello world start begin',
            Body: () => (
                <>
                    <p>
                        A fragment shader is a function that runs once for every pixel and answers with its color. In ShaderHub that function is called <C>mainImage</C>.
                    </p>
                    <Code run={{ pass: 'image', name: 'My first shader' }}>
                        {{
                            wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // Red grows to the right, green grows upwards
    return vec4f(fragUV, 0.5 + 0.5 * sin(iTime), 1.0);
}`,
                            glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // Red grows to the right, green grows upwards
    return vec4(fragUV, 0.5 + 0.5 * sin(iTime), 1.0);
}`
                        }}
                    </Code>
                    <List>
                        <li>
                            <C>fragUV</C> is the position of the pixel, from 0 to 1.
                        </li>
                        <li>
                            <C>fragCoord</C> is the same position in pixels. The center of the first one is at 0.5.
                        </li>
                        <li>
                            <C>iTime</C> is the time in seconds, so the blue changes on its own.
                        </li>
                    </List>
                    <p>The origin is the bottom left corner, in both languages. Colors go from 0 to 1.</p>
                    <p>
                        <Link to="/learn/first-shader" className={LINK}>
                            Its lesson
                        </Link>{' '}
                        starts here and ends with a sunset over the sea.
                    </p>
                </>
            )
        },
        {
            id: 'editor',
            title: 'The editor',
            keywords: 'compile errors tabs restart pause autosave',
            Body: () => (
                <>
                    <p>The result is on the left and the code on the right, unless you swap them in Settings. On a narrow screen, the result is on top.</p>
                    <List>
                        <li>
                            <Term>It compiles while you write.</Term> Mistakes are marked on their line, and the last good picture stays until you fix them.
                        </li>
                        <li>
                            <Term>One tab for each pass.</Term> The plus button adds another one.
                        </li>
                        <li>
                            <Term>Channels and uniforms</Term> of the open pass are under the result, or in Inputs on a narrow screen.
                        </li>
                        <li>
                            <Term>Restart, pause, export, share and full screen</Term> are right below the canvas, next to the time and the frames per second.
                        </li>
                    </List>
                    <Note>Your shaders are saved in this browser as you write, without an account. Clearing the data of the site deletes them, unless you save them in your account.</Note>
                </>
            )
        },
        {
            id: 'languages',
            title: 'WGSL or GLSL',
            keywords: 'WebGPU WebGL Shadertoy',
            Body: () => (
                <>
                    <p>
                        Each shader uses one language, which you choose when you create it. WGSL runs on WebGPU and GLSL on WebGL 2. Passes, models, channels, uniforms and inspecting work in both, with the same result.
                    </p>
                    <p>Choose GLSL if you come from Shadertoy or need to support older browsers. Choose WGSL to learn the language of WebGPU.</p>
                    <Note>
                        Compute passes only exist in WGSL, because WebGL 2 has nothing like them.
                    </Note>
                </>
            )
        },
        {
            id: 'learn-by-doing',
            title: 'Learn by doing',
            Body: () => (
                <p>
                    This guide says how ShaderHub works. To learn how to write shaders,{' '}
                    <Link to="/learn" className={LINK}>
                        the lessons
                    </Link>{' '}
                    explain one idea at a time, with figures to play with. In the ones that have code you can change it, and press <Key>Alt</Key> and click a name to see its value.
                </p>
            )
        }
    ]
};
