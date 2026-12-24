import bands from '@/assets/lessons/torus-bands.jpg';
import stripes from '@/assets/lessons/torus-stripes.jpg';
import twist from '@/assets/lessons/torus-twist.jpg';
import uv from '@/assets/lessons/torus-uv.jpg';
import type { Lesson } from './lesson';
import { Code, Look } from './look';

const wgsl = (body: string) => `fn mainFragment(in : Varyings) -> vec4f {\n${body}\n}`;
const glsl = (body: string) => `vec4 mainFragment(Varyings i) {\n${body}\n}`;

/** The same code except for how the stripes are placed. */
const striped = (position: string) => ({
    wgsl: wgsl(`    let uv = in.texcoord;

    let bands   = fract(${position});
    let stripes = step(0.5, bands);
    let orange  = vec3f(1.0, 0.45, 0.12);
    let navy    = vec3f(0.1, 0.16, 0.62);
    let color   = mix(orange, navy, stripes);

    let light   = normalize(vec3f(0.6, 0.8, 0.5));
    let diffuse = max(dot(normalize(in.normal), light), 0.0);
    return vec4f(color * (0.15 + diffuse), 1.0);`),
    glsl: glsl(`    vec2 uv = i.texcoord;

    float bands   = fract(${position});
    float stripes = step(0.5, bands);
    vec3  orange  = vec3(1.0, 0.45, 0.12);
    vec3  navy    = vec3(0.1, 0.16, 0.62);
    vec3  color   = mix(orange, navy, stripes);

    vec3  light   = normalize(vec3(0.6, 0.8, 0.5));
    float diffuse = max(dot(normalize(i.normal), light), 0.0);
    return vec4(color * (0.15 + diffuse), 1.0);`)
});

export const uvsToStripes: Lesson = {
    slug: 'uvs-to-stripes',
    title: 'From UVs to stripes',
    summary: 'Three steps to paint a pattern on a torus without any texture, then a twist to match by yourself.',
    images: [uv, bands, stripes, twist],
    model: 'torus',
    intro: 'Every point of a model carries two numbers that say where it is on the surface, like a street and a house number. They are called UVs, and with a bit of arithmetic they turn into patterns.',
    steps: [
        {
            id: 'uv',
            title: 'See the UVs',
            code: {
                wgsl: wgsl(`    let uv = in.texcoord;

    return vec4f(uv.x, uv.y, 0.0, 1.0);`),
                glsl: glsl(`    vec2 uv = i.texcoord;

    return vec4(uv.x, uv.y, 0.0, 1.0);`)
            },
            text: (
                <>
                    <p>
                        On this torus, <Look>uv.x</Look> goes once around the ring and shows as red. <Look>uv.y</Look> goes once around the tube and shows as green. Both start at 0 and end at 1.
                    </p>
                    <p>Drag the torus until you find two hard edges. That is where 1 meets 0 again, and it will matter later.</p>
                </>
            )
        },
        {
            id: 'bands',
            title: 'Repeat them',
            code: {
                wgsl: wgsl(`    let uv = in.texcoord;

    let bands = fract(uv.x * 12.0);
    return vec4f(vec3f(bands), 1.0);`),
                glsl: glsl(`    vec2 uv = i.texcoord;

    float bands = fract(uv.x * 12.0);
    return vec4(vec3(bands), 1.0);`)
            },
            text: (
                <>
                    <p>
                        <Look>uv.x * 12.0</Look> goes from 0 to 12 around the ring. <Code>fract</Code> keeps only the decimals, so <Look>bands</Look> climbs from 0 to 1 and starts over, twelve times.
                    </p>
                    <p>Change the 12 to get more or fewer bands. Then try 12.5: the last band is cut in half, right at one of the edges you found before.</p>
                </>
            )
        },
        {
            id: 'stripes',
            title: 'Cut and color',
            code: striped('uv.x * 12.0'),
            text: (
                <>
                    <p>
                        <Code>step(0.5, bands)</Code> is 0 below 0.5 and 1 above it. That turns each soft band into a hard edge, which you can see in <Look>stripes</Look>.
                    </p>
                    <p>
                        <Code>mix</Code> blends two colors: 0 gives the first one, 1 gives the second. As <Look>stripes</Look> is only ever 0 or 1, <Look>color</Look> is always one or the other. The last three lines
                        are the light from the first lesson.
                    </p>
                    <p>Change the 0.5 to make one color wider than the other.</p>
                </>
            )
        }
    ],
    challenge: {
        id: 'twist',
        title: 'Your turn: twist them',
        task: (
            <p>
                Each stripe goes straight around the tube and ends where it started. Twist them, so that a stripe has moved two places along the ring by the time it comes back around. You only need to change
                the line that sets <Look>bands</Look>.
            </p>
        ),
        start: striped('uv.x * 12.0'),
        target: striped('uv.x * 12.0 + uv.y * 2.0'),
        hints: [
            {
                text: (
                    <>
                        The stripes only depend on <Look>uv.x</Look>, so they can’t change on their way around the tube. The number that does change there is <Code>uv.y</Code>.
                    </>
                )
            },
            {
                text: (
                    <>
                        Add <Code>uv.y</Code> inside <Code>fract</Code>, after the 12. The stripes lean, but they only move one place.
                    </>
                )
            },
            {
                text: 'Multiply it by the number of places to move. If the stripes lean the wrong way, change the sign. The whole line is:',
                code: {
                    wgsl: 'let bands = fract(uv.x * 12.0 + uv.y * 2.0);',
                    glsl: 'float bands = fract(uv.x * 12.0 + uv.y * 2.0);'
                }
            }
        ],
        solved: 'It matches, and both ends of every stripe meet because 2 is a whole number. This is the Candy torus from the home page without its rim light, and you already know how to add that.'
    }
};
