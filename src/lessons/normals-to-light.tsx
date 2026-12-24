import diffuse from '@/assets/lessons/sphere-diffuse.jpg';
import lit from '@/assets/lessons/sphere-lit.jpg';
import normal from '@/assets/lessons/sphere-normal.jpg';
import rim from '@/assets/lessons/sphere-rim.jpg';
import type { Lesson } from './lesson';
import { Code, Look } from './look';

const wgsl = (body: string) => `fn mainFragment(in : Varyings) -> vec4f {\n${body}\n}`;
const glsl = (body: string) => `vec4 mainFragment(Varyings i) {\n${body}\n}`;

export const normalsToLight: Lesson = {
    slug: 'normals-to-light',
    title: 'From normals to light',
    summary: 'Three steps on one sphere, then a rim light to match by yourself.',
    images: [normal, diffuse, lit, rim],
    model: 'sphere',
    intro: 'A normal is an arrow pointing straight out of the surface. It has no color of its own, but we can paint its three numbers as red, green and blue. Once you can see it, lighting is one line of code.',
    steps: [
        {
            id: 'normal',
            title: 'Start with the normal',
            code: {
                wgsl: wgsl(`    let normal = normalize(in.normal);

    return vec4f(normal * 0.5 + 0.5, 1.0);`),
                glsl: glsl(`    vec3 normal = normalize(i.normal);

    return vec4(normal * 0.5 + 0.5, 1.0);`)
            },
            text: (
                <>
                    <p>
                        Red is how much the arrow points to the right, green is up and blue is towards the front. Drag the sphere: the colors turn with it, because the normal belongs to the surface and not to
                        the camera.
                    </p>
                    <p>
                        Each number in <Look>normal</Look> goes from -1 to 1, but a color can’t be negative. That is why the code returns <Look>normal * 0.5 + 0.5</Look>, which fits between 0 and 1. Click either
                        of them to see its value, then move the pointer over the sphere to read the numbers.
                    </p>
                </>
            )
        },
        {
            id: 'diffuse',
            title: 'Compare it with the light',
            code: {
                wgsl: wgsl(`    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.6, 0.8, 0.5));

    let diffuse = max(dot(normal, light), 0.0);
    return vec4f(vec3f(diffuse), 1.0);`),
                glsl: glsl(`    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.6, 0.8, 0.5));

    float diffuse = max(dot(normal, light), 0.0);
    return vec4(vec3(diffuse), 1.0);`)
            },
            text: (
                <>
                    <p>
                        <Look>light</Look> is another arrow: the direction the light comes from. It is the same for the whole sphere, so it shows as one flat color.
                    </p>
                    <p>
                        <Look>dot(normal, light)</Look> is 1 where the surface faces the light, 0 where it is side-on, and negative behind. <Code>max</Code> throws the negative part away, because a surface can’t
                        receive less than no light. That is <Look>diffuse</Look>.
                    </p>
                    <p>Change the three numbers of the light and watch the bright side move.</p>
                </>
            )
        },
        {
            id: 'color',
            title: 'Give it a color',
            code: {
                wgsl: wgsl(`    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.6, 0.8, 0.5));
    let orange = vec3f(1.0, 0.45, 0.12);

    let diffuse = max(dot(normal, light), 0.0);
    let color   = orange * (0.08 + diffuse);
    return vec4f(color, 1.0);`),
                glsl: glsl(`    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.6, 0.8, 0.5));
    vec3 orange = vec3(1.0, 0.45, 0.12);

    float diffuse = max(dot(normal, light), 0.0);
    vec3  color   = orange * (0.08 + diffuse);
    return vec4(color, 1.0);`)
            },
            text: (
                <>
                    <p>
                        Light multiplies color. Where <Look>diffuse</Look> is 1 you get all of the <Look>orange</Look>, and where it is 0 you get none.
                    </p>
                    <p>
                        A real shadow is never fully black, because some light bounces off everything around it. The <Code>0.08</Code> stands for all of that. Set it to 0 to see how flat the dark side becomes.
                    </p>
                </>
            )
        }
    ],
    challenge: {
        id: 'rim',
        title: 'Your turn: rim light',
        task: (
            <p>
                Make the edge glow blue where the surface turns away from the camera. The code already has <Look>view</Look>, an arrow from the surface to the camera, and the <Look>blue</Look> to use.
            </p>
        ),
        start: {
            wgsl: wgsl(`    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.6, 0.8, 0.5));
    let view   = normalize(iScene.cameraPos - in.worldPos);
    let orange = vec3f(1.0, 0.45, 0.12);
    let blue   = vec3f(0.45, 0.75, 1.0);

    let diffuse = max(dot(normal, light), 0.0);
    let color   = orange * (0.08 + diffuse);
    return vec4f(color, 1.0);`),
            glsl: glsl(`    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.6, 0.8, 0.5));
    vec3 view   = normalize(iScene.cameraPos - i.worldPos);
    vec3 orange = vec3(1.0, 0.45, 0.12);
    vec3 blue   = vec3(0.45, 0.75, 1.0);

    float diffuse = max(dot(normal, light), 0.0);
    vec3  color   = orange * (0.08 + diffuse);
    return vec4(color, 1.0);`)
        },
        target: {
            wgsl: wgsl(`    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.6, 0.8, 0.5));
    let view   = normalize(iScene.cameraPos - in.worldPos);
    let orange = vec3f(1.0, 0.45, 0.12);
    let blue   = vec3f(0.45, 0.75, 1.0);

    let diffuse = max(dot(normal, light), 0.0);
    let rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    let color   = orange * (0.08 + diffuse) + blue * rim;
    return vec4f(color, 1.0);`),
            glsl: glsl(`    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.6, 0.8, 0.5));
    vec3 view   = normalize(iScene.cameraPos - i.worldPos);
    vec3 orange = vec3(1.0, 0.45, 0.12);
    vec3 blue   = vec3(0.45, 0.75, 1.0);

    float diffuse = max(dot(normal, light), 0.0);
    float rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    vec3  color   = orange * (0.08 + diffuse) + blue * rim;
    return vec4(color, 1.0);`)
        },
        hints: [
            {
                text: (
                    <>
                        You already compared the normal with the light. Compare it with <Look>view</Look> in the same way: the result is 1 in the middle of the sphere and 0 at the edge.
                    </>
                )
            },
            {
                text: (
                    <>
                        The glow has to be strong at the edge, so take that number away from 1. Then add it to the color, multiplied by <Look>blue</Look>.
                    </>
                )
            },
            {
                text: (
                    <>
                        Now it reaches too far into the sphere, so the match can still be 0%. <Code>pow(x, 3.0)</Code> keeps 1 as it is and pushes everything else towards 0, so only a thin line stays bright.
                    </>
                )
            },
            {
                text: 'All together, in place of the line that sets the color:',
                code: {
                    wgsl: `let rim   = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
let color = orange * (0.08 + diffuse) + blue * rim;`,
                    glsl: `float rim   = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
vec3  color = orange * (0.08 + diffuse) + blue * rim;`
                }
            }
        ],
        solved: 'It matches. You lit a sphere with two dot products: one with the light and one with the camera. Most lighting models start from those same two numbers.'
    }
};
