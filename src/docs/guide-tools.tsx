import { C, Code, Key, List, NotYet, Note, Table, Term } from './blocks';
import type { Section } from './contents';

const MOD = /Mac|iPhone|iPad/.test(navigator.userAgent) ? 'Cmd' : 'Ctrl';

export const TOOLS: Section = {
    id: 'tools',
    title: 'Tools',
    chapters: [
        {
            id: 'inspecting',
            title: 'Inspecting a value',
            Body: () => (
                <>
                    <p>
                        See any variable on the canvas. Press <Key>Alt</Key> and click its name, or press <Key>{MOD} I</Key> with the cursor on it. To see an expression, such as <C>normal * 0.5 + 0.5</C>, select it.
                    </p>
                    <p>Move the pointer over the canvas to read the numbers at a pixel. Click to stay on that pixel, and click again to let it go.</p>
                    <Table
                        head={['Mode', 'How it shows the value']}
                        rows={[
                            ['Direct', 'As a color'],
                            ['Signed', 'From -1 to 1, so negative values are visible'],
                            ['Fract', 'Only the fractional part, to see how big values change'],
                            ['Length', 'The size of a vector, in gray']
                        ]}
                    />
                    <List>
                        <li>A checkerboard marks the pixels where that code did not run.</li>
                        <li>Inside a loop, you see the last time around.</li>
                        <li>Matrices and textures have no value to show.</li>
                    </List>
                    <Note>Your shader does not change. Inspecting runs a copy of the pass that writes to its own texture, so not even feedback notices.</Note>
                </>
            )
        },
        {
            id: 'preprocessor',
            title: 'Preprocessor',
            Body: () => (
                <>
                    <p>WGSL has no preprocessor, so ShaderHub adds the useful part of the one in GLSL.</p>
                    <Code>
                        {{
                            wgsl: `#define QUALITY 2

#if QUALITY > 1
const STEPS = 128;
#elif QUALITY == 1
const STEPS = 64;
#else
const STEPS = 32;
#endif`,
                            glsl: `#define QUALITY 2

#if QUALITY > 1
const int STEPS = 128;
#elif QUALITY == 1
const int STEPS = 64;
#else
const int STEPS = 32;
#endif`
                        }}
                    </Code>
                    <List>
                        <li>
                            <C>#define</C>, <C>#undef</C>, <C>#if</C>, <C>#ifdef</C>, <C>#ifndef</C>, <C>#elif</C>, <C>#else</C> and <C>#endif</C>.
                        </li>
                        <li>
                            In WGSL, <C>#define</C> cannot have parameters. Write a function instead.
                        </li>
                        <li>What Common defines reaches every pass.</li>
                    </List>
                </>
            )
        },
        {
            id: 'shortcuts',
            title: 'Shortcuts',
            Body: () => (
                <Table
                    head={['Keys', 'What they do']}
                    rows={[
                        [<><Key>Alt</Key> and click</>, 'Inspect a name'],
                        [<Key>{MOD} I</Key>, 'Inspect what is under the cursor, or stop'],
                        [<Key>Esc</Key>, 'Stop inspecting'],
                        [<Key>{MOD} F</Key>, 'Find and replace'],
                        [<Key>{MOD} /</Key>, 'Comment the line, or stop commenting it'],
                        [<Key>{MOD} Z</Key>, 'Undo. Each pass has its own history']
                    ]}
                />
            )
        },
        {
            id: 'importing',
            title: 'Importing',
            soon: true,
            Body: () => (
                <NotYet>
                    <ul className="grid gap-1.5">
                        <li>
                            <Term>Unity.</Term> Drop a <C>.shadergraph</C> file and get a GLSL shader, with its properties as uniforms and its textures as channels.
                        </li>
                        <li>
                            <Term>3D models.</Term> Use your own <C>.glb</C> or <C>.gltf</C> file in a Mesh pass.
                        </li>
                        <li>
                            <Term>Images.</Term> Read your own pictures in a channel.
                        </li>
                    </ul>
                </NotYet>
            )
        },
        {
            id: 'exporting',
            title: 'Exporting and sharing',
            soon: true,
            Body: () => <NotYet>Saving a picture, a GIF or a video, and putting a shader in another page.</NotYet>
        }
    ]
};
