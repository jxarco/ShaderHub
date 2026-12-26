import { Link } from 'react-router';
import { C, Code, Key, List, Note, Table, Term } from './blocks';
import type { Section } from './contents';

const LINK = 'underline underline-offset-4 hover:no-underline';
const MOD = /Mac|iPhone|iPad/.test(navigator.userAgent) ? 'Cmd' : 'Ctrl';

export const TOOLS: Section = {
    id: 'tools',
    title: 'Tools',
    chapters: [
        {
            id: 'searching',
            title: 'Searching',
            keywords: 'find command palette',
            Body: () => (
                <>
                    <p>
                        <Key>{MOD} K</Key> finds anything from any page, also while you write code: your shaders and the ones of others, lessons, this guide, snippets and people. The arrows move through the results and <Key>Enter</Key> opens one. With <Key>{MOD} Enter</Key> it opens in another tab.
                    </p>
                    <List>
                        <li>
                            <Term>Lessons are found by what they explain.</Term> Search for z-fighting, or for the dot product, and you go to the part that tells you about it.
                        </li>
                        <li>
                            <Term>So is this guide.</Term> Any built-in name, such as <C>iMouse</C>, leads to its chapter.
                        </li>
                        <li>
                            <Term>Nobody else sees what is only yours.</Term> Your private shaders, and the ones that are only in this browser, are there just for you.
                        </li>
                        <li>
                            Before you write anything, it has your latest shaders. It can also change the theme.
                        </li>
                    </List>
                </>
            )
        },
        {
            id: 'inspecting',
            title: 'Inspecting a value',
            keywords: 'debug print variable value inspector',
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
            id: 'snippets',
            title: 'Snippets',
            keywords: 'library functions noise autocomplete suggestions',
            Body: () => (
                <>
                    <p>
                        Noise, colors, shapes, easing and more, ready to use. Write the name of a function, such as <C>fbm2</C>, and pick it from the suggestions. The call goes where you are, and the function goes above, with everything it needs.
                    </p>
                    <List>
                        <li>
                            <Key>Tab</Key> goes from one argument to the next.
                        </li>
                        <li>What your pass or Common already has is not added again.</li>
                        <li>It is normal code, in your shader. Change it, or inspect it.</li>
                        <li>
                            <Term>Snippets</Term>, above the code, opens the whole library with a picture of each one. It is also <Link to="/snippets" className={LINK}>a page of its own</Link>.
                        </li>
                    </List>
                    <p>
                        To keep code of your own, select it and choose <Term>Save as a snippet</Term>, below the code. It stays in this browser. If it has functions, they are suggested like the rest.
                    </p>
                    <Note>
                        Ray marching needs to know your scene. Its functions call <C>map</C>, which comes with them as an example: change it for the distance to what you want to draw.
                    </Note>
                </>
            )
        },
        {
            id: 'preprocessor',
            title: 'Preprocessor',
            keywords: '#define #undef #if #ifdef #ifndef #elif #else #endif macro',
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
            keywords: 'keys hotkeys keyboard commands',
            Body: () => (
                <Table
                    head={['Keys', 'What they do']}
                    rows={[
                        [<Key>{MOD} K</Key>, 'Search in the whole site'],
                        [<Key>{MOD} S</Key>, 'Save in your account'],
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
            id: 'settings',
            title: 'Settings',
            keywords: 'theme dark light antialiasing MSAA resolution performance slow side',
            Body: () => (
                <>
                    <p>
                        The gear at the top right of every page. They stay in this browser, with or without an account, and your shader changes while you choose.
                    </p>
                    <List>
                        <li>
                            <Term>Theme.</Term> Light, dark, or the one of your system.
                        </li>
                        <li>
                            <Term>Side of the preview.</Term> At the left or at the right of the code. Narrow screens always have it on top.
                        </li>
                        <li>
                            <Term>Antialiasing.</Term> Smooth edges for the models of Mesh passes: off, 2×, 4× or 8×. WebGPU only has 4×, so in WGSL the other numbers are 4× too. In GLSL, it depends on the device.
                        </li>
                        <li>
                            <Term>Resolution.</Term> How many pixels shaders draw. Fewer of them is what helps a slow device the most, and <C>iResolution</C> changes with it.
                        </li>
                        <li>
                            <Term>Previews in cards.</Term> Whether a card runs its shader when the mouse is over it.
                        </li>
                    </List>
                </>
            )
        },
        {
            id: 'shader-settings',
            title: 'The aspect of a shader',
            keywords: 'shader settings shape ratio 16:9 square vertical 9:16 1:1 fill size resolution',
            Body: () => (
                <>
                    <p>
                        The sliders below the canvas open the settings of that shader, which are saved with it. There you can choose its shape, and see how many pixels it is drawing.
                    </p>
                    <List>
                        <li>
                            <Term>Fill</Term> takes all the space there is. It is how new shaders start, and <C>iResolution</C> tells the code what shape that is.
                        </li>
                        <li>
                            <Term>16:9, 1:1 and 9:16</Term> stay the same everywhere: in the editor, in full screen, in other pages, and as the first choice when you export it.
                        </li>
                        <li>
                            <Term>Cards are always 16:9.</Term> Their picture is the center of yours, and the whole shape appears when it runs.
                        </li>
                    </List>
                    <p>If the shader is in your account, you can also go from there to its details, to choose who can see it and whether others can save copies.</p>
                </>
            )
        },
        {
            id: 'exporting',
            title: 'Exporting',
            keywords: 'download record recording PNG GIF MP4 WebM video image 4K screenshot',
            Body: () => (
                <>
                    <p>Next to full screen, below the canvas. It is all made in your browser, and goes to your downloads.</p>
                    <Table
                        head={['Format', 'What it is for']}
                        rows={[
                            ['PNG', 'The picture you see, or the same moment again in 1080p or 4K'],
                            ['GIF', 'Works anywhere, but it only has 256 colors, so soft gradients lose some of them'],
                            ['MP4', 'A video for almost any app or phone'],
                            ['WebM', 'A video for the web']
                        ]}
                    />
                    <List>
                        <li>
                            <Term>Frame by frame</Term> draws each frame at its exact moment, from the second you choose. The video is smooth even if your device is slow, and it can be bigger than your screen.
                        </li>
                        <li>
                            <Term>Live</Term> records what you see while you use the mouse and the keys, with the size of the canvas. It takes the sounds of the channels too, but not your microphone or the sound of a video.
                        </li>
                        <li>Shaders with sounds, videos or a camera can only be recorded live, because those go at their own pace.</li>
                        <li>Shaders with memory, such as the Feedback template, run again from the start. A bigger picture of them can be a bit different from what you see.</li>
                    </List>
                </>
            )
        }
    ]
};
