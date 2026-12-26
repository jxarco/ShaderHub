import { Link } from 'react-router';
import { Code as Sample } from '@/docs/blocks';
import { BookLesson } from '../book/book-lesson';
import { BuildSteps, type BuildStep } from '../book/build-steps';
import { Exercise } from '../book/exercise';
import { Scrub } from '../book/scrub';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import type { LessonChallenge as Challenge } from '../lesson';
import { Code, Look } from '../look';
import { DRY, EGG, FLAT, ROUND, SEA, SKY, SUN, SUNSET_ALONE, TIME } from './code';
import { FunctionFigure } from './function-figure';
import { MixFigure } from './mix-figure';
import { PlaceFigure } from './place-figure';
import { SunsetFigure } from './sunset-figure';
import { UniformFigure } from './uniform-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    Nobody painted this sunset. There is no picture in any file, no model and no light. There is only a function of about twenty lines, and the graphics card runs it once for each pixel, again and again. Turn off its parts to see what each one brings.
                </p>
            </Prose>
            <Figure n={1} caption="The sky depends on how high each pixel is. The sun, on how far away it is. The sea is the same sky, folded. And everything moves because one number does.">
                <SunsetFigure />
            </Figure>
            <Prose>
                <p>
                    In the{' '}
                    <Link to="/learn/triangle-to-pixel" className={LINK}>
                        last lesson
                    </Link>{' '}
                    you saw the whole trip from a model to the screen. Now we stay in its last station, the <Term>fragment shader</Term>, and take the triangles away: a single flat surface covers the whole picture, so there is exactly one fragment for each pixel. All that is left is one question: <strong className="font-semibold">what color goes here?</strong>
                </p>
                <p>You will write the answer yourself, one line at a time. By the end you will have the sky, the sun and the sea.</p>
            </Prose>
        </>
    );
}

function FunctionPart() {
    return (
        <>
            <Prose>
                <p>
                    A <Term>function</Term> is a machine with a slot and a tray. Something goes in through the slot, and something comes out on the tray. In a fragment shader, what goes in is a place, and what comes out is a color.
                </p>
                <p>This is a complete one. It paints everything orange:</p>
            </Prose>
            <div className="max-w-[760px]">
                <Sample>{FLAT}</Sample>
            </div>
            <Prose>
                <p>Read it slowly, because every shader that you will write has this shape:</p>
                <ul className={LIST}>
                    <li>
                        <Code>mainImage</Code> is its name. It is the one that ShaderHub calls for each pixel.
                    </li>
                    <li>
                        <Code>fragUV</Code> and <Code>fragCoord</Code> are what goes in. Both say where the pixel is, and the next part is about them.
                    </li>
                    <li>
                        <Code>color</Code> is a <Term>variable</Term>: a name for a value, to use it later.
                    </li>
                    <li>
                        <Code>return</Code> puts the answer on the tray. It has four numbers: red, green, blue, and the <Term>alpha</Term>, which says how opaque it is. Here it is always 1.
                    </li>
                </ul>
                <p>Choose another program, and follow a pixel to see what it does there:</p>
            </Prose>
            <Figure n={2} hint="Drag the point to another pixel, and change the program" caption="All the pixels run the same line. If the line uses the place, each one gets a different answer. With more pixels nothing changes in the program, only how many times it runs.">
                <FunctionFigure />
            </Figure>
            <Prose>
                <p>
                    This is the part that feels strange at first, even for people who have programmed for years. You never say “draw a circle here”. There is no pencil. You write the answer to a question that every pixel asks at the same time, and none of them knows what the others got.
                </p>
                <H3>Types, and two languages</H3>
                <p>
                    A GPU wants to know in advance what kind of value each name has: its <Term>type</Term>. A single number with decimals is a <Term>float</Term>, and groups of 2, 3 and 4 of them are <Code>vec2</Code>, <Code>vec3</Code> and <Code>vec4</Code>. A color without alpha is a <Code>vec3</Code>, and with it, a <Code>vec4</Code>.
                </p>
                <p>
                    There are two languages to write all this. <Term>GLSL</Term> is the one of WebGL, and <Term>WGSL</Term> the one of WebGPU, which is newer. They look different, but they say the same things. Use the switch at the top to choose yours. If you do not know which one, stay with the one you have: what you learn here works in both.
                </p>
            </Prose>
            <Table
                head={['', 'WGSL', 'GLSL']}
                rows={[
                    ['A number', <Code key="1">let far = 0.5;</Code>, <Code key="2">float far = 0.5;</Code>],
                    ['Three numbers', <Code key="1">let color = vec3f(1.0, 0.5, 0.0);</Code>, <Code key="2">vec3 color = vec3(1.0, 0.5, 0.0);</Code>],
                    ['One that will change later', <Code key="1">var sum = 0.0;</Code>, <Code key="2">float sum = 0.0;</Code>],
                    ['The type of a color', <Code key="1">vec3f</Code>, <Code key="2">vec3</Code>]
                ]}
            />
            <KeyIdea>
                <p>A fragment shader is a function. A place goes in, and a color comes out. The same function runs for every pixel, all of them at once.</p>
            </KeyIdea>
            <Deeper title="Write 1.0, and not 1">
                <p>
                    For a GPU, <Code>1</Code> is an integer and <Code>1.0</Code> is a float, and it does not always accept one where it expects the other. Integers also divide in another way: <Code>1 / 2</Code> is 0, because what is left over is thrown away. Many black screens come from there. When you mean a number with decimals, write the point.
                </p>
                <p>
                    Lines end with a semicolon, and capital letters matter: <Code>fraguv</Code> is not <Code>fragUV</Code>. If something is wrong, the editor marks the line, and the last picture that worked stays there until you fix it.
                </p>
            </Deeper>
        </>
    );
}

function Place() {
    return (
        <>
            <Prose>
                <p>
                    “It is 960 steps from the door” and “it is in the middle of the room” can be the same place. The first one is exact, but it is only true in that room. The second one works in any room, big or small.
                </p>
                <p>
                    A pixel gets both. <Code>fragCoord</Code> is its place in pixels, counting from the lower left corner. <Code>fragUV</Code> is the same place as a part of the whole: 0 at one side, 1 at the other, and 0.5 in the middle.
                </p>
            </Prose>
            <Figure n={3} hint="Drag the pixel, and then the corner of the picture" caption="Red is fragUV.x and green is fragUV.y, so the color of each place says where it is. Change the size of the picture: 0.5 is still the middle, and the number of pixels is not.">
                <PlaceFigure />
            </Figure>
            <Prose>
                <p>
                    To go from one to the other, divide by the size of the picture. That size is its <Term>resolution</Term>, and in ShaderHub it is called <Code>iResolution</Code>:
                </p>
                <Formula n={1}>{'\\text{fragUV} = \\frac{\\text{fragCoord}}{\\text{iResolution}}'}</Formula>
                <p>
                    Coordinates that go from 0 to 1, whatever the size, are called <Term>normalized</Term>. Use them by default: your shader will look the same in a small card and in a full screen. Go to the pixels when you need something as thin as one of them.
                </p>
                <p>
                    Each of them is a <Code>vec2</Code>, with two numbers inside. To take one out, write a point and its name: <Code>fragUV.x</Code> grows to the right, and <Code>fragUV.y</Code> grows upwards.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    <Code>fragUV</Code> says where a pixel is, from 0 to 1. It is the only thing that makes one pixel different from the next, so everything that you draw starts there.
                </p>
            </KeyIdea>
            <Deeper title="Why the first pixel is not at 0">
                <p>
                    A pixel is not a point. It is a small square, and it asks from its center. So the <Code>fragCoord</Code> of the first one is <M>{'(0.5,\\ 0.5)'}</M>, and not <M>{'(0,\\ 0)'}</M>. It hardly ever matters, until you want to read exactly one pixel of an image and you get a mix of two.
                </p>
                <p>
                    Not everybody puts the zero in the same corner, either. Here it is at the bottom, like in the plots of school. In web pages, in Photoshop and in Direct3D it is at the top. When something comes out upside down, this is almost always why.
                </p>
            </Deeper>
        </>
    );
}

function Color() {
    return (
        <>
            <Prose>
                <p>
                    A color is three numbers, so you can calculate with it. Multiply it by 0.5, and it has half of the light. Add another one, and you have both lights at once. But the operation that you will use most is a different one: going smoothly from one color to another.
                </p>
                <p>
                    Think of the tap of a shower. All the way to one side it is cold, all the way to the other it is hot, and anything in between is a bit of each. That tap is <Code>mix</Code>. It takes two values and a number from 0 to 1, which says how much of the second one you want.
                </p>
            </Prose>
            <Figure n={4} hint="Drag the point from one color to the other" caption="A gradient is three straight lines, one for each light. Each of them goes from its value in the first color to its value in the second.">
                <MixFigure />
            </Figure>
            <Prose>
                <Formula n={2}>{'\\operatorname{mix}(a,\\ b,\\ t) = a\\,(1 - t) + b\\,t'}</Formula>
                <p>
                    Its name in mathematics is <Term>linear interpolation</Term>, and in engines it is called <Term>lerp</Term>. It is not only for colors: it also goes from one position to another, or from one size to another. You already know it, too. It is what the rasterizer does between the vertices of a triangle, with two of them instead of three.
                </p>
                <p>
                    Now put both ideas together. If <M>t</M> is <Code>fragUV.y</Code>, the pixels at the bottom get the first color, the ones at the top get the second, and the rest get something in between. That is a sky.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    <Code>mix(a, b, t)</Code> goes from <Code>a</Code> to <Code>b</Code> while <Code>t</Code> goes from 0 to 1. If <Code>t</Code> depends on the place, you get a gradient.
                </p>
            </KeyIdea>
        </>
    );
}

function Uniforms() {
    return (
        <>
            <Prose>
                <p>
                    The place is different for each pixel. Other things are the same for all of them: what time it is, how big the picture is, where the mouse is. Imagine a stadium again. Each person has their own seat number, but there is only one clock, and everybody looks at it.
                </p>
                <p>
                    That clock is a <Term>uniform</Term>: a value that comes from outside, and that has the same value in every pixel of a frame. In the next frame it can be another one.
                </p>
            </Prose>
            <Figure n={5} hint="Choose what each pixel looks at" caption="What the expression is worth in each pixel. The gray is only its decimals, so it goes from black to white and starts again.">
                <UniformFigure />
            </Figure>
            <Prose>
                <p>
                    Look at the third one. Each pixel adds its place and the time, and the bands start to move. Nothing really travels. Every pixel only calculates its own number again, a little later. <strong className="font-semibold">All the animations of a shader are this</strong>: the time, mixed with the place.
                </p>
                <p>A shader has no memory. It does not know what it painted in the last frame, only what time it is now. These are the uniforms that ShaderHub gives you, and you can add your own, with a slider or a color:</p>
            </Prose>
            <Table
                head={['Uniform', 'What it has']}
                rows={[
                    [<Code key="1">iTime</Code>, 'The seconds since the shader started'],
                    [<Code key="2">iResolution</Code>, 'The size of the picture, in pixels'],
                    [<Code key="3">iMouse</Code>, 'Where the pointer is, and if it is pressed'],
                    [<Code key="4">iFrame</Code>, 'How many frames have been drawn']
                ]}
            />
            <KeyIdea>
                <p>
                    A uniform is the same for every pixel of a frame. <Code>iTime</Code> is the one that makes things move.
                </p>
            </KeyIdea>
        </>
    );
}

const STEPS: BuildStep[] = [
    {
        id: 'flat',
        title: 'One color',
        code: FLAT,
        text: (
            <>
                <p>
                    This is the function that you already know. Click any number, change it, and the picture changes while you write. You cannot break anything: <em>Reset code</em> brings it back.
                </p>
                <p>
                    You can also move the numbers from here: <Scrub name="color" i={0} label="Red" min={0} max={1} /> red, <Scrub name="color" i={1} label="Green" min={0} max={1} /> green and <Scrub name="color" i={2} label="Blue" min={0} max={1} /> blue.
                </p>
            </>
        ),
        task: {
            text: <p>Make it blue: the third number has to be clearly the biggest one.</p>,
            isDone: ({ values: { color } }) => color?.length === 3 && color[2] > 0.3 && color[2] > 1.5 * Math.max(color[0], color[1]),
            done: <p>You have written your first shader. Two million pixels in a full screen, and all of them did what you said.</p>
        }
    },
    {
        id: 'sky',
        title: 'A sky',
        code: SKY,
        text: (
            <>
                <p>
                    Now there are two colors, and <Look>height</Look> says how much of the second one each pixel gets. It is formula 2, with the place as <M>t</M>.
                </p>
                <p>
                    Next to each line you have its value at the pixel in the circle. <Look>orange</Look> and <Look>navy</Look> are the same everywhere, and <Look>height</Look> is not. Click those names in the text to see them as a picture.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Click near the top of the picture, until <Code>height</Code> is 0.95 or more, and compare <Code>color</Code> with <Code>navy</Code>.
                </p>
            ),
            isDone: ({ values }) => (values.height?.[0] ?? 0) >= 0.95,
            done: (
                <p>
                    Almost the same numbers. Now try to write <Code>fragUV.x</Code> instead of <Code>fragUV.y</Code>, and the sun sets on one side.
                </p>
            )
        }
    },
    {
        id: 'sun',
        title: 'A sun',
        code: SUN,
        text: (
            <>
                <p>
                    How do you draw something round without a pencil? Every pixel asks how far the sun is. <Code>distance</Code> measures it, and you can see it in <Look>far</Look>: black at the sun, and brighter as you go away.
                </p>
                <p>
                    A light does the opposite, so we divide by it. Close to the sun <Look>far</Look> is tiny, and dividing by something tiny gives something huge. That is <Look>glow</Look>. Then it is added to the sky, because light adds up.
                </p>
                <p>
                    The sun is at <Scrub name="sun" i={0} label="Sun to the right" min={0} max={1} /> to the right and <Scrub name="sun" i={1} label="Sun up" min={0} max={1} /> up. Its size is the 0.05.
                </p>
            </>
        ),
        task: {
            text: <p>Take the sun to the left, so its first number is 0.25 or less.</p>,
            isDone: ({ values }) => (values.sun?.[0] ?? 1) <= 0.25,
            done: <p>You did not move a drawing. You changed the question, and every pixel answered it again. If you look closely, the sun is not always round. We will fix that in a moment.</p>
        }
    },
    {
        id: 'time',
        title: 'Make it move',
        code: TIME,
        text: (
            <>
                <p>
                    Only the height of the sun has changed. It was a number, and now it is calculated with the time. <Code>sin</Code> goes up and down between -1 and 1, forever. Multiplied by 0.2 it moves only a little, and the 0.4 is the height that it moves around.
                </p>
                <p>
                    Inspect <Look>height</Look>: the whole picture has the same value, because <Code>iTime</Code> is a uniform. The numbers next to the code are from the moment when you clicked. The speed is <Scrub name="speed" min={0} max={5} step={0.1} />.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Make it go at least three times as fast, changing <Code>speed</Code>.
                </p>
            ),
            isDone: ({ values }) => (values.speed?.[0] ?? 0) >= 3,
            done: (
                <p>
                    Why a sine, and what that curve has to do with a circle, is the subject of{' '}
                    <Link to="/learn/angles-and-waves" className={LINK}>
                        Angles and waves
                    </Link>
                    .
                </p>
            )
        }
    }
];

const Build = () => <BuildSteps partId="build" steps={STEPS} />;

const EGG_FIX: Challenge = {
    id: 'fix',
    title: 'The sun is an egg',
    task: (
        <p>
            In a square picture nobody noticed, but this one is wider, and the sun has been stretched with it. <Look>fragUV</Look> goes from 0 to 1 in both directions, so 0.1 to the right is a longer way than 0.1 up. Correct <Look>toSun</Look>, the arrow from the sun to each pixel, so that both directions measure the same.
        </p>
    ),
    start: EGG,
    target: ROUND,
    hints: [
        {
            text: (
                <>
                    How much longer is it? As much as the picture is wider than it is tall. That number is its <strong className="font-semibold">aspect ratio</strong>, and you can calculate it with <Code>iResolution</Code>.
                </>
            )
        },
        {
            text: (
                <>
                    It is <Code>iResolution.x / iResolution.y</Code>. The horizontal part of <Look>toSun</Look> has to be multiplied by it, and the vertical one has to stay as it is. When you multiply two <Code>vec2</Code>, each number goes with its partner.
                </>
            )
        },
        {
            text: 'The whole line is:',
            code: {
                wgsl: 'let toSun = (fragUV - sun) * vec2f(iResolution.x / iResolution.y, 1.0);',
                glsl: 'vec2 toSun = (fragUV - sun) * vec2(iResolution.x / iResolution.y, 1.0);'
            }
        }
    ],
    solved: 'Round, whatever the size of the picture. This happens to everybody the first time that they draw a circle, and you will write that correction in most of your shaders. Notice where it goes: after taking the sun away, so that it stays in its place.'
};

const SEA_CHALLENGE: Challenge = {
    id: 'challenge',
    title: 'Put the sea',
    task: (
        <p>
            Only the sea is missing, and it is easier than it seems: in calm water, you see the sky upside down. Here <Look>height</Look> is how high each pixel is over the horizon. Below it, it is negative. What if a pixel that is under the horizon used the same height as the one above it? You only need to change that line.
        </p>
    ),
    start: DRY,
    target: SEA,
    hints: [
        {
            text: (
                <>
                    Inspect <Look>height</Look>. A pixel that is 0.1 above the horizon has 0.1, and the one that is 0.1 below has -0.1. Both should have 0.1.
                </>
            )
        },
        {
            text: (
                <>
                    There is a function that takes the sign away from a number. It is called the absolute value, and it is written <Code>abs</Code>.
                </>
            )
        },
        {
            text: 'All of it goes inside:',
            code: { wgsl: 'let height = abs(fragUV.y - horizon);', glsl: 'float height = abs(fragUV.y - horizon);' }
        }
    ],
    solved: 'With three letters you got a sea with its own reflection of the sky and of the sun, because both ask for the height. That is how you think in shaders: you do not draw the reflection, you change the place that each pixel asks about.'
};

const Fix = () => <Exercise challenge={EGG_FIX} />;
const Sea = () => <Exercise challenge={SEA_CHALLENGE} />;

function Takeaway() {
    return (
        <>
            <Prose>
                <p>
                    This is the sunset of the first figure, with everything together. You already know most of its lines. What is new are the ripples, which are a sine that pushes the place to the sides, and <Code>smoothstep</Code>, a softer way to cut that you will meet in{' '}
                    <Link to="/learn/uvs-to-stripes" className={LINK}>
                        From UVs to stripes
                    </Link>
                    . Open figure 1 in the editor, and make it yours.
                </p>
            </Prose>
            <div className="max-w-[760px]">
                <Sample>{SUNSET_ALONE}</Sample>
            </div>
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['Circles look like eggs', 'The aspect ratio is missing'],
                    ['Everything is black', 'A division between integers, or a color that is negative. Inspect the lines one by one'],
                    ['Everything is white', 'The numbers are far over 1. Remember that a color goes from 0 to 1'],
                    ['It is upside down', 'Someone has the zero at the top, and someone else at the bottom'],
                    ['It changes when you resize the window', <>It uses <Code key="1">fragCoord</Code> where it should use <Code key="2">fragUV</Code></>],
                    ['It does not move', <>Nothing depends on <Code key="1">iTime</Code></>]
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        A fragment shader is a <strong className="font-semibold">function</strong>: a place goes in, and a color comes out.
                    </li>
                    <li>
                        <strong className="font-semibold">fragUV</strong> goes from 0 to 1, and <strong className="font-semibold">fragCoord</strong> is in pixels.
                    </li>
                    <li>
                        <strong className="font-semibold">mix</strong> goes from one value to another.
                    </li>
                    <li>
                        A <strong className="font-semibold">uniform</strong> is the same for all the pixels. With the time, things move.
                    </li>
                    <li>You do not draw shapes. You ask each pixel how far it is from them.</li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    That <Code>distance</Code>, and the arrow that goes from the sun to each pixel, are{' '}
                    <Link to="/learn/vectors" className={LINK}>
                        Vectors
                    </Link>
                    . They are the next lesson, and from there on you will find them everywhere.
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://thebookofshaders.com/" target="_blank" rel="noreferrer">
                            The Book of Shaders
                        </a>
                        , by Patricio Gonzalez Vivo and Jen Lowe: the best known introduction to fragment shaders, with examples to change.
                    </li>
                    <li>
                        <a className={LINK} href="https://google.github.io/tour-of-wgsl/" target="_blank" rel="noreferrer">
                            Tour of WGSL
                        </a>
                        : the language of WebGPU, piece by piece.
                    </li>
                    <li>
                        <Link to="/docs" className={LINK}>
                            The guide of ShaderHub
                        </Link>
                        : everything else that the editor can do.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    function: { Body: FunctionPart },
    place: { Body: Place },
    color: { Body: Color },
    uniforms: { Body: Uniforms },
    build: { Body: Build, active: true },
    fix: { Body: Fix, active: true },
    challenge: { Body: Sea, active: true },
    takeaway: { Body: Takeaway }
} as const;

export default function FirstShader({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>Write a few lines, and two million pixels obey at once. This is where you stop looking at how pictures are made, and start making them.</p>
                    <p className="mt-3 text-muted-foreground">
                        You do not need to have programmed before. If you want to know where a fragment shader fits in the whole trip, it is in{' '}
                        <Link to="/learn/triangle-to-pixel" className={LINK}>
                            From triangle to pixel
                        </Link>
                        .
                    </p>
                </>
            }
        />
    );
}
