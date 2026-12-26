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
import { CandyFigure } from './candy-figure';
import { BANDS, HALF_SOFT, SHOW_UV, SNIPPET, SOFT, STRAIGHT, STRIPES, TWISTED } from './code';
import { CurveFigure } from './curve-figure';
import { EdgeFigure } from './edge-figure';
import { CUT, FOLD, REPEAT } from './functions';
import { MasksFigure } from './masks-figure';
import { UnwrapFigure } from './unwrap-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    This candy has no image on it. Its stripes are calculated, so they have no pixels of their own: get as close as you want and they are still sharp. And to have thirty instead of twelve, nobody has to paint them again. It is one number.
                </p>
            </Prose>
            <Figure n={1} hint="Move the four sliders, and turn it by dragging" caption="A pattern made with a formula, with four of its numbers in your hands. Count how many of them you would have to repaint if it were an image.">
                <CandyFigure />
            </Figure>
            <Prose>
                <p>
                    A picture that comes out of a formula, and not out of a file, is called <Term>procedural</Term>. Wood, bricks, scales, camouflage, the dots of a comic: a lot of what covers the things of a game is made like this. The tools are half a dozen very simple functions. The trick is to know them as shapes, and not as names, and that is what this lesson is for.
                </p>
            </Prose>
        </>
    );
}

function Uv() {
    return (
        <>
            <Prose>
                <p>
                    In a flat picture, <Code>fragUV</Code> said where each pixel was. On a model that is not enough, because the stripes have to belong to the candy and turn with it. We need an address for each point of its <em>skin</em>.
                </p>
                <p>
                    Imagine a square sheet of very elastic paper, and wrap the model with it. Every point of the model is now touching one point of the paper, and that point has two numbers. They are its <Term>UV coordinates</Term>. They are called <M>u</M> and <M>v</M> because <M>x</M>, <M>y</M> and <M>z</M> were already taken by the position.
                </p>
            </Prose>
            <Figure n={2} hint="Drag the point around the sheet, and turn the model" caption="The same point, on the sheet and on the model. Take it to the left side of the sheet, and then to the right one: on the torus they are the same place.">
                <UnwrapFigure />
            </Figure>
            <Prose>
                <p>
                    Whoever makes the model decides how it is wrapped, and saves two more numbers in each vertex. The rasterizer mixes them for each fragment, as you saw in{' '}
                    <Link to="/learn/triangle-to-pixel#interpolation" className={LINK}>
                        From triangle to pixel
                    </Link>
                    , and your shader receives them ready to use. They go from 0 to 1, like <Code>fragUV</Code>, so everything that you know how to paint in a rectangle, you also know how to paint on a model.
                </p>
                <p>Two things happen when you wrap something, and you can see both in the figure:</p>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">There is a seam.</strong> Two sides of the sheet meet, and the 1 of one of them touches the 0 of the other. The line where that happens is the <Term>seam</Term>, as in clothes. In the colors, it is a hard edge.
                    </li>
                    <li>
                        <strong className="font-semibold">The paper stretches.</strong> Change to the ball with the squares. At the poles they are squeezed into triangles, for the same reason that Greenland looks huge on a map. No sheet covers a ball without that.
                    </li>
                </ul>
            </Prose>
            <KeyIdea>
                <p>The UVs of a point say where it is on the surface, with two numbers from 0 to 1. What you paint with them sticks to the model.</p>
            </KeyIdea>
        </>
    );
}

function Repeat() {
    return (
        <>
            <Prose>
                <p>
                    A function takes a number and gives back another one. In a shader you can look at it in two ways: as a curve, like in school, or as a picture, where 0 is black and 1 is white. Being able to jump from one to the other in your head is most of the craft.
                </p>
                <p>
                    Let’s start with <Code>uv.x</Code>, which is a slope from 0 to 1. How do you get twelve slopes instead of one?
                </p>
            </Prose>
            <Figure n={3} hint="Try the four functions, and drag the point along the curve" caption="Above, the function as a curve. Below, the same function as what you would see in a picture. The point is at the same place in both.">
                <CurveFigure functions={REPEAT} />
            </Figure>
            <Prose>
                <p>
                    First you <strong className="font-semibold">multiply</strong>, so the slope goes from 0 to 12. Nearly all of it is over 1, and you only see white. Then you keep only the decimals. That is <Code>fract</Code>, for fractional part: 3.7 becomes 0.7. The slope climbs to 1, falls, and starts again.
                </p>
                <Formula n={1}>{'\\operatorname{fract}(x) = x - \\lfloor x \\rfloor'}</Formula>
                <p>
                    It is like the clock. The hours go on forever, but the hand only knows how far you are into this turn. <Code>floor</Code>, written <M>{'\\lfloor x \\rfloor'}</M>, is the other half: it counts the turns. With both you know in which repetition you are, and where inside of it. Whenever you see bricks, tiles or a crowd of anything, these two are there.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    <Code>fract(x * n)</Code> repeats something <M>n</M> times. <Code>floor(x * n)</Code> says in which one you are.
                </p>
            </KeyIdea>
            <Deeper title="Doing it in both directions">
                <p>
                    With a <Code>vec2</Code>, both functions work on its two numbers at once. <Code>fract(uv * 8.0)</Code> gives 64 small squares, each one with its own coordinates from 0 to 1, and <Code>floor(uv * 8.0)</Code> gives the column and the row. Draw something once, and you have it 64 times. This is called <Term>domain repetition</Term>: you repeat the space, and not the drawing.
                </p>
            </Deeper>
        </>
    );
}

function Cut() {
    return (
        <>
            <Prose>
                <p>
                    Twelve slopes are twelve blurry shadows. A stripe has an edge: up to here one thing, and from here on another. Somebody has to decide, and that is <Code>step</Code>. It is the light switch, and <Code>smoothstep</Code> is the dimmer.
                </p>
            </Prose>
            <Figure n={4} hint="Move the limits, and then repeat it" caption="With step there is one limit. With smoothstep there are two, and between them it goes from 0 to 1 without corners. Bring both limits together and it becomes a step.">
                <CurveFigure functions={CUT} repeat />
            </Figure>
            <Prose>
                <Formula n={2}>{'\\operatorname{step}(e,\\ x) = \\begin{cases} 0 & x < e \\\\ 1 & x \\geq e \\end{cases}'}</Formula>
                <p>
                    Notice the order: first the limit, and then what you compare with it. Everybody writes it backwards once, and gets the negative. A value that has become only 0 or 1 has a name, a <Term>mask</Term>, because it is used like the tape and paper of whoever paints a car: it says where the paint goes, and where it does not.
                </p>
                <H3>An edge without teeth</H3>
                <p>
                    If <Code>step</Code> is what we want, why would anybody need the other one? Look at an edge from very close:
                </p>
            </Prose>
            <Figure n={5} hint="Make the edge wider, little by little" caption="Slanted stripes in a tiny picture of 44 by 24 pixels. Step away from the screen, and compare 0 with 1.5.">
                <EdgeFigure />
            </Figure>
            <Prose>
                <p>
                    It is the <strong className="font-semibold">aliasing</strong> of the first lesson. There, the staircase was at the edge of the triangles, and the hardware can take care of that. These edges are inside of a triangle, in your code, and nobody else is going to do it for you. The remedy is a transition as wide as a pixel, and not more.
                </p>
                <p>
                    But how much is a pixel? If the candy is far away, a pixel covers half a stripe. Up close, almost nothing. There is a function that answers exactly that: <Code>fwidth(x)</Code> says how much <M>x</M> changes from this pixel to the next. Use it as the width of a <Code>smoothstep</Code>, and your edges will be clean from any distance.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    <Code>step</Code> turns a slope into a mask of 0 and 1. <Code>smoothstep</Code> does the same with a soft edge, and with <Code>fwidth</Code> that edge is as wide as a pixel.
                </p>
            </KeyIdea>
            <Deeper title="How can a pixel know what its neighbor has?">
                <p>
                    The pixels do not see each other, so <Code>fwidth</Code> looks like cheating. The GPU works in small blocks of 2 by 2 pixels, all four going through the code at the same time. So it can subtract the value of one from the value of the next one, and that difference is the <Term>derivative</Term>. <Code>fwidth</Code> adds the horizontal one and the vertical one, without their sign.
                </p>
                <p>
                    It is also how it knows which size of an image to read, which you will see in{' '}
                    <Link to="/learn/textures" className={LINK}>
                        Textures
                    </Link>
                    .
                </p>
                <p>
                    And the shape of <Code>smoothstep</Code>? It is <M>{'3t^2 - 2t^3'}</M>, a curve that is flat at both ends. That is why the eye does not notice where it starts.
                </p>
            </Deeper>
        </>
    );
}

function Fold() {
    return (
        <>
            <Prose>
                <p>
                    There is a small group of functions left, and each one is a gesture: to fold, to turn around, to bend and to set a limit. Try them alone first, and then repeated.
                </p>
            </Prose>
            <Figure n={6} hint="Try the four, alone and repeated" caption="Four ways to change the shape of a slope. All of them go from 0 to 1 here, so you can put one after another.">
                <CurveFigure functions={FOLD} repeat />
            </Figure>
            <Prose>
                <ul className={LIST}>
                    <li>
                        <Code>abs</Code> <strong className="font-semibold">folds</strong>. It takes the sign away, so both sides of the zero become the same. You used it to put the sea under the sky. Repeated, the saw becomes a zigzag, and the jump disappears. Keep this in mind for later.
                    </li>
                    <li>
                        <Code>1.0 - x</Code> <strong className="font-semibold">turns it around</strong>. It is the most written line of all shaders.
                    </li>
                    <li>
                        <Code>pow</Code> <strong className="font-semibold">bends</strong>. With a power over 1 the slope wakes up late, and with one under 1, early. It is used to make a glow tighter or a shadow deeper.
                    </li>
                    <li>
                        <Code>clamp</Code> <strong className="font-semibold">sets a limit</strong>, like a wall. It is there to stop a calculation from getting out of hand. <Code>min</Code> and <Code>max</Code> are each one of its halves.
                    </li>
                </ul>
                <p>
                    And if a value goes from 20 to 80, and you need it to go from 0 to 1? Take the start away, and divide by how long it is. This is the <Term>remapping</Term> that you saw with the waves, now for any range:
                </p>
                <Formula n={3}>{'t = \\frac{x - \\text{from}}{\\text{to} - \\text{from}}'}</Formula>
            </Prose>
            <KeyIdea>
                <p>Each function is a gesture: repeat, cut, fold, bend. A pattern is some of them in a row, and the way to understand one is to look at it after each step.</p>
            </KeyIdea>
        </>
    );
}

function Masks() {
    return (
        <>
            <Prose>
                <p>
                    With one mask you have stripes. With two, almost anything. As they are numbers, you join them by calculating, and each operation has a meaning in words.
                </p>
            </Prose>
            <Figure n={7} hint="Change how they are joined, and then use the result to mix two colors" caption="Two simple pictures and what comes out of them. The third one is a mask too, so it can be joined with another one, and so on.">
                <MasksFigure />
            </Figure>
            <Prose>
                <p>
                    The last step is always the same one. A mask says <em>where</em>, and <Code>mix</Code> puts a color on each side:
                </p>
                <Formula n={4}>{'\\text{color} = \\operatorname{mix}(\\text{orange},\\ \\text{navy},\\ \\text{mask})'}</Formula>
                <p>
                    If you learned to program somewhere else, you were probably going to write an <Code>if</Code>. It works, but a mask can have an edge as soft as you like, and an <Code>if</Code> cannot. That is why shaders are full of arithmetic where you expected decisions.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    Masks are joined with arithmetic: multiply for “and”, <Code>max</Code> for “or”, and <Code>1.0 - x</Code> for “not”. Then <Code>mix</Code> gives each side its color.
                </p>
            </KeyIdea>
        </>
    );
}

const STEPS: BuildStep[] = [
    {
        id: 'uv',
        title: 'See the UVs',
        code: SHOW_UV,
        text: (
            <>
                <p>
                    The UVs get here as <Code>texcoord</Code>, already mixed for this fragment. <Look>uv.x</Look> goes around the ring and shows as red, and <Look>uv.y</Look> goes around the tube and shows as green.
                </p>
                <p>Turn the torus until you find two hard edges. They are the two seams of figure 2.</p>
            </>
        ),
        task: {
            text: (
                <p>
                    Click just before one of the seams, where the first number of <Code>uv</Code> is 0.95 or more.
                </p>
            ),
            isDone: ({ values }) => (values.uv?.[0] ?? 0) >= 0.95,
            done: <p>One step more and it would be 0 again. Everything that you paint has to be the same on both sides of that line, or it will show.</p>
        }
    },
    {
        id: 'bands',
        title: 'Repeat them',
        code: BANDS,
        text: (
            <>
                <p>
                    <Look>uv.x * count</Look> goes from 0 to 12 around the ring, and <Look>bands</Look> keeps only the decimals. Twelve slopes, as in figure 3.
                </p>
                <p>
                    There are <Scrub name="count" min={1} max={30} step={0.5} /> of them now.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Set <Code>count</Code> to a number that is not whole, such as 12.5, and look for the band that has been cut.
                </p>
            ),
            isDone: ({ values }) => Math.abs((values.count?.[0] ?? 0) % 1) > 0.05,
            done: <p>The last band ends in the middle, right at the seam. With whole numbers, both sides match, and nobody can tell that there is a seam. Remember it for the last exercise.</p>
        }
    },
    {
        id: 'stripes',
        title: 'Cut and color',
        code: STRIPES,
        text: (
            <>
                <p>
                    <Look>stripes</Look> is the mask: 0 where <Look>bands</Look> is under the limit, and 1 where it is over it. Then <Look>color</Look> uses it to choose between orange and navy.
                </p>
                <p>
                    The last lines are a bit of light, so that it does not look like a flat drawing. Light has{' '}
                    <Link to="/learn#surfaces" className={LINK}>
                        its own block
                    </Link>
                    . For now, leave them as they are. The limit is <Scrub name="edge" min={0} max={1} />.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Make the orange stripes much thinner than the blue ones: <Code>edge</Code> has to be 0.25 or less, but more than 0.
                </p>
            ),
            isDone: ({ values }) => (values.edge?.[0] ?? 1) <= 0.25 && (values.edge?.[0] ?? 0) > 0.01,
            done: <p>The limit is the part of each repetition that stays at 0, so 0.25 is a quarter of orange. If you had thought of it as “the width of the stripe”, you were right.</p>
        }
    }
];

const Build = () => <BuildSteps partId="build" model="torus" steps={STEPS} />;

const HALF: Challenge = {
    id: 'fix',
    title: 'Soft on one side only',
    task: (
        <p>
            Somebody wanted a candy with soft stripes, and changed <Code>step</Code> for <Code>smoothstep</Code>. One edge of each stripe is soft, and the other one is still a cut. The <Look>stripes</Look> line is right. What it receives is not: look at <Look>bands</Look>, and correct that line.
        </p>
    ),
    start: HALF_SOFT,
    target: SOFT,
    hints: [
        {
            text: (
                <>
                    <Look>bands</Look> climbs slowly to 1, and then falls to 0 at once. No <Code>smoothstep</Code> can soften a fall that takes no space. You need a shape that goes up and also comes down.
                </>
            )
        },
        {
            text: (
                <>
                    It is the first button of figure 6, repeated. Move the slope so that its middle is at 0, and fold it with <Code>abs</Code>. It will go from 0.5 to 0, and back to 0.5.
                </>
            )
        },
        {
            text: 'And multiplied by 2, so it goes from 0 to 1 again:',
            code: { wgsl: 'let bands = abs(fract(across) - 0.5) * 2.0;', glsl: 'float bands = abs(fract(across) - 0.5) * 2.0;' }
        }
    ],
    solved: 'Soft on both sides. That line is worth learning by heart: it is the distance to the middle of each stripe, and with a distance you can choose the width, the softness and even a border. A lot of patterns are only that.'
};

const TWIST: Challenge = {
    id: 'challenge',
    title: 'Twist them',
    task: (
        <p>
            Each stripe goes straight around the tube, and ends where it started. Twist them, so that a stripe has moved two places along the ring by the time it comes back around. You only need to change the line that sets <Look>across</Look>.
        </p>
    ),
    start: STRAIGHT,
    target: TWISTED,
    hints: [
        {
            text: (
                <>
                    The stripes only depend on <Look>uv.x</Look>, so they cannot change on their way around the tube. The number that does change there is <Code>uv.y</Code>.
                </>
            )
        },
        {
            text: (
                <>
                    Add <Code>uv.y</Code> at the end of that line. The stripes lean, but they only move one place.
                </>
            )
        },
        {
            text: 'Multiply it by the number of places to move. If the stripes lean the wrong way, change the sign. The whole line is:',
            code: { wgsl: 'let across = uv.x * 12.0 + uv.y * 2.0;', glsl: 'float across = uv.x * 12.0 + uv.y * 2.0;' }
        }
    ],
    solved: 'It matches, and both ends of every stripe meet, because 2 is a whole number. This is the torus of the Mesh + post-process template, and now you can read all of its pattern.'
};

const Fix = () => <Exercise challenge={HALF} model="torus" />;
const Twist = () => <Exercise challenge={TWIST} model="torus" />;

function Takeaway() {
    return (
        <>
            <Prose>
                <p>Two functions to keep. The first one is all the stripes of this lesson, and the second one, the chessboard:</p>
            </Prose>
            <div className="max-w-[760px]">
                <Sample>{SNIPPET}</Sample>
            </div>
            <Prose>
                <H3>What you want, and how to ask for it</H3>
            </Prose>
            <Table
                head={['You want', 'You write']}
                rows={[
                    ['To repeat it 8 times', <Code key="1">fract(x * 8.0)</Code>],
                    ['To know in which repetition you are', <Code key="2">floor(x * 8.0)</Code>],
                    ['A hard edge', <Code key="3">step(0.5, x)</Code>],
                    ['A soft edge', <Code key="4">smoothstep(0.4, 0.6, x)</Code>],
                    ['A clean edge, from any distance', <span key="5">A <Code>smoothstep</Code> as wide as <Code>fwidth(x)</Code></span>],
                    ['The distance to the middle', <Code key="6">abs(x - 0.5)</Code>],
                    ['The opposite', <Code key="7">1.0 - x</Code>],
                    ['One color or the other', <Code key="8">mix(orange, navy, mask)</Code>]
                ]}
            />
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['A line where the pattern does not match', 'The seam. Repeat it a whole number of times'],
                    ['The colors are the other way around', 'The two values of step are swapped'],
                    ['One edge is soft, and the other is not', 'A smoothstep over a fract. Fold it first'],
                    ['The edges flicker when it moves', 'They are thinner than a pixel. Use fwidth'],
                    ['It is squeezed at the poles of a ball', 'That is how its UVs are. Use the position instead, or another model'],
                    ['Everything is white', 'You multiplied, and forgot the fract']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        The <strong className="font-semibold">UVs</strong> are the address of each point on the surface.
                    </li>
                    <li>
                        <strong className="font-semibold">fract</strong> repeats, <strong className="font-semibold">step</strong> cuts, <strong className="font-semibold">abs</strong> folds, <strong className="font-semibold">pow</strong> bends.
                    </li>
                    <li>
                        A <strong className="font-semibold">mask</strong> goes from 0 to 1 and says where. <strong className="font-semibold">mix</strong> says what.
                    </li>
                    <li>If you do not understand a pattern, inspect it line by line.</li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    A formula is perfect for stripes, and terrible for a face. When what you want is already painted or photographed, the same UVs are used to read it from an image. That is the next lesson,{' '}
                    <Link to="/learn/textures" className={LINK}>
                        Textures
                    </Link>
                    .
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://thebookofshaders.com/09/" target="_blank" rel="noreferrer">
                            Patterns
                        </a>
                        , from <em>The Book of Shaders</em>: from tiles to the patterns of old floors.
                    </li>
                    <li>
                        <a className={LINK} href="https://iquilezles.org/articles/functions/" target="_blank" rel="noreferrer">
                            Useful functions
                        </a>
                        , by Inigo Quilez: a collection of curves, each one with its use.
                    </li>
                    <li>
                        <em>Texturing and Modeling: A Procedural Approach</em>, by David Ebert and others: the classic book about all this.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    uv: { Body: Uv },
    repeat: { Body: Repeat },
    cut: { Body: Cut },
    fold: { Body: Fold },
    masks: { Body: Masks },
    build: { Body: Build, active: true },
    fix: { Body: Fix, active: true },
    challenge: { Body: Twist, active: true },
    takeaway: { Body: Takeaway }
} as const;

export default function UvsToStripes({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        How do you paint something without an image and without a brush? You ask each point of the surface where it is, and a few tiny functions turn that answer into stripes, squares or scales. They are the alphabet of shaders, and there are fewer letters than you may think.
                    </p>
                    <p className="mt-3 text-muted-foreground">
                        It helps to have written{' '}
                        <Link to="/learn/first-shader" className={LINK}>
                            your first shader
                        </Link>
                        .
                    </p>
                </>
            }
        />
    );
}
