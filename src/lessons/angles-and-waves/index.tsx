import { Link } from 'react-router';
import { BookLesson } from '../book/book-lesson';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import { Code } from '../look';
import { AddFigure } from './add-figure';
import { AimFigure } from './aim-figure';
import { BlinkFigure } from './blink-figure';
import { CircleFigure } from './circle-figure';
import { RollFigure } from './roll-figure';
import { TravelFigure } from './travel-figure';
import { UnrollFigure } from './unroll-figure';
import { WaveFigure } from './wave-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    Look at the valve of a wheel while it turns, and only at how high it is. It goes up, slows down, stops for an instant, comes down, and starts again. Now draw that height on a strip of paper that moves. What comes out is a <Term>wave</Term>.
                </p>
                <p>
                    That is the secret of this lesson: <strong className="font-semibold">a wave is a circle seen from the side</strong>. Whatever turns and whatever swings are the same thing.
                </p>
            </Prose>
            <Figure n={1} hint="Drag the valve of the wheel, or change its speed" caption="The wheel turns, and its valve draws its height. What is on the left of the paper is now, and what is on the right was drawn some seconds ago.">
                <UnrollFigure />
            </Figure>
            <Prose>
                <p>
                    In graphics you will use it for wheels and orbits, but also for water, breathing lights, flags, vibrations, patterns and sounds. If something repeats, there is probably a circle hidden inside.
                </p>
            </Prose>
        </>
    );
}

function Radians() {
    return (
        <>
            <Prose>
                <p>
                    Why does a full turn have 360 degrees? There is no reason in the circle itself. Somebody in Babylon liked the number, because it is easy to divide. It is a good unit for people, and a strange one for formulas.
                </p>
                <p>
                    There is a more natural way to measure a turn: ask the wheel how far it has rolled. The <Term>radian</Term> measures the angle with the piece of the edge that has passed, using the <Term>radius</Term> of the wheel as the ruler. If a wheel has rolled as far as its own radius, it has turned 1 radian.
                </p>
            </Prose>
            <Figure n={2} hint="Roll the wheel along the ground" caption="The blue piece of the tire has touched the ground, and it is as long as the blue line. The numbers of the ground are radii of the wheel, so they are also radians.">
                <RollFigure />
            </Figure>
            <Prose>
                <p>
                    Go to a whole turn. The wheel has rolled a bit more than 6 radii: exactly <M>{'2\\pi'}</M>, or 6.28. That is all the number <M>{'\\pi'}</M> is: how many radii there are in half a turn, 3.14. It does not depend on the size of the wheel.
                </p>
                <Formula n={1}>{'360^\\circ = 2\\pi \\qquad 180^\\circ = \\pi \\qquad 90^\\circ = \\frac{\\pi}{2}'}</Formula>
                <p>And here is the prize. In radians, the length of any arc is just the radius multiplied by the angle:</p>
                <Formula n={2}>{'\\text{distance} = r \\, \\theta'}</Formula>
                <p>
                    The letter <M>{'\\theta'}</M> is the Greek <em>theta</em>, the usual name for an angle. With this formula you know how much to turn the wheels of a car that moves 10 meters, so they do not seem to slide: the distance divided by the radius.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    A radian is the angle that rolls one radius. A whole turn is <M>{'2\\pi'}</M>. Every function of a shader expects its angles in radians.
                </p>
            </KeyIdea>
        </>
    );
}

function Circle() {
    return (
        <>
            <Prose>
                <p>
                    You know the angle. Where is the point? A direction is comfortable for a person (“at 35 degrees”), but to draw something you need <M>x</M> and <M>y</M>. The two functions that translate one into the other are the <Term>cosine</Term> and the <Term>sine</Term>.
                </p>
                <p>
                    Imagine the sun exactly above the circle, and a wall lit from the side. The shadow of the point on the floor is the cosine. Its shadow on the wall is the sine. They have fancy names, but they are only that: how far to the right, and how far up.
                </p>
            </Prose>
            <Figure n={3} hint="Drag the point around the circle" caption="In violet, the cosine. In orange, the sine. The circle has a radius of 1, so both go from -1 to 1. If you change the radius, both are multiplied by it.">
                <CircleFigure />
            </Figure>
            <Prose>
                <Formula n={3}>{'x = r \\cos\\theta \\qquad y = r \\sin\\theta'}</Formula>
                <p>Go once around, and look at the two numbers:</p>
                <ul className={LIST}>
                    <li>At 0° everything goes to the right: the cosine is 1, and the sine is 0. At 90° it is the other way around.</li>
                    <li>On the left half, the cosine is negative. On the lower half, the sine is.</li>
                    <li>
                        At 45° both are 0.71, and not 0.5. It is the vector <M>{'(1, 1)'}</M> after normalizing it, which you know from{' '}
                        <Link to="/learn/vectors" className={LINK}>
                            Vectors
                        </Link>
                        .
                    </li>
                </ul>
                <p>
                    With them you can put twelve numbers around a clock, make a planet orbit, or place the lights of a tunnel. Each one is the same formula with a different angle.
                </p>
                <p>
                    Both are the short sides of a triangle whose long side is the radius. So, by Pythagoras, their squares always add up to 1:
                </p>
                <Formula n={4}>{'\\cos^2\\theta + \\sin^2\\theta = 1'}</Formula>
                <p>
                    In other words, <M>{'(\\cos\\theta, \\sin\\theta)'}</M> is always a unit vector. It is a direction, ready to use.
                </p>
            </Prose>
            <KeyIdea>
                <p>The cosine and the sine turn an angle into a direction: how much it goes to the right, and how much it goes up.</p>
            </KeyIdea>
            <Deeper title="Turning a vector that already exists">
                <p>
                    What if you want to turn an arrow that is already pointing somewhere? Turn its two components apart. The horizontal part becomes <M>{'(\\cos\\theta, \\sin\\theta)'}</M> times <M>x</M>. The vertical one was already a quarter of a turn ahead, so it becomes <M>{'(-\\sin\\theta, \\cos\\theta)'}</M> times <M>y</M>. Add them:
                </p>
                <Formula>{"x' = x\\cos\\theta - y\\sin\\theta \\qquad y' = x\\sin\\theta + y\\cos\\theta"}</Formula>
                <p>This is a rotation, and those four numbers in a table are a rotation matrix. There will be a whole lesson about them.</p>
            </Deeper>
        </>
    );
}

function Aim() {
    return (
        <>
            <Prose>
                <p>
                    Now the way back. You have an arrow, and you want its angle: to turn a car towards a cone, a turret towards its target, or to know which color of a color wheel somebody has clicked.
                </p>
                <p>
                    School teaches a function for that, the <Term>arctangent</Term> of <M>{'y / x'}</M>. The problem is in the division. <M>{'(2, 1)'}</M> and <M>{'(-2, -1)'}</M> point in opposite directions, but dividing gives 0.5 in both cases. It is like a street without a number: you know which line it is, but not to which of its two ends you have to go.
                </p>
            </Prose>
            <Figure n={4} hint="Drag the cone around the car, with and without atan2" caption="Without atan2, the car is right only while the cone is on the right half. On the gray half, it turns its back on it.">
                <AimFigure />
            </Figure>
            <Prose>
                <p>
                    That is why every language has a second version, <Code>atan2</Code>, which receives the two numbers without dividing them. It looks at both signs, and it knows in which of the four quarters of the circle the arrow is. In GLSL it is also called <Code>atan</Code>, but with two values.
                </p>
                <Formula n={5}>{'\\theta = \\operatorname{atan2}(y,\\ x)'}</Formula>
                <p>
                    Notice the order: <M>y</M> goes first. The result goes from <M>{'-\\pi'}</M> to <M>{'\\pi'}</M>, so there is a jump when you cross the left side, from 180° to -180°. It is the same place with two names, like midnight being 24:00 and 0:00.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    <Code>atan2(y, x)</Code> gives the angle of an arrow, in any direction. It is the way back from the sine and the cosine.
                </p>
            </KeyIdea>
            <Deeper title="Do you really need the angle?">
                <p>
                    Often you do not. If you have a direction, you can normalize it and use it as it is. Going to an angle with <Code>atan2</Code>, only to come back with a sine and a cosine, is slower and brings that jump with it. Experienced people keep the vector for as long as they can.
                </p>
                <p>
                    And if you have to go from one angle to another, remember the jump. From 170° to -170° there are only 20° by the short way. A camera that suddenly spins almost a whole turn has gone the long way.
                </p>
            </Deeper>
        </>
    );
}

function Waves() {
    return (
        <>
            <Prose>
                <p>
                    If instead of an angle you give the sine the time, it goes up and down forever, smoothly. It is the simplest way to make something alive: a car over its springs, a boat, somebody who breathes.
                </p>
                <p>To make it move as you like, there are three knobs, and they are the same ones of a synthesizer.</p>
            </Prose>
            <Figure n={5} hint="Move the three sliders, one at a time" caption="The body of the car goes up and down with the orange curve. The point says where it is now.">
                <WaveFigure />
            </Figure>
            <Prose>
                <Formula n={6}>{'y = A \\sin(2\\pi f\\, t + \\varphi)'}</Formula>
                <ul className={LIST}>
                    <li>
                        <M>A</M> is the <Term>amplitude</Term>: how far it goes from the center. In a sound, it is the volume.
                    </li>
                    <li>
                        <M>f</M> is the <Term>frequency</Term>: how many times it repeats every second, in <Term>hertz</Term>. In a sound, it is how high the note is. The time that each repetition takes is its <Term>period</Term>, <M>{'1/f'}</M>.
                    </li>
                    <li>
                        <M>{'\\varphi'}</M>, the Greek <em>phi</em>, is the <Term>phase</Term>: at which point of the turn it starts. It does not change the shape. It moves it along the time.
                    </li>
                </ul>
                <p>
                    The <M>{'2\\pi'}</M> is there because the sine needs that much for a whole turn. Without it, <Code>sin(time)</Code> takes 6.28 seconds to repeat, and that is why the first animations of almost everybody look so slow.
                </p>
                <p>
                    And the cosine? It is the same curve with a head start of a quarter of a turn, a phase of <M>{'\\pi/2'}</M>. It makes sense: it is the same wheel, looked at from above instead of from the side.
                </p>
            </Prose>
            <KeyIdea>
                <p>A sine of the time is a smooth movement that repeats. The amplitude says how much, the frequency how often, and the phase from where.</p>
            </KeyIdea>
        </>
    );
}

function Travel() {
    return (
        <>
            <Prose>
                <p>
                    Back to the stadium. Somebody starts “the wave”, and a wall of people runs around the whole place. But nobody runs. Each person only stands up and sits down, a bit later than the one next to them.
                </p>
            </Prose>
            <Figure n={6} hint="Move the phase, and follow only the blue one" caption="All of them do exactly the same movement. The only difference is the moment. With a phase of zero they all move at once, and with a negative one the wave goes the other way.">
                <TravelFigure />
            </Figure>
            <Prose>
                <p>
                    What makes a wave travel is the phase: it depends on where each one is. If <M>x</M> is the place and <M>t</M> is the time, the height is:
                </p>
                <Formula n={7}>{'y = A \\sin(k\\,x - \\omega\\, t)'}</Formula>
                <p>
                    <M>k</M> says how close the crests are, and <M>{'\\omega'}</M>, the Greek <em>omega</em>, how fast each one goes up and down. With the minus sign the wave moves to the right, and with a plus, to the left.
                </p>
                <p>
                    This formula is behind flags, water, grass in the wind and the tail of a fish. The vertex shader moves each vertex with a phase that depends on its position, and the whole surface seems to flow, although every vertex only goes up and down. And if you use it for a color, and not for a height, you get stripes that move.
                </p>
            </Prose>
            <KeyIdea>
                <p>If the phase depends on the position, the wave travels. The things themselves stay where they are.</p>
            </KeyIdea>
        </>
    );
}

function Adding() {
    return (
        <>
            <Prose>
                <p>
                    A single sine is too perfect. The sea never looks like that. But the sea is also not a different kind of thing: it is many waves at once, large and slow ones with small and fast ones on top. To combine them you only have to add their heights, as when several instruments play together and only one sound gets to your ear.
                </p>
            </Prose>
            <Figure n={7} hint="Add waves one by one, and choose what to build" caption="The thin lines are the waves, and the thick one is their sum. Build a square with 1, 3 and 12 of them.">
                <AddFigure />
            </Figure>
            <Prose>
                <p>
                    With three or four waves you already have believable water. The trick is that their frequencies should not be simple multiples of each other, so that they hardly ever coincide and the eye does not find the repetition.
                </p>
                <p>
                    The square and the saw show something deeper. In 1807, Joseph Fourier said that any shape that repeats can be made by adding sines, even one with corners. Many of the best mathematicians of his time did not believe it. Today we compress music and pictures with that idea: it keeps the waves that you notice, and drops the rest.
                </p>
            </Prose>
            <KeyIdea>
                <p>Complicated movements are sums of simple waves. Each one you add is smaller and faster, and brings more detail.</p>
            </KeyIdea>
            <Deeper title="The little horns of the square">
                <p>
                    Next to every jump, the sum goes a bit too far before it settles. With more waves those peaks get narrower, but never lower: they are always about 9% of the jump. This is the <Term>Gibbs phenomenon</Term>, and you have seen it many times, as a faint halo around the letters of a picture that was compressed too much.
                </p>
                <p>
                    Adding layers, each one with more frequency and less amplitude, is also how clouds and mountains are made, but with noise instead of sines. The layers are called <Term>octaves</Term>, as in music. They have their own lesson.
                </p>
            </Deeper>
        </>
    );
}

function Shapes() {
    return (
        <>
            <Prose>
                <p>
                    A sine goes from -1 to 1, but most of what you want to animate does not. A light goes from 0 to 1. So does the mix between two colors, or how transparent something is. If you connect a sine directly to a light, it stays off half of the time.
                </p>
                <p>You need to change the range, and there is one line that you will write hundreds of times. Multiply by 0.5 to make it half as tall, and add 0.5 to move it up:</p>
                <Formula n={8}>{'0.5 + 0.5 \\sin(t)'}</Formula>
            </Prose>
            <Figure n={8} hint="Try the five functions on the headlights" caption="The blue band goes from 0 to 1, which is what a light understands. Anything below it is dark. The time is the same for all of them, and only the function changes.">
                <BlinkFigure />
            </Figure>
            <Prose>
                <p>
                    You have seen this trick before, if you have read{' '}
                    <Link to="/learn/normals-to-light" className={LINK}>
                        From normals to light
                    </Link>
                    : it is how a normal is turned into a color. Taking a value from one range to another is called <Term>remapping</Term>.
                </p>
                <p>
                    The other buttons are the rest of the basic toolbox. <Code>abs</Code> folds, <Code>fract</Code> repeats, and <Code>step</Code> cuts. A function that receives the time and returns how things are at that moment is an animation, and choosing its shape is choosing its character. The same light can look like it is sleeping, alive, or broken.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    <Code>0.5 + 0.5 * sin(time)</Code> goes smoothly from 0 to 1 and back. Use it whenever something should breathe.
                </p>
            </KeyIdea>
        </>
    );
}

function Takeaway() {
    return (
        <>
            <Prose>
                <H3>What you want, and how to ask for it</H3>
                <p>The names are the same in WGSL and in GLSL, except where it says so. The angles are always in radians.</p>
            </Prose>
            <Table
                head={['You want', 'You write']}
                rows={[
                    ['Degrees to radians', <Code key="1">radians(90.0)</Code>],
                    ['A point on a circle', <Code key="2">center + radius * vec2(cos(a), sin(a))</Code>],
                    ['The angle of an arrow', <span key="3"><Code>atan2(v.y, v.x)</Code>, or <Code>atan(v.y, v.x)</Code> in GLSL</span>],
                    ['Something that swings once a second', <Code key="4">sin(6.2832 * time)</Code>],
                    ['Something that breathes from 0 to 1', <Code key="5">0.5 + 0.5 * sin(time)</Code>],
                    ['A wave that travels', <Code key="6">sin(k * x - speed * time)</Code>],
                    ['Something that blinks', <Code key="7">step(0.5, fract(time))</Code>],
                    ['How much a wheel has to turn', <Code key="8">distance / radius</Code>]
                ]}
            />
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['It turns a crazy amount, or to a random place', 'Degrees in a function that expects radians'],
                    ['It aims well on one side, and backwards on the other', 'An arctangent of a division, and not atan2'],
                    ['It suddenly spins almost a whole turn', 'It crossed the jump from 180° to -180°'],
                    ['It is dark half of the time', 'A sine that was not remapped to go from 0 to 1'],
                    ['The wheels of the car slide', 'They turn at their own speed, and not by the distance divided by the radius'],
                    ['The animation gets rough after hours', 'The time is a very big number, and there are no decimals left. Start it again after some whole turns']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        A <strong className="font-semibold">radian</strong> is the angle that rolls one radius. A whole turn is 6.28.
                    </li>
                    <li>
                        <strong className="font-semibold">Cosine and sine</strong> are the horizontal and the vertical part of a direction. <strong className="font-semibold">atan2</strong> goes back to the angle.
                    </li>
                    <li>
                        A <strong className="font-semibold">wave</strong> is a circle seen from the side, with amplitude, frequency and phase.
                    </li>
                    <li>
                        If the <strong className="font-semibold">phase</strong> depends on the place, it travels. If you <strong className="font-semibold">add</strong> some of them, they look natural.
                    </li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    Next, those same functions stop moving things and start drawing them, in{' '}
                    <Link to="/learn/uvs-to-stripes" className={LINK}>
                        From UVs to stripes
                    </Link>
                    , with your first lines of code. And with vectors and angles you already have the tools to understand light. In{' '}
                    <Link to="/learn/normals-to-light" className={LINK}>
                        From normals to light
                    </Link>{' '}
                    a cosine is the reason why a ball looks round.
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://jackschaedler.github.io/circles-sines-signals/" target="_blank" rel="noreferrer">
                            Circles, Sines and Signals
                        </a>
                        , by Jack Schaedler: a whole book of figures that move, from the circle to Fourier.
                    </li>
                    <li>
                        <a className={LINK} href="https://thebookofshaders.com/05/" target="_blank" rel="noreferrer">
                            Shaping functions
                        </a>
                        , from <em>The Book of Shaders</em>: many more curves like the ones of figure 8, with their code.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    radians: { Body: Radians },
    circle: { Body: Circle },
    aim: { Body: Aim },
    waves: { Body: Waves },
    travel: { Body: Travel },
    adding: { Body: Adding },
    shapes: { Body: Shapes },
    takeaway: { Body: Takeaway }
} as const;

export default function AnglesAndWaves({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        A wheel, the sea, a light that breathes and a car that turns towards you have something in common: all of them are a point that goes around a circle. If trigonometry was a page of formulas for you, forget it for a while. Here it is a wheel.
                    </p>
                    <p className="mt-3 text-muted-foreground">
                        It helps to know what a vector is. If you do not, start with{' '}
                        <Link to="/learn/vectors" className={LINK}>
                            Vectors
                        </Link>
                        . There is no code here, only figures to play with.
                    </p>
                </>
            }
        />
    );
}
