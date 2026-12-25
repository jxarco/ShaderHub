import { Link } from 'react-router';
import { BookLesson } from '../book/book-lesson';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import { Code } from '../look';
import { ArrowFigure } from './arrow-figure';
import { CrossFigure } from './cross-figure';
import { DifferenceFigure } from './difference-figure';
import { LengthFigure } from './length-figure';
import { NormalFigure } from './normal-figure';
import { SensorFigure } from './sensor-figure';
import { SumFigure } from './sum-figure';
import { ViewFigure } from './view-figure';
import { WalkFigure } from './walk-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    A parking sensor has to answer three questions all the time. How far is that thing? Is it in front of me, or behind? On which side? It does not know what a cone is, or a wall. It only has positions, and a bit of arithmetic with arrows.
                </p>
                <p>
                    Those arrows are <Term>vectors</Term>, and nearly everything in graphics is made of them: where a vertex is, which way a surface faces, where the light comes from, how a camera moves. Even a color is one.
                </p>
            </Prose>
            <Figure n={1} hint="Drag the cone, and turn the car" caption="The three answers come from the blue arrow, which goes from the car to the cone, and the orange one, which is where the car looks. There is no angle anywhere in the calculation.">
                <SensorFigure />
            </Figure>
            <Prose>
                <p>
                    In this lesson you will meet the operations behind them: adding, subtracting, measuring, and two ways of multiplying. At the end you will see this figure again with its formulas, and you will be able to read them all.
                </p>
            </Prose>
        </>
    );
}

function ArrowPart() {
    return (
        <>
            <Prose>
                <p>
                    “The bakery is at number 12” and “the bakery is two streets up and one to the right” are different kinds of information. The first one is a place. The second one is a way to move, and it works from wherever you are.
                </p>
                <p>
                    In graphics the first one is a <Term>point</Term>, and the second one is a <Term>vector</Term>. A vector has a direction and a length, and nothing else. It does not have a place.
                </p>
            </Prose>
            <Figure
                n={2}
                hint="Drag the start of the arrow, and then its tip"
                caption={
                    <>
                        The two dashed lines are the components of the vector: how much it goes along each axis. When you move the start, the whole arrow comes along, and the numbers of <M>{'\\va'}</M> do not change.
                    </>
                }
            >
                <ArrowFigure />
            </Figure>
            <Prose>
                <p>
                    We write a vector as a list of numbers, one for each axis. They are its <Term>components</Term>:
                </p>
                <Formula n={1}>{'\\va = (\\va_x,\\ \\va_y) \\qquad \\text{or in space} \\qquad \\va = (\\va_x,\\ \\va_y,\\ \\va_z)'}</Formula>
                <p>
                    Points are also written with two or three numbers, and that is where the confusion comes from. A position is really “how to get there from zero”, and that zero is called the <Term>origin</Term>. So a point can be drawn as an arrow too, one that always starts at the origin.
                </p>
                <p>
                    The figures of this lesson are flat because they are easier to look at. Everything in them also works with three numbers, just by adding the third one.
                </p>
                <H3>In a shader, everything is a vector</H3>
                <p>
                    A GPU has special types for lists of 2, 3 and 4 numbers, called <Code>vec2</Code>, <Code>vec3</Code> and <Code>vec4</Code>, and it calculates with all of their numbers at the same time. They hold positions and directions, but also anything else that comes in a small group. A color is a <Code>vec3</Code> with red, green and blue. That is why you can add two colors, or multiply one by 0.5 to make it darker: they are the same operations that you are about to see.
                </p>
            </Prose>
            <KeyIdea>
                <p>A point says where. A vector says how to move: in which direction, and how much. It is the same vector wherever you draw it.</p>
            </KeyIdea>
        </>
    );
}

function Length() {
    return (
        <>
            <Prose>
                <p>
                    If you go 4 meters to the right and 3 up, how far are you from where you started? Not 7: you would have to walk 7, but a bird would fly less. The two components are the short sides of a triangle with a right angle, and the vector is the long one. Pythagoras solved that 2,500 years ago.
                </p>
            </Prose>
            <Figure
                n={3}
                hint="Drag the tip of the arrow"
                caption={
                    <>
                        Each square has the area of one component multiplied by itself. Both areas together are the area of a square whose side is exactly as long as <M>{'\\va'}</M>.
                    </>
                }
            >
                <LengthFigure />
            </Figure>
            <Prose>
                <p>
                    The length of a vector is also called its <Term>magnitude</Term>, and it is written between bars. With three numbers there is one more square to add, and nothing else changes:
                </p>
                <Formula n={2}>{'\\lvert \\va \\rvert = \\sqrt{\\va_x^2 + \\va_y^2 + \\va_z^2}'}</Formula>
                <p>
                    Try the button “1 and 1”. The length is 1.41, not 1. It is one of the oldest bugs in games: if the right key adds 1 to the right, and the up key adds 1 up, a character that goes diagonally runs 41% faster. We will fix it in two pages.
                </p>
            </Prose>
            <KeyIdea>
                <p>The length of a vector is the square root of the sum of its components, each one squared. It works the same in 2D and in 3D.</p>
            </KeyIdea>
            <Deeper title="Avoiding the square root">
                <p>
                    If you only want to know which of two things is closer, you do not need the root. The one with the smaller <M>{'\\lvert \\va \\rvert^2'}</M> is also the one with the smaller <M>{'\\lvert \\va \\rvert'}</M>. You will find this “squared distance” in a lot of code. To compare with a limit, square the limit too.
                </p>
            </Deeper>
        </>
    );
}

function Adding() {
    return (
        <>
            <Prose>
                <p>
                    A car drives across the deck of a ferry while the ferry sails. Somebody on the ferry sees the car go up. Somebody on the beach sees it move diagonally. Both are right, and what the second one sees is the sum of two movements: the one of the ferry, and the one of the car over the ferry.
                </p>
            </Prose>
            <Figure
                n={4}
                hint="Drag the tips of both arrows"
                caption={
                    <>
                        <M>{'\\va'}</M> is the ferry, <M>{'\\vb'}</M> is the car over it, and <M>{'\\vc'}</M> is what they see from the beach. To add two vectors, put the start of the second one on the tip of the first one.
                    </>
                }
            >
                <SumFigure />
            </Figure>
            <Prose>
                <p>With numbers it is even simpler. Each component is added to its partner, and they never mix:</p>
                <Formula n={3}>{'\\va + \\vb = (\\va_x + \\vb_x,\\ \\va_y + \\vb_y,\\ \\va_z + \\vb_z)'}</Formula>
                <p>Turn on the other order. You go around by the other side, and you get to the same place. The shape that both ways draw together is a parallelogram.</p>
                <p>
                    This is how things move. In every frame, the new position of a car is the old one plus a small vector, its <Term>velocity</Term> multiplied by the time that has passed. Gravity, wind and the push of an engine are vectors as well, and they are simply added.
                </p>
            </Prose>
            <KeyIdea>
                <p>Adding two vectors is making one movement after the other. The order does not matter.</p>
            </KeyIdea>
        </>
    );
}

function Difference() {
    return (
        <>
            <Prose>
                <p>
                    You know where the car is, and where the cone is. How do you go from one to the other? This is probably the operation that you will write most often: the direction from a surface to the light, from the camera to an object, from an enemy to the player. All of them are a subtraction.
                </p>
            </Prose>
            <Figure
                n={5}
                hint="Drag the car and the cone"
                caption={
                    <>
                        The faint arrows are the two positions, from the origin. The arrow <M>{'\\vc'}</M> goes straight from one to the other, without passing through it.
                    </>
                }
            >
                <DifferenceFigure />
            </Figure>
            <Prose>
                <Formula n={4}>{'\\text{from } \\va \\text{ to } \\vb \\ =\\ \\vb - \\va'}</Formula>
                <p>
                    Look at the arrows to see why. If you stand on the car and undo <M>{'\\va'}</M>, you are back at the origin. From there you follow <M>{'\\vb'}</M>, and you get to the cone. Undoing <M>{'\\va'}</M> and adding <M>{'\\vb'}</M> is <M>{'\\vb - \\va'}</M>.
                </p>
                <p>
                    It is easy to write it backwards. Turn on the switch: the arrow is as long as before, but it points the other way. To remember it: <strong className="font-semibold">where you go, minus where you are</strong>. If a light in your shader comes from the opposite side, check this first.
                </p>
                <p>
                    The length of that arrow is the <Term>distance</Term> between both points. That is the first answer of the parking sensor.
                </p>
            </Prose>
            <KeyIdea>
                <p>The vector from one point to another is the destination minus the origin. Its length is the distance between them.</p>
            </KeyIdea>
        </>
    );
}

function Unit() {
    return (
        <>
            <Prose>
                <p>
                    You can multiply a vector by a number, and all of its components grow by the same factor. By 2 it is twice as long, by 0.5 half as long, and by -1 it turns around. The direction is the same (or the opposite), so in mathematics that number is called a <Term>scalar</Term>: it changes the scale.
                </p>
                <p>
                    Now imagine that you want to move the car exactly 3 meters towards the cone. The arrow to the cone has the right direction, but its length is whatever the distance is. You need an arrow with that direction and length 1, so that multiplying it by 3 gives 3 meters.
                </p>
            </Prose>
            <Figure
                n={6}
                hint="Move the slider, drag the cone, and then turn off Normalize"
                caption={
                    <>
                        The dashed circle has a radius of 1, and normalized arrows always end on it. Without normalizing, the car goes too far, and how far depends on where the cone is.
                    </>
                }
            >
                <WalkFigure />
            </Figure>
            <Prose>
                <p>
                    To get length 1, divide the vector by its own length. This is <Term>normalizing</Term> it, and the result is a <Term>unit vector</Term>. It is often written with a hat:
                </p>
                <Formula n={5}>{'\\hat{\\va} = \\frac{\\va}{\\lvert \\va \\rvert}'}</Formula>
                <p>
                    It is like a compass. It tells you where north is, and it does not care if north is 2 or 2,000 kilometers away. With the direction on one side and the distance on the other, you can change one without touching the other. The faster diagonal of two pages ago is fixed like this: normalize the direction of the keys, and then multiply it by the speed.
                </p>
                <p>
                    From now on, whenever you read “direction” in a book or in the name of a variable, you can expect a unit vector. And if a result is wrong by a strange factor, suspect one that is not.
                </p>
            </Prose>
            <KeyIdea>
                <p>To normalize a vector is to divide it by its length. It keeps the direction, and its length becomes 1.</p>
            </KeyIdea>
            <Deeper title="The vector that cannot be normalized">
                <p>
                    The vector <M>{'(0, 0, 0)'}</M> has length 0 and no direction, and dividing by zero is not possible. On a GPU nothing stops and nobody warns you. You get a value that is not a number, <Term>NaN</Term>, and everything that touches it becomes NaN too. You usually see it as black or flickering pixels.
                </p>
                <p>It happens when two points are in the same place, such as a light exactly on the surface. If it can happen, check the length before dividing.</p>
            </Deeper>
        </>
    );
}

function DotPart() {
    return (
        <>
            <Prose>
                <p>
                    Now two ways of multiplying one vector by another. The first one takes two vectors and gives back a single number. That number answers a very useful question: <strong className="font-semibold">how much do these two agree?</strong>
                </p>
                <p>
                    Think of pushing a car. If you push in the direction it rolls, all of your strength counts. If you push it from the side, it does not move at all. In between, only a part of your push is useful. That part is the <Term>dot product</Term>.
                </p>
            </Prose>
            <Figure
                n={7}
                hint="Turn the car, and drag the cone"
                caption={
                    <>
                        <M>{'\\vb'}</M> is where the car looks, with length 1, and <M>{'\\vc'}</M> goes from the car to the cone. The thick line is how much of <M>{'\\vc'}</M> goes along the line of the car: the dot product, in meters. The gray half is what is behind.
                    </>
                }
            >
                <ViewFigure />
            </Figure>
            <Prose>
                <p>It is calculated by multiplying each component by its partner, and adding the results:</p>
                <Formula n={6}>{'\\vb \\cdot \\vc = \\vb_x \\vc_x + \\vb_y \\vc_y + \\vb_z \\vc_z'}</Formula>
                <p>You can already use it to ask three things:</p>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">Is it in front?</strong> Only the sign matters. Positive is in front, negative is behind, and 0 is exactly at your side, at a right angle.
                    </li>
                    <li>
                        <strong className="font-semibold">How far along?</strong> If one of the two has length 1, the result is how many meters of the other go in its direction. That is a <Term>projection</Term>, like the shadow that a stick casts on the ground at noon.
                    </li>
                    <li>
                        <strong className="font-semibold">Is it inside of my view?</strong> If both have length 1, the result goes from -1 to 1 and only depends on the angle between them. Compare it with a limit, and you have the beam of a headlight.
                    </li>
                </ul>
                <p>
                    When both have length 1, that number is the cosine of the angle. What a cosine is comes in the{' '}
                    <Link to="/learn/angles-and-waves" className={LINK}>
                        next lesson
                    </Link>
                    , and how it turns into light, in{' '}
                    <Link to="/learn/normals-to-light" className={LINK}>
                        From normals to light
                    </Link>
                    .
                </p>
            </Prose>
            <KeyIdea>
                <p>The dot product says how much two vectors agree. Positive, they go the same way. Zero, they are perpendicular. Negative, they go opposite ways.</p>
            </KeyIdea>
        </>
    );
}

function CrossPart() {
    return (
        <>
            <Prose>
                <p>
                    The second way takes two vectors and gives back another vector, <strong className="font-semibold">perpendicular to both</strong>. Put two pens on a table, pointing in different directions. There is only one line that forms a right angle with both of them: the one that goes straight up from the table. That is where the <Term>cross product</Term> points.
                </p>
            </Prose>
            <Figure
                n={8}
                hint="Turn it by dragging, and move the sliders"
                caption={
                    <>
                        <M>{'\\va'}</M> and <M>{'\\vb'}</M> are on the floor. The blue arrow is as long as the area of the shape between them. When both are on the same line there is no shape, and no arrow.
                    </>
                }
            >
                <CrossFigure />
            </Figure>
            <Prose>
                <p>
                    Up or down? Use your right hand. Point your fingers along <M>{'\\va'}</M>, and curl them towards <M>{'\\vb'}</M>. Your thumb points along <M>{'\\va \\times \\vb'}</M>. This is the <Term>right-hand rule</Term>. It also tells you that the order matters here: if you swap them, the thumb points the other way.
                </p>
                <Formula n={7}>{'\\va \\times \\vb = -(\\vb \\times \\va)'}</Formula>
                <p>
                    The sign is useful on its own. On flat ground, up means that <M>{'\\vb'}</M> is to the left of <M>{'\\va'}</M>, and down means that it is to the right. That is the third answer of the parking sensor.
                </p>
                <H3>Which way a triangle faces</H3>
                <p>
                    Its most important use is this one. Two sides of a triangle are two vectors, and what is perpendicular to both is perpendicular to the triangle. That is its <Term>normal</Term>, the direction that tells the light how to fall on it.
                </p>
            </Prose>
            <Figure n={9} hint="Click any triangle, and turn the car" caption="Two sides that start at the same corner, and their cross product, normalized. If you swap them, the normal points into the car, and the light would think that this is the inside.">
                <NormalFigure />
            </Figure>
            <Prose>
                <p>
                    In{' '}
                    <Link to="/learn/triangle-to-pixel" className={LINK}>
                        From triangle to pixel
                    </Link>{' '}
                    you read that the three vertices of a triangle go around in a fixed order. Now you can see why: that order decides which side of it is the outside.
                </p>
            </Prose>
            <KeyIdea>
                <p>The cross product gives a vector that is perpendicular to other two. With two sides of a triangle, it gives its normal. The order matters.</p>
            </KeyIdea>
            <Deeper title="How it is calculated">
                <p>Each component is made with the other two, in a small cross that gives the operation its shape:</p>
                <Formula>{'\\va \\times \\vb = (\\va_y \\vb_z - \\va_z \\vb_y,\\ \\ \\va_z \\vb_x - \\va_x \\vb_z,\\ \\ \\va_x \\vb_y - \\va_y \\vb_x)'}</Formula>
                <p>
                    Nobody remembers it, and you do not have to. In shaders it is a function that is already there. The last part alone, <M>{'\\va_x \\vb_y - \\va_y \\vb_x'}</M>, is what you use on a flat plane to know left from right.
                </p>
                <p>
                    Not every program agrees on which way the thumb goes. Unity, Unreal Engine and Direct3D use the left hand for their axes, and Blender and OpenGL the right one. A model that arrives mirrored or inside out has probably crossed that border.
                </p>
            </Deeper>
        </>
    );
}

function Takeaway() {
    return (
        <>
            <Prose>
                <p>
                    Here is the parking sensor again. <M>{'\\vb'}</M> is where the car looks, and <M>{'\\vc'}</M> is the cone minus the car. Each answer is one operation.
                </p>
            </Prose>
            <Figure n={10} hint="Drag the cone, and turn the car" caption="A length, a dot product and a cross product. With these three you can solve a surprising amount of what you will find in graphics.">
                <SensorFigure formulas />
            </Figure>
            <Prose>
                <H3>What you want, and how to ask for it</H3>
                <p>There is no code in this lesson, but these are the names that you will find when you get there. They are the same in WGSL and in GLSL.</p>
            </Prose>
            <Table
                head={['You want', 'You write']}
                rows={[
                    ['To go from A to B', <Code key="1">B - A</Code>],
                    ['How far they are', <Code key="2">length(B - A)</Code>],
                    ['Only the direction', <Code key="3">normalize(B - A)</Code>],
                    ['To move some meters in that direction', <Code key="4">position + direction * meters</Code>],
                    ['To know if something is in front', <Code key="5">dot(forward, toIt) &gt; 0.0</Code>],
                    ['How much a surface faces the light', <Code key="6">dot(normal, light)</Code>],
                    ['The normal of a triangle', <Code key="7">normalize(cross(B - A, C - A))</Code>]
                ]}
            />
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['Something moves away instead of coming closer', 'The subtraction is backwards. Where you go, minus where you are'],
                    ['Moving diagonally is faster', 'The direction is not normalized'],
                    ['The result depends on how far things are, and it should not', 'The same: a vector that should have length 1 does not'],
                    ['Black or flickering pixels', 'Something normalizes a vector of length 0'],
                    ['The light comes from inside of the model', 'The two sides of a cross product are swapped']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        A vector is a <strong className="font-semibold">direction and a length</strong>, without a place.
                    </li>
                    <li>
                        <strong className="font-semibold">Adding</strong> makes one movement after another. <strong className="font-semibold">Subtracting</strong> gives the way from one point to another.
                    </li>
                    <li>
                        <strong className="font-semibold">Normalizing</strong> keeps only the direction.
                    </li>
                    <li>
                        The <strong className="font-semibold">dot product</strong> is a number: how much they agree. The <strong className="font-semibold">cross product</strong> is a vector: perpendicular to both.
                    </li>
                </ul>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://www.3blue1brown.com/topics/linear-algebra" target="_blank" rel="noreferrer">
                            Essence of linear algebra
                        </a>
                        , by 3Blue1Brown: videos where all of this moves. The first ones, and the ones about the dot and the cross product.
                    </li>
                    <li>
                        <em>3D Math Primer for Graphics and Game Development</em>, by Fletcher Dunn and Ian Parberry, chapters 2 and 3.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    arrow: { Body: ArrowPart },
    length: { Body: Length },
    adding: { Body: Adding },
    difference: { Body: Difference },
    unit: { Body: Unit },
    dot: { Body: DotPart },
    cross: { Body: CrossPart },
    takeaway: { Body: Takeaway }
} as const;

export default function Vectors({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        Where is it, how far, which way does it look, and what is on its left? Graphics asks these questions millions of times per second, and it answers all of them with arrows. This is the mathematics that you will use every day, and there is less of it than you may fear.
                    </p>
                    <p className="mt-3 text-muted-foreground">You only need to add, subtract and multiply. There is no code here, only figures to play with.</p>
                </>
            }
        />
    );
}
