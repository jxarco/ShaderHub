import { Link } from 'react-router';
import { BookLesson } from '../book/book-lesson';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import { Code } from '../look';
import { AnglesFigure } from './angles-figure';
import { ArmFigure } from './arm-figure';
import { AxesFigure } from './axes-figure';
import { BasisFigure } from './basis-figure';
import { FourthFigure } from './fourth-figure';
import { OrderFigure } from './order-figure';
import { SpacesFigure } from './spaces-figure';
import { TableFigure } from './table-figure';
import { ThreeFigure } from './three-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    A model is a list of vertices, and that list was written once, by whoever made it. In a game the same car is parked, turns a corner and lies upside down, and nobody touches the list. What changes is a small table of sixteen numbers, and every vertex goes through it on its way to the screen.
                </p>
            </Prose>
            <Figure n={1} hint="Move the sliders, and drag the picture to look around" caption="The table is all that the GPU needs to know to place this car. The same one is used for all of its vertices.">
                <TableFigure />
            </Figure>
            <Prose>
                <p>
                    Changing where things are, which way they look and how big they are is a <Term>transformation</Term>, and the table is a <Term>matrix</Term>. Matrices have a bad reputation, mostly because they are usually taught as rules for multiplying numbers. Here you will see what the numbers mean first. After that, the rules are only bookkeeping.
                </p>
            </Prose>
        </>
    );
}

function Three() {
    return (
        <>
            <Prose>
                <p>
                    Almost everything that you do to an object is one of three things: move it, turn it, or change its size. Their proper names are <Term>translation</Term>, <Term>rotation</Term> and <Term>scale</Term>. Let us see them from above, in 2D, where there is one number less to follow.
                </p>
            </Prose>
            <Figure n={2} hint="Choose one, and drag the point" caption="Follow the front left corner of the car. The empty circle is where it was, and the full one is where it ends.">
                <ThreeFigure />
            </Figure>
            <Prose>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">Moving adds.</strong> Every point gets the same amount, wherever it is.
                    </li>
                    <li>
                        <strong className="font-semibold">Scaling multiplies.</strong> A point that is twice as far moves twice as much. Stretch only one side, and the car gets longer. Go below zero, and you see it in a mirror.
                    </li>
                    <li>
                        <strong className="font-semibold">Turning mixes both coordinates.</strong> The new <M>x</M> has a bit of the old <M>x</M> and a bit of the old <M>y</M>. It is the rotation that you met in{' '}
                        <Link to="/learn/angles-and-waves" className={LINK}>
                            Angles and waves
                        </Link>
                        .
                    </li>
                </ul>
                <p>
                    Look at what does not move. When you scale or turn, there is one point that stays: the zero, or <Term>origin</Term>. Things grow away from it, and turn around it. That is why a door with its origin in the middle spins like a propeller, and a door with its origin at the hinge opens. In a modeling program, that point is the <Term>pivot</Term>.
                </p>
            </Prose>
            <KeyIdea>
                <p>Moving adds, scaling multiplies, and turning mixes the coordinates. The last two happen around the origin.</p>
            </KeyIdea>
        </>
    );
}

function MatrixPart() {
    return (
        <>
            <Prose>
                <p>
                    Imagine a sheet of rubber with a grid drawn on it, and the car printed on top. To say how the sheet has been stretched, you do not have to describe every point. It is enough to say where two arrows have gone: the one that was 1 to the right, and the one that was 1 up.
                </p>
            </Prose>
            <Figure n={3} hint="Drag the two arrows, or try the buttons" caption="The two columns of the matrix are the tips of the two arrows. That is all it says, and it is enough to place everything else.">
                <BasisFigure />
            </Figure>
            <Prose>
                <p>
                    That is how to read a matrix: <strong className="font-semibold">each column says where one of the axes goes</strong>. To place any other point, use its coordinates as a recipe. The point <M>(3, 2)</M> is three times the first arrow plus twice the second one, wherever those arrows are now:
                </p>
                <Formula n={1}>{'\\begin{bmatrix} a & c \\\\ b & d \\end{bmatrix} \\begin{bmatrix} x \\\\ y \\end{bmatrix} = x \\begin{bmatrix} a \\\\ b \\end{bmatrix} + y \\begin{bmatrix} c \\\\ d \\end{bmatrix} = \\begin{bmatrix} a\\,x + c\\,y \\\\ b\\,x + d\\,y \\end{bmatrix}'}</Formula>
                <p>
                    The two arrows are called the <Term>basis</Term>. In 3D there are three of them, and the matrix is 3 by 3. Now you can read some of them without calculating anything. If the columns are perpendicular and their length is 1, it only turns, or shows things in a mirror. If they are longer, it also makes things bigger.
                </p>
                <p>
                    One matrix deserves a name: the one that leaves everything where it was, with ones in the diagonal and zeros everywhere else. It is the <Term>identity</Term>, and it is the “1” of matrices.
                </p>
            </Prose>
            <KeyIdea>
                <p>The columns of a matrix are the places where the axes end. Multiplying a point by it means walking its coordinates along the new axes.</p>
            </KeyIdea>
            <Deeper title="The determinant, and what cannot be undone">
                <p>
                    A square of the grid had an area of 1, and now it has another one. That number is the <Term>determinant</Term>. If it is 2, everything is twice as big. If it is negative, the sheet has been turned over, and your car has its steering wheel on the other side. Engines watch for that sign, because a mirrored triangle has its corners in the opposite order, and it would be taken for one seen from behind.
                </p>
                <p>
                    Press <em>Flatten</em>, and it is 0. Both arrows are on the same line, so the whole car has become a line too. Many different points have ended in the same place, and there is no way to know which was which. It cannot be undone. Every other matrix has an <Term>inverse</Term>, which is the one that takes everything back.
                </p>
            </Deeper>
        </>
    );
}

function Order() {
    return (
        <>
            <Prose>
                <p>
                    “Take ten steps, and turn right” does not leave you in the same place as “turn right, and take ten steps”. The same happens here, and it is probably the most common mistake with transformations.
                </p>
            </Prose>
            <Figure n={4} hint="Change the order, and keep the same numbers" caption="The palest car is the start, and the one in the middle is after the first step. If the turn goes last, it swings the whole car around the origin.">
                <OrderFigure />
            </Figure>
            <Prose>
                <p>
                    The good thing about matrices is that you can multiply two of them, and the result is a single matrix that does both. A thousand steps still fit in one table. But the order is written backwards:
                </p>
                <Formula n={2}>{"p' = T\\,R\\,S\\,p"}</Formula>
                <p>
                    The point is on the right, so the closest matrix touches it first. Read it from right to left: scale, then turn, then move. It is like getting dressed, where the socks have to go before the shoes. That order, known as <Term>TRS</Term>, is what every engine does with the three boxes of an object, <em>Position</em>, <em>Rotation</em> and <em>Scale</em>. It is what you nearly always want: the size and the turn happen at home, around the pivot, and only then does the object travel.
                </p>
            </Prose>
            <KeyIdea>
                <p>The order matters, and it is read from right to left. The usual one is to scale first, then turn, and move at the end.</p>
            </KeyIdea>
        </>
    );
}

function Fourth() {
    return (
        <>
            <Prose>
                <p>
                    There is something that does not fit. A matrix multiplies, and whatever you multiply by zero is still zero, so the origin never goes anywhere. But moving is precisely that. How can a table of numbers move things?
                </p>
                <p>
                    With a trick. Give each point one number more, which is always 1, and give the matrix one column more. That column is multiplied by the 1, so it is simply added.
                </p>
            </Prose>
            <Figure n={5} hint="Move the car, first with the point and then with the direction" caption="In 2D the extra number is the third one, and in 3D it is the fourth. The blue column is the movement.">
                <FourthFigure />
            </Figure>
            <Prose>
                <p>
                    The extra number is called <M>w</M>, and it is more useful than it looks, because it can also be 0. The headlight of the car is a <strong className="font-semibold">point</strong>: if the car moves, so does it. Where the car looks is a <strong className="font-semibold">direction</strong>, and a direction has no place. North is still north when you change city. With a 0 the last column does not count, and only the turn is left.
                </p>
                <p>You have been using both. This is what places each vertex of a model in ShaderHub, before you write anything:</p>
            </Prose>
            <Table
                head={['What', 'In WGSL']}
                rows={[
                    ['A position is a point', <Code key="1">iScene.model * vec4f(v.position, 1.0)</Code>],
                    ['A normal is a direction', <Code key="1">iScene.model * vec4f(v.normal, 0.0)</Code>]
                ]}
            />
            <Prose>
                <p>
                    These are <Term>homogeneous coordinates</Term>, and they are the reason why the matrices of 3D graphics are 4 by 4 and not 3 by 3. In the next lesson that fourth number will do something even better: it will make far things small.
                </p>
            </Prose>
            <KeyIdea>
                <p>The fourth number lets a matrix move things. It is 1 for points, which have a place, and 0 for directions, which do not.</p>
            </KeyIdea>
        </>
    );
}

function Spaces() {
    return (
        <>
            <Prose>
                <p>
                    Where is the cone? For someone who looks at a map, 9 meters to the east and 6 to the north. For the driver, 6 ahead and a bit to the left. Both are right, and neither of them has moved the cone. They only measure from another place.
                </p>
            </Prose>
            <Figure n={6} hint="Turn the car, and change who measures" caption="The orange arrow is the first number, and the blue one is the second. They always end at the cone.">
                <SpacesFigure />
            </Figure>
            <Prose>
                <p>
                    Each way of measuring is a <Term>space</Term>, with its own origin and its own axes. The vertices of a model are in <Term>object space</Term>, or local space: the front left wheel is always at the same coordinates, however far the car has gone. The matrix of the car takes them to <Term>world space</Term>, which is shared by everything in the scene. It is called the <Term>model matrix</Term>, or world matrix.
                </p>
                <p>
                    The inverse goes the other way, and answers the question of the driver: where is that, as seen from me? You need it to know if something is in front of a character, or if a click has hit a box that is turned. It undoes the steps in the opposite order, as you take off your shoes before your socks:
                </p>
                <Formula n={3}>{'(T\\,R\\,S)^{-1} = S^{-1}\\,R^{-1}\\,T^{-1}'}</Formula>
                <p>
                    Many bugs in shaders come from mixing two spaces: a normal in one, and a light in the other. The numbers look perfectly fine, and the picture does not. It is a good habit to write the space in the name of the variable, as in <Code>normalWS</Code> or <Code>positionOS</Code>.
                </p>
            </Prose>
            <KeyIdea>
                <p>Coordinates mean nothing until you know who measures. A matrix takes them from one space to another, and its inverse brings them back.</p>
            </KeyIdea>
        </>
    );
}

function Hierarchy() {
    return (
        <>
            <Prose>
                <p>
                    Lift your arm. Your hand has gone up too, and you did not tell it anything. It only knows how it is attached to your forearm, the forearm to the arm, and the arm to you.
                </p>
            </Prose>
            <Figure n={7} hint="Turn the arm, and then break the hierarchy" caption="A robot that paints cars. Each of its three angles is measured from the part that holds it. Turn only the first one, and the other two come along without changing theirs.">
                <ArmFigure />
            </Figure>
            <Prose>
                <p>
                    That is a <Term>hierarchy</Term>, and it is the tree of objects that you see at the side of every engine. Each object is the <Term>parent</Term> of the ones that hang from it, and its children are placed in its space. To know where the hand is in the world, multiply all the matrices from the root:
                </p>
                <Formula n={4}>{'M_{\\text{hand}} = M_{\\text{arm}}\\;M_{\\text{forearm}}\\;M_{\\text{in the forearm}}'}</Formula>
                <p>
                    The skeleton of a character is the same thing with many more bones. An animation is only a list of angles for each one, and the matrices do the rest.
                </p>
            </Prose>
            <KeyIdea>
                <p>In a hierarchy, each object is placed from its parent. Its place in the world is the product of all the matrices above it.</p>
            </KeyIdea>
        </>
    );
}

function Angles() {
    return (
        <>
            <Prose>
                <p>
                    On a plane there is only one way to turn. In space there are three, and pilots gave them names: <Term>yaw</Term> is to look left and right, <Term>pitch</Term> is to raise the nose, and <Term>roll</Term> is to tilt to one side. Three angles, one after another, can reach any position. They are called <Term>Euler angles</Term>.
                </p>
            </Prose>
            <Figure n={8} hint="Press “Nose straight up”, and then move the yaw and the roll" caption="The green axis holds the blue one, and the blue one holds the red one. When the car looks up, the red one ends on top of the green one.">
                <AnglesFigure />
            </Figure>
            <Prose>
                <p>
                    With the nose up, the yaw and the roll do the same. You still have three sliders, but there are only two different movements left. It is a <Term>gimbal lock</Term>, and it does not mean that the car is stuck. It means that some small turns, which look easy, would need two of the angles to jump at once. In an animation you see it as a strange swing half way.
                </p>
                <p>
                    That is why engines show you three angles, which people understand, but store something else inside: a <Term>quaternion</Term>. It is four numbers that describe a single turn around a single axis, whichever it is. It has no special positions, and going smoothly from one to another is easy. You do not have to understand its algebra to use it. Think of it as a rotation in a box: you can join two of them, undo one, and find the half way between two.
                </p>
            </Prose>
            <KeyIdea>
                <p>Three angles can describe any turn, but they depend on their order and sometimes two of them become the same. Quaternions do not have that problem.</p>
            </KeyIdea>
        </>
    );
}

function Axes() {
    return (
        <>
            <Prose>
                <p>
                    You export a car from one program, open it in another, and it is lying on its back, a hundred times bigger. Nobody has made a mistake. They only disagree on what the letters mean.
                </p>
            </Prose>
            <Figure n={9} hint="Change the program, and look at the arrows" caption="The car is always the same. In red, green and blue, what each program calls x, y and z.">
                <AxesFigure />
            </Figure>
            <Prose>
                <p>
                    Some say that <M>y</M> is up, as on a sheet of paper on the wall. Others say that it is <M>z</M>, because they started with the map of the floor and added the height later. There is also the <Term>handedness</Term>. Point your thumb along <M>x</M>, your index finger along <M>y</M> and your middle finger along <M>z</M>. Only one of your hands can do it, and that is the hand of the program.
                </p>
                <p>
                    Going from one to another is one more matrix. Exporters usually add it for you, and that is the mysterious <M>-90</M> degrees that some objects have in their rotation when they arrive. ShaderHub follows glTF, with <M>y</M> up and the right hand.
                </p>
            </Prose>
        </>
    );
}

function Takeaway() {
    return (
        <>
            <Prose>
                <H3>How to read a matrix</H3>
                <p>The next time that you see sixteen numbers in a debugger, look at them by columns.</p>
            </Prose>
            <Table
                head={['Where', 'What it says']}
                rows={[
                    ['The first column', 'Where x goes. Its length is the scale in x'],
                    ['The second and the third', 'The same, for y and z'],
                    ['The last column', 'Where the origin goes, which is the position of the object'],
                    ['The last row', 'It is 0, 0, 0, 1, unless there is a perspective in it']
                ]}
            />
            <Prose>
                <p>
                    If you find the position in the last row, the matrix is not wrong. It has been written for points that go on the left, as DirectX traditionally does, and then everything is read from left to right.
                </p>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['It turns around a far point', 'It has moved before turning, or its pivot is somewhere else'],
                    ['It is lying on its back', 'Another program, with another axis for up'],
                    ['It is a hundred times bigger or smaller', 'Meters on one side, and centimeters on the other'],
                    ['It is inside out, or like in a mirror', 'A negative scale, or the other hand'],
                    ['It gets slanted when it turns', 'Its parent is stretched more on one side'],
                    ['The light does not follow the object', 'The normals and the light are in different spaces']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">Move, turn, scale</strong>: adding, mixing and multiplying.
                    </li>
                    <li>
                        A <strong className="font-semibold">matrix</strong> says where the axes go, one in each column.
                    </li>
                    <li>
                        Read them <strong className="font-semibold">from right to left</strong>. First scale, then turn, then move.
                    </li>
                    <li>
                        The fourth number is <strong className="font-semibold">1 for points and 0 for directions</strong>.
                    </li>
                    <li>
                        Before you compare two things, put them in the <strong className="font-semibold">same space</strong>.
                    </li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    The car is in its place. There is one space left, the most important for the picture: the one of whoever is looking. The next lesson is{' '}
                    <Link to="/learn/3d-camera" className={LINK}>
                        The 3D camera
                    </Link>
                    .
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://www.3blue1brown.com/topics/linear-algebra" target="_blank" rel="noreferrer">
                            Essence of linear algebra
                        </a>
                        , by 3Blue1Brown: figure 3, in motion and taken much further.
                    </li>
                    <li>
                        <a className={LINK} href="https://learnopengl.com/Getting-started/Transformations" target="_blank" rel="noreferrer">
                            Transformations
                        </a>
                        , from Learn OpenGL: the same tables, with the code that fills them.
                    </li>
                    <li>
                        <em>Real-Time Rendering</em>, chapter 4, “Transforms”.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    three: { Body: Three },
    matrix: { Body: MatrixPart },
    order: { Body: Order },
    fourth: { Body: Fourth },
    spaces: { Body: Spaces },
    hierarchy: { Body: Hierarchy },
    angles: { Body: Angles },
    axes: { Body: Axes },
    takeaway: { Body: Takeaway }
} as const;

export default function Transformations({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        Moving a car, opening a door, waving a hand: in 3D all of them are the same operation, a multiplication by a small table of numbers. This lesson is about how to read that table, so that it stops being a mystery.
                    </p>
                    <p className="mt-3 text-muted-foreground">
                        It helps to know what a vector is, and what a sine and a cosine do. If you need it, go through{' '}
                        <Link to="/learn/vectors" className={LINK}>
                            Vectors
                        </Link>{' '}
                        and{' '}
                        <Link to="/learn/angles-and-waves" className={LINK}>
                            Angles and waves
                        </Link>{' '}
                        first.
                    </p>
                </>
            }
        />
    );
}
