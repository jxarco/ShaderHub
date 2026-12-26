import { Link } from 'react-router';
import { BookLesson } from '../book/book-lesson';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import { Code } from '../look';
import { DepthFigure } from './depth-figure';
import { FlatFigure } from './flat-figure';
import { LensFigure } from './lens-figure';
import { PlanesFigure } from './planes-figure';
import { SetFigure } from './set-figure';
import { TripFigure } from './trip-figure';
import { ViewFigure } from './view-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    A film set has actors, props and lights, but the audience never sees the set. They see what the camera sees. In 3D it is the same, and with less work: a camera weighs nothing, it can go through walls, and it costs six numbers to put it anywhere.
                </p>
            </Prose>
            <Figure n={1} hint="Drag the camera and what it looks at" caption="On the left, the set from above, with what the camera can see in purple. On the right, the film.">
                <SetFigure />
            </Figure>
            <Prose>
                <p>
                    A virtual <Term>camera</Term> needs to know two things. One is <strong className="font-semibold">where it is and which way it looks</strong>, as with any other object. The other is <strong className="font-semibold">what its lens is like</strong>: how much it takes in, and from which distance to which. Each one becomes a matrix, and this lesson is about those two.
                </p>
            </Prose>
        </>
    );
}

function View() {
    return (
        <>
            <Prose>
                <p>
                    You are in a train, and the one next to yours starts to move. For a second you cannot tell which of the two is leaving. From the window, both things look exactly the same.
                </p>
                <p>
                    A GPU uses that doubt. It has no cameras: it always draws from the origin, looking straight ahead. So instead of taking the camera to a place, <strong className="font-semibold">we move the whole world in the opposite direction</strong>. If the camera goes to the right, everything else goes to the left.
                </p>
            </Prose>
            <Figure n={2} hint="Move the camera, and look at the other drawing" caption="The same instant, measured from two places. On the right, the camera never moves. Follow the cone with the ring.">
                <ViewFigure />
            </Figure>
            <Prose>
                <p>
                    You know this from{' '}
                    <Link to="/learn/transformations#spaces" className={LINK}>
                        the last lesson
                    </Link>
                    : it is asking where things are <em>as seen from the camera</em>. If a matrix would place the camera in the world, its inverse does the job. That inverse is the <Term>view matrix</Term>, and where it takes you is <Term>view space</Term>, or camera space:
                </p>
                <Formula n={1}>{'V = (\\text{matrix of the camera})^{-1}'}</Formula>
                <p>
                    One detail that confuses everybody once. In OpenGL, and also in ShaderHub, the camera looks towards <M>-z</M>. What is in front of you has a negative <M>z</M>, as you can see in the numbers of the cone. In others, such as DirectX or Unreal, it is the opposite.
                </p>
            </Prose>
            <KeyIdea>
                <p>The camera never moves. The view matrix moves the world, so that the camera is at the origin and looks straight ahead.</p>
            </KeyIdea>
            <Deeper title="How to look at something">
                <p>
                    Usually you do not have angles. You have a place for the camera and something to look at, as in figure 1. A function called <Term>look-at</Term> makes the matrix, with two operations that you met in{' '}
                    <Link to="/learn/vectors" className={LINK}>
                        Vectors
                    </Link>
                    . First, the arrow from the camera to its target, with length 1:
                </p>
                <Formula>{'\\text{forward} = \\operatorname{normalize}(\\text{target} - \\text{camera})'}</Formula>
                <p>Then two cross products, each one perpendicular to what there was:</p>
                <Formula>{'\\begin{aligned} \\text{right} &= \\operatorname{normalize}(\\text{forward} \\times (0, 1, 0)) \\\\ \\text{up} &= \\text{right} \\times \\text{forward} \\end{aligned}'}</Formula>
                <p>
                    The <M>(0, 1, 0)</M> only says which way the sky is, so that the picture is not tilted. If you look exactly up or down, both arrows are on the same line, there is no perpendicular, and the camera breaks. That is why in most games you cannot look at 90 degrees, but at 89.
                </p>
            </Deeper>
        </>
    );
}

function Lens() {
    return (
        <>
            <Prose>
                <p>
                    Hold your hand like a frame in front of your eye. Closer to the eye it shows half of the room, and with your arm stretched, only a lamp. The angle that fits in the frame is the <Term>field of view</Term>, or FOV.
                </p>
            </Prose>
            <Figure n={3} hint="Move the field of view, and then keep the car the same size" caption="In the second case, the camera goes away as the lens gets longer. The car does not change, and what is behind it does.">
                <LensFigure />
            </Figure>
            <Prose>
                <p>
                    With a wide angle, things that are close look huge and the background runs away. With a narrow one, as in a telephoto lens, everything seems to be pressed together. People say that a lens “flattens” a face, but the figure shows who does it. <strong className="font-semibold">Perspective depends only on the distance</strong>. The lens just decides how much of the picture you keep.
                </p>
                <p>
                    Move both at once and you have one of the most famous effects in cinema, the <Term>dolly zoom</Term>. Hitchcock used it in <em>Vertigo</em>, and Spielberg on the beach of <em>Jaws</em>.
                </p>
                <p>In the matrix, all of this is one number, the scale of the picture. It is larger when the angle is smaller:</p>
                <Formula n={2}>{'f = \\frac{1}{\\tan(\\text{fov} / 2)}'}</Formula>
                <p>
                    Be careful when someone gives you an angle without saying of what. Unity measures the height of the picture, and Unreal its width. In a wide window, 60 degrees in height are more than 90 in width.
                </p>
            </Prose>
            <KeyIdea>
                <p>The field of view is how much fits in the picture. The perspective comes from the distance, and not from the lens.</p>
            </KeyIdea>
        </>
    );
}

function Flat() {
    return (
        <>
            <Prose>
                <p>
                    Follow the last figure to its end. A narrower and narrower lens, from further and further away. When the camera is ten times further than the size of the scene, the front and the back are almost at the same distance, and they are drawn almost at the same size. What if it is infinitely far?
                </p>
            </Prose>
            <Figure n={4} hint="Take the field of view down to zero, and drag to turn" caption="Three equal cars. The camera goes back as the angle closes, so the one in the middle always looks the same.">
                <FlatFigure />
            </Figure>
            <Prose>
                <p>
                    Perspective disappears. Parallel lines stay parallel, and a meter is as long here as there. This is an <Term>orthographic</Term> camera, and it has its own matrix, without any division by the distance.
                </p>
                <p>
                    It is the camera of plans and of technical drawings, because you can measure over them. It is also the one of many strategy games, where a house has to look the same wherever you build it. And the sun uses it: as it is so far away, its shadows are calculated by looking at the scene from it with an orthographic camera.
                </p>
            </Prose>
            <KeyIdea>
                <p>An orthographic camera does not make far things smaller. It is like a perspective one from infinitely far away.</p>
            </KeyIdea>
        </>
    );
}

function Planes() {
    return (
        <>
            <Prose>
                <p>
                    A camera does not see everything that is in front of it. It starts at some distance, the <Term>near plane</Term>, and stops at another one, the <Term>far plane</Term>. What is between them is a pyramid with its tip cut off, the <Term>frustum</Term>.
                </p>
            </Prose>
            <Figure n={5} hint="Take the near plane through the car, and the far one over the cones" caption="Nothing out of the purple area is drawn. A triangle that crosses a plane is cut in two.">
                <PlanesFigure />
            </Figure>
            <Prose>
                <p>
                    You have seen this in games. You stand against a wall, and suddenly you see through it: it has crossed the near plane. Or mountains pop up in the distance as you walk, which is the far one. That is what the fog is often there to hide.
                </p>
                <p>
                    Whole objects out of the frustum are not even sent to the GPU. The engine checks a simple box around each one before drawing it, which is called <Term>frustum culling</Term>. Most of the world of a game is behind you, and it costs almost nothing.
                </p>
            </Prose>
            <KeyIdea>
                <p>The camera only sees what is inside of its frustum, between the near plane and the far plane.</p>
            </KeyIdea>
        </>
    );
}

function Depth() {
    return (
        <>
            <Prose>
                <p>
                    So why not put the near plane at a millimeter and the far one at a thousand kilometers, and forget about them? Because of the depth buffer. It keeps how far each pixel is, to know who is in front, and it has a limited amount of different numbers to do it with.
                </p>
                <p>
                    And it does not share them fairly. Look at this road, which has its lines painted 2 centimeters over it.
                </p>
            </Prose>
            <Figure n={6} hint="Move the near plane slowly to the right" caption="The curve is the number that is saved for each distance, from 0 to 1, with a buffer of 16 bits. The orange point is where half of the numbers are already spent.">
                <DepthFigure />
            </Figure>
            <Prose>
                <p>
                    With the near plane at 1 centimeter, half of all the numbers are used in the first 2 centimeters. For the rest of the world there is hardly anything left, so the road and its lines get the same one. Then it is a matter of rounding who wins, and it changes at every step. That is <Term>z-fighting</Term>.
                </p>
                <p>
                    It happens because what is saved is not the distance, but something that depends on <M>1/z</M>. The division of the perspective does that to it. It is good to have more detail close to you, but not this much.
                </p>
                <Formula n={3}>{'\\text{depth} = \\frac{\\text{far}}{\\text{far} - \\text{near}} \\left(1 - \\frac{\\text{near}}{z}\\right)'}</Formula>
                <p>
                    The advice is simple: <strong className="font-semibold">take the near plane as far as you can</strong>. Going from 1 centimeter to 10 makes it ten times more precise everywhere. The far plane, on the other hand, hardly matters.
                </p>
            </Prose>
            <KeyIdea>
                <p>Depth has a limited number of steps, and most of them are spent very close to the near plane. If two surfaces flicker, move it away.</p>
            </KeyIdea>
            <Deeper title="The trick of turning it around">
                <p>
                    Modern engines save the depth backwards: 1 at the near plane, and 0 at the far one. It looks like a whim, but decimal numbers in a computer are much more precise around zero. So the lack of steps far away and the extra precision near zero cancel each other. It is called <Term>reversed Z</Term>, and with 32 bits you can forget about z-fighting in nearly any scene.
                </p>
                <p>
                    If you read the depth buffer in Unity or Unreal and it looks upside down, this is why.
                </p>
            </Deeper>
        </>
    );
}

function Trip() {
    return (
        <>
            <Prose>
                <p>
                    Now you have all the pieces. Let us follow one point, at the front of the roof of a car, from the file of the model to a pixel. In each step it is the same point. Only who measures it changes.
                </p>
            </Prose>
            <Figure n={7} hint="Go through the six steps, and drag to look around" caption="The white dot is the point. In the first five steps you are looking from outside, and in the last one, from the camera.">
                <TripFigure />
            </Figure>
            <Prose>
                <p>
                    The second matrix of the camera is the <Term>projection matrix</Term>. Its result is <Term>clip space</Term>, because it is where the hardware cuts what is out of the picture. A multiplication cannot divide, so the matrix does something clever. It copies the distance to the fourth number, that <M>w</M> that was always 1, and leaves the division for later.
                </p>
                <p>
                    The GPU does it on its own, for every vertex: <M>{'(x/w,\\ y/w,\\ z/w)'}</M>. It is the <Term>perspective divide</Term>, and it is the moment when far things become small. What remains are <Term>normalized device coordinates</Term>, or NDC: a box where <M>x</M> and <M>y</M> go from -1 to 1, whatever the screen is like. The last step only stretches it over the pixels.
                </p>
                <p>In a shader, the whole trip is one line. It is read from right to left, as always:</p>
                <Formula n={4}>{'\\text{clip} = P\\;V\\;M\\;p'}</Formula>
            </Prose>
            <Table
                head={['Matrix', 'From', 'To', 'In ShaderHub']}
                rows={[
                    ['Model', 'Object', 'World', <Code key="3">iScene.model</Code>],
                    ['View and projection', 'World', 'Clip', <Code key="3">iScene.viewProjection</Code>]
                ]}
            />
            <KeyIdea>
                <p>Object, world, view, clip, screen. The model matrix places things, the view matrix puts the camera in the center, and the projection matrix prepares the division that makes perspective.</p>
            </KeyIdea>
        </>
    );
}

function Takeaway() {
    return (
        <>
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['Nothing at all', 'The camera looks the other way, or it is inside of something'],
                    ['You see through things that are close', 'They have crossed the near plane'],
                    ['Things disappear in the distance', 'The far plane'],
                    ['Two surfaces flicker', 'They are too close together, or the near plane is too close to you'],
                    ['Everything is stretched to the sides', 'The width and the height of the window are not in the projection'],
                    ['It feels like looking through a tube, or a door hole', 'The field of view is too small, or too big'],
                    ['The camera goes crazy when you look up', 'It is parallel to the up of the look-at']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        The <strong className="font-semibold">view matrix</strong> moves the world, and not the camera.
                    </li>
                    <li>
                        <strong className="font-semibold">Perspective</strong> comes from the distance. The lens only chooses how much you see.
                    </li>
                    <li>
                        An <strong className="font-semibold">orthographic</strong> camera has no perspective, so you can measure in it.
                    </li>
                    <li>
                        Keep the <strong className="font-semibold">near plane</strong> as far as you can.
                    </li>
                    <li>
                        Far things are small because of a <strong className="font-semibold">division by w</strong>, which the GPU does by itself.
                    </li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    These were the basics. You know how a triangle becomes pixels, how to write what happens in each one, and how things and cameras are placed in space. The picture is still missing something, though. Everything has been lit by a sun that nobody has explained. That is where the next block, <em>Surfaces</em>, will start. It is being written.
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://learnopengl.com/Getting-started/Coordinate-Systems" target="_blank" rel="noreferrer">
                            Coordinate Systems
                        </a>
                        , from Learn OpenGL: figure 7, with its code.
                    </li>
                    <li>
                        <a className={LINK} href="https://developer.nvidia.com/content/depth-precision-visualized" target="_blank" rel="noreferrer">
                            Depth Precision Visualized
                        </a>
                        , by Nathan Reed: figure 6 in detail, and why turning it around works so well.
                    </li>
                    <li>
                        <em>Real-Time Rendering</em>, chapter 4, “Transforms”, in its part about projections.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    view: { Body: View },
    lens: { Body: Lens },
    orthographic: { Body: Flat },
    planes: { Body: Planes },
    depth: { Body: Depth },
    trip: { Body: Trip },
    takeaway: { Body: Takeaway }
} as const;

export default function Camera({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        Every 3D picture is taken from somewhere, with some lens. Choosing them well is a craft with more than a century of history, and what the GPU does with them fits in two matrices. Here you will see both sides.
                    </p>
                    <p className="mt-3 text-muted-foreground">
                        This lesson is the second half of{' '}
                        <Link to="/learn/transformations" className={LINK}>
                            Transformations
                        </Link>
                        , so it is better to read that one first.
                    </p>
                </>
            }
        />
    );
}
