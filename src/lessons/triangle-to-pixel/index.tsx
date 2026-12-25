import { Link } from 'react-router';
import { BookLesson } from '../book/book-lesson';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import { DepthFigure } from './depth-figure';
import { MeshFigure } from './mesh-figure';
import { MixFigure } from './mix-figure';
import { PipelineFigure } from './pipeline-figure';
import { PixelFigure } from './pixel-figure';
import { ProjectionFigure } from './projection-figure';
import { RasterFigure } from './raster-figure';
import { ShadeFigure } from './shade-figure';
import { TripFigure } from './trip-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    A 3D model is a list of numbers. A screen is a grid of tiny lights. Between one and the other there is a trip with a few stops, and it is the same one in every game, car configurator and film preview that runs in real time. It is called the <Term>graphics pipeline</Term>.
                </p>
                <p>
                    Think of the assembly line of a car factory. Each station does one job, always the same one, and hands the result to the next. No station knows how to build a whole car. And nobody waits for the first car to be finished to start the second one, which is why so many come out.
                </p>
            </Prose>
            <Figure n={1} hint="Go through each stage, and turn the car by dragging it" caption="The whole trip of one car. Every picture is calculated while you move it, by a small version of what a graphics card does.">
                <TripFigure />
            </Figure>
            <Prose>
                <p>
                    The machine that does it is the <Term>GPU</Term>, the graphics processor. Doing this trip again for every picture is called <Term>rendering</Term>, and each finished picture is a <Term>frame</Term>. To look smooth you need about 60 frames per second, so the whole trip has to fit in 16 milliseconds.
                </p>
                <p>This lesson stops once at each station. There is no code in it. At the end you will know what each part does, and what it is called when you hear about it at work.</p>
            </Prose>
        </>
    );
}

function Pixels() {
    return (
        <>
            <Prose>
                <p>
                    Let’s start from the end, with what has to come out. A picture is a grid, and each square of it is a <Term>pixel</Term>, short for picture element. Seen from far away it is a car. From up close it is a mosaic: tiles of one flat color, and none of them knows that it is part of a car.
                </p>
                <p>
                    Each pixel is only three numbers: how much red, green and blue light it gives. That is <Term>RGB</Term>. With those three your eye can be convinced of nearly any color, because it has three kinds of cells to see color, and each of them answers mostly to one of these lights.
                </p>
            </Prose>
            <Figure n={2} hint="Drag the magnifier, and change the color of the pixel" caption="A picture of 96 by 60 pixels, and a magnifier that shows 35 of them. Turn on its three lights to see what a real screen does: there is no yellow or white in it, only red, green and blue very close together.">
                <PixelFigure />
            </Figure>
            <Prose>
                <p>
                    Move the three sliders to the top and you get white. All at zero is black. Red and green together make yellow, which feels wrong if you learned to mix colors with paint. Paint takes light away, and a screen adds it, so this is called <Term>additive color</Term>.
                </p>
                <p>
                    The number of pixels is the <Term>resolution</Term>. A Full HD screen has <M>{'1920 \\times 1080'}</M>, a bit more than 2 million. The memory where the GPU writes them is the <Term>framebuffer</Term>.
                </p>
                <H3>From 0 to 255, or from 0 to 1?</H3>
                <p>
                    Files and screens usually keep each number in one byte, which goes from 0 to 255. Shaders use 0 to 1 instead, because it is easier to calculate with: half of the light is 0.5, and multiplying two colors never goes over the top. It is the same color in another unit, like centimeters and inches.
                </p>
            </Prose>
            <KeyIdea>
                <p>A picture is a grid of numbers, three for each pixel. All the rest of the trip is about finding out which numbers go there.</p>
            </KeyIdea>
        </>
    );
}

function Triangles() {
    return (
        <>
            <Prose>
                <p>
                    Now the other end: what goes in. A model is a <Term>mesh</Term>, a surface made of triangles. Each corner is a <Term>vertex</Term> (two of them are <em>vertices</em>), which is a position with three numbers: how far to go along <M>x</M>, <M>y</M> and <M>z</M>.
                </p>
                <p>
                    Why triangles, and not squares? A stool with three legs never wobbles, on any floor. One with four can. In the same way, three points always lie on one flat plane, and four may not. A triangle can never be bent or ambiguous, so the hardware only has to know how to do one thing, and does it extremely fast.
                </p>
            </Prose>
            <Figure n={3} hint="Turn the car, and click any triangle" caption="Each triangle is a list of three vertices, and each vertex is three numbers. With more sides the wheels look rounder, but they are still made of flat pieces.">
                <MeshFigure />
            </Figure>
            <Prose>
                <p>Three things to notice here:</p>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">Vertices are shared.</strong> Neighbor triangles use the same ones, so the mesh has two lists: one with the vertices, and one that says which three make each triangle. They are the <Term>vertex buffer</Term> and the <Term>index buffer</Term>. A buffer is just a piece of memory with a list in it.
                    </li>
                    <li>
                        <strong className="font-semibold">There are no curves.</strong> A wheel with 3 sides is a triangle, and with 40 your eye gives up looking for the corners. More triangles look better and cost more, so far away objects use simpler versions of the same model. Those are its <Term>levels of detail</Term>, or LOD.
                    </li>
                    <li>
                        <strong className="font-semibold">It is hollow.</strong> A mesh is only the skin. There is no engine under the hood unless someone modeled it.
                    </li>
                </ul>
                <p>
                    A vertex usually carries more than its position: a <Term>normal</Term>, which says which way the surface faces, and <Term>UV</Term> coordinates, which say what part of an image goes there. They are its <Term>attributes</Term>, and each of them has its own lesson.
                </p>
            </Prose>
            <KeyIdea>
                <p>A model is a list of vertices, and a list of which ones make each triangle. Anything you see in real time, from a face to a car, has been turned into that.</p>
            </KeyIdea>
            <Deeper title="Triangles have a front and a back">
                <p>
                    The order of the three vertices is not random. Seen from outside, they go around in the same direction in every triangle, usually counterclockwise. That is the <Term>winding order</Term>. From behind, the same three go around the other way, and that is how the GPU knows that you are looking at the back of it.
                </p>
                <p>
                    In a closed object you never see the backs, so most engines skip them. This is <Term>backface culling</Term>, and it saves about half of the work. It is also why a wall can disappear when you look at it from the other side, and why a model that was exported with its winding inverted looks inside out.
                </p>
            </Deeper>
        </>
    );
}

function Projection() {
    return (
        <>
            <Prose>
                <p>
                    The vertices are in space, in meters, and the screen is flat. We need the place of each one on the screen. This step is the <Term>projection</Term>.
                </p>
                <p>
                    Stand in front of a window, close one eye, and trace on the glass what you see outside with a marker. Painters did this 500 years ago to learn perspective. Each point of the street goes in a straight line to your eye, and you draw it where that line crosses the glass. The glass is the screen, and your eye is the <Term>camera</Term>.
                </p>
            </Prose>
            <Figure
                n={4}
                hint="Drag the car closer or farther"
                caption={
                    <>
                        First, the scene from the side: the camera, the glass at 1 meter from it, and a car that is seen from its front. The line goes from the point <M>P</M> of its roof to the eye. Below, what the camera sees.
                    </>
                }
            >
                <ProjectionFigure />
            </Figure>
            <Prose>
                <p>
                    There are two triangles with the same shape in that drawing: a small one from the eye to the glass, and a big one from the eye to <M>P</M>. The same shape means the same proportions, so with the glass at distance 1, the height on it is the real height divided by the distance:
                </p>
                <Formula n={1}>{"x' = \\frac{x}{z} \\qquad y' = \\frac{y}{z}"}</Formula>
                <p>
                    That is all perspective is: <strong className="font-semibold">dividing by the distance</strong>. Try 2, 4 and 8 meters. At twice the distance, half the size. Railway tracks seem to meet at the horizon for the same reason: the space between them stays the same, and the distance that divides it keeps growing.
                </p>
                <H3>The vertex shader</H3>
                <p>
                    On a GPU, a small program does this for every vertex. A program that runs on the GPU is called a <Term>shader</Term>, and this one is the <Term>vertex shader</Term>. It gets one vertex, and returns where it goes. It knows nothing about the others.
                </p>
                <p>
                    Before projecting, it has to place the car in the world, and then see that world from the camera. All of this is done with <Term>matrices</Term>, which are tables of numbers that move, turn and scale points. For now, it is enough to know what they are for.
                </p>
            </Prose>
            <KeyIdea>
                <p>The vertex shader runs once for each vertex, and says where it goes on the screen. Things look smaller far away because their position is divided by the distance.</p>
            </KeyIdea>
            <Deeper title="Who does the division, and what is out of the picture">
                <p>
                    The vertex shader does not divide by itself. It returns four numbers, <M>{'(x, y, z, w)'}</M>, in what is called <Term>clip space</Term>, with the distance in <M>w</M>. The hardware first cuts off what is outside of the view, and then divides by <M>w</M>. Doing it in that order avoids dividing by zero for things that are exactly at the camera.
                </p>
                <p>
                    What the camera can see is a pyramid with its tip cut off, the <Term>frustum</Term>. It ends at two planes, <em>near</em> and <em>far</em>, which you will find in the settings of the camera of any engine. If objects disappear when you get too close, they have crossed the near plane.
                </p>
                <p>
                    Moving the glass closer to the eye makes the camera see more, like a wide-angle lens. That is the <Term>field of view</Term>. Without any division you get an <Term>orthographic</Term> camera, where nothing gets smaller, as in technical drawings.
                </p>
            </Deeper>
        </>
    );
}

function Raster() {
    return (
        <>
            <Prose>
                <p>
                    Now we have flat triangles on the screen, but they are still three points each. Which pixels do they fill? Finding out is <Term>rasterization</Term>, and the part of the GPU that does it is the <Term>rasterizer</Term>.
                </p>
                <p>
                    Imagine a paper stencil with a triangle cut out of it, over a sheet of graph paper. For each square you ask one question: is its center inside of the hole? If it is, you paint the whole square. If not, you leave it, even if a bit of it can be seen.
                </p>
            </Prose>
            <Figure n={5} hint="Drag the three vertices" caption="Each dot is where a pixel checks if it is inside. The blue pixels are the ones that the triangle gets. Make the triangle very thin, and see what is left of it.">
                <RasterFigure />
            </Figure>
            <Prose>
                <p>
                    Each blue square is a <Term>fragment</Term>: a piece of one triangle that wants to become a pixel. It is not a pixel yet, because another triangle may want the same place. We will get to that.
                </p>
                <p>
                    The edge looks like a staircase, because each pixel is all or nothing. That defect is <Term>aliasing</Term>, the “jaggies”. It appears whenever you describe something continuous with a few samples. More resolution makes the steps smaller, but never takes them away. And with a very thin triangle, some centers fall outside and it breaks into pieces: this is why distant wires and fences flicker.
                </p>
                <p>
                    Turn on the 4 samples. Now each pixel asks four times, in four different places, and the ones on the edge get a color in between. That is <Term>antialiasing</Term>, in the version called <Term>MSAA</Term>, multisample antialiasing. It is what the “4x” in the settings of a game means.
                </p>
            </Prose>
            <KeyIdea>
                <p>The rasterizer turns each triangle into fragments, one for each pixel whose center is inside. You do not program it: it is built into the hardware.</p>
            </KeyIdea>
            <Deeper title="How it knows if a point is inside">
                <p>
                    With one short formula for each side. For a side that goes from <M>A</M> to <M>B</M>, and a point <M>P</M>:
                </p>
                <Formula n={2}>{'E_{AB}(P) = (B_x - A_x)(P_y - A_y) - (B_y - A_y)(P_x - A_x)'}</Formula>
                <p>
                    It is positive on one side of the line and negative on the other. This is the <Term>edge function</Term>. If the three sides give the same sign, the point is inside. It is only a few products and subtractions, and each pixel can be checked without waiting for the others, so a GPU checks many at the same time.
                </p>
                <p>
                    When a center falls exactly on a side that two triangles share, a rule decides which one gets it. Otherwise it would be painted twice, or never.
                </p>
            </Deeper>
        </>
    );
}

function Interpolation() {
    return (
        <>
            <Prose>
                <p>
                    Only the vertices have data: a color, a normal, a UV. But nearly every fragment is somewhere in the middle of its triangle, where nobody wrote anything. What does it get?
                </p>
                <p>
                    Think of a room with a heater in each of its three corners, each one at a different temperature. Next to one of them you feel almost only that one. In the middle, a bit of all three. A fragment gets its data in the same way: a mix of the three vertices, with more of the closest ones. That is <Term>interpolation</Term>.
                </p>
            </Prose>
            <Figure n={6} hint="Drag the point around the triangle" caption="Each vertex has only one color. All the others come from mixing them. The thickness of each line is the weight of that vertex.">
                <MixFigure />
            </Figure>
            <Prose>
                <p>How much each vertex counts is its weight. The three of them always add up to 1, and the result is:</p>
                <Formula n={3}>{'\\text{value} = w_A \\, A + w_B \\, B + w_C \\, C \\qquad w_A + w_B + w_C = 1'}</Formula>
                <p>
                    These weights are the <Term>barycentric coordinates</Term> of the point. The name comes from the Greek for “weight”: if you hang those weights from the corners of a triangle, that point is where it balances on a finger.
                </p>
                <p>
                    Here it mixes colors, because they are easy to see, but it works with any number. With the normals, a car made of flat pieces gets smooth reflections. With the UVs, an image is stretched over the whole surface. You write a value in three places, and the hardware fills in the thousands between them.
                </p>
            </Prose>
            <KeyIdea>
                <p>What you store in the vertices reaches each fragment already mixed, according to how close it is to each one.</p>
            </KeyIdea>
            <Deeper title="Where the weights come from">
                <p>
                    The point splits the triangle into three smaller ones. The weight of <M>A</M> is the area of the one in front of it, <M>PBC</M>, divided by the whole area:
                </p>
                <Formula>{'w_A = \\frac{\\text{area}(PBC)}{\\text{area}(ABC)}'}</Formula>
                <p>
                    The edge function of formula 2 is exactly twice that area. So the calculation that tells if a pixel is inside gives its weights almost for free.
                </p>
                <p>
                    There is one more detail. The middle of a triangle on the screen is not its middle in space if one side is farther away. The GPU corrects the weights with the distance of each vertex. The first PlayStation did not, and that is why the drawings on its floors seemed to bend when you walked. This is <Term>perspective-correct interpolation</Term>.
                </p>
            </Deeper>
        </>
    );
}

function Depth() {
    return (
        <>
            <Prose>
                <p>
                    Two cars, one behind the other. Some pixels get fragments from both. Only one can be seen, and it should be the closest one. But the triangles arrive in any order, and nobody sorts them.
                </p>
                <p>
                    The solution is a second grid, as big as the picture, which keeps a distance for each pixel instead of a color. It works like the record of a competition. It starts at infinity. When a fragment arrives, it compares its distance with the record. If it is closer, it takes the pixel and sets the new record. If not, it is thrown away. That grid is the <Term>depth buffer</Term>, or z-buffer, and the comparison is the <Term>depth test</Term>.
                </p>
            </Prose>
            <Figure n={7} hint="Drag the point to follow one pixel, and move the blue car" caption="The picture and its depth buffer. The list says what happened in the pixel that you follow, in the order in which the cars were drawn. Take the blue car through the orange one: each pixel solves it on its own.">
                <DepthFigure />
            </Figure>
            <Prose>
                <p>Try two things:</p>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">Change which car is drawn last.</strong> With the depth test on, the picture does not change at all.
                    </li>
                    <li>
                        <strong className="font-semibold">Turn off the depth test.</strong> Now the last one always wins. The far car covers the close one, and even the wheels from the other side show through the doors, because they were drawn later.
                    </li>
                </ul>
                <p>
                    It uses a lot of memory for something that you never see, and it was considered wasteful when Edwin Catmull and Wolfgang Straßer described it, separately, in 1974. Today every GPU has it built in.
                </p>
            </Prose>
            <KeyIdea>
                <p>For each pixel, the depth buffer remembers how far the closest fragment was so far. Whatever comes after and is farther away is thrown away.</p>
            </KeyIdea>
            <Deeper title="When it goes wrong: z-fighting and glass">
                <p>
                    If two surfaces are at almost the same distance, such as a sticker on a door, the rounding of the numbers decides who wins, and it changes from one pixel to the next. You see them flicker and mix in stripes. That is <Term>z-fighting</Term>. It is fixed by separating them a little, or by using a near plane that is not so close, because that is where most of the precision of the buffer goes.
                </p>
                <p>
                    Transparent things are the other problem. Through a windshield you should see both the glass and the seat, but there is only room for one distance. So engines draw first everything that is opaque, and then what is transparent, sorted from far to near. When a transparent object suddenly jumps in front of another one, that order has just changed.
                </p>
            </Deeper>
        </>
    );
}

function Shading() {
    return (
        <>
            <Prose>
                <p>
                    There is only one thing left: which color each fragment gets. That is the job of the <Term>fragment shader</Term>, the other program that you write. Unreal Engine and Direct3D call it the pixel shader. It gets one fragment, with its interpolated data, and returns a color.
                </p>
                <p>
                    Have you seen those huge pictures that a crowd makes in a stadium, where each person holds up a card? Everyone got the same instructions: “look at your seat number, and hold up the color that belongs to it”. Nobody sees the whole picture, and nobody asks the person next to them. That is exactly how a fragment shader works. The same program for all, with different data for each one.
                </p>
            </Prose>
            <Figure n={8} hint="Drag the point to another fragment, and draw it with more workers" caption="The program here is one multiplication: the color of the paint by the light that this point gets. The gray fragments are still waiting. The time of each step is made much longer, so you can see it.">
                <ShadeFigure />
            </Figure>
            <Prose>
                <p>
                    Since no fragment depends on another, it does not matter how many are done at the same time. One worker needs hundreds of steps for this little car. With one for each fragment, a single step is enough. This is <Term>parallelism</Term>, and it is the reason why GPUs exist.
                </p>
                <p>
                    A <Term>CPU</Term>, the main processor of a computer, is like a few brilliant engineers who can solve anything, one thing after another. A GPU is a stadium full of people who can only do simple sums, but all at once. Look at the size of the job, with only one fragment for each pixel:
                </p>
                <Formula n={4}>{'1920 \\times 1080 \\times 60 \\approx 124 \\text{ million times per second}'}</Formula>
                <p>
                    If each one took a millionth of a second, one worker alone would need two minutes for each second of a game. Thousands of them working together have time to spare.
                </p>
                <H3>What fits in that program</H3>
                <p>
                    Here it is a multiplication. In a real project it reads textures, adds up lights, reflects the surroundings, or invents a pattern out of nothing. A <Term>material</Term> in an engine is a shader with its settings: the paint of a car and its tires are the same kind of triangles, with a different program or different numbers. Everything else on this site is about what to write there.
                </p>
            </Prose>
            <KeyIdea>
                <p>The fragment shader runs once for each fragment, all of them in parallel and without seeing each other. It gets data from its place, and returns a color.</p>
            </KeyIdea>
        </>
    );
}

function Takeaway() {
    return (
        <>
            <Prose>
                <p>This is the complete pipeline, with the names that you will find in any engine, book or conversation. The two stages that you write are the vertex shader and the fragment shader. The rest is done by the hardware, and you only choose its settings.</p>
            </Prose>
            <Figure n={9} hint="Go through the six stages" caption="The trip of figure 1 again, with its real names. The numbers are the ones of this car, in a picture of 800 by 500 pixels.">
                <PipelineFigure />
            </Figure>
            <Deeper title="Two details about the order">
                <p>
                    You may have noticed that the lesson talked about depth before color, and here it comes after. Officially, the depth test goes after the fragment shader. But calculating a color to throw it away is a waste, so whenever it is safe the GPU does the test before. That is <Term>early-z</Term>. It is also why engines like to draw what is close first.
                </p>
                <p>
                    Not everything goes through here. There are also <Term>compute shaders</Term>, which use the GPU for any calculation, without triangles or pixels, and <Term>ray tracing</Term>, which starts from the other end: it follows a line from each pixel until it finds a triangle.
                </p>
            </Deeper>
            <Prose>
                <H3>What you will hear at work</H3>
            </Prose>
            <Table
                head={['They say', 'They mean']}
                rows={[
                    ['“We have too many draw calls”', 'The CPU gives too many separate orders. Join meshes or share materials, so there are fewer of them'],
                    ['“It is vertex bound”', 'There are too many vertices. Simpler models or levels of detail help, and a lower resolution does not'],
                    ['“It is fill rate” or “fragment bound”', 'There are too many fragments, or each one is too expensive. Try a lower resolution: if it gets faster, it was this'],
                    ['“There is a lot of overdraw”', 'The same pixels are painted many times, often by smoke, glass or leaves']
                ]}
            />
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['Edges like a staircase', 'Aliasing. Turn on some antialiasing'],
                    ['Two surfaces flicker and mix in stripes', 'Z-fighting. They are at the same distance'],
                    ['A wall that is only there from one side', 'Backface culling. You are looking at the back of its triangles'],
                    ['An object is cut when you get close', 'It crossed the near plane of the camera'],
                    ['A round thing has corners', 'It needs more triangles. Smooth normals hide them inside, but not at the outline']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        A model is <strong className="font-semibold">vertices and triangles</strong>. A picture is <strong className="font-semibold">pixels</strong>, with three numbers each.
                    </li>
                    <li>
                        The <strong className="font-semibold">vertex shader</strong> says where, and the <strong className="font-semibold">fragment shader</strong> says what color.
                    </li>
                    <li>
                        In between, the <strong className="font-semibold">rasterizer</strong> finds the pixels, and mixes the data of the vertices for each of them.
                    </li>
                    <li>
                        The <strong className="font-semibold">depth buffer</strong> keeps the closest one.
                    </li>
                    <li>It is fast because every vertex and every fragment can be calculated without the others.</li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    Positions, directions and which way a surface faces: most of what goes through this trip are arrows with numbers. The next lesson,{' '}
                    <Link to="/learn/vectors" className={LINK}>
                        Vectors
                    </Link>
                    , is about them. If you are curious about where that number for the light came from, it is in{' '}
                    <Link to="/learn/normals-to-light" className={LINK}>
                        From normals to light
                    </Link>
                    . If you would rather write something right away, start with{' '}
                    <Link to="/docs#first-shader" className={LINK}>
                        Your first shader
                    </Link>
                    .
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://learnopengl.com/Getting-started/Hello-Triangle" target="_blank" rel="noreferrer">
                            Hello Triangle
                        </a>
                        , from Learn OpenGL: the same pipeline, with the code to draw your first triangle.
                    </li>
                    <li>
                        <a className={LINK} href="https://webgpufundamentals.org/webgpu/lessons/webgpu-fundamentals.html" target="_blank" rel="noreferrer">
                            WebGPU Fundamentals
                        </a>
                        : how to do it in a browser, step by step.
                    </li>
                    <li>
                        <a className={LINK} href="https://fgiesen.wordpress.com/2011/07/09/a-trip-through-the-graphics-pipeline-2011-index/" target="_blank" rel="noreferrer">
                            A trip through the graphics pipeline
                        </a>
                        , by Fabian Giesen: what really happens inside of the hardware. For later, when all of this feels easy.
                    </li>
                    <li>
                        <em>Real-Time Rendering</em>, chapter 2, “The Graphics Rendering Pipeline”.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    pixels: { Body: Pixels },
    triangles: { Body: Triangles },
    projection: { Body: Projection },
    raster: { Body: Raster },
    interpolation: { Body: Interpolation },
    depth: { Body: Depth },
    shading: { Body: Shading },
    takeaway: { Body: Takeaway }
} as const;

export default function TriangleToPixel({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        How does a 3D car end up as light on a screen? This is the first lesson, and the map for all the others: what happens from the model to the pixel, who does each part, and what each thing is called.
                    </p>
                    <p className="mt-3 text-muted-foreground">You do not need to know anything before starting. There is no code here, only figures to play with.</p>
                </>
            }
        />
    );
}
