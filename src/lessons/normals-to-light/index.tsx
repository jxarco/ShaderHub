import { useMemo } from 'react';
import { Link } from 'react-router';
import { Code as Sample } from '@/docs/blocks';
import { BookLesson } from '../book/book-lesson';
import { BuildSteps, type BuildStep } from '../book/build-steps';
import { useBook } from '../book/context';
import { Question } from '../book/question';
import { Scrub } from '../book/scrub';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import { WhenNear } from '../book/when-near';
import type { LessonInfo } from '../info';
import { lessonProject, type LessonChallenge as Challenge, type Scene } from '../lesson';
import { LessonChallenge } from '../lesson-challenge';
import { Code, Look } from '../look';
import { BeamFigure } from './beam-figure';
import { BROKEN, DIFFUSE, FIXED, GUESSES, LAMBERT, RIM_START, RIM_TARGET, SHOW_NORMAL, SNIPPET } from './code';
import { DotFigure } from './dot-figure';
import { PlanetFigure } from './planet-figure';
import { SunFigure } from './sun-figure';
import { SurfaceFigure } from './surface-figure';

const BALL: Scene = { slug: 'normals-to-light', title: 'From normals to light', model: 'sphere' };
const LINK = 'underline underline-offset-4 hover:no-underline';

function See() {
    return (
        <>
            <Prose>
                <p>
                    This planet is a sphere with a map painted on it. What turns it into something round, with a day, a night and an atmosphere, is a sum of three numbers for each pixel. They are called the <Term>ambient</Term>, <Term>diffuse</Term> and <Term>rim</Term> terms.
                    Turn them off, one at a time.
                </p>
            </Prose>
            <Figure n={1} caption="A planet made with the three terms of this lesson. The map and the clouds are noise, which has a lesson of its own.">
                <PlanetFigure />
            </Figure>
            <Prose>
                <p>
                    Leave only the ambient term, and the planet becomes a flat disc. The model is still a sphere, but every point gets the same amount of light. We see shapes because light <em>changes</em> across them. Painters call that shading, and it is where the word <Term>shader</Term> comes from.
                </p>
                <p>By the end you will have written those three terms yourself, and you will know where each one comes from: what is physics, what is an approximation, and what is only there because it looks good.</p>
            </Prose>
        </>
    );
}

function Guess() {
    const { language, progress } = useBook();
    const pictures = useMemo(() => {
        const project = (code: typeof GUESSES.soft) => lessonProject(BALL, language, code[language]);
        return { hard: project(GUESSES.hard), soft: project(GUESSES.soft), shiny: project(GUESSES.shiny) };
    }, [language]);
    return (
        <Question
            onAnswer={() => progress.complete('guess')}
            options={[
                { label: 'Half of it is lit', picture: pictures.hard, why: 'This is what you get if each point only asks whether it can see the light. But seeing it is not enough: how directly the light arrives matters too.' },
                { label: 'It fades little by little', picture: pictures.soft, right: true, why: 'The more a point turns away from the light, the less it gets. The next pages explain how much less, exactly.' },
                { label: 'There is a small bright spot', picture: pictures.shiny, why: 'That is how something polished looks, because it reflects the light towards one place. Chalk scatters it everywhere.' }
            ]}
        >
            <p>Imagine a ball of chalk in a dark room, with one lamp far away on the right. Before reading on: which of these is it?</p>
        </Question>
    );
}

function Surface() {
    return (
        <>
            <Prose>
                <p>
                    A GPU does not know what a sphere is. It draws <Term>triangles</Term>, thousands of them, and each corner is a <Term>vertex</Term>: a position, with some more data attached. To light a point we need to know where it is, but above all which way the surface faces there.
                </p>
                <p>
                    That direction is the <Term>normal</Term>, written <M>{'\\N'}</M>: a vector perpendicular to the surface that points outwards. A <Term>vector</Term> here is three numbers, how far to go along <M>x</M>, <M>y</M> and <M>z</M>. Only its direction matters, so we agree that its length is always 1. That is a{' '}
                    <Term>unit vector</Term>:
                </p>
                <Formula n={1}>{'\\lvert \\N \\rvert = \\sqrt{\\N_x^2 + \\N_y^2 + \\N_z^2} = 1'}</Formula>
                <H3>From vertices to pixels</H3>
                <p>
                    Normals are stored in the vertices, but most pixels fall somewhere in the middle of a triangle. The part of the GPU that finds those pixels, the <Term>rasterizer</Term>, also mixes the data of the three vertices, giving more weight to the closest one. This is <Term>interpolation</Term>, and every value that goes from the vertex shader to the fragment shader
                    gets it.
                </p>
                <p>The next figure is a slice of a ball made of flat pieces. Drag the point along it.</p>
            </Prose>
            <Figure
                n={2}
                caption={
                    <>
                        The faint arrows are the normals of the vertices. In between, the violet one is their mix, and the gray one is the real direction of the flat piece.
                    </>
                }
            >
                <SurfaceFigure />
            </Figure>
            <Prose>
                <p>Two things happen between vertices, and both matter:</p>
                <ul className="grid list-disc gap-2 pl-5 marker:text-muted-foreground">
                    <li>
                        <strong className="font-semibold">The violet arrow turns smoothly, and the gray one does not.</strong> That is why a ball of flat triangles looks round when you light it with interpolated normals. The technique is <Term>Phong shading</Term>, from 1975. Only its outline gives it away.
                    </li>
                    <li>
                        <strong className="font-semibold">The violet arrow gets shorter in the middle.</strong> A mix of two unit vectors is not a unit vector. With 4 pieces you lose almost a third of the length. That is why the first line of nearly every fragment shader that uses a normal is <Code>normalize</Code>, which divides a vector by its length.
                    </li>
                </ul>
                <H3>Seeing a normal</H3>
                <p>
                    A direction has no color, but it has three numbers, and so does a color. Each number of <M>{'\\N'}</M> goes from -1 to 1, while a color goes from 0 to 1, so we squeeze one into the other:
                </p>
                <Formula n={2}>{'\\text{color} = \\N \\times 0.5 + 0.5'}</Formula>
                <p>
                    You will see this palette everywhere. Red is right, green is up and blue is towards the front. Normal maps, the textures that fake small bumps, are stored with this same formula. They look blue because most of their normals point straight out.
                </p>
            </Prose>
            <KeyIdea>
                <p>A normal says which way a surface faces, and it only works with length 1. Normalize it in the fragment shader, even if it was already normalized in the vertices.</p>
            </KeyIdea>
            <Deeper title="Normals do not move like positions">
                <p>
                    To place a model in the world, its positions are multiplied by a matrix <M>M</M>. If that matrix only moves, turns or scales everything by the same amount, normals can use it too. But if it stretches the model more in one direction, the result stops being perpendicular to the surface. Think of a ball squashed into a plate: its sides become
                    flatter, so their normals have to point more upwards, not less.
                </p>
                <p>
                    What keeps them perpendicular is the <Term>inverse transpose</Term>, usually called the normal matrix:
                </p>
                <Formula>{"\\N' = \\operatorname{normalize}\\big((M^{-1})^{\\mathsf T}\\, \\N\\big)"}</Formula>
                <p>
                    In these lessons <Code>iScene.model</Code> has no scale, so the vertex code uses it directly. In a real project, if the light looks wrong only on stretched objects, look here first.
                </p>
            </Deeper>
        </>
    );
}

function Cosine() {
    return (
        <>
            <Prose>
                <p>
                    Light carries energy. What makes a point bright is not how much light there is in the room, but how much of it lands on each piece of the surface. In physics that is <Term>irradiance</Term>, <M>E</M>: the power that arrives for each unit of area, in watts per square meter.
                </p>
                <p>
                    Think of the lamp as a beam of parallel rays, which is how the light of something very far away arrives, such as the Sun. Engines call it a <Term>directional light</Term>. The beam always carries the same energy. Drag the light, and look at how much surface has to share it.
                </p>
            </Prose>
            <Figure
                n={3}
                caption={
                    <>
                        One beam, always as wide and as strong. The angle <M>{'\\theta'}</M> goes from the normal to the light, and is called the angle of incidence. The strip under the line shows what you would see on the surface.
                    </>
                }
            >
                <BeamFigure />
            </Figure>
            <Prose>
                <p>
                    From straight above, the beam lights an area as wide as itself. Tilt it, and the same energy is spread over an area <M>{'1 / \\cos\\theta'}</M> times bigger. Each part of it gets less, by exactly the opposite factor:
                </p>
                <Formula n={3}>{'E = E_{\\perp} \\cos\\theta'}</Formula>
                <p>
                    <M>{'E_{\\perp}'}</M> is what the surface would get facing the light. This is <Term>Lambert’s cosine law</Term>, which Johann Heinrich Lambert published in 1760. You know it from outside: at noon the Sun is high and burns, and in the evening the same Sun arrives almost flat and hardly warms. It is also the reason for winter.
                </p>
                <p>
                    Put it at 60° and read the number: 0.50. Two thirds of the way down, but half of the light. The cosine changes slowly at the beginning and fast at the end, and that is the soft fade that you saw on the chalk ball.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    A tilted surface is darker because the same light is spread over more of it. The amount is the cosine of the angle between the normal and the light.
                </p>
            </KeyIdea>
        </>
    );
}

function Dot() {
    return (
        <>
            <Prose>
                <p>
                    So for every pixel we need a cosine. Finding the angle first would be slow, and we do not need it. There is an operation that goes straight from two vectors to the cosine between them: the <Term>dot product</Term>. It multiplies them number by number, and adds the results.
                </p>
                <Formula n={4}>{'\\N \\cdot \\L = \\N_x \\L_x + \\N_y \\L_y + \\N_z \\L_z'}</Formula>
                <p>
                    <M>{'\\L'}</M> is the direction <em>towards</em> the light, also with length 1. The surprise is that this sum has a geometric meaning:
                </p>
                <Formula n={5}>{'\\N \\cdot \\L = \\lvert \\N \\rvert\\, \\lvert \\L \\rvert \\cos\\theta'}</Formula>
                <p>
                    When both lengths are 1 they disappear, and what is left is <M>{'\\cos\\theta'}</M>. Three multiplications and two additions, with no angle anywhere. Move both arrows.
                </p>
            </Prose>
            <Figure n={4} caption="On the left, the thick line is the shadow that L casts on the line of N: its projection. On the right, that same length on the curve of the cosine. It does not matter how both arrows are placed, only the angle between them.">
                <DotFigure />
            </Figure>
            <Prose>
                <p>It helps to read the result as an answer to “how much do these two agree?”:</p>
            </Prose>
            <Table
                head={[<M key="dot">{'\\N \\cdot \\L'}</M>, 'Angle', 'What it means for the light']}
                rows={[
                    ['1', '0°', 'The surface faces the light. It gets all of it'],
                    ['Between 0 and 1', 'Less than 90°', 'It is tilted. It gets a part'],
                    ['0', '90°', 'The light only grazes it. On a ball, this is the line between day and night, the terminator'],
                    ['Less than 0', 'More than 90°', 'The light is on the other side']
                ]}
            />
            <Prose>
                <p>
                    There is no negative light, so everything below 0 becomes 0. The code does it with <Code>max(dot(normal, light), 0.0)</Code>, and papers write it as <M>{'(\\N \\cdot \\L)^{+}'}</M>. Without it, the dark side would <em>take light away</em> from any other lamp that you add.
                </p>
                <p>
                    You will use the dot product in almost everything from here on: highlights, reflections, outlines, fog, whether something is in front of the camera. Whenever you need to know how much two directions agree, this is it.
                </p>
            </Prose>
            <KeyIdea>
                <p>
                    With two unit vectors, <Code>dot</Code> is the cosine of the angle between them. If one of them does not have length 1, the result is multiplied by its length, and the light comes out wrong.
                </p>
            </KeyIdea>
            <Deeper title="Why a sum of products is a cosine">
                <p>
                    Take the triangle with sides <M>{'\\N'}</M>, <M>{'\\L'}</M> and <M>{'\\N - \\L'}</M>. The law of cosines says:
                </p>
                <Formula>{'\\lvert \\N - \\L \\rvert^2 = \\lvert \\N \\rvert^2 + \\lvert \\L \\rvert^2 - 2\\, \\lvert \\N \\rvert \\lvert \\L \\rvert \\cos\\theta'}</Formula>
                <p>
                    The square of a length is the dot product of a vector with itself. If you expand the left side with that, you get:
                </p>
                <Formula>{'\\lvert \\N - \\L \\rvert^2 = \\lvert \\N \\rvert^2 + \\lvert \\L \\rvert^2 - 2\\, (\\N \\cdot \\L)'}</Formula>
                <p>Both are the same number, so what is different in each one has to be equal. That is formula 5.</p>
            </Deeper>
        </>
    );
}

function Model() {
    return (
        <>
            <Prose>
                <p>
                    We know how much light arrives. What leaves towards your eye depends on the material. The part of the light that a surface gives back, for red, green and blue, is its <Term>albedo</Term>. An orange has an albedo close to (1, 0.45, 0.12): it returns nearly all of the red, half of the green, and keeps most of the blue. Light and albedo
                    are <em>multiplied</em>, one color at a time. Under a pure blue lamp, that orange is almost black.
                </p>
                <p>
                    The other half of the question is where that light goes. A surface like chalk, plaster or cloth is so rough at a small scale that it scatters light in every direction by the same amount. It looks just as bright from wherever you look, so the camera is not in the formula at all. That is an ideal <Term>diffuse</Term> surface, or{' '}
                    <Term>Lambertian</Term>.
                </p>
                <H3>The light that comes from everywhere</H3>
                <p>
                    A real shadow is hardly ever black. Light bounces off the floor, the walls and the sky, and ends up reaching it. Calculating all those bounces is <Term>global illumination</Term>, one of the hard problems of graphics. The oldest approximation is to add the same amount everywhere, and call it <Term>ambient</Term> light. It is not physics. It is a
                    constant that keeps the shadows from being black.
                </p>
                <p>All together, this is the whole model:</p>
                <Formula n={6}>{'\\text{color} = \\text{albedo} \\times \\big(\\text{ambient} + \\max(\\N \\cdot \\L,\\ 0)\\big)'}</Formula>
            </Prose>
            <Figure n={5} caption="Drag the light around the ball. Past the edge it goes behind, and leaves a crescent, like the Moon. The three numbers are its direction, seen from where you are.">
                <SunFigure />
            </Figure>
            <Prose>
                <p>Try to break it, to see what it cannot do:</p>
                <ul className="grid list-disc gap-2 pl-5 marker:text-muted-foreground">
                    <li>Raise the ambient light. The shape disappears, as it did with the planet.</li>
                    <li>
                        Look for a <strong className="font-semibold">shadow on something else</strong>. There are none: each point only knows its own normal, not what is between it and the light. That takes shadow maps, or rays.
                    </li>
                    <li>
                        Look for a <strong className="font-semibold">highlight</strong>. There are none either, because a diffuse surface has no preferred direction. That is the specular part, and it does need the camera.
                    </li>
                </ul>
            </Prose>
            <Deeper title="The same thing in the language of papers">
                <p>
                    Physically based rendering starts from the <Term>rendering equation</Term>. The light that leaves a point towards the camera is everything that arrives from the hemisphere above it, <M>{'\\Omega'}</M>, times what the material does with it:
                </p>
                <Formula>{'L_o = \\int_{\\Omega} f_r \\, L_i \\, (\\N \\cdot \\omega_i) \\; d\\omega_i'}</Formula>
                <p>
                    <M>{'f_r'}</M> is the <Term>BRDF</Term>, the function that describes a material, and there is our cosine again. For a Lambertian surface the BRDF is a constant, <M>{'f_r = \\text{albedo} / \\pi'}</M>. The <M>{'\\pi'}</M> is there so that the surface never returns more energy than it gets, because the integral of the cosine over the hemisphere is
                    exactly <M>{'\\pi'}</M>.
                </p>
                <p>
                    With one directional light the integral becomes a single product. Many engines leave the <M>{'\\pi'}</M> out, and consider it part of the strength of the light. If a light looks about three times too bright or too dark when you move a material from one engine to another, that is almost always why.
                </p>
            </Deeper>
        </>
    );
}

const STEPS: BuildStep[] = [
    {
        id: 'normal',
        title: 'See the normal',
        code: SHOW_NORMAL,
        text: (
            <>
                <p>
                    The normal gets here already interpolated, so the first thing is to give it back its length, as in figure 2. Then <Look>normal * 0.5 + 0.5</Look> is formula 2, to be able to see it.
                </p>
                <p>
                    Next to each line you have its value at the pixel in the circle. Look at <Look>normal</Look>: some of its numbers can be negative, but the ones of <Look>shown</Look> cannot.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Find a pixel where the normal points almost straight up: the second number of <Code>normal</Code> has to be 0.95 or more. Click the ball to try each one.
                </p>
            ),
            isDone: ({ values }) => (values.normal?.[1] ?? 0) >= 0.95,
            done: <p>That is the top of the ball, close to (0, 1, 0), and its color is close to (0.5, 1, 0.5): light green. Now you can read a normal by its color.</p>
        }
    },
    {
        id: 'diffuse',
        title: 'Compare it with the light',
        code: DIFFUSE,
        text: (
            <>
                <p>
                    <Look>light</Look> is the direction towards the light. It is the same for every pixel, so it shows as one flat color. <Look>cosine</Look> is the dot product of formula 4, and <Look>diffuse</Look> is the same number without its negative part.
                </p>
                <p>
                    Follow a pixel on the dark side to see the difference between both. Then move the light from here: <Scrub name="light" i={0} label="Light to the right" min={-1} max={1} /> to the right, <Scrub name="light" i={1} label="Light up" min={-1} max={1} /> up, and <Scrub name="light" i={2} label="Light to the front" min={-1} max={1} /> to the front. The numbers are the ones of
                    the code.
                </p>
            </>
        ),
        task: {
            text: <p>Bring the light from the left, until the left half of the picture is clearly the brightest.</p>,
            isDone: ({ brightness }) => brightness(0, 0.5) > 0.03 && brightness(0, 0.5) > 1.6 * brightness(0.5, 1),
            done: (
                <p>
                    You only changed one vector, and the whole ball followed. Notice that <Code>normalize</Code> lets you write any three numbers: only their direction counts.
                </p>
            )
        }
    },
    {
        id: 'color',
        title: 'Add the material',
        code: LAMBERT,
        text: (
            <>
                <p>
                    What is left is formula 6. <Look>albedo</Look> is the color of the material, and <Look>ambient</Look> the light that comes from everywhere: <Scrub name="ambient" min={0} max={0.6} />.
                </p>
                <p>
                    The multiplication goes number by number. That is why <Look>color</Look> keeps the proportions of the albedo in the shadow too: it is darker, but still orange.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Follow a pixel in the shadow, where <Code>cosine</Code> is negative. Then raise the ambient light until the first number of <Code>color</Code> there gets to 0.25.
                </p>
            ),
            isDone: ({ values }) => (values.cosine?.[0] ?? 1) < 0 && (values.color?.[0] ?? 0) >= 0.249,
            done: <p>Now look at the ball: the shadow starts to look flat, because ambient light says nothing about the shape. Use as little as you can. Later on you will replace this constant with light that is measured around the object.</p>
        }
    }
];

const Build = () => <BuildSteps partId="build" model="sphere" steps={STEPS} />;

const FIX: Challenge = {
    id: 'fix',
    title: 'Someone connected the light of the engine',
    task: (
        <>
            <p>
                A colleague replaced the light of the lesson with the one of the engine, and now the ball is lit from the wrong side, and burnt. The value of <Look>sun</Look> is right, and so is the formula. What is wrong is the line in between, the one that sets <Look>light</Look>. There are two mistakes in it.
            </p>
        </>
    ),
    start: BROKEN,
    target: FIXED,
    hints: [
        {
            text: (
                <>
                    Look for the first one in the place where the light is. The comment says that <Code>sun</Code> is where the light <em>travels</em>. What does formula 4 need?
                </>
            )
        },
        {
            text: (
                <>
                    It needs the direction <em>towards</em> the light, which is the opposite one: <Code>-sun</Code>. Now it comes from the right place, but there is too much of it. Inspect <Look>light</Look> and think about its length.
                </>
            )
        },
        {
            text: 'Its length is almost 3, so all the light is multiplied by that. As always, it has to be 1:',
            code: { wgsl: 'let light = normalize(-sun);', glsl: 'vec3 light = normalize(-sun);' }
        }
    ],
    solved: 'Fixed. These are the two most common mistakes with a directional light: one flips it, and the other burns it. When the light of a scene looks wrong, check the direction first, and then the length.'
};

const RIM: Challenge = {
    id: 'challenge',
    title: 'Make the edge glow',
    task: (
        <p>
            Only the third term of the planet is missing: a blue glow where the surface turns away from the camera. The code already has <Look>view</Look>, the direction from the surface to the camera, and the <Look>blue</Look> to use. You have everything you need: which operation says how much two directions agree?
        </p>
    ),
    start: RIM_START,
    target: RIM_TARGET,
    hints: [
        {
            text: (
                <>
                    You already compared the normal with the light. Compare it with <Look>view</Look> in the same way. The result is 1 in the middle of the ball, where the surface faces you, and 0 at the edge.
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
                    Now it reaches too far into the ball, so the match can still be 0%. <Code>pow(x, 3.0)</Code> leaves 1 as it is and pushes everything else towards 0, so only a thin line stays bright.
                </>
            )
        },
        {
            text: 'All together, in place of the line that sets the color:',
            code: {
                wgsl: `let rim   = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
let color = albedo * (ambient + diffuse) + blue * rim;`,
                glsl: `float rim   = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
vec3  color = albedo * (ambient + diffuse) + blue * rim;`
            }
        }
    ],
    solved:
        'It matches, and that was the atmosphere of the planet. The 3 is not physics, it only looks good. But the idea is: real surfaces reflect more when you look at them at an angle, which is called the Fresnel effect. Try other colors and other powers, or open it in the editor and make it yours.'
};

function Exercise({ challenge }: { challenge: Challenge }) {
    const { language, progress } = useBook();
    return (
        <WhenNear className="min-h-[50rem]">
            <LessonChallenge scene={BALL} challenge={challenge} language={language} progress={progress} heading="h3" />
        </WhenNear>
    );
}
const Fix = () => <Exercise challenge={FIX} />;
const Rim = () => <Exercise challenge={RIM} />;

function Check() {
    const { progress } = useBook();
    return (
        <div className="flex flex-col gap-10">
            <Question
                options={[
                    { label: 'It is twice as bright', why: 'The formula would not notice: it has no idea what is next to a point.' },
                    { label: 'Nothing changes', right: true, why: 'Each point only knows its normal, its albedo and the light. To let a wall cast a shadow or bounce light, the shader needs to know about the rest of the scene.' },
                    { label: 'It gets the shadow of the wall', why: 'That is what would happen outside of a computer. Here nobody checks what is between a point and the light.' }
                ]}
            >
                <p>
                    <strong className="font-semibold">1.</strong> You put a wall between the ball and the light. What does this shader draw?
                </p>
            </Question>
            <Question
                options={[
                    { label: '0.5', right: true, why: 'The cosine of 60° is 0.5. The beam is spread over twice the area.' },
                    { label: '0.33', why: 'That would be a light that falls in proportion to the angle. The cosine falls slowly at first, and fast at the end.' },
                    { label: '0.87', why: 'That is the cosine of 30°.' }
                ]}
            >
                <p>
                    <strong className="font-semibold">2.</strong> The light arrives at 60° from the normal, and both vectors have length 1. What is <M>{'\\N \\cdot \\L'}</M>?
                </p>
            </Question>
            <Question
                onAnswer={() => progress.complete('check')}
                options={[
                    { label: 'It moves with you', why: 'That is what a highlight does, or the rim light, because they use the camera.' },
                    { label: 'It stays on the ball', right: true, why: 'There is no camera in the diffuse term: a matte surface looks as bright from anywhere. The view only appears in the rim light.' }
                ]}
            >
                <p>
                    <strong className="font-semibold">3.</strong> You walk around a matte ball with a fixed light. What does the bright side do?
                </p>
            </Question>
        </div>
    );
}

function Takeaway() {
    return (
        <>
            <Prose>
                <ul className="grid list-disc gap-2 pl-5 marker:text-muted-foreground">
                    <li>
                        A <strong className="font-semibold">normal</strong> says which way a surface faces. Interpolation makes it shorter, so normalize it.
                    </li>
                    <li>
                        A tilted surface gets less light, by the <strong className="font-semibold">cosine</strong> of the angle. The <strong className="font-semibold">dot product</strong> of two unit vectors is that cosine.
                    </li>
                    <li>
                        <strong className="font-semibold">Diffuse</strong> is physics, <strong className="font-semibold">ambient</strong> is an approximation, and <strong className="font-semibold">rim</strong> is a trick that hints at a real effect.
                    </li>
                </ul>
                <p>These two functions are the whole lesson. Take them with you:</p>
            </Prose>
            <div className="max-w-[760px]">
                <Sample>{SNIPPET}</Sample>
            </div>
            <Prose>
                <H3>In a real project</H3>
                <p>
                    <strong className="font-semibold">When to use it.</strong> For anything matte, as the base of almost any stylized look, and on small screens or far objects, where nothing else would be noticed. Metal, car paint, glass, skin or water need more than this. Even then, this cosine is still in the formula.
                </p>
                <p>
                    <strong className="font-semibold">What it costs.</strong> Close to nothing: a dot product and a <Code>max</Code> for each light. If a scene is slow, it will not be because of this.
                </p>
                <p>
                    <strong className="font-semibold">What it is called elsewhere:</strong>
                </p>
            </Prose>
            <Table
                head={['Where', 'Diffuse light', 'Rim light']}
                rows={[
                    ['Unity (URP)', <Code key="a">LightingLambert</Code>, 'The Fresnel Effect node'],
                    ['Unreal Engine', 'The diffuse part of Default Lit', 'The Fresnel node'],
                    ['Three.js', <Code key="b">MeshLambertMaterial</Code>, 'You write it yourself'],
                    ['Blender', 'The Diffuse BSDF node, with roughness 0', 'The Layer Weight node']
                ]}
            />
            <Prose>
                <p>
                    <strong className="font-semibold">When it looks wrong:</strong>
                </p>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['It is lit from the opposite side', 'The light points where it travels, and not where it comes from'],
                    ['It is burnt, or too dark, everywhere', 'The light is not normalized'],
                    ['It gets darker in the middle of each triangle', 'The normal is not normalized in the fragment shader'],
                    ['You can see the triangles', 'The normals belong to the faces, and not to the vertices'],
                    ['It is only wrong on stretched objects', 'The normals need the inverse transpose of the matrix'],
                    ['The light turns with the camera, or with the object', 'The normal and the light are in different spaces. Both have to be in the world, or both in the view']
                ]}
            />
            <Prose>
                <H3>To read more</H3>
                <ul className="grid list-disc gap-2 pl-5 marker:text-muted-foreground">
                    <li>
                        <a className={LINK} href="https://learnopengl.com/Lighting/Basic-Lighting" target="_blank" rel="noreferrer">
                            Basic Lighting
                        </a>
                        , from Learn OpenGL: the same model, with the code around it.
                    </li>
                    <li>
                        <a className={LINK} href="https://pbr-book.org/4ed/Reflection_Models/Diffuse_Reflection" target="_blank" rel="noreferrer">
                            Diffuse Reflection
                        </a>
                        , from <em>Physically Based Rendering</em>: where the <M>{'\\pi'}</M> comes from. The whole book is free to read.
                    </li>
                    <li>
                        <em>Real-Time Rendering</em>, chapter 5, “Shading Basics”: how engines organize all this.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    guess: { Body: Guess, active: true },
    surface: { Body: Surface },
    cosine: { Body: Cosine },
    dot: { Body: Dot },
    model: { Body: Model },
    build: { Body: Build, active: true },
    fix: { Body: Fix, active: true },
    challenge: { Body: Rim, active: true },
    check: { Body: Check, active: true },
    takeaway: { Body: Takeaway }
} as const;

export default function NormalsToLight({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        Nearly everything you see in 3D is light that leaves a surface. This lesson goes from the direction that a surface faces to a ball with light, shadow and a glow at its edge, with the oldest lighting model that is still in every engine.
                    </p>
                    <p className="mt-3 text-muted-foreground">
                        You only need to know that a shader runs once for every pixel, and returns its color. If that is new, start with{' '}
                        <Link to="/docs#first-shader" className={LINK}>
                            Your first shader
                        </Link>
                        .
                    </p>
                </>
            }
        />
    );
}
