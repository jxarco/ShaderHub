import { Link } from 'react-router';
import { BookLesson } from '../book/book-lesson';
import { BuildSteps, type BuildStep } from '../book/build-steps';
import { Exercise } from '../book/exercise';
import { Scrub } from '../book/scrub';
import { Deeper, Figure, Formula, H3, KeyIdea, M, Prose, Table, Term } from '../book/text';
import type { LessonInfo } from '../info';
import type { LessonChallenge as Challenge } from '../lesson';
import { Code, Look } from '../look';
import { DRY, METAL, PEBBLES, READ, STREET, STRETCHED, TILE, WET, WORN, WRAPPED } from './code';
import { FilterFigure } from './filter-figure';
import { GammaFigure } from './gamma-figure';
import { MappingFigure } from './mapping-figure';
import { MipFigure } from './mip-figure';
import { OldPaintFigure } from './old-paint-figure';
import { WrapFigure } from './wrap-figure';

const LINK = 'underline underline-offset-4 hover:no-underline';
const LIST = 'grid list-disc gap-2 pl-5 marker:text-muted-foreground';

function See() {
    return (
        <>
            <Prose>
                <p>
                    Nobody modeled the scratches of this ball, and no formula describes them. They are in a photo. A second image, which nobody would hang on a wall, decides where the paint has come off. Between them, a perfect sphere has years of rain on it.
                </p>
            </Prose>
            <Figure n={1} hint="Move the wear, and take each image away" caption="The model never changes. Only what each point of it reads from two images does.">
                <OldPaintFigure />
            </Figure>
            <Prose>
                <p>
                    An image that a shader can read is a <Term>texture</Term>. It is the oldest and the cheapest way to have detail: triangles give the shape, and textures give everything that is too small to be a triangle. In this lesson you will learn how a pixel finds its place in an image, and what can go wrong on the way. In the end you will paint this ball yourself.
                </p>
            </Prose>
        </>
    );
}

function Image() {
    return (
        <>
            <Prose>
                <p>
                    You already have the address. The UVs go from 0 to 1 along the surface, and also from 0 to 1 along the image, so they join both: “at this point of the model, look at that point of the image”. Reading it is called <Term>sampling</Term>.
                </p>
                <p>
                    Think of a tailor. The image is the fabric, and the UVs are the pattern on it that says which piece goes where. The same fabric can be used straight, turned, or only a corner of it, and the jacket underneath is still the same.
                </p>
            </Prose>
            <Figure n={2} hint="Drag the four corners over the image" caption="The poster is made of two triangles, and it never moves. Each corner only says where to look, and between them everything is interpolated. Cross two corners, and see what happens to each triangle.">
                <MappingFigure />
            </Figure>
            <Prose>
                <p>
                    A <Term>texel</Term> is a pixel of a texture. It has another name because they are hardly ever the same size as the ones of the screen: if you get close to the poster, one texel covers a hundred pixels, and if you go away, one pixel covers a hundred texels. Nearly everything in this lesson comes from that difference.
                </p>
                <p>In a shader, it is one line. The first value says which image, and the last one says where:</p>
            </Prose>
            <Table
                head={['WGSL', 'GLSL']}
                rows={[[<Code key="1">textureSample(iChannel0, trilinearRepeatSampler, uv)</Code>, <Code key="2">texture(iChannel0, uv)</Code>]]}
            />
            <Prose>
                <p>
                    <Code>iChannel0</Code> is the first of the images that you connect to your pass. The one in the middle is the <Term>sampler</Term>, the set of rules for reading: what to do between texels, and what to do out of the image. In GLSL those rules go with the channel, and you choose them in the editor. They are the next three parts.
                </p>
            </Prose>
            <KeyIdea>
                <p>A texture is a table of colors, and the UVs say where to look. Change the UVs, and you move the image without touching it.</p>
            </KeyIdea>
        </>
    );
}

function Filter() {
    return (
        <>
            <Prose>
                <p>
                    The UVs are numbers with decimals, and texels are not. If a point falls at the column 19.7, which color is that? There are two answers, and both are right somewhere.
                </p>
            </Prose>
            <Figure n={3} hint="Drag the point slowly, and change the filter" caption="An image of only 28 by 21 texels, seen very big. On the right, the texels around the point, and how much each one counts.">
                <FilterFigure />
            </Figure>
            <Prose>
                <ul className={LIST}>
                    <li>
                        <strong className="font-semibold">The nearest one.</strong> The point takes the texel where it falls, whole. You see squares. It is what you want for pixel art, and for data that cannot be mixed, such as a list of materials.
                    </li>
                    <li>
                        <strong className="font-semibold">A mix of four.</strong> The point takes the four around it, and more of the ones that are closer. It is a <Code>mix</Code> from left to right, twice, and another one from bottom to top. That is why it is called <Term>bilinear filtering</Term>.
                    </li>
                </ul>
                <Formula n={1}>{'\\text{color} = \\operatorname{mix}\\big(\\operatorname{mix}(c_{00}, c_{10}, f_x),\\ \\operatorname{mix}(c_{01}, c_{11}, f_x),\\ f_y\\big)'}</Formula>
                <p>
                    Here <M>{'f_x'}</M> and <M>{'f_y'}</M> are the decimals: how far the point is between one center and the next. The GPU has a piece of hardware only for this, so it costs almost the same as reading one. It does not invent detail, it only hides the squares. Get close enough to any wall in a game, and you will find that fog.
                </p>
            </Prose>
            <KeyIdea>
                <p>A filter says what there is between texels: the nearest one, with its squares, or a mix of the four around, which is soft.</p>
            </KeyIdea>
        </>
    );
}

function WrapPart() {
    return (
        <>
            <Prose>
                <p>
                    What is there at <M>{'u = 1.3'}</M>? In the image, nothing: it ends at 1. But the question will arrive, because you will multiply the UVs to make things smaller, as you did with the stripes. The sampler needs a rule for it too, its <Term>wrap mode</Term>.
                </p>
            </Prose>
            <Figure n={4} hint="Change the rule, and then multiply the UVs" caption="The white frame is the image, from 0 to 1. Everything else is out of it.">
                <WrapFigure />
            </Figure>
            <Prose>
                <p>
                    <strong className="font-semibold">Repeat</strong> is the <Code>fract</Code> of the last lesson, done by the hardware. It is how a small photo of a brick wall covers a whole building. For that, its left side has to match its right side, and the top has to match the bottom. An image made like that is <Term>tileable</Term>, or seamless.
                </p>
                <p>
                    <strong className="font-semibold">Clamp</strong> is for images that happen only once, such as a logo or a gradient. If one of those shows a thin line of the other side at its border, it is in repeat, and the filter is mixing the last texel with the first one.
                </p>
            </Prose>
            <KeyIdea>
                <p>Out of the image, a texture can repeat, stay at its edge, or come back like a mirror. To cover a lot with a little, multiply the UVs and repeat.</p>
            </KeyIdea>
        </>
    );
}

function Mip() {
    return (
        <>
            <Prose>
                <p>
                    Close up, there are too few texels. Far away there are too many, and that is worse. Look at the horizon of this floor. A single pixel covers dozens of tiles there, and it can only be one color. If it takes one texel at random, the next frame it will take another one, and all of it boils.
                </p>
            </Prose>
            <Figure n={5} hint="Drag the line towards the horizon, and turn on the mipmaps" caption="A floor that you walk over. Below, the same image at half the size, again and again. With mipmaps, each row reads the one whose texels are as big as its pixels.">
                <MipFigure />
            </Figure>
            <Prose>
                <p>
                    What that pixel should be is the average of everything that it covers. Calculating it each time would be very slow, so it is done before, once. The image is saved also at half its size, at a quarter, at an eighth, until there is a single texel left. Those are its <Term>mipmaps</Term>. The name comes from the Latin <em>multum in parvo</em>, “much in little”, and Lance Williams described them in 1983.
                </p>
                <p>
                    To choose one, the GPU looks at how many texels there are from one pixel to the next. If there are 8, it needs the image that is 8 times smaller, which is level 3:
                </p>
                <Formula n={2}>{'\\text{level} = \\log_2(\\text{texels per pixel})'}</Formula>
                <p>
                    The logarithm only asks how many times you have to divide by 2. As the answer is almost never a whole number, it reads two levels and mixes them, so that you do not see where one ends. That is <Term>trilinear filtering</Term>: bilinear in the image, and a third mix between two sizes.
                </p>
            </Prose>
            <KeyIdea>
                <p>Mipmaps are smaller copies of an image, made in advance. Far away the GPU reads a small one, so it does not flicker, and it is faster too.</p>
            </KeyIdea>
            <Deeper title="They only cost a third more">
                <p>
                    Each level has a quarter of the texels of the one before. All together, <M>{'\\tfrac14 + \\tfrac1{16} + \\tfrac1{64} + \\dots'}</M> gets closer and closer to <M>{'\\tfrac13'}</M>, and never passes it. For a third more of memory you get a clean picture, and usually a faster one: the small images fit in the cache, the little memory that the GPU has at hand.
                </p>
                <p>
                    That is also why texture sizes are 512, 1024 or 2048. A power of two can be cut in half until 1 without anything left over. It is no longer mandatory, but it is still comfortable.
                </p>
            </Deeper>
            <Deeper title="Why the floor gets blurry too soon">
                <p>
                    Look at the figure again with the mipmaps on. The flicker is gone, but the floor far away has turned into soup. A pixel of a floor covers a long and narrow strip: many texels along, and few across. A mipmap is square, so to cover the long side it also blurs the short one.
                </p>
                <p>
                    <Term>Anisotropic filtering</Term> reads several times along that strip from a sharper level. It is the “16x” in the settings of a game, and it is one of the cheapest ways to make a road look good.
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
                    This part surprises everybody. The numbers of an image are not amounts of light. Below there are black and white lines, so thin that your eye mixes them: half of the light. In the middle there is a flat gray. Step back a little, and look for the gray that is as bright as the lines.
                </p>
            </Prose>
            <Figure n={6} hint="Move the gray until it disappears among the lines" caption="Half of 255 is 128, but it is far too dark. Below, a gradient calculated in both ways: mixing the numbers leaves a dirty brown in the middle.">
                <GammaFigure />
            </Figure>
            <Prose>
                <p>
                    It is around 188. The eye notices small differences in the dark much better than in the light, so files spend more of their 256 values on dark colors. It is like a map with more detail where more people live. That agreement is <Term>sRGB</Term>, and the curve that it follows is often called its <Term>gamma</Term>:
                </p>
                <Formula n={3}>{'\\text{light} \\approx \\text{stored}^{\\,2.2}'}</Formula>
                <p>
                    It does not matter if you only show the image. It matters when you calculate with it: adding two lamps, mixing two colors or making a mipmap are sums of <em>light</em>, so first you have to undo the curve, and at the end put it back. Working like that is called <Term>linear color</Term>, and it is what engines do.
                </p>
                <p>
                    ShaderHub gives you the numbers as they are in the file, like Shadertoy, because it is simpler to start with. When you want the light instead, raise the color to 2.2, or choose <em>Linear</em> in the options of the channel.
                </p>
                <H3>Not every image is a picture</H3>
                <p>
                    A texture is a table of numbers, and nothing forces them to be colors. The noise of figure 1 says where the paint falls off. Others say how rough a surface is, or which way its normal points. Those must <strong className="font-semibold">not</strong> go through the curve, because their 0.5 really means a half. The box called <em>sRGB</em> in the import settings of Unity or Unreal is this question: is it a color, or is it data?
                </p>
            </Prose>
            <KeyIdea>
                <p>Files store colors with a curve, sRGB, and not as light. To calculate with light, undo it first. For textures that hold data, leave them as they are.</p>
            </KeyIdea>
        </>
    );
}

const STEPS: BuildStep[] = [
    {
        id: 'read',
        title: 'Read an image',
        code: READ,
        text: (
            <>
                <p>
                    In <Code>iChannel0</Code> there is a photo of rusty metal. <Look>image</Look> is what each point of the ball reads from it, with its own UVs. The <Code>.rgb</Code> at the end takes the color, without its alpha.
                </p>
                <p>
                    Inspect <Look>uv</Look> and <Look>image</Look>, one after the other. The first one is the address, and the second one what lives there.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Find a bright scratch, and click it: any number of <Code>image</Code> has to be 0.45 or more.
                </p>
            ),
            isDone: ({ values }) => Math.max(...(values.image ?? [0])) >= 0.45,
            done: <p>That pixel did not calculate anything. It only looked it up. And as the photo goes only once around the whole ball, each of its texels covers a lot of pixels, so it looks blurry.</p>
        }
    },
    {
        id: 'tile',
        title: 'Make it smaller',
        code: TILE,
        text: (
            <>
                <p>
                    <Look>place</Look> goes over 1, and the sampler repeats the image. Now it goes <Scrub name="tiles" i={0} label="Times around" min={1} max={12} step={1} /> times around and <Scrub name="tiles" i={1} label="Times from pole to pole" min={1} max={12} step={1} /> times from pole to pole.
                </p>
                <p>
                    With the same number in both, the scratches look stretched to the sides. Around the ball there are 360 degrees, and from pole to pole only 180.
                </p>
            </>
        ),
        task: {
            text: <p>Leave the scratches small and without stretching: six times or more around, and half as many from pole to pole.</p>,
            isDone: ({ values: { tiles } }) => tiles?.length === 2 && tiles[0] >= 6 && Math.abs(tiles[0] - 2 * tiles[1]) < 0.01,
            done: <p>The same photo, and now it looks sharp, because there are more texels for each pixel. If you look from far away you can start to see the repetition. Every trick against that begins with a second image.</p>
        }
    },
    {
        id: 'wear',
        title: 'Paint over it',
        code: WORN,
        text: (
            <>
                <p>
                    <Code>iChannel1</Code> has noise: soft gray stains, without any meaning. <Look>noise</Look> takes only its red number, with <Code>.r</Code>, because in a gray image the three are the same.
                </p>
                <p>
                    Then come your old friends. A <Code>smoothstep</Code> turns the stains into a <Look>mask</Look>, and <Code>mix</Code> puts the paint on one side and the rust on the other. The limit is <Scrub name="wear" min={0} max={1} />.
                </p>
            </>
        ),
        task: {
            text: (
                <p>
                    Leave it outside for ten years: raise <Code>wear</Code> to 0.6 or more.
                </p>
            ),
            isDone: ({ values }) => (values.wear?.[0] ?? 0) >= 0.6 && (values.wear?.[0] ?? 1) < 0.95,
            done: <p>This is how wear, moss, snow and dirt are made in every game: two materials, and a mask that decides. Tie that number to the time, and it rusts in front of you.</p>
        }
    }
];

const Build = () => <BuildSteps partId="build" model="sphere" channels={METAL} steps={STEPS} />;

const STICK: Challenge = {
    id: 'fix',
    title: 'The stones are stretched',
    task: (
        <p>
            Someone covered this ball with stones. From the front it looks fine, but turn it: on the sides they are stretched into long lines. The image is right, and so is the line that reads it. Look at where <Look>uv</Look> comes from.
        </p>
    ),
    start: STRETCHED,
    target: WRAPPED,
    hints: [
        {
            text: (
                <>
                    <Code>worldPos</Code> is the place of each point in space. Taking only its <M>x</M> and its <M>y</M> is like shining a slide projector on the ball from the front. Where the surface is facing sideways, the light grazes it and stretches.
                </>
            )
        },
        { text: 'The image should be wrapped around the model, and not thrown at it. Each point already has an address on the surface, the one that you have used in the whole lesson.' },
        {
            text: 'Read the UVs of the model:',
            code: { wgsl: 'let uv = in.texcoord;', glsl: 'vec2 uv = i.texcoord;' }
        }
    ],
    solved: 'Now they follow the surface. The projector was not a silly idea, though. With three of them, one for each axis, and a mix of the three according to the normal, you can cover rocks and terrains that have no UVs at all. It is called triplanar mapping.'
};

const WATER: Challenge = {
    id: 'challenge',
    title: 'Under the water',
    task: (
        <p>
            Flood this street. The photo does not move, and you cannot change it. What you can change is where each pixel looks. Make <Look>push</Look> a wave: how far to the side a pixel looks has to depend on its height and on the time. You have <Look>size</Look>, <Look>waves</Look> and <Look>speed</Look> ready to use.
        </p>
    ),
    start: DRY,
    target: WET,
    hints: [
        {
            text: (
                <>
                    It is the wave that travels, from{' '}
                    <Link to="/learn/angles-and-waves#travel" className={LINK}>
                        Angles and waves
                    </Link>
                    . It needs a <Code>sin</Code>, with the place and the time inside.
                </>
            )
        },
        {
            text: (
                <>
                    The place is <Code>fragUV.y</Code> times <Look>waves</Look>. Add <Code>iTime</Code> times <Look>speed</Look>, and multiply the sine by <Look>size</Look>, or it will push much too far.
                </>
            )
        },
        {
            text: 'The whole line is:',
            code: { wgsl: 'let push = size * sin(fragUV.y * waves + iTime * speed);', glsl: 'float push = size * sin(fragUV.y * waves + iTime * speed);' }
        }
    ],
    solved: 'The street is under water, and no pixel of the photo has moved. Heat over a road, the glass of a shower, a flag or a broken television are this same idea: ask in a slightly wrong place, on purpose. It is called distortion, and in the Effects block you will see a lot of it.'
};

const Fix = () => <Exercise challenge={STICK} model="sphere" channels={PEBBLES} />;
const Water = () => <Exercise challenge={WATER} channels={STREET} />;

function Takeaway() {
    return (
        <>
            <Prose>
                <H3>What you want, and how to ask for it</H3>
                <p>
                    In WGSL the rules are in the name of the sampler, which is the second value of <Code>textureSample</Code>. In GLSL, they are in the options of the channel.
                </p>
            </Prose>
            <Table
                head={['You want', 'WGSL', 'GLSL']}
                rows={[
                    ['Squares, for pixel art', <Code key="1">nearestSampler</Code>, 'Nearest'],
                    ['Soft, for something that you see close', <Code key="1">bilinearSampler</Code>, 'Linear'],
                    ['Clean at any distance, for almost everything', <Code key="1">trilinearSampler</Code>, 'Mipmap'],
                    ['To repeat it', <span key="1">The same ones, with <Code>Repeat</Code> in the name</span>, 'Repeat']
                ]}
            />
            <Prose>
                <H3>When it looks wrong</H3>
            </Prose>
            <Table
                head={['What you see', 'What it usually is']}
                rows={[
                    ['Far away, it flickers', 'There are no mipmaps, or they are not used'],
                    ['It is blurry close up', 'There are too few texels. Repeat it more, or use a bigger image'],
                    ['A floor is blurry in the distance', 'The mipmaps are square. Anisotropic filtering'],
                    ['A thin line at the border', 'It is repeating, and it should clamp'],
                    ['It is upside down', 'The first row of the image is the top one for one program, and the bottom one for the other'],
                    ['The colors are washed out, or too dark', 'The sRGB curve has been undone twice, or never'],
                    ['The light on a normal map looks strange', 'It is being read as a color, and it is data']
                ]}
            />
            <Prose>
                <H3>To remember</H3>
                <ul className={LIST}>
                    <li>
                        A <strong className="font-semibold">texture</strong> is a table, and the <strong className="font-semibold">UVs</strong> say where to look in it.
                    </li>
                    <li>
                        The <strong className="font-semibold">filter</strong> says what there is between texels, and the <strong className="font-semibold">wrap mode</strong>, what there is outside.
                    </li>
                    <li>
                        <strong className="font-semibold">Mipmaps</strong> are for far away.
                    </li>
                    <li>
                        Images store <strong className="font-semibold">sRGB</strong>, and not light. Data is only data.
                    </li>
                    <li>To deform an image, change where you read it.</li>
                </ul>
                <H3>Where to go now</H3>
                <p>
                    You can paint any surface now. But all of them were in the middle of the picture, and someone else had put them there. Moving, turning and scaling things in space is the next lesson,{' '}
                    <Link to="/learn/transformations" className={LINK}>
                        Transformations
                    </Link>
                    .
                </p>
                <H3>To read more</H3>
                <ul className={LIST}>
                    <li>
                        <a className={LINK} href="https://learnopengl.com/Getting-started/Textures" target="_blank" rel="noreferrer">
                            Textures
                        </a>
                        , from Learn OpenGL: the same ideas, with the code that prepares them.
                    </li>
                    <li>
                        <a className={LINK} href="https://blog.johnnovak.net/2016/09/21/what-every-coder-should-know-about-gamma/" target="_blank" rel="noreferrer">
                            What every coder should know about gamma
                        </a>
                        , by John Novak: figure 6, explained to the end.
                    </li>
                    <li>
                        <em>Real-Time Rendering</em>, chapter 6, “Texturing”.
                    </li>
                </ul>
            </Prose>
        </>
    );
}

const PARTS = {
    see: { Body: See },
    image: { Body: Image },
    filter: { Body: Filter },
    wrap: { Body: WrapPart },
    mipmaps: { Body: Mip },
    color: { Body: Color },
    build: { Body: Build, active: true },
    fix: { Body: Fix, active: true },
    challenge: { Body: Water, active: true },
    takeaway: { Body: Takeaway }
} as const;

export default function Textures({ info }: { info: LessonInfo }) {
    return (
        <BookLesson
            info={info}
            parts={PARTS}
            intro={
                <>
                    <p>
                        A photo wrapped around a shape can turn a gray ball into a planet, an orange or a rusty buoy. It looks like the easiest thing in graphics, and it nearly is. The interesting part is what happens between the pixels of the photo, and far away.
                    </p>
                    <p className="mt-3 text-muted-foreground">
                        You need to know what UVs are. If you do not, start with{' '}
                        <Link to="/learn/uvs-to-stripes" className={LINK}>
                            From UVs to stripes
                        </Link>
                        .
                    </p>
                </>
            }
        />
    );
}
