import { createElement, lazy } from 'react';
import anglesAim from '@/assets/lessons/angles-aim.jpg';
import anglesCircle from '@/assets/lessons/angles-circle.jpg';
import anglesSquare from '@/assets/lessons/angles-square.jpg';
import anglesWave from '@/assets/lessons/angles-wave.jpg';
import carColors from '@/assets/lessons/car-colors.jpg';
import carPicture from '@/assets/lessons/car-picture.jpg';
import carTriangles from '@/assets/lessons/car-triangles.jpg';
import carVertices from '@/assets/lessons/car-vertices.jpg';
import diffuse from '@/assets/lessons/sphere-diffuse.jpg';
import lit from '@/assets/lessons/sphere-lit.jpg';
import normal from '@/assets/lessons/sphere-normal.jpg';
import rim from '@/assets/lessons/sphere-rim.jpg';
import bands from '@/assets/lessons/torus-bands.jpg';
import stripes from '@/assets/lessons/torus-stripes.jpg';
import twist from '@/assets/lessons/torus-twist.jpg';
import uv from '@/assets/lessons/torus-uv.jpg';
import vectorsNormal from '@/assets/lessons/vectors-normal.jpg';
import vectorsSensor from '@/assets/lessons/vectors-sensor.jpg';
import vectorsSum from '@/assets/lessons/vectors-sum.jpg';
import vectorsView from '@/assets/lessons/vectors-view.jpg';
import type { LessonBlock, LessonInfo } from './info';

/** The way from zero to pro. Each block needs what the ones before it teach. */
export const BLOCKS: LessonBlock[] = [
    { id: 'basics', level: 'Basics', text: 'The ground that everything else stands on: how a picture is made, the mathematics that you need, and your first patterns.' },
    { id: 'surfaces', level: 'Surfaces', text: 'Why a material looks like what it is. How it takes the light, and how it fakes detail that is not there.' },
    { id: 'effects', level: 'Effects', text: 'Noise, glows, holograms and things that dissolve. Small tricks, one on top of another.' },
    { id: 'scenes', level: 'Scenes', text: 'Whole worlds without a single model, drawn by a formula.' },
    { id: 'pro', level: 'Pro', text: 'Simulations, shadows, and what it takes to keep it all fast.' }
];

/** Every lesson, also the hidden ones, in reading order: one block after another. */
export const ALL_LESSONS: LessonInfo[] = [
    {
        slug: 'triangle-to-pixel',
        title: 'From triangle to pixel',
        summary: 'How a 3D car ends up as light on a screen. The whole trip through the graphics pipeline, with figures to play with and no code.',
        level: 'Basics',
        images: [carVertices, carTriangles, carColors, carPicture],
        goals: ['Know what vertices, fragments and pixels are', 'Tell what the vertex shader, the rasterizer and the fragment shader do', 'Understand what people say about draw calls, aliasing or z-fighting'],
        withoutCode: true,
        parts: [
            { id: 'see', title: 'The whole trip', terms: ['graphics pipeline', 'GPU', 'rendering', 'frame'] },
            { id: 'pixels', title: 'A picture is a grid of numbers', terms: ['pixel', 'RGB', 'additive color', 'resolution', 'framebuffer'] },
            { id: 'triangles', title: 'Everything is made of triangles', terms: ['mesh', 'vertex', 'vertex buffer', 'index buffer', 'levels of detail', 'normal', 'UV', 'attributes', 'winding order', 'backface culling'] },
            { id: 'projection', title: 'From 3D to a flat screen', terms: ['projection', 'camera', 'shader', 'vertex shader', 'matrices', 'clip space', 'frustum', 'field of view', 'orthographic', 'matrix'] },
            { id: 'raster', title: 'Which pixels it touches', terms: ['rasterization', 'rasterizer', 'fragment', 'aliasing', 'antialiasing', 'MSAA', 'edge function'] },
            { id: 'interpolation', title: 'What happens in between', terms: ['interpolation', 'barycentric coordinates', 'perspective-correct interpolation'] },
            { id: 'depth', title: 'Who is in front', terms: ['depth buffer', 'depth test', 'z-fighting', 'depth testing', 'z-buffer'] },
            { id: 'shading', title: 'What color it is', terms: ['fragment shader', 'parallelism', 'CPU', 'material'] },
            { id: 'takeaway', title: 'The map to take with you', terms: ['early-z', 'compute shaders', 'ray tracing'] }
        ],
        Page: lazy(() => import('./triangle-to-pixel'))
    },
    {
        slug: 'vectors',
        title: 'Vectors',
        summary: 'The arrows behind everything in graphics. With a parking sensor as the excuse: how far something is, whether it is in front, and on which side.',
        level: 'Basics',
        images: [vectorsSensor, vectorsSum, vectorsView, vectorsNormal],
        goals: ['Tell a point from a direction, and go from one place to another', 'Know when to normalize, and why', 'Understand what the dot and the cross product are for'],
        withoutCode: true,
        parts: [
            { id: 'see', title: 'What an arrow can do', terms: ['vectors'] },
            { id: 'arrow', title: 'A point and a direction', terms: ['point', 'vector', 'components', 'origin'] },
            { id: 'length', title: 'How long it is', terms: ['magnitude'] },
            { id: 'adding', title: 'One arrow after another', terms: ['velocity'] },
            { id: 'difference', title: 'From here to there', terms: ['distance'] },
            { id: 'unit', title: 'Only the direction', terms: ['scalar', 'normalizing', 'unit vector', 'NaN'] },
            { id: 'dot', title: 'How much two agree', terms: ['dot product', 'projection'] },
            { id: 'cross', title: 'Perpendicular to both', terms: ['cross product', 'right-hand rule', 'normal'] },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./vectors'))
    },
    {
        slug: 'angles-and-waves',
        title: 'Angles and waves',
        summary: 'Trigonometry with a wheel. From how much it turns to where its valve is, and from there to everything that swings, flows or breathes.',
        level: 'Basics',
        images: [anglesCircle, anglesAim, anglesWave, anglesSquare],
        goals: ['Think in radians, and know why they exist', 'See the sine and the cosine as the shadow of a point that turns', 'Animate with waves: amplitude, frequency and phase'],
        withoutCode: true,
        parts: [
            { id: 'see', title: 'A circle seen from the side', terms: ['wave'] },
            { id: 'radians', title: 'How to measure a turn', terms: ['radian', 'radius', 'degrees'] },
            { id: 'circle', title: 'From an angle to a point', terms: ['cosine', 'sine'] },
            { id: 'aim', title: 'From an arrow to its angle', terms: ['arctangent'] },
            { id: 'waves', title: 'Something that swings', terms: ['amplitude', 'frequency', 'hertz', 'period', 'phase'] },
            { id: 'travel', title: 'A wave that travels', terms: ['traveling wave'] },
            { id: 'adding', title: 'Waves on top of waves', terms: ['Gibbs phenomenon', 'octaves'] },
            { id: 'shapes', title: 'The shape of an animation', terms: ['remapping'] },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./angles-and-waves'))
    },
    {
        slug: 'uvs-to-stripes',
        title: 'From UVs to stripes',
        summary: 'Three steps to paint a pattern on a torus without any texture, then a twist to match by yourself.',
        level: 'Basics',
        images: [uv, bands, stripes, twist],
        goals: ['Know where you are on a surface', 'Repeat and cut a pattern'],
        parts: [
            { id: 'uv', title: 'See the UVs' },
            { id: 'bands', title: 'Repeat them' },
            { id: 'stripes', title: 'Cut and color' },
            { id: 'twist', title: 'Your turn: twist them' }
        ],
        Page: lazy(async () => {
            const [{ ClassicLesson }, { uvsToStripes }] = await Promise.all([import('./classic-lesson'), import('./uvs-to-stripes')]);
            return { default: ({ info }: { info: LessonInfo }) => createElement(ClassicLesson, { info, lesson: uvsToStripes }) };
        })
    },
    {
        slug: 'normals-to-light',
        title: 'From normals to light',
        summary: 'Why a ball looks round: normals, the cosine law and the dot product, from the theory to a lit sphere with a glow at its edge.',
        level: 'Surfaces',
        hidden: true,
        images: [normal, diffuse, lit, rim],
        goals: ['Read a normal by its color', 'Light a matte surface, and know where the formula comes from', 'Find out why a light looks wrong'],
        parts: [
            { id: 'see', title: 'What you will build', terms: ['ambient', 'diffuse', 'rim', 'shader'] },
            { id: 'surface', title: 'Which way a surface faces', terms: ['triangles', 'vertex', 'normal', 'vector', 'unit vector', 'rasterizer', 'interpolation', 'Phong shading', 'inverse transpose'] },
            { id: 'cosine', title: 'Why tilted surfaces are darker', terms: ['irradiance', 'directional light', 'Lambert’s cosine law'] },
            { id: 'dot', title: 'The dot product', terms: ['dot product', 'projection'] },
            { id: 'model', title: 'From light to color', terms: ['albedo', 'diffuse', 'Lambertian', 'global illumination', 'ambient', 'rendering equation', 'BRDF'] },
            { id: 'build', title: 'Build it' },
            { id: 'fix', title: 'Fix it' },
            { id: 'challenge', title: 'Your turn' },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./normals-to-light'))
    }
];

/** The ones that people can find. */
export const LESSONS = ALL_LESSONS.filter(({ hidden }) => !hidden);

export const lessonPath = (lesson: LessonInfo) => `/learn/${lesson.slug}`;
export const blockPath = ({ level }: LessonInfo) => `/learn#${BLOCKS.find((block) => block.level === level)!.id}`;
