import { lazy } from 'react';
import anglesAim from '@/assets/lessons/angles-aim.jpg';
import anglesCircle from '@/assets/lessons/angles-circle.jpg';
import anglesSquare from '@/assets/lessons/angles-square.jpg';
import anglesWave from '@/assets/lessons/angles-wave.jpg';
import cameraBox from '@/assets/lessons/camera-box.jpg';
import cameraFilm from '@/assets/lessons/camera-film.jpg';
import cameraFlat from '@/assets/lessons/camera-flat.jpg';
import cameraSet from '@/assets/lessons/camera-set.jpg';
import carColors from '@/assets/lessons/car-colors.jpg';
import carPicture from '@/assets/lessons/car-picture.jpg';
import carTriangles from '@/assets/lessons/car-triangles.jpg';
import carVertices from '@/assets/lessons/car-vertices.jpg';
import firstFlat from '@/assets/lessons/first-flat.jpg';
import firstSky from '@/assets/lessons/first-sky.jpg';
import firstSun from '@/assets/lessons/first-sun.jpg';
import firstSunset from '@/assets/lessons/first-sunset.jpg';
import spaceArm from '@/assets/lessons/space-arm.jpg';
import spaceAxes from '@/assets/lessons/space-axes.jpg';
import spaceBasis from '@/assets/lessons/space-basis.jpg';
import spaceOrder from '@/assets/lessons/space-order.jpg';
import diffuse from '@/assets/lessons/sphere-diffuse.jpg';
import lit from '@/assets/lessons/sphere-lit.jpg';
import normal from '@/assets/lessons/sphere-normal.jpg';
import rim from '@/assets/lessons/sphere-rim.jpg';
import texturesImage from '@/assets/lessons/textures-image.jpg';
import texturesPaint from '@/assets/lessons/textures-paint.jpg';
import texturesTiles from '@/assets/lessons/textures-tiles.jpg';
import texturesWater from '@/assets/lessons/textures-water.jpg';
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
    { id: 'basics', level: 'Basics', text: 'The ground that everything else stands on: how a picture is made, the mathematics that you need, your first shaders, and how to place things in space.' },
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
        summary: 'How a 3D car ends up as light on a screen. The whole trip through the graphics pipeline, with figures to play with.',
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
        slug: 'first-shader',
        title: 'Your first shader',
        summary: 'A sunset over the sea, without a picture or a model. You write the color of every pixel, from a single line to something that moves.',
        level: 'Basics',
        images: [firstFlat, firstSky, firstSun, firstSunset],
        goals: ['Write a function that gives each pixel its color', 'Use the place, the size of the picture and the time', 'Draw something round without drawing it'],
        parts: [
            { id: 'see', title: 'What you will write', terms: ['fragment shader'] },
            { id: 'function', title: 'One function for every pixel', terms: ['function', 'variable', 'alpha', 'type', 'float', 'GLSL', 'WGSL', 'return', 'vec3', 'mainImage'] },
            { id: 'place', title: 'Where am I?', terms: ['resolution', 'normalized', 'coordinates', 'fragUV', 'fragCoord'] },
            { id: 'color', title: 'From one color to another', terms: ['linear interpolation', 'lerp', 'mix', 'gradient'] },
            { id: 'uniforms', title: 'What everybody knows', terms: ['uniform', 'iTime', 'animation'] },
            { id: 'build', title: 'Build it' },
            { id: 'fix', title: 'Fix it' },
            { id: 'challenge', title: 'Your turn' },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./first-shader'))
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
        summary: 'How to paint a pattern without an image. A few small functions that repeat, cut, fold and mix, first as curves and then on a candy.',
        level: 'Basics',
        images: [uv, bands, stripes, twist],
        goals: ['Know where you are on a surface, with its UVs', 'See a function as a curve and as a picture at the same time', 'Make a pattern with clean edges, and join it with others'],
        parts: [
            { id: 'see', title: 'What you will build', terms: ['procedural'] },
            { id: 'uv', title: 'An address for every point', terms: ['UV coordinates', 'seam', 'texcoord', 'unwrapping'] },
            { id: 'repeat', title: 'Repeat it', terms: ['domain repetition', 'fract', 'floor', 'tiling'] },
            { id: 'cut', title: 'Cut it', terms: ['mask', 'derivative', 'step', 'smoothstep', 'fwidth'] },
            { id: 'fold', title: 'Fold it, bend it', terms: ['remapping', 'abs', 'pow', 'clamp'] },
            { id: 'masks', title: 'One mask over another', terms: ['checkerboard'] },
            { id: 'build', title: 'Build it' },
            { id: 'fix', title: 'Fix it' },
            { id: 'challenge', title: 'Your turn' },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./uvs-to-stripes'))
    },
    {
        slug: 'textures',
        title: 'Textures',
        summary: 'How an image gets onto a model. What there is between its pixels, out of its edges and far away, until a clean ball is covered in rust.',
        level: 'Basics',
        images: [texturesImage, texturesTiles, texturesWater, texturesPaint],
        goals: ['Read an image, repeat it and deform it', 'Choose how to read it, and know why things flicker far away', 'Mix two materials with a mask'],
        parts: [
            { id: 'see', title: 'What you will build', terms: ['texture'] },
            { id: 'image', title: 'Where to look', terms: ['sampling', 'texel', 'sampler', 'UV mapping'] },
            { id: 'filter', title: 'Between two texels', terms: ['bilinear filtering', 'nearest filtering'] },
            { id: 'wrap', title: 'Out of the image', terms: ['wrap mode', 'tileable', 'repeat', 'clamp', 'mirror'] },
            { id: 'mipmaps', title: 'Far away', terms: ['mipmaps', 'trilinear filtering', 'Anisotropic filtering', 'minification'] },
            { id: 'color', title: 'Numbers that are not light', terms: ['sRGB', 'gamma', 'linear color', 'color space'] },
            { id: 'build', title: 'Build it' },
            { id: 'fix', title: 'Fix it' },
            { id: 'challenge', title: 'Your turn' },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./textures'))
    },
    {
        slug: 'transformations',
        title: 'Transformations',
        summary: 'How to move, turn and scale things in space. What the numbers of a matrix mean, why their order matters, and who measures from where.',
        level: 'Basics',
        withoutCode: true,
        images: [spaceBasis, spaceOrder, spaceArm, spaceAxes],
        goals: ['Read a matrix by its columns', 'Put transformations in the right order', 'Go from the space of an object to the world, and back'],
        parts: [
            { id: 'see', title: 'Sixteen numbers', terms: ['transformation', 'matrix'] },
            { id: 'three', title: 'Move, turn and scale', terms: ['translation', 'rotation', 'scale', 'origin', 'pivot'] },
            { id: 'matrix', title: 'What the numbers mean', terms: ['basis', 'identity', 'determinant', 'inverse'] },
            { id: 'order', title: 'The order matters', terms: ['TRS'] },
            { id: 'fourth', title: 'The fourth number', terms: ['homogeneous coordinates'] },
            { id: 'spaces', title: 'Who is measuring', terms: ['space', 'object space', 'world space', 'model matrix', 'local space'] },
            { id: 'hierarchy', title: 'Things that hang from others', terms: ['hierarchy', 'parent'] },
            { id: 'angles', title: 'Turning in space', terms: ['yaw', 'pitch', 'roll', 'Euler angles', 'gimbal lock', 'quaternion'] },
            { id: 'axes', title: 'Nobody agrees on the axes', terms: ['handedness', 'Unity', 'Unreal', 'Blender', 'glTF'] },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./transformations'))
    },
    {
        slug: '3d-camera',
        title: 'The 3D camera',
        summary: 'What a camera is for a GPU. Why the world moves instead of it, what a lens does, and the whole trip of a point from its model to a pixel.',
        level: 'Basics',
        withoutCode: true,
        images: [cameraSet, cameraFlat, cameraBox, cameraFilm],
        goals: ['Place a camera, and choose its field of view', 'Know why things are cut or flicker, and how to avoid it', 'Follow a point through all of its spaces'],
        parts: [
            { id: 'see', title: 'A film set', terms: ['camera'] },
            { id: 'view', title: 'The world moves', terms: ['view matrix', 'view space', 'look-at', 'camera space'] },
            { id: 'lens', title: 'The lens', terms: ['field of view', 'dolly zoom', 'FOV'] },
            { id: 'orthographic', title: 'Without perspective', terms: ['orthographic'] },
            { id: 'planes', title: 'Where it starts and ends', terms: ['near plane', 'far plane', 'frustum', 'frustum culling', 'clipping'] },
            { id: 'depth', title: 'Two things in the same place', terms: ['z-fighting', 'reversed Z', 'depth buffer'] },
            { id: 'trip', title: 'The whole trip of a point', terms: ['projection matrix', 'clip space', 'perspective divide', 'normalized device coordinates', 'NDC'] },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./3d-camera'))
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
