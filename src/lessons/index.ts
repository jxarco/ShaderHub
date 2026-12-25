import { createElement, lazy } from 'react';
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
import type { LessonInfo } from './info';

/** In reading order. */
export const LESSONS: LessonInfo[] = [
    {
        slug: 'triangle-to-pixel',
        title: 'From triangle to pixel',
        summary: 'How a 3D car ends up as light on a screen. The whole trip through the graphics pipeline, with figures to play with and no code.',
        level: 'Basics',
        images: [carVertices, carTriangles, carColors, carPicture],
        goals: ['Know what vertices, fragments and pixels are', 'Tell what the vertex shader, the rasterizer and the fragment shader do', 'Understand what people say about draw calls, aliasing or z-fighting'],
        withoutCode: true,
        parts: [
            { id: 'see', title: 'The whole trip' },
            { id: 'pixels', title: 'A picture is a grid of numbers' },
            { id: 'triangles', title: 'Everything is made of triangles' },
            { id: 'projection', title: 'From 3D to a flat screen' },
            { id: 'raster', title: 'Which pixels it touches' },
            { id: 'interpolation', title: 'What happens in between' },
            { id: 'depth', title: 'Who is in front' },
            { id: 'shading', title: 'What color it is' },
            { id: 'takeaway', title: 'The map to take with you' }
        ],
        Page: lazy(() => import('./triangle-to-pixel'))
    },
    {
        slug: 'normals-to-light',
        title: 'From normals to light',
        summary: 'Why a ball looks round: normals, the cosine law and the dot product, from the theory to a lit sphere with a glow at its edge.',
        level: 'Surfaces',
        images: [normal, diffuse, lit, rim],
        goals: ['Read a normal by its color', 'Light a matte surface, and know where the formula comes from', 'Find out why a light looks wrong'],
        parts: [
            { id: 'see', title: 'What you will build' },
            { id: 'surface', title: 'Which way a surface faces' },
            { id: 'cosine', title: 'Why tilted surfaces are darker' },
            { id: 'dot', title: 'The dot product' },
            { id: 'model', title: 'From light to color' },
            { id: 'build', title: 'Build it' },
            { id: 'fix', title: 'Fix it' },
            { id: 'challenge', title: 'Your turn' },
            { id: 'takeaway', title: 'Take it with you' }
        ],
        Page: lazy(() => import('./normals-to-light'))
    },
    {
        slug: 'uvs-to-stripes',
        title: 'From UVs to stripes',
        summary: 'Three steps to paint a pattern on a torus without any texture, then a twist to match by yourself.',
        level: 'Surfaces',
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
    }
];

export const lessonPath = (lesson: LessonInfo) => `/learn/${lesson.slug}`;
