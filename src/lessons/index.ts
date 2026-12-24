import type { Lesson } from './lesson';
import { normalsToLight } from './normals-to-light';
import { uvsToStripes } from './uvs-to-stripes';

/** In reading order. */
export const LESSONS: Lesson[] = [normalsToLight, uvsToStripes];

export const lessonPath = (lesson: Lesson) => `/learn/${lesson.slug}`;
