import { createContext, use } from 'react';
import type { Language } from '@/format/project';
import type { LessonInfo } from '../info';
import type { LessonProgress } from '../use-progress';

export interface Book {
    info: LessonInfo;
    language: Language;
    progress: LessonProgress;
}

export const BookContext = createContext<Book | null>(null);

/** The lesson that a block is in. */
export const useBook = () => use(BookContext)!;
