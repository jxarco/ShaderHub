import { Suspense } from 'react';
import { useParams } from 'react-router';
import { ALL_LESSONS } from '@/lessons';
import { NoticePage } from './notice-page';

export function LessonPage() {
    const { slug } = useParams();
    const lesson = ALL_LESSONS.find((lesson) => lesson.slug === slug);
    if (!lesson) return <NoticePage title="Lesson not found" text="The address may be wrong, or the lesson may have moved." action={{ to: '/learn', label: 'Go to the lessons' }} />;
    const { Page } = lesson;
    return (
        <Suspense
            fallback={
                <main aria-busy="true" className="grid min-h-[60vh] place-content-center text-muted-foreground">
                    <p role="status">Opening the lesson</p>
                </main>
            }
        >
            <Page key={lesson.slug} info={lesson} />
        </Suspense>
    );
}
