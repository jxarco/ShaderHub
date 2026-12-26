import { useMemo } from 'react';
import type { LessonChallenge as Challenge, Scene } from '../lesson';
import { LessonChallenge } from '../lesson-challenge';
import { useBook } from './context';
import { WhenNear } from './when-near';

/** A picture to match, as a part of a lesson. */
export function Exercise({ challenge, model, channels }: { challenge: Challenge } & Pick<Scene, 'model' | 'channels'>) {
    const { info, language, progress } = useBook();
    const scene = useMemo<Scene>(() => ({ slug: info.slug, title: info.title, model, channels }), [info, model, channels]);
    return (
        <WhenNear className="min-h-[50rem]">
            <LessonChallenge scene={scene} challenge={challenge} language={language} progress={progress} />
        </WhenNear>
    );
}
