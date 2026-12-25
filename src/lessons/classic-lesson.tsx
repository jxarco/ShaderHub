import { useRef, useState } from 'react';
import { useLanguage } from '@/hooks/use-language';
import { LessonFrame } from './book/lesson-frame';
import type { LessonInfo } from './info';
import type { Lesson } from './lesson';
import { LessonChallenge } from './lesson-challenge';
import { LessonSteps } from './lesson-steps';
import { useProgress } from './use-progress';

/** A lesson with some steps in the same place, and a challenge. */
export function ClassicLesson({ info, lesson }: { info: LessonInfo; lesson: Lesson }) {
    const { steps, challenge } = lesson;
    const { language, setLanguage } = useLanguage();
    const progress = useProgress(lesson.slug);
    const { done, complete } = progress;
    // Comes back to where you left it
    const [stepId, setStepId] = useState(() => (steps.find(({ id }) => !done.includes(id)) ?? steps[0]).id);
    const stepsSection = useRef<HTMLElement>(null);
    const challengeSection = useRef<HTMLElement>(null);

    // A step is done once you move on from it
    const goTo = (id: string) => {
        const position = (stepId: string) => steps.findIndex((step) => step.id === stepId);
        if (position(id) > position(stepId)) complete(stepId);
        setStepId(id);
    };
    const showChallenge = () => challengeSection.current?.scrollIntoView({ behavior: 'smooth' });
    const finishSteps = () => {
        complete(stepId);
        showChallenge();
    };

    return (
        <LessonFrame
            info={info}
            intro={<p>{lesson.intro}</p>}
            language={language}
            onLanguage={setLanguage}
            current={stepId}
            done={done}
            onGo={(id) => {
                if (id === challenge.id) return showChallenge();
                goTo(id);
                stepsSection.current?.scrollIntoView({ behavior: 'smooth' });
            }}
        >
            <section ref={stepsSection} aria-label="Steps" className="scroll-mt-6">
                <LessonSteps lesson={lesson} language={language} progress={progress} stepId={stepId} onStep={goTo} onFinish={finishSteps} />
            </section>
            <section ref={challengeSection} aria-label="Challenge" className="scroll-mt-6 border-t pt-9">
                <LessonChallenge scene={lesson} challenge={challenge} language={language} progress={progress} />
            </section>
        </LessonFrame>
    );
}
